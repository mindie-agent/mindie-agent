# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strictly zero-side-effect read-only environment and installation health doctor.

[Role] Diagnoses runtime version drift, WSL2 DrvFS violations, `pointers.json` & slot
integrity, `<50L` stable shim validity, read-only SQLite health, privacy consent integrity,
8-host registration health, and optional `--remote` SSH/machines readiness.
[Invariants]
- Strictly 0 disk writes: NEVER creates directories, `.lock`/`.inuse` files, SQLite files,
  or `-wal`/`-shm` sidecars (`SqlitePolicy(create=False, readonly=True)`).
- Time-bounded: <=5s local mode, <=15s `--remote` mode.
- All subprocess calls (optional `--remote` SSH probe) route exclusively via `core.process.run_owned()`.
- Always handles `except TimeoutError: raise` before `except OSError:`.
- Exposes `run_doctor(argv=None) -> int` and alias `main = run_doctor` for `cli/main.py`.
[Timeouts & Locks] Zero write locks acquired; read-only queries strictly bounded by `Deadline`.
[Side-Effect Policy] Strictly read-only across all code paths.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sqlite3
import stat
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mindie_agent.coord.machines import MachinesRegistryError, _read_raw_document, machine_from_dict
from mindie_agent.core.consent import ConsentState, read_consent
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, ExitCode, MindieCoreError, OutcomeState, PreconditionError
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_wsl_drvfs,
    resolve_config_home,
    resolve_data_home,
    resolve_diagnostics_root,
    resolve_effective_cache_home,
    resolve_exp_ledger_path,
    resolve_machines_path,
    resolve_reporter_db_path,
    which_native,
)
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.runtime import RuntimeVersionInfo, runtime_version_info
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install.api import HostHealthItem, HostId, HostInstaller
from mindie_agent.install.installer import load_host_installers
from mindie_agent.install.shim import verify_shim_readonly
from mindie_agent.install.updater import (
    _read_corpora_manifest_version,
    read_pointers,
    read_update_state,
    slot_python_path,
)
from mindie_agent.knowledge.snapshot import (
    COMPACT_FEED_MANIFEST_NAME,
    resolve_active_feeds_root,
    scan_nodes_tree,
)
from mindie_agent.remote.api import RemoteError, TargetSpec
from mindie_agent.remote.ssh_pool import build_ssh_argv, discover_ssh_binary
from mindie_agent.remote.target import target_from_machine_entry

__all__ = (
    "DEFAULT_LOCAL_TIMEOUT_S",
    "DEFAULT_REMOTE_TIMEOUT_S",
    "DOCTOR_REPORT_SCHEMA",
    "DoctorCheckItem",
    "DoctorReport",
    "main",
    "run_doctor",
    "run_doctor_checks",
)

DOCTOR_REPORT_SCHEMA: Literal["mindie-doctor-report/1"] = "mindie-doctor-report/1"
DEFAULT_LOCAL_TIMEOUT_S: float = 5.0
DEFAULT_REMOTE_TIMEOUT_S: float = 15.0
_HostRegistryInput = Sequence[HostInstaller] | Mapping[HostId, HostInstaller] | None
_CheckStatus = Literal["ok", "info", "warn", "fail"]


@dataclass(frozen=True, slots=True)
class DoctorCheckItem:
    """Single read-only diagnostic check result."""

    name: str
    status: _CheckStatus
    details: str
    remediation: str | None = None
    error_code: str | None = None
    machine_errors: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """Complete read-only health report emitted by `run_doctor_checks()`."""

    ok: bool
    exit_code: ExitCode
    platform: PlatformKind
    remote_checked: bool
    version: RuntimeVersionInfo
    checks: tuple[DoctorCheckItem, ...]
    hosts: tuple[HostHealthItem, ...]
    elapsed_ms: float
    schema: Literal["mindie-doctor-report/1"] = DOCTOR_REPORT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "ok": self.ok,
            "exit_code": int(self.exit_code),
            "platform": self.platform.value,
            "remote_checked": self.remote_checked,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "version": {
                "loaded_version": self.version.loaded_version,
                "active_disk_version": self.version.active_disk_version,
                "active_slot_id": self.version.active_slot_id,
                "previous_slot_id": self.version.previous_slot_id,
                "restart_required": self.version.restart_required,
                "platform_abi_key": self.version.platform_abi_key,
            },
            "checks": [
                {
                    "name": item.name,
                    "status": item.status,
                    "details": item.details,
                    "remediation": item.remediation,
                    "error_code": item.error_code,
                    **({"machine_errors": dict(item.machine_errors)} if item.machine_errors else {}),
                }
                for item in self.checks
            ],
            "hosts": [
                {
                    "host_id": h.host_id,
                    "status": h.status,
                    "details": h.details,
                    "remediation": h.remediation,
                }
                for h in self.hosts
            ],
        }


def _check_drvfs(data_home: Path, diagnostics_root: Path) -> DoctorCheckItem:
    flagged: list[str] = []
    if is_wsl_drvfs(data_home):
        flagged.append(f"MINDIE_DATA_HOME={data_home}")
    if is_wsl_drvfs(diagnostics_root):
        flagged.append(f"MINDIE_DIAGNOSTICS_ROOT={diagnostics_root}")
    if flagged:
        return DoctorCheckItem(
            name="drvfs",
            status="fail",
            details=f"Writable runtime/SQLite paths resolve onto WSL2 DrvFS: {', '.join(flagged)}",
            remediation="Move MINDIE_DATA_HOME to a native Linux path (e.g. ~/.local/share/mindie-agent).",
            error_code="DRVFS_UNSUPPORTED",
        )
    return DoctorCheckItem(
        name="drvfs",
        status="ok",
        details="Runtime and diagnostics paths are not on WSL2 DrvFS.",
    )


def _check_pointers(
    data_home: Path,
    plat: PlatformKind,
) -> tuple[DoctorCheckItem, bool]:
    pointers_path = data_home / "runtime" / "pointers.json"
    runtimes_dir = data_home / "runtime" / "runtimes"
    try:
        ptrs = read_pointers(data_home)
    except PreconditionError as exc:
        return (
            DoctorCheckItem("pointers", "fail", str(exc), exc.remediation, exc.error_code),
            True,
        )
    if ptrs is None:
        return (
            DoctorCheckItem(
                name="pointers",
                status="info",
                details=f"not_initialized ({pointers_path} absent; wheel/dev runtime mode)",
                remediation="Run `mindie-agent install --host auto` to initialize managed slots.",
            ),
            False,
        )

    cur_py = slot_python_path(runtimes_dir / ptrs.current, platform_kind=plat)
    try:
        current_usable = cur_py.is_file()
        prev_ok = bool(
            ptrs.previous and slot_python_path(runtimes_dir / ptrs.previous, platform_kind=plat).is_file()
        )
        if current_usable:
            slot_count = sum(stat.S_ISDIR(entry.stat().st_mode) for entry in runtimes_dir.iterdir())
    except TimeoutError:
        raise
    except OSError as exc:
        return (
            DoctorCheckItem(
                "pointers", "fail", f"Cannot inventory {runtimes_dir}: {exc}",
                "Verify access to the runtime slots.", "RUNTIME_SLOT_INVENTORY_UNAVAILABLE",
            ),
            True,
        )

    if not current_usable:
        fb = f" (previous={ptrs.previous} usable for rollback)" if prev_ok else " (no usable previous slot)"
        return (
            DoctorCheckItem(
                name="pointers",
                status="fail",
                details=f"Active slot {ptrs.current} missing runtime Python{fb}.",
                remediation="Run `mindie-agent update rollback` or `mindie-agent update apply`.",
                error_code="RUNTIME_MISSING",
            ),
            True,
        )

    if slot_count > 2:
        return (
            DoctorCheckItem(
                name="pointers",
                status="warn",
                details=(
                    f"current={ptrs.current}, previous={ptrs.previous}, "
                    f"rev={ptrs.channel_revision}, slots_on_disk={slot_count} (>2 awaiting GC)"
                ),
                remediation="Close legacy sessions or run `mindie-agent update apply` to sweep retired slots.",
            ),
            True,
        )

    return (
        DoctorCheckItem(
            name="pointers",
            status="ok",
            details=(
                f"current={ptrs.current}, previous={ptrs.previous}, "
                f"rev={ptrs.channel_revision}, slots_on_disk={slot_count}"
            ),
        ),
        True,
    )


def _check_shim(data_home: Path, plat: PlatformKind, *, pointers_present: bool) -> DoctorCheckItem:
    ver = verify_shim_readonly(data_home=data_home, platform_kind=plat)
    if not ver.exists:
        if pointers_present:
            return DoctorCheckItem(
                name="shim",
                status="fail",
                details=f"Stable shim missing at {ver.shim_path} despite active pointers.json.",
                remediation="Re-run `mindie-agent install --host auto` to regenerate mindie_shim.py.",
                error_code="SHIM_MISSING",
            )
        return DoctorCheckItem(
            name="shim",
            status="info",
            details=f"not_initialized ({ver.shim_path} absent)",
            remediation="Run `mindie-agent install --host auto` to install the <50L shim.",
        )

    if not ver.ok:
        return DoctorCheckItem(
            name="shim",
            status="fail",
            details=f"Shim validation failed ({ver.line_count}L): {', '.join(ver.errors)}",
            remediation="Regenerate the <50L shim via `mindie-agent update apply` or reinstall.",
            error_code="SHIM_INVALID",
        )
    if not ver.wrapper_exists:
        return DoctorCheckItem(
            name="shim",
            status="warn",
            details=f"Shim OK ({ver.line_count}L), but CLI wrapper missing at {ver.wrapper_path}.",
            remediation="Re-run install to regenerate bin/mindie-agent wrapper.",
        )
    return DoctorCheckItem(
        name="shim",
        status="ok",
        details=f"Shim OK ({ver.line_count}L, template_match={ver.matches_template}, wrapper_ok=True).",
    )


def _check_sqlite_databases(
    data_home: Path,
    diagnostics_root: Path,
    deadline: Deadline,
    *,
    kb_root: Path,
) -> DoctorCheckItem:
    candidates = (
        ("kb", kb_root / "kb-state.sqlite3"),
        ("diagnostics", resolve_reporter_db_path(diagnostics_root)),
        ("exp", resolve_exp_ledger_path(data_home)),
    )
    summaries: list[str] = []
    failures: list[str] = []

    for label, db_path in candidates:
        if deadline.is_expired():
            failures.append(f"{label}:timeout")
            break
        policy = SqlitePolicy(
            create=False,
            readonly=True,
            busy_timeout_ms=1000,
            sealed_snapshot=not any(Path(f"{db_path}-{suffix}").exists() for suffix in ("shm", "wal")),
        )
        try:
            conn = open_database(db_path, policy=policy, deadline=deadline)
        except TimeoutError:
            failures.append(f"{label}:timeout")
            continue
        except (sqlite3.Error, OSError) as exc:
            failures.append(f"{label}:corrupt({type(exc).__name__})")
            continue
        if conn is None:
            summaries.append(f"{label}=not_initialized")
            continue
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()
            journal = str(mode[0]).lower() if mode else "unavailable"
            if journal == "delete" and not any(Path(f"{db_path}-{suffix}").exists() for suffix in ("shm", "wal")):
                # SQLite reports DELETE on immutable handles. Read the file-format version bytes
                # to verify persisted WAL mode without creating sidecars.
                with db_path.open("rb") as db_file:
                    header = db_file.read(20)
                if header.startswith(b"SQLite format 3\x00") and header[18:20] == b"\x02\x02":
                    journal = "wal"
            if journal != "wal":
                failures.append(f"{label}:journal_mode={journal}")
                continue
            row = conn.execute("PRAGMA quick_check;").fetchone()
            verdict = str(row[0]) if row else "unknown"
            if verdict.lower() != "ok":
                failures.append(f"{label}:quick_check={verdict}")
            else:
                summaries.append(f"{label}=ok")
        except TimeoutError:
            failures.append(f"{label}:timeout")
        except (sqlite3.Error, OSError) as exc:
            failures.append(f"{label}:error({type(exc).__name__})")
        finally:
            try:
                conn.close()
            except TimeoutError:
                raise
            except (sqlite3.Error, OSError) as exc:
                record_degraded("DOCTOR_SQLITE_CLOSE_FAILED", f"{label}:{type(exc).__name__}: {exc}")
                summaries.append(f"{label}=close_warn")

    if failures:
        return DoctorCheckItem(
            name="sqlite",
            status="fail",
            details=f"SQLite read-only check failed: {', '.join(failures)} ({', '.join(summaries)})",
            remediation="Inspect or back up and rebuild the affected SQLite database; doctor never auto-unlinks.",
            error_code="SQLITE_UNHEALTHY",
        )
    return DoctorCheckItem(
        name="sqlite",
        status="ok",
        details=f"Read-only SQLite checks passed (zero DB/WAL created): {', '.join(summaries)}",
    )


def _check_kb_corpora(kb_home: Path) -> DoctorCheckItem:
    """Verify the configured active release with the Knowledge feed reader."""
    override = os.environ.get("MINDIE_KB_FEEDS_ROOT", "").strip()
    pointer = kb_home / "feeds" / "active-pointer.json"
    location = Path(override).expanduser() if override else pointer
    try:
        try:
            location.lstat()
        except FileNotFoundError:
            if override:
                raise
            return DoctorCheckItem(
                "kb_corpora", "warn", f"No active feed at {pointer}.",
                "Run `mindie kb sync --offline-bundle <archive>` or reinstall with corpora.",
            )
        release, release_sha, pointer_version = resolve_active_feeds_root(
            kb_home, allow_repo_fallback=False,
        )
        if release is None or (override and release != location.resolve(strict=True)):
            raise ValueError(f"active feed release {release_sha or 'identity unavailable'} cannot be resolved")
        location = release
        if not override:
            feed_dir = pointer.parent.resolve()
            if not re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", release_sha) or release.resolve() not in (
                feed_dir / "r" / release_sha[:16], feed_dir / "releases" / release_sha,
            ):
                raise ValueError(f"active release directory does not match its identity {release_sha!r}")
        version = _read_corpora_manifest_version(release)
        if release_sha and version != pointer_version:
            raise ValueError(f"release {release_sha} has corpus version {version}; pointer declares {pointer_version}")
        compact_path = release / COMPACT_FEED_MANIFEST_NAME
        try:
            compact_mode = compact_path.lstat().st_mode
        except FileNotFoundError:
            if (release / "n").is_dir():
                raise ValueError(f"Compact feed units lack {compact_path.name}") from None
        else:
            if not stat.S_ISREG(compact_mode):
                raise ValueError(f"Compact metadata is not a regular file: {compact_path}")
        count = len(scan_nodes_tree(release, source_layer="feed"))
        if not count:
            raise ValueError("active release contains no valid feed units")
    except TimeoutError:
        raise
    except (OSError, ValueError, MindieCoreError) as exc:
        return DoctorCheckItem(
            "kb_corpora", "fail", f"Active KB feed at {location}: {exc}",
            "Resync the configured feed or reinstall with a verified corpus archive.", "KB_FEED_INVALID",
        )
    return DoctorCheckItem("kb_corpora", "ok", f"units={count}, release={location}, corpus_version={version}")


def _check_kb_local(kb_home: Path) -> DoctorCheckItem:
    local = kb_home / "local"
    try:
        count = len(scan_nodes_tree(local, source_layer="local"))
    except TimeoutError:
        raise
    except (OSError, ValueError, PreconditionError) as exc:
        return DoctorCheckItem(
            "kb_local", "warn", f"Local KB inventory at {local}: {exc}", error_code="KB_LOCAL_INVENTORY_UNAVAILABLE",
        )
    return DoctorCheckItem("kb_local", "info", f"units={count}, local_root={local}")


def _check_privacy(config_home: Path) -> DoctorCheckItem:
    decision = read_consent(config_home=config_home)
    if decision.state is ConsentState.UNAVAILABLE:
        return DoctorCheckItem(
            name="privacy",
            status="fail",
            details=f"privacy.json is unreadable or corrupt ({decision.reason}); outbound exports paused.",
            remediation="Fix or rewrite privacy.json via `mindie-agent sharing set local-only`.",
            error_code="CONSENT_UNAVAILABLE",
        )
    if decision.record is None:
        return DoctorCheckItem(
            name="privacy",
            status="info",
            details="not_initialized (defaults to local-only; zero outbound telemetry)",
        )
    return DoctorCheckItem(
        name="privacy",
        status="ok",
        details=(
            f"tier={decision.record.tier.value}, "
            f"rev={decision.record.choice_revision}, "
            f"roots={len(decision.record.project_roots)}"
        ),
    )


def _check_update_cache(cache_home: Path) -> DoctorCheckItem:
    try:
        state = read_update_state(cache_home=cache_home)
    except PreconditionError as exc:
        return DoctorCheckItem("update_cache", "fail", str(exc), exc.remediation, exc.error_code)
    if state is None:
        return DoctorCheckItem(
            name="update_cache",
            status="info",
            details="no_cached_update_check",
        )
    if state.consecutive_failures > 0:
        return DoctorCheckItem(
            name="update_cache",
            status="warn",
            details=(
                f"consecutive_failures={state.consecutive_failures}, "
                f"last_error={state.last_error}, last_successful_check_epoch={state.last_successful_check}"
            ),
            remediation="Verify HTTPS access or use `--wheelhouse-dir` for offline updates.",
        )
    avail = state.available_version or "up_to_date"
    return DoctorCheckItem(
        name="update_cache",
        status="ok",
        details=f"available={avail}, last_check_epoch={int(state.last_check_epoch)}",
    )


def _check_remote(
    config_home: Path,
    deadline: Deadline,
    *,
    probe_ssh: bool = True,
) -> DoctorCheckItem:
    machines_path = resolve_machines_path(config_home)
    try:
        machines_path.lstat()
        machines = _read_raw_document(machines_path)["machines"]
        if machines_path.is_symlink():
            machines_path.stat()
    except TimeoutError:
        raise
    except FileNotFoundError as exc:
        if not machines_path.is_symlink():
            return DoctorCheckItem("remote", "info", f"No remote machine registry at {machines_path}.")
        return DoctorCheckItem("remote", "fail", str(exc), error_code="REMOTE_CONFIG_UNREADABLE")
    except MachinesRegistryError as exc:
        return DoctorCheckItem("remote", "fail", str(exc), exc.remediation, exc.error_code)
    except (OSError, UnicodeError) as exc:
        return DoctorCheckItem("remote", "fail", str(exc), error_code="REMOTE_CONFIG_UNREADABLE")

    targets: list[tuple[str, TargetSpec]] = []
    invalid: list[tuple[str, str]] = []
    for alias, entry in machines.items():
        try:
            if not isinstance(entry, dict):
                raise ValueError("expected a machine object")
            # Validate the endpoint before the typed registry record can coerce ssh_port.
            port_key = "ssh_port" if "ssh_port" in entry else "port"
            if port_key in entry and entry[port_key] is None:
                raise ValueError(f"{port_key} must be a TCP port when supplied")
            target = target_from_machine_entry(alias, entry, force_mode="host", default_user="root")
            record = machine_from_dict(alias, entry)
            targets.append((record.alias, target))
        except (MachinesRegistryError, RemoteError, TypeError, ValueError, OverflowError) as exc:
            invalid.append((alias, str(exc)))
    if invalid:
        return DoctorCheckItem(
            "remote", "fail",
            f"Invalid machine registrations in machines.json ({len(targets)} valid): "
            + "; ".join(f"{alias!r}: {message}" for alias, message in invalid),
            "Correct the listed aliases in machines.json.", "MACHINES_SCHEMA_INVALID", tuple(invalid),
        )
    if not targets:
        return DoctorCheckItem(
            name="remote",
            status="info",
            details="machines.json present with 0 configured remote targets.",
        )

    try:
        ssh_bin_str = discover_ssh_binary()
    except RemoteError:
        return DoctorCheckItem(
            name="remote",
            status="warn",
            details=f"{len(targets)} remote target(s) configured, but native `ssh` binary not found on PATH.",
            remediation="Install OpenSSH client to enable remote checks.",
        )

    if not probe_ssh:
        return DoctorCheckItem(
            name="remote",
            status="ok",
            details=f"{len(targets)} remote target(s) configured; ssh={ssh_bin_str}.",
        )

    def _probe_one(label: str, spec: TargetSpec) -> tuple[str, bool, str]:
        remaining = deadline.remaining_s()
        if remaining <= 0.25:
            return label, False, f"{label}:budget_exhausted"
        connect_s = max(1, min(3, int(remaining)))
        probe_deadline = Deadline.from_timeout(min(remaining, 4.0), cleanup_grace_s=0.2)
        try:
            ssh_argv = build_ssh_argv(
                spec, "true", ssh_bin=ssh_bin_str, disable_mux=True, connect_timeout_s=connect_s,
            )
        except RemoteError as exc:
            return label, False, f"{label}:{exc.code}"
        res = run_owned(
            ProcessSpec(
                argv=tuple(ssh_argv),
                deadline=probe_deadline,
                max_capture_bytes=8192,
            )
        )
        if res.outcome is OutcomeState.SUCCEEDED:
            return label, True, ""
        return label, False, f"{label}:exit_{res.exit_code}"

    reachable: list[str] = []
    unreachable: list[str] = []
    max_workers = max(1, min(8, len(targets)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="doctor-ssh") as pool:
        futs = [pool.submit(_probe_one, label, spec) for label, spec in targets]
        for fut in futs:
            label, ok, err = fut.result()
            if ok:
                reachable.append(label)
            else:
                unreachable.append(err)

    if unreachable:
        return DoctorCheckItem(
            name="remote",
            status="warn",
            details=f"reachable={len(reachable)}/{len(targets)} ({', '.join(unreachable)})",
            remediation="Verify SSH keys in $MINDIE_CONFIG_HOME/ssh and network connectivity.",
        )
    return DoctorCheckItem(
        name="remote",
        status="ok",
        details=f"All {len(reachable)} remote target(s) reachable via parallel BatchMode SSH.",
    )


def _check_diagnostics_status(
    *,
    config_home: Path,
    data_home: Path,
    diagnostics_root: Path,
) -> DoctorCheckItem:
    try:
        from mindie_agent.diagnostics.bundle_doctor import run_diag_status

        rep = run_diag_status(
            config_home=config_home,
            data_home=data_home,
            diagnostics_root=diagnostics_root,
        )
        return DoctorCheckItem(
            name="diagnostics",
            status="ok" if rep.overall_status == "healthy" else "warn",
            details=f"status={rep.overall_status}, recent_failures={len(rep.recent_failures)}",
            remediation="\n".join(rep.remediations) or None,
        )
    except Exception as exc:
        return DoctorCheckItem(
            name="diagnostics",
            status="info",
            details=f"diagnostics_status_unavailable:{type(exc).__name__}",
        )


def _check_offload_readiness(data_home: Path) -> DoctorCheckItem:
    try:
        from mindie_agent.core.host_spec import detect_host_spec
        from mindie_agent.offload.router import LocalProbeSnapshot, collect_doctor_readiness

        spec = detect_host_spec()
        gib = 1024.0 * 1024.0 * 1024.0
        snap = LocalProbeSnapshot(
            cpu_count=max(1, spec.cpu_count),
            total_ram_gib=round(spec.mem_total_bytes / gib, 3),
            available_ram_gib=round(spec.mem_available_bytes / gib, 3),
            c11_accel_available=False,
            c11_accel_active=False,
            compiler_available=bool(which_native("clang") or which_native("gcc") or which_native("cc")),
            compiler_name="clang" if which_native("clang") else ("gcc" if which_native("gcc") else None),
            execution_backend="python_fallback",
        )
        del data_home
        rep = collect_doctor_readiness(include_remote=False, local_probe=snap)
        local_ok = bool(getattr(rep, "severity", "ok") != "fail")
        return DoctorCheckItem(
            name="offload_readiness",
            status="ok" if local_ok else "warn",
            details=f"backend={getattr(rep, 'execution_backend', 'python_fallback')}, cpu={snap.cpu_count}",
        )
    except Exception as exc:
        return DoctorCheckItem(
            name="offload_readiness",
            status="info",
            details=f"offload_readiness_unavailable:{type(exc).__name__}",
        )


def _check_enterprise_network(deadline: Deadline) -> DoctorCheckItem:
    try:
        from mindie_agent.core.net import probe_enterprise_network

        probe_rep = probe_enterprise_network(timeout_s=min(10.0, max(1.0, deadline.remaining_s())))
        ok = bool(getattr(probe_rep, "ok", True))
        summary = getattr(probe_rep, "summary", None) or json.dumps(
            probe_rep.to_dict() if hasattr(probe_rep, "to_dict") else {"ok": ok},
            separators=(",", ":"),
        )[:240]
        return DoctorCheckItem(
            name="network",
            status="ok" if ok else "warn",
            details=f"enterprise_network_probe: {summary}",
            remediation=None if ok else "See docs/install/enterprise-network.md for proxy/CA/airgap setup.",
        )
    except Exception as exc:
        return DoctorCheckItem(
            name="network",
            status="warn",
            details=f"enterprise_network_probe_error: {type(exc).__name__}: {exc}",
            remediation="Inspect proxy/CA settings or run with --airgap.",
        )


def run_doctor_checks(
    *,
    remote: bool = False,
    network: bool = False,
    probe_remote_ssh: bool = True,
    data_home: Path | None = None,
    config_home: Path | None = None,
    cache_home: Path | None = None,
    diagnostics_root: Path | None = None,
    host_installers: _HostRegistryInput = None,
    timeout_s: float | None = None,
    platform_kind: PlatformKind | None = None,
) -> DoctorReport:
    """Execute all read-only health checks strictly within <=5s (local) or <=15s (remote)."""
    started = time.perf_counter()
    max_budget = DEFAULT_REMOTE_TIMEOUT_S if (remote or network) else DEFAULT_LOCAL_TIMEOUT_S
    effective_timeout = max_budget if timeout_s is None else min(max_budget, max(0.1, timeout_s))
    deadline = Deadline.from_timeout(effective_timeout, cleanup_grace_s=0.2)

    plat = current_platform() if platform_kind is None else platform_kind
    base_data = resolve_data_home() if data_home is None else Path(data_home)
    base_cfg = resolve_config_home() if config_home is None else Path(config_home)
    base_cache = resolve_effective_cache_home(data_home, cache_home=cache_home, prefer_explicit_data_home=True)
    base_diag = resolve_diagnostics_root(data_home, diagnostics_root=diagnostics_root)
    kb_env = os.environ.get("MINDIE_KB_HOME", "").strip()
    kb_root = Path(kb_env).expanduser() if kb_env else base_data / "kb"

    ver_info = runtime_version_info(data_home=base_data)
    checks: list[DoctorCheckItem] = []

    checks.append(
        DoctorCheckItem(
            name="version",
            status="warn" if ver_info.restart_required else "ok",
            details=(
                f"loaded={ver_info.loaded_version}, "
                f"active_disk={ver_info.active_disk_version or 'none'}, "
                f"abi={ver_info.platform_abi_key}, "
                f"restart_required={ver_info.restart_required}"
            ),
            remediation="Restart your host session to load the newly active generation."
            if ver_info.restart_required
            else None,
        )
    )

    fb_from = os.environ.get("MINDIE_SHIM_FALLBACK_FROM", "").strip()
    if fb_from:
        checks.append(
            DoctorCheckItem(
                name="shim_fallback",
                status="warn",
                details=(
                    f"degraded=True: shim fell back from broken slot {fb_from} "
                    f"to {os.environ.get('MINDIE_SHIM_ACTIVE_SLOT', 'previous')}"
                ),
                remediation="Run `mindie-agent update apply` or reinstall to repair active generation slot.",
            )
        )

    drvfs_item = _check_drvfs(base_data, base_diag)
    checks.append(drvfs_item)

    pointers_item, pointers_present = _check_pointers(base_data, plat)
    checks.append(pointers_item)
    checks.append(_check_shim(base_data, plat, pointers_present=pointers_present))
    checks.append(_check_sqlite_databases(base_data, base_diag, deadline, kb_root=kb_root))
    checks.append(_check_kb_corpora(kb_root))
    checks.append(_check_kb_local(kb_root))
    checks.append(_check_privacy(base_cfg))
    checks.append(_check_update_cache(base_cache))
    checks.append(_check_diagnostics_status(config_home=base_cfg, data_home=base_data, diagnostics_root=base_diag))
    checks.append(_check_offload_readiness(base_data))

    host_items: list[HostHealthItem] = []
    try:
        drivers = load_host_installers(host_installers, platform_kind=plat)
    except PreconditionError as exc:
        checks.append(DoctorCheckItem("hosts", "fail", str(exc), exc.remediation, exc.error_code))
    else:
        for hid, drv in drivers.items():
            if deadline.is_expired():
                host_items.append(HostHealthItem(hid, "misconfigured", "Verification budget expired."))
                continue
            try:
                host_items.append(drv.verify_readonly(drv.detect()))
            except TimeoutError as exc:
                record_degraded("DOCTOR_HOST_VERIFICATION_TIMEOUT", f"{hid}: {exc}")
                host_items.append(HostHealthItem(hid, "misconfigured", f"Verification timed out: {exc}"))
            except (OSError, PreconditionError, ValueError, TypeError) as exc:
                host_items.append(HostHealthItem(hid, "misconfigured", f"Verification failed: {exc}"))

        unhealthy = [f"{h.host_id}:{h.status}" for h in host_items if h.status in ("misconfigured", "stale_pointer")]
        uninstalled = [h.host_id for h in host_items if h.status == "not_installed"]
        healthy = [h.host_id for h in host_items if h.status == "healthy"]
        summaries = []
        if healthy:
            summaries.append("Healthy: " + ", ".join(healthy))
        if uninstalled:
            summaries.append("Not installed: " + ", ".join(uninstalled))
        if unhealthy:
            summaries.append("Unhealthy: " + ", ".join(unhealthy))
        checks.append(DoctorCheckItem(
            "hosts", "fail" if unhealthy else ("ok" if healthy else "info"),
            ". ".join(summaries) or "No host drivers requested.",
            "Repair the listed host registrations with `mindie-agent install --host <id>`." if unhealthy else None,
            "HOST_MISCONFIGURED" if unhealthy else None,
        ))

    if remote:
        checks.append(_check_remote(base_cfg, deadline, probe_ssh=probe_remote_ssh))
    if network:
        checks.append(_check_enterprise_network(deadline))

    has_fail = any(item.status == "fail" for item in checks)
    if drvfs_item.status == "fail":
        exit_code = ExitCode.PRECONDITION_DENIED
    elif has_fail:
        exit_code = ExitCode.RUNTIME_ERROR
    else:
        exit_code = ExitCode.OK

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return DoctorReport(
        ok=not has_fail,
        exit_code=exit_code,
        platform=plat,
        remote_checked=remote,
        version=ver_info,
        checks=tuple(checks),
        hosts=tuple(host_items),
        elapsed_ms=elapsed_ms,
    )


def _format_text_report(report: DoctorReport) -> str:
    lines = [
        f"mindie-agent doctor ({report.platform.value}, {report.elapsed_ms:.1f}ms): "
        + ("OK" if report.ok else "FAIL"),
    ]
    for item in report.checks:
        lines.append(f"  [{item.status.upper():4s}] {item.name}: {item.details}")
        if item.remediation and item.status in ("warn", "fail"):
            lines.append(f"         remediation: {item.remediation}")
    for host in report.hosts:
        lines.append(f"  [HOST] {host.host_id}: {host.status} - {host.details}")
    return "\n".join(lines) + "\n"


def build_doctor_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for `mindie-agent doctor` (used by `--schema` and `--json` guard)."""
    parser = argparse.ArgumentParser(
        prog="mindie-agent doctor",
        description="Read-only zero-side-effect health check for MindIE-Agent.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Include remote machines.json and parallel BatchMode SSH checks (<=15s budget).",
    )
    parser.add_argument(
        "--network",
        action="store_true",
        help="Run zero-write enterprise network/proxy/CA probe (<=10s budget).",
    )
    parser.add_argument("--data-home", type=Path, default=None, help="Override MINDIE_DATA_HOME.")
    parser.add_argument("--config-home", type=Path, default=None, help="Override MINDIE_CONFIG_HOME.")
    parser.add_argument(
        "--diagnostics-root",
        type=Path,
        default=None,
        help="Override MINDIE_DIAGNOSTICS_ROOT.",
    )
    return parser


def run_doctor(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint (`mindie-agent doctor [--json] [--remote] [--network]`) for `cli/main.py`."""
    parser = build_doctor_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = run_doctor_checks(
        remote=args.remote,
        network=args.network,
        data_home=args.data_home,
        config_home=args.config_home,
        diagnostics_root=args.diagnostics_root,
    )
    if args.as_json:
        sys.stdout.write(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n")
    else:
        sys.stdout.write(_format_text_report(report))
    return int(report.exit_code)


main = run_doctor


if __name__ == "__main__":
    raise SystemExit(run_doctor())
