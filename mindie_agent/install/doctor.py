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
import sqlite3
import stat
import subprocess
import sys
import tarfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from mindie_agent.coord.machines import MachinesRegistryError, _read_raw_document, machine_from_dict
from mindie_agent.core.consent import ConsentState, read_consent
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import (
    Deadline,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    PreconditionError,
    StateCorruptError,
)
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_win_long_paths_enabled,
    is_wsl_drvfs,
    resolve_config_home,
    resolve_data_home,
    resolve_diagnostics_root,
    resolve_effective_cache_home,
    resolve_exp_ledger_path,
    resolve_machines_path,
    resolve_reporter_db_path,
)
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.runtime import (
    RuntimeVersionInfo,
    loaded_version,
    platform_abi_key,
    runtime_version_info,
)
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install.api import HostDetection, HostHealthItem, HostId, HostInstaller
from mindie_agent.install.installer import load_host_installers
from mindie_agent.install.path_guard import detect_cli_path_shadows
from mindie_agent.install.shim import verify_shim_readonly
from mindie_agent.install.updater import read_pointers, read_update_state, slot_python_path
from mindie_agent.knowledge.snapshot import (
    read_bundled_feed,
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
    execution_backend: str | None = None
    offload_recommended: bool | None = None
    severity: Literal["ok", "info", "warn", "error"] | None = None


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
    host_detections: tuple[HostDetection, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        executables = {item.host_id: item.binary_path is not None for item in self.host_detections}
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
                    **(
                        {
                            "execution_backend": item.execution_backend,
                            "offload_recommended": item.offload_recommended,
                            "severity": item.severity,
                        }
                        if item.name == "offload_readiness" else {}
                    ),
                }
                for item in self.checks
            ],
            "hosts": [
                {
                    "host_id": h.host_id,
                    "status": h.status,
                    "details": h.details,
                    "remediation": h.remediation,
                    "unregistered_profiles": list(h.unregistered_profiles),
                    "native_discovery": h.native_discovery,
                    "executable_present": executables.get(h.host_id),
                }
                for h in self.hosts
            ],
        }


def _check_drvfs(
    data_home: Path,
    diagnostics_root: Path,
    *,
    config_home: Path | None = None,
    cache_home: Path | None = None,
    mountinfo_path: Path | None = None,
) -> DoctorCheckItem:
    def _on_drvfs(path: Path) -> bool:
        return is_wsl_drvfs(path) if mountinfo_path is None else is_wsl_drvfs(path, mountinfo_path=mountinfo_path)

    flagged: list[str] = []
    if _on_drvfs(data_home):
        flagged.append(f"MINDIE_DATA_HOME={data_home}")
    if _on_drvfs(diagnostics_root):
        flagged.append(f"MINDIE_DIAGNOSTICS_ROOT={diagnostics_root}")
    if config_home is not None and _on_drvfs(config_home):
        flagged.append(f"MINDIE_CONFIG_HOME={config_home}")
    if cache_home is not None and _on_drvfs(cache_home):
        flagged.append(f"MINDIE_CACHE_HOME={cache_home}")
    if flagged:
        return DoctorCheckItem(
            name="drvfs",
            status="fail",
            details=f"Writable runtime/SQLite/lock paths resolve onto WSL2 DrvFS: {', '.join(flagged)}",
            remediation="Move MINDIE_DATA_HOME (and config/cache roots) to a native Linux path (e.g. ~/.local/share/mindie-agent).",
            error_code="DRVFS_UNSUPPORTED",
        )
    return DoctorCheckItem(
        name="drvfs",
        status="ok",
        details="Runtime, config, cache, and diagnostics paths are not on WSL2 DrvFS.",
    )


def _read_win_smart_app_control_state() -> str:
    """Read Windows Smart App Control policy state (0=off, 1=enforced, 2=evaluation) read-only."""
    if sys.platform != "win32":
        return "unavailable"
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\CI\Policy",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "VerifiedAndReputablePolicyState")
    except TimeoutError:
        raise
    except OSError:
        return "unavailable"
    mapping = {0: "off", 1: "enforced", 2: "evaluation"}
    return mapping.get(int(val), f"unknown({val})") if isinstance(val, int) else "unavailable"


def _check_windows_runtime(data_home: Path, plat: PlatformKind) -> DoctorCheckItem | None:
    """Read-only Windows 11 environment readiness check (Smart App Control, Long Paths, UTF-8)."""
    if plat is not PlatformKind.WIN32:
        return None
    import locale

    sac_state = _read_win_smart_app_control_state()
    long_paths = is_win_long_paths_enabled()
    stdout_enc = (getattr(sys.stdout, "encoding", None) or "unknown").lower()
    pref_enc = (locale.getpreferredencoding(False) or "unknown").lower()
    utf8_mode = bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get("PYTHONUTF8") == "1"
    data_len = len(str(data_home))

    parts = [
        f"smart_app_control={sac_state}",
        f"long_paths={'enabled' if long_paths else 'disabled'}",
        f"stdio={stdout_enc}",
        f"locale={pref_enc}",
        f"utf8_mode={'on' if utf8_mode else 'off'}",
    ]
    remediations: list[str] = []
    status: _CheckStatus = "ok"

    if sac_state == "enforced":
        parts.append("venv_strategy=stdlib_signed_python")
    if not long_paths and data_len > 140:
        status = "warn"
        remediations.append(
            "Enable Windows LongPathsEnabled or choose a shorter MINDIE_DATA_HOME to avoid MAX_PATH (WinError 206)."
        )
    if not utf8_mode and stdout_enc not in ("utf-8", "utf8"):
        remediations.append(
            "Set PYTHONUTF8=1 (or use UTF-8 console) if piping non-ASCII output in Windows PowerShell 5.1."
        )

    return DoctorCheckItem(
        name="windows_runtime",
        status=status,
        details=", ".join(parts),
        remediation=" ".join(remediations) if remediations else None,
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


def _check_cli_path_shadow(data_home: Path, plat: PlatformKind, *, pointers_present: bool) -> DoctorCheckItem:
    if not pointers_present:
        return DoctorCheckItem(
            name="cli_path_shadow",
            status="info",
            details="not_initialized (runtime pointers absent; PATH shadow check skipped)",
        )
    audit = detect_cli_path_shadows(data_home, platform_kind=plat, probe_login_shell=True)
    if audit.shadows:
        summary = "; ".join(
            f"{s.command}@{s.source}={s.shadow_path}->{s.resolved_path} ({s.kind})"
            for s in audit.shadows
        )
        remediation = " ".join(dict.fromkeys(s.remediation for s in audit.shadows))
        return DoctorCheckItem(
            name="cli_path_shadow",
            status="warn",
            details=f"Shadowed CLI detected ahead of {audit.managed_bin_dir}: {summary}",
            remediation=remediation,
            error_code="CLI_PATH_SHADOWED",
        )
    scope = f"login_shell={audit.checked_login_shell}" if audit.checked_login_shell else "current_path"
    return DoctorCheckItem(
        name="cli_path_shadow",
        status="ok",
        details=f"No shadowing CLI ahead of {audit.managed_bin_dir} ({scope}).",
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
    live_wal: list[str] = []

    for label, db_path in candidates:
        if deadline.is_expired():
            failures.append(f"{label}:timeout")
            break
        if _has_wal_sidecars(db_path):
            live_wal.append(label)
            continue
        policy = SqlitePolicy(create=False, readonly=True, busy_timeout_ms=1000, sealed_snapshot=True)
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
            if journal == "delete":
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
    if live_wal:
        return DoctorCheckItem(
            "sqlite", "warn", f"Live WAL checks skipped for {', '.join(live_wal)}. {', '.join(summaries)}",
        )
    return DoctorCheckItem(
        name="sqlite",
        status="ok",
        details=f"Read-only SQLite checks passed (zero DB/WAL created): {', '.join(summaries)}",
    )


def _has_wal_sidecars(db_path: Path) -> bool:
    return any(Path(f"{db_path}-{suffix}").exists() for suffix in ("shm", "wal"))


def _check_kb_corpora(kb_home: Path) -> DoctorCheckItem:
    """Verify the feed selected by the Knowledge read path."""
    location = kb_home / "feeds" / "active-pointer.json"
    try:
        release, _, version = resolve_active_feeds_root(kb_home, read_only=True)
        if release is None:
            return DoctorCheckItem(
                "kb_corpora", "warn", "No knowledge feed available.",
                "Run `mindie kb sync --offline-bundle <archive>` or reinstall with corpora.",
            )
        location = release
        if release.is_file():
            units, _, version = read_bundled_feed(release)
        else:
            units = scan_nodes_tree(release, source_layer="feed")
        count = len(units)
        if not count:
            raise ValueError("active release contains no valid feed units")
    except TimeoutError:
        raise
    except (OSError, ValueError, MindieCoreError, tarfile.TarError) as exc:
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
    ssh_bin: str | None,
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

    readable_identities = 0
    unreadable_identities: list[str] = []
    for label, spec in targets:
        if spec.identity_file is not None:
            identity = Path(spec.identity_file)
            if identity.is_file() and os.access(identity, os.R_OK):
                readable_identities += 1
            else:
                unreadable_identities.append(label)
    ambient = len(targets) - readable_identities - len(unreadable_identities)
    credentials = (
        f"{len(targets)} remote target(s) configured; "
        f"readable identity files={readable_identities}; "
        f"missing or unreadable identity files={len(unreadable_identities)}; "
        f"credentials unverified for {ambient} target(s) without an identity file"
    )

    if not probe_ssh or ssh_bin is None:
        return DoctorCheckItem(
            name="remote",
            status="warn" if unreadable_identities or (probe_ssh and ssh_bin is None) else "info",
            details=f"{credentials}; authenticated SSH reachability not checked.",
            remediation="Install OpenSSH client to enable remote checks." if ssh_bin is None else None,
        )

    def _probe_one(label: str, spec: TargetSpec) -> tuple[str, bool, str]:
        remaining = deadline.remaining_s()
        if remaining <= 0.25:
            return label, False, f"{label}:budget_exhausted"
        connect_s = max(1, min(3, int(remaining)))
        probe_deadline = Deadline.from_timeout(min(remaining, 4.0), cleanup_grace_s=0.2)
        try:
            ssh_argv = build_ssh_argv(
                spec, "true", ssh_bin=ssh_bin, disable_mux=True, connect_timeout_s=connect_s,
            )
        except RemoteError as exc:
            return label, False, f"{label}:{exc.code}"
        res = run_owned(
            ProcessSpec(
                # OpenSSH uses the first value for each option. Probe only already-trusted hosts.
                argv=(ssh_argv[0], "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no", *ssh_argv[1:]),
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
            details=f"{credentials}; authenticated SSH={len(reachable)}/{len(targets)} ({', '.join(unreachable)}).",
            remediation="Verify SSH credentials, trusted host keys, and network connectivity.",
        )
    return DoctorCheckItem(
        name="remote",
        status="ok",
        details=f"{credentials}; authenticated SSH={len(reachable)}/{len(targets)} via BatchMode.",
    )


def _check_diagnostics_status(
    *,
    config_home: Path,
    data_home: Path,
    diagnostics_root: Path,
) -> DoctorCheckItem:
    if _has_wal_sidecars(resolve_reporter_db_path(diagnostics_root)):
        return DoctorCheckItem("diagnostics", "info", "Diagnostics status skipped while the reporter WAL is present.")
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


def _check_offload_readiness() -> DoctorCheckItem:
    from mindie_agent.core.host_spec import detect_host_spec
    from mindie_agent.integrations.sim_adapter import sim_accel_status_readonly
    from mindie_agent.offload.router import (
        LocalProbeSnapshot,
        OffloadRoutingError,
        collect_doctor_readiness,
    )

    try:
        spec = detect_host_spec()
        accel = sim_accel_status_readonly()
        library_ready = bool(accel.get("ok") and accel.get("library_ready"))
        raw_abi = accel.get("abi")
        abi_ver = int(raw_abi) if library_ready and isinstance(raw_abi, int) and raw_abi > 0 else None
        compiler_path = accel.get("compiler")
        gib = 1024.0 * 1024.0 * 1024.0
        snap = LocalProbeSnapshot(
            cpu_count=max(1, spec.cpu_count),
            total_ram_gib=round(spec.mem_total_bytes / gib, 3),
            available_ram_gib=round(spec.mem_available_bytes / gib, 3),
            c11_accel_available=library_ready,
            c11_accel_active=library_ready and abi_ver is not None,
            c11_abi_version=abi_ver,
            compiler_available=bool(accel.get("toolchain_ready") or compiler_path),
            compiler_name=Path(str(compiler_path)).name if compiler_path else None,
            execution_backend="c11" if (library_ready and abi_ver is not None) else "python_fallback",
        )
        rep = collect_doctor_readiness(include_remote=False, local_probe=snap)
    except TimeoutError:
        raise
    except (OffloadRoutingError, OSError, subprocess.SubprocessError) as exc:
        return DoctorCheckItem(
            name="offload_readiness",
            status="info",
            details=f"offload_readiness_unavailable:{type(exc).__name__}",
            severity="info",
        )
    return DoctorCheckItem(
        name="offload_readiness",
        status="warn" if rep.severity == "error" else rep.severity,
        details=f"backend={rep.execution_backend}, cpu={rep.host_cpu_count}",
        execution_backend=rep.execution_backend,
        offload_recommended=rep.offload_recommended,
        severity=rep.severity,
    )


def _check_gh() -> DoctorCheckItem:
    from mindie_agent.diagnostics.bundle_doctor import _probe_gh_cli_readonly

    installed, authenticated, _ = _probe_gh_cli_readonly()
    if installed and authenticated:
        return DoctorCheckItem("gh", "ok", "optional_ready")
    return DoctorCheckItem("gh", "info", "optional_unconfigured")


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

    checks: list[DoctorCheckItem] = []
    try:
        ver_info = runtime_version_info(data_home=base_data)
    except TimeoutError:
        raise
    except (StateCorruptError, MindieCoreError, OSError) as exc:
        ver_info = RuntimeVersionInfo(
            loaded_version=loaded_version(),
            active_disk_version=None,
            active_slot_id=None,
            previous_slot_id=None,
            restart_required=False,
            platform_abi_key=platform_abi_key(),
        )
        checks.append(
            DoctorCheckItem(
                name="version",
                status="fail",
                details=(
                    f"loaded={ver_info.loaded_version}, "
                    f"active_disk=unavailable ({exc}), "
                    f"abi={ver_info.platform_abi_key}"
                ),
                remediation=(
                    exc.remediation
                    if isinstance(exc, MindieCoreError) and exc.remediation
                    else "Restore valid runtime pointers before updating or collecting slots."
                ),
                error_code=exc.error_code if isinstance(exc, MindieCoreError) else "STATE_CORRUPT",
            )
        )
    else:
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

    drvfs_item = _check_drvfs(base_data, base_diag, config_home=base_cfg, cache_home=base_cache)
    checks.append(drvfs_item)
    win_rt_item = _check_windows_runtime(base_data, plat)
    if win_rt_item is not None:
        checks.append(win_rt_item)

    pointers_item, pointers_present = _check_pointers(base_data, plat)
    checks.append(pointers_item)
    checks.append(_check_shim(base_data, plat, pointers_present=pointers_present))
    checks.append(_check_cli_path_shadow(base_data, plat, pointers_present=pointers_present))
    checks.append(_check_sqlite_databases(base_data, base_diag, deadline, kb_root=kb_root))
    checks.append(_check_kb_corpora(kb_root))
    checks.append(_check_kb_local(kb_root))
    checks.append(_check_privacy(base_cfg))
    checks.append(_check_update_cache(base_cache))
    checks.append(_check_diagnostics_status(config_home=base_cfg, data_home=base_data, diagnostics_root=base_diag))

    # Run fast local host checks before slower offload/gh probes so they never starve the deadline.
    host_items: list[HostHealthItem] = []
    host_detections: list[HostDetection] = []
    hosts_check_item: DoctorCheckItem
    try:
        drivers = load_host_installers(host_installers, platform_kind=plat)
    except PreconditionError as exc:
        hosts_check_item = DoctorCheckItem("hosts", "fail", str(exc), exc.remediation, exc.error_code)
    else:
        for hid, drv in drivers.items():
            if deadline.is_expired():
                host_items.append(HostHealthItem(hid, "misconfigured", "Verification budget expired."))
                continue
            try:
                detection = drv.detect()
                host_detections.append(detection)
                host_items.append(drv.verify_readonly(detection))
            except TimeoutError as exc:
                record_degraded("DOCTOR_HOST_VERIFICATION_TIMEOUT", f"{hid}: {exc}")
                host_items.append(HostHealthItem(hid, "misconfigured", f"Verification timed out: {exc}"))
            except (OSError, PreconditionError, ValueError, TypeError) as exc:
                host_items.append(HostHealthItem(hid, "misconfigured", f"Verification failed: {exc}"))

        unhealthy = [f"{h.host_id}:{h.status}" for h in host_items if h.status in ("misconfigured", "stale_pointer")]
        uninstalled = [h.host_id for h in host_items if h.status == "not_installed"]
        healthy = [h.host_id for h in host_items if h.status == "healthy"]
        unregistered_profiles = [f"{h.host_id}/{profile}" for h in host_items for profile in h.unregistered_profiles]
        summaries = []
        if healthy:
            summaries.append("Healthy: " + ", ".join(healthy))
        if uninstalled:
            summaries.append("Not installed: " + ", ".join(uninstalled))
        if unregistered_profiles:
            summaries.append("Unregistered profiles: " + ", ".join(unregistered_profiles))
        if unhealthy:
            summaries.append("Unhealthy: " + ", ".join(unhealthy))
        hosts_check_item = DoctorCheckItem(
            "hosts", "fail" if unhealthy else ("ok" if healthy else "info"),
            ". ".join(summaries) or "No host drivers requested.",
            "Repair the listed host registrations with `mindie-agent install --host <id>`." if unhealthy or unregistered_profiles else None,
            "HOST_MISCONFIGURED" if unhealthy else None,
        )

    checks.append(_check_offload_readiness())
    checks.append(_check_gh())
    checks.append(hosts_check_item)

    ssh_bin = None
    try:
        ssh_bin = discover_ssh_binary()
    except RemoteError as exc:
        checks.append(DoctorCheckItem("ssh_executable", "info", "Native OpenSSH executable unavailable.", error_code=exc.code))
    else:
        checks.append(DoctorCheckItem("ssh_executable", "ok", f"Native OpenSSH executable present at {ssh_bin}."))
    remote_check = _check_remote(base_cfg, deadline, ssh_bin=ssh_bin, probe_ssh=remote and probe_remote_ssh)
    if not remote and remote_check.status == "fail":
        remote_check = replace(remote_check, status="warn")
    checks.append(remote_check)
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
        host_detections=tuple(host_detections),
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
    executables = {item.host_id: "present" if item.binary_path else "absent" for item in report.host_detections}
    for host in report.hosts:
        executable = executables.get(host.host_id, "unverified")
        lines.append(f"  [HOST] {host.host_id}: executable {executable}, integration {host.status} - {host.details}")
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
