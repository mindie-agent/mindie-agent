# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One-step MindIE-Agent installer state machine and 8-host HostInstaller orchestration.

[Role] Implements pre-flight checks (DrvFS, disk space, signed Python, <1ms read-only `gh`
check), zero-write <30ms `--dry-run` planning, one-step isolated runtime installation via
`updater.apply_update`, default `local-only` consent initialization, `HostInstaller` driver
execution, and P4.1 Receipt Honesty.
[Invariants]
- Zero `bootstrap-venv`, zero URL writeback on `--wheelhouse-dir`, zero giant inline `-c` blobs.
- `--dry-run` / `--dry` performs strictly 0 disk writes and 0 directory creations (<30ms).
- Never overwrites an existing `$MINDIE_CONFIG_HOME/privacy.json` unless explicitly requested
  (and never mutates a corrupt `UNAVAILABLE` consent file).
- Every host MCP command targets `<MINDIE_DATA_HOME>/current/mindie_shim.py`, never `/runtimes/`.
- Local receipt write failures after primary success keep `OutcomeState.SUCCEEDED` + `ExitCode.OK`
  with `receipt_unconfirmed=True` and `receipt_warning` (P4.1).
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Honors `Deadline` across update and per-host `apply()` steps.
[Side-Effect Policy] Zero side effects on import or during `plan_install()`.
"""

from __future__ import annotations

import argparse
import errno
import importlib.util
import json
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.core.cli_kit import emit_raw_json, scan_cli_modes
from mindie_agent.core.consent import ConsentState, ConsentTier, read_consent, write_consent
from mindie_agent.core.io import atomic_write_text, retire_to_trash
from mindie_agent.core.locks import is_generation_in_use, try_acquire_generation_retirement_lease
from mindie_agent.core.net import sanitize_url
from mindie_agent.core.observability import get_active_trace, record_degraded, register_trace_sink
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    PreconditionError,
)
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_subpath,
    is_wsl_drvfs,
    path_identity,
    resolve_config_home,
    resolve_data_home,
    resolve_diagnostics_root,
    resolve_effective_cache_home,
    strip_extended_path_prefix,
    to_win_extended_path,
)
from mindie_agent.install.api import (
    ALL_HOST_IDS,
    HostDetection,
    HostId,
    HostInstaller,
    HostInstallPlan,
    HostInstallReceipt,
)
from mindie_agent.install.channel import (
    DEFAULT_CHANNEL_URL,
    read_configured_channel_url,
    resolve_channel_url,
)
from mindie_agent.install.path_guard import (
    clean_shadowed_cli_installs,
    detect_cli_path_shadows,
    ensure_managed_bin_in_shell_rc,
    remove_managed_bin_from_shell_rc,
)
from mindie_agent.install.shim import (
    LAUNCHER_HOMES_REL_PATH,
    POSIX_ALIAS_REL_PATH,
    POSIX_BIN_REL_PATH,
    SHIM_REL_PATH,
    WIN_ALIAS_CMD_REL_PATH,
    WIN_CMD_REL_PATH,
    WIN_LAUNCHER_JSON_NAME,
    WIN_LAUNCHER_PS1_NAME,
    cli_wrapper_path_for,
    expose_posix_user_bin_symlinks,
    normalize_surface_spec,
    read_launcher_homes,
    remove_posix_user_bin_symlinks,
    resolve_signed_python,
    shim_path_for,
    write_shim_and_wrapper,
)

if TYPE_CHECKING:
    from mindie_agent.install.updater import UpdateApplyResult

__all__ = (
    "DEFAULT_CHANNEL_URL",
    "MIN_FREE_DISK_BYTES",
    "InstallOptions",
    "InstallPlan",
    "InstallReceipt",
    "UninstallOptions",
    "UninstallReceipt",
    "apply_hosts_only",
    "check_free_disk_bytes",
    "detect_gh_hosts_readonly",
    "install_mindie_agent",
    "load_host_installers",
    "parse_host_selection",
    "plan_install",
    "read_configured_channel_url",
    "uninstall_mindie_agent",
    "validate_uninstall_roots",
)

MIN_FREE_DISK_BYTES: int = 256 * 1024 * 1024  # 256 MiB pre-flight floor
_VALID_HOSTS_SET: frozenset[str] = frozenset(ALL_HOST_IDS)
_INSTALL_RECEIPT_SCHEMA: Literal["mindie-install-receipt/1"] = "mindie-install-receipt/1"
_HostRegistryInput = Sequence[HostInstaller] | Mapping[HostId, HostInstaller] | None
_ReceiptWriter = Callable[[Path, dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class InstallOptions:
    """Immutable configuration for one-step installation or `--dry-run` planning."""

    hosts: tuple[str, ...] = ("auto",)
    dry_run: bool = False
    wheelhouse_dir: Path | None = None
    channel_url: str | None = None
    allow_file_url: bool = False
    privacy_tier: ConsentTier | None = None
    surface: str = "all"
    non_interactive: bool = False
    data_home: Path | None = None
    config_home: Path | None = None
    cache_home: Path | None = None
    signed_python: Path | None = None
    expected_version: str | None = None
    channel_revision: int | None = None
    probe_a_budget_s: float = 2.0
    probe_b_budget_s: float = 3.0
    timeout_s: float = 300.0
    platform_kind: PlatformKind | None = None
    airgap: bool = False
    bundle_dir: Path | None = None
    corpora_path: Path | None = None
    ca_bundle: Path | str | None = None
    index_url: str | None = None
    no_uv: bool = False
    skip_corpora: bool = False
    upgrade: bool = False
    no_shell_rc: bool = False
    clean_shadow: bool = False


@dataclass(frozen=True, slots=True)
class InstallPlan:
    """Zero-write auditable installation plan produced by `plan_install()`."""

    platform: PlatformKind
    data_home: Path
    config_home: Path
    cache_home: Path
    shim_path: Path
    cli_wrapper_path: Path
    pointers_path: Path
    privacy_path: Path
    signed_python: Path
    wheelhouse_dir: Path | None
    effective_channel_url: str | None
    requested_hosts: tuple[Literal["auto"] | HostId, ...]
    selected_hosts: tuple[HostId, ...]
    detections: tuple[HostDetection, ...]
    host_plans: tuple[HostInstallPlan, ...]
    missing_drivers: tuple[HostId, ...]
    privacy_tier: ConsentTier
    privacy_would_create: bool
    gh_hosts_present: bool
    free_disk_bytes: int
    actions: tuple[str, ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "mindie-install-plan/1",
            "platform": self.platform.value,
            "data_home": str(self.data_home),
            "config_home": str(self.config_home),
            "cache_home": str(self.cache_home),
            "shim_path": str(self.shim_path),
            "cli_wrapper_path": str(self.cli_wrapper_path),
            "pointers_path": str(self.pointers_path),
            "privacy_path": str(self.privacy_path),
            "signed_python": str(self.signed_python),
            "wheelhouse_dir": str(self.wheelhouse_dir) if self.wheelhouse_dir is not None else None,
            "effective_channel_url": (
                sanitize_url(self.effective_channel_url) if self.effective_channel_url is not None else None
            ),
            "requested_hosts": list(self.requested_hosts),
            "selected_hosts": list(self.selected_hosts),
            "missing_drivers": list(self.missing_drivers),
            "privacy_tier": self.privacy_tier.value,
            "privacy_would_create": self.privacy_would_create,
            "gh_hosts_present": self.gh_hosts_present,
            "free_disk_bytes": self.free_disk_bytes,
            "detections": [
                {
                    "host_id": det.host_id,
                    "installed": det.installed,
                    "binary_path": str(det.binary_path) if det.binary_path is not None else None,
                    "config_dir": str(det.config_dir) if det.config_dir is not None else None,
                    "detected_version": det.detected_version,
                    "notes": list(det.notes),
                }
                for det in self.detections
            ],
            "host_plans": [
                {
                    "host_id": hp.host_id,
                    "target_paths": [str(p) for p in hp.target_paths],
                    "mcp_command": list(hp.mcp_command),
                    "hooks_count": hp.hooks_count,
                    "skill_path": str(hp.skill_path) if hp.skill_path is not None else None,
                    "actions": list(hp.actions),
                    "missing_binary": hp.missing_binary,
                }
                for hp in self.host_plans
            ],
            "actions": list(self.actions),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True, slots=True)
class InstallReceipt:
    """Structured terminal receipt for `install_mindie_agent()` honoring P4.1 Receipt Honesty."""

    outcome: OutcomeState
    dry_run: bool
    plan: InstallPlan
    update: UpdateApplyResult | None
    host_receipts: tuple[HostInstallReceipt, ...]
    privacy_initialized: bool
    exit_code: ExitCode = ExitCode.OK
    error_code: str | None = None
    message: str = ""
    receipt_path: Path | None = None
    receipt_unconfirmed: bool = False
    receipt_warning: str | None = None
    shell_rc_updated: tuple[Path, ...] = ()
    path_shadows: tuple[dict[str, Any], ...] = ()
    shadow_cleanup: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": _INSTALL_RECEIPT_SCHEMA,
            "outcome": self.outcome.value,
            "dry_run": self.dry_run,
            "exit_code": int(self.exit_code),
            "error_code": self.error_code,
            "message": self.message,
            "privacy_initialized": self.privacy_initialized,
            "receipt_path": str(self.receipt_path) if self.receipt_path is not None else None,
            "receipt_unconfirmed": self.receipt_unconfirmed,
            "receipt_warning": self.receipt_warning,
            "shell_rc_updated": [str(p) for p in self.shell_rc_updated],
            "path_shadows": list(self.path_shadows),
            "shadow_cleanup": self.shadow_cleanup,
            "runtime": {
                "slot_id": self.update.slot_id,
                "previous_slot_id": self.update.previous_slot_id,
                "version": self.update.version,
                "channel_revision": self.update.channel_revision,
            }
            if self.update is not None
            else None,
            "host_receipts": [
                {
                    "host_id": hr.host_id,
                    "outcome": "skipped" if hr.skipped else hr.outcome.value,
                    "written_paths": [str(p) for p in hr.written_paths],
                    "verified": hr.verified,
                    "native_discovery": hr.native_discovery,
                    "message": hr.message,
                    "receipt_unconfirmed": hr.receipt_unconfirmed,
                    "receipt_warning": hr.receipt_warning,
                    "skipped": hr.skipped,
                }
                for hr in self.host_receipts
            ],
            "plan": self.plan.to_dict(),
        }


def _host_tokens(raw_hosts: Sequence[str] | str) -> tuple[str, ...]:
    items = (raw_hosts,) if isinstance(raw_hosts, str) else raw_hosts
    return tuple(token for raw in items for piece in raw.split(",") if (token := piece.strip().lower()))


def parse_host_selection(raw_hosts: Sequence[str] | str) -> tuple[Literal["auto"] | HostId, ...]:
    """Normalize auto, all, CSV and repeated host selections."""
    selected: list[Literal["auto"] | HostId] = []
    for token in _host_tokens(raw_hosts) or ("auto",):
        if token == "all":
            selected.extend(ALL_HOST_IDS)
        elif token == "auto" or token in _VALID_HOSTS_SET:
            selected.append(token)  # type: ignore[arg-type]
        else:
            raise MindieCoreError(
                f"Unsupported host identifier: {token!r}",
                error_code="UNKNOWN_HOST",
                remediation=f"Use 'auto', 'all', or one of: {', '.join(ALL_HOST_IDS)}.",
                exit_code=ExitCode.USAGE_ERROR,
                reportable=False,
            )
    return tuple(dict.fromkeys(selected))


def _selected_hosts(
    requested: Sequence[Literal["auto"] | HostId], detections: Mapping[HostId, HostDetection],
) -> tuple[HostId, ...]:
    explicit = tuple(token for token in requested if token != "auto")
    if "auto" not in requested:
        return explicit
    detected = (hid for hid in ALL_HOST_IDS if hid in detections and detections[hid].binary_path is not None)
    return tuple(dict.fromkeys((*detected, *explicit)))


def _host_skip_receipt(plan: HostInstallPlan, tokens: tuple[str, ...]) -> HostInstallReceipt | None:
    if "all" not in tokens or plan.host_id in tokens or plan.missing_binary is None:
        return None
    return HostInstallReceipt(
        plan.host_id, OutcomeState.SUCCEEDED, (), False,
        f"Skipped {plan.host_id}: {plan.missing_binary} binary not found. "
        f"Install the host and re-run `mindie install --host {plan.host_id}`.",
        skipped=True,
    )


def _normalize_host_drivers(raw: Any) -> dict[HostId, HostInstaller]:
    drivers: dict[HostId, HostInstaller] = {}
    if isinstance(raw, Mapping):
        for key, drv in raw.items():
            if key in _VALID_HOSTS_SET:
                drivers[key] = drv  # type: ignore[index]
    else:
        for drv in raw:
            hid = getattr(drv, "host_id", None)
            if hid in _VALID_HOSTS_SET:
                drivers[hid] = drv
    return {hid: drivers[hid] for hid in ALL_HOST_IDS if hid in drivers}


def load_host_installers(
    host_installers: _HostRegistryInput = None,
    *,
    platform_kind: PlatformKind | None = None,
) -> dict[HostId, HostInstaller]:
    """Return injected HostInstaller drivers or lazy-load `mindie_agent.install.hosts`."""
    if host_installers is not None:
        return _normalize_host_drivers(host_installers)
    try:
        from mindie_agent.install.hosts import get_host_installers

        drivers = get_host_installers(platform_kind=platform_kind)
    except (ImportError, TypeError) as exc:
        raise PreconditionError(
            "HOST_REGISTRY_INVALID",
            f"Cannot load the installed host driver registry: {exc}",
            "Reinstall the MindIE-Agent package.",
        ) from exc
    if (
        not isinstance(drivers, dict)
        or set(drivers) != _VALID_HOSTS_SET
        or any(hid != getattr(drv, "host_id", None) for hid, drv in drivers.items())
    ):
        raise PreconditionError(
            "HOST_REGISTRY_INVALID",
            f"Installed host drivers must match {', '.join(ALL_HOST_IDS)}.",
            "Reinstall the MindIE-Agent package.",
        )
    return drivers


def detect_gh_hosts_readonly(*, platform_kind: PlatformKind | None = None) -> bool:
    """<1ms read-only existence check for GitHub CLI `hosts.yml` (never spawns `gh` or reads content)."""
    plat = current_platform() if platform_kind is None else platform_kind
    candidates: list[Path] = []
    gh_dir = os.environ.get("GH_CONFIG_DIR")
    if gh_dir:
        candidates.append(Path(gh_dir).expanduser() / "hosts.yml")
    if plat is PlatformKind.WIN32:
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "GitHub CLI" / "hosts.yml")
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    if xdg_cfg:
        candidates.append(Path(xdg_cfg).expanduser() / "gh" / "hosts.yml")
    candidates.append(Path.home() / ".config" / "gh" / "hosts.yml")

    for cand in candidates:
        try:
            if cand.is_file():
                return True
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("gh_install_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
    return False


def check_free_disk_bytes(
    target_path: Path,
    *,
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
) -> int:
    """Verify available disk space on the deepest existing ancestor without creating directories."""
    probe = target_path.expanduser()
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    try:
        free_bytes = int(shutil.disk_usage(probe).free)
    except TimeoutError:
        raise
    except OSError as exc:
        raise PreconditionError(
            "DISK_SPACE_CHECK_FAILED",
            f"Unable to determine free disk space for {target_path}: {exc}",
            "Verify the target volume is mounted and readable.",
        ) from exc
    if free_bytes < min_free_bytes:
        raise PreconditionError(
            "DISK_SPACE_LOW",
            f"Insufficient free disk space at {probe}: {free_bytes} bytes < {min_free_bytes} bytes required.",
            "Free at least 256 MiB on the target filesystem or point MINDIE_DATA_HOME to another native volume.",
        )
    return free_bytes


def _persist_channel_url(channel_url: str, *, config_home: Path) -> None:
    """Persist explicit mirror `--channel-url` into `$MINDIE_CONFIG_HOME/config.json`."""
    cfg_path = config_home / "config.json"
    doc: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except TimeoutError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PreconditionError(
                "CONFIG_CORRUPT",
                f"Cannot update corrupt {cfg_path}: {exc}",
                "Repair $MINDIE_CONFIG_HOME/config.json before persisting channel_url.",
            ) from exc
        if not isinstance(parsed, dict):
            raise PreconditionError(
                "CONFIG_CORRUPT",
                f"Expected JSON object in {cfg_path}",
                "Repair $MINDIE_CONFIG_HOME/config.json.",
            )
        doc = dict(parsed)
    doc["channel_url"] = channel_url.strip()
    atomic_write_text(cfg_path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def _assert_non_generational_plan(host_plan: HostInstallPlan) -> None:
    for token in host_plan.mcp_command:
        normalized = token.replace("\\", "/").lower()
        if "/runtimes/" in normalized or "/generations/" in normalized:
            raise PreconditionError(
                "GENERATIONAL_PATH_FORBIDDEN",
                f"Host {host_plan.host_id!r} plan references generational runtime path: {token!r}",
                "Host MCP commands must always target <MINDIE_DATA_HOME>/current/mindie_shim.py.",
            )


def plan_install(
    options: InstallOptions,
    *,
    host_installers: _HostRegistryInput = None,
) -> InstallPlan:
    """Compute a complete, auditable install plan with strictly 0 disk writes (<30ms)."""
    requested_hosts = parse_host_selection(options.hosts)
    plat = current_platform() if options.platform_kind is None else options.platform_kind
    drivers = load_host_installers(host_installers, platform_kind=plat)
    started = time.perf_counter()
    data_home = resolve_data_home() if options.data_home is None else Path(options.data_home)
    data_home = data_home.expanduser().resolve()
    config_home = resolve_config_home() if options.config_home is None else Path(options.config_home)
    cache_home = resolve_effective_cache_home(
        data_home if options.data_home is not None else None,
        cache_home=options.cache_home,
        prefer_explicit_data_home=True,
    )

    if is_wsl_drvfs(data_home):
        raise DrvFSUnsupportedError(data_home, "drvfs")

    free_disk_bytes = check_free_disk_bytes(
        data_home, min_free_bytes=0 if options.dry_run else MIN_FREE_DISK_BYTES
    )
    preferred_python = options.signed_python
    if preferred_python is None and not options.upgrade and (options.wheelhouse_dir or options.bundle_dir):
        launcher_python = read_launcher_homes(data_home / LAUNCHER_HOMES_REL_PATH).get("python")
        if launcher_python is not None:
            preferred_python = Path(launcher_python)
    signed_python = resolve_signed_python(preferred=preferred_python, platform_kind=plat)
    gh_hosts_present = detect_gh_hosts_readonly(platform_kind=plat)
    shim_path = shim_path_for(data_home)
    cli_wrapper_path = cli_wrapper_path_for(data_home, platform_kind=plat)
    pointers_path = data_home / "runtime" / "pointers.json"
    privacy_path = config_home / "privacy.json"

    consent_decision = read_consent(config_home=config_home)
    privacy_would_create = (
        consent_decision.record is None and consent_decision.state is not ConsentState.UNAVAILABLE
    )
    effective_tier = options.privacy_tier or (
        consent_decision.record.tier if consent_decision.record is not None else ConsentTier.LOCAL_ONLY
    )

    is_offline_plan = (
        options.bundle_dir is not None
        or options.wheelhouse_dir is not None
        or options.airgap
        or os.environ.get("MINDIE_OFFLINE", "").strip() == "1"
    )
    effective_channel_url: str | None
    if is_offline_plan:
        effective_channel_url = read_configured_channel_url(config_home=config_home)
    else:
        effective_channel_url = resolve_channel_url(options.channel_url, config_home=config_home)

    norm_surface = normalize_surface_spec(options.surface)

    detections_map: dict[HostId, HostDetection] = {}
    detections_list: list[HostDetection] = []
    for hid in ALL_HOST_IDS:
        drv = drivers.get(hid)
        if drv is not None:
            det = drv.detect()
            detections_map[hid] = det
            detections_list.append(det)

    selected_hosts = _selected_hosts(requested_hosts, detections_map)
    missing_drivers: list[HostId] = []
    host_plans: list[HostInstallPlan] = []
    for hid in selected_hosts:
        drv = drivers.get(hid)
        if drv is None:
            missing_drivers.append(hid)
            continue
        det = detections_map[hid]
        hp = drv.plan(
            det,
            shim_path=shim_path,
            signed_python=signed_python,
            surface=norm_surface,
        )
        _assert_non_generational_plan(hp)
        host_plans.append(hp)

    actions: list[str] = []
    if options.bundle_dir is not None:
        actions.append(f"install_offline_bundle:{options.bundle_dir}")
    elif options.wheelhouse_dir is not None:
        actions.append(f"install_offline_wheelhouse:{options.wheelhouse_dir}")
    elif is_offline_plan:
        actions.append("install_offline_airgap:local_bundle_required")
    else:
        actions.append(f"fetch_release_channel:{sanitize_url(effective_channel_url)}")
    actions.extend(
        [
            f"build_isolated_venv:{data_home / 'runtime' / 'runtimes'}",
            "probe_candidate_slot:<1s",
            f"write_stable_shim:{shim_path}",
            f"write_cli_wrapper:{cli_wrapper_path}",
            f"cas_switch_pointers:{pointers_path}",
            "gc_retired_slots:max_generations=2",
        ]
    )
    if privacy_would_create:
        actions.append(f"init_privacy_consent:{privacy_path}:tier={effective_tier.value}")
    elif options.privacy_tier is not None and consent_decision.state is not ConsentState.UNAVAILABLE:
        actions.append(f"update_privacy_consent:{privacy_path}:tier={options.privacy_tier.value}")
    for hp in host_plans:
        skipped = _host_skip_receipt(hp, _host_tokens(options.hosts))
        if skipped is not None:
            actions.append(f"host:{hp.host_id}:skip_missing_binary:{hp.missing_binary}")
        else:
            actions.extend(f"host:{hp.host_id}:{act}" for act in hp.actions)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return InstallPlan(
        platform=plat,
        data_home=data_home,
        config_home=config_home,
        cache_home=cache_home,
        shim_path=shim_path,
        cli_wrapper_path=cli_wrapper_path,
        pointers_path=pointers_path,
        privacy_path=privacy_path,
        signed_python=signed_python,
        wheelhouse_dir=Path(options.wheelhouse_dir) if options.wheelhouse_dir is not None else None,
        effective_channel_url=effective_channel_url,
        requested_hosts=requested_hosts,
        selected_hosts=tuple(selected_hosts),
        detections=tuple(detections_list),
        host_plans=tuple(host_plans),
        missing_drivers=tuple(missing_drivers),
        privacy_tier=effective_tier,
        privacy_would_create=privacy_would_create,
        gh_hosts_present=gh_hosts_present,
        free_disk_bytes=free_disk_bytes,
        actions=tuple(actions),
        elapsed_ms=elapsed_ms,
    )


def _default_receipt_writer(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def apply_hosts_only(
    *,
    hosts: Sequence[str] | str = ("auto",),
    data_home: Path | None = None,
    surface: str = "all",
    signed_python: Path | None = None,
    host_installers: _HostRegistryInput = None,
    deadline: Deadline | None = None,
    platform_kind: PlatformKind | None = None,
) -> tuple[HostInstallReceipt, ...]:
    """Run `HostInstaller.detect/plan/apply` against an already-installed shim."""
    plat = current_platform() if platform_kind is None else platform_kind
    base_data = resolve_data_home() if data_home is None else Path(data_home)
    budget = deadline if deadline is not None else Deadline.from_timeout(60.0, cleanup_grace_s=5.0)
    python_path = resolve_signed_python(preferred=signed_python, platform_kind=plat)
    shim_path = shim_path_for(base_data.expanduser().resolve())
    norm_surface = normalize_surface_spec(surface)

    requested = parse_host_selection(hosts)
    drivers = load_host_installers(host_installers, platform_kind=plat)
    detections: dict[HostId, HostDetection] = {
        hid: drv.detect() for hid, drv in drivers.items()
    }

    target_hosts = _selected_hosts(requested, detections)

    receipts: list[HostInstallReceipt] = []
    for hid in target_hosts:
        drv = drivers.get(hid)
        if drv is None:
            receipts.append(
                HostInstallReceipt(
                    host_id=hid,
                    outcome=OutcomeState.FAILED,
                    written_paths=(),
                    verified=False,
                    message=f"No HostInstaller driver registered for host '{hid}'",
                )
            )
            continue
        hp = drv.plan(
            detections[hid],
            shim_path=shim_path,
            signed_python=python_path,
            surface=norm_surface,
        )
        _assert_non_generational_plan(hp)
        skipped = _host_skip_receipt(hp, _host_tokens(hosts))
        receipts.append(skipped if skipped is not None else drv.apply(hp, deadline=budget))
    return tuple(receipts)


def _try_reuse_active_slot(
    *,
    data_home: Path,
    config_home: Path | None,
    signed_python: Path,
    platform_kind: PlatformKind,
    probe_a_budget_s: float = 2.0,
) -> UpdateApplyResult | None:
    """Reuse an already-installed valid runtime slot without hitting the network (RT-LIVE-012)."""
    from mindie_agent import __version__ as loaded_ver
    from mindie_agent.core.runtime import runtime_version_info
    from mindie_agent.install.updater import (
        UpdateApplyResult,
        probe_slot_interpreter,
        read_pointers,
    )

    ptr = read_pointers(data_home)
    if ptr is None:
        return None
    slot_dir = data_home / "runtime" / "runtimes" / ptr.current
    probe = probe_slot_interpreter(
        slot_dir,
        budget_s=probe_a_budget_s,
        platform_kind=platform_kind,
        require_main_module=True,
    )
    if not probe.ok:
        raise PreconditionError(
            "ACTIVE_SLOT_BROKEN",
            f"Active runtime slot {ptr.current!r} failed interpreter probe: {probe.details}",
            "Run `mindie update apply --repair`, `mindie update rollback`, or `mindie-agent install --upgrade` (or pass `--wheelhouse-dir`).",
        )
    write_shim_and_wrapper(
        data_home=data_home,
        signed_python=signed_python,
        platform_kind=platform_kind,
        config_home=config_home,
    )
    expose_posix_user_bin_symlinks(data_home, platform_kind=platform_kind)
    info = runtime_version_info(data_home=data_home)
    ver = probe.detected_version or info.active_disk_version or info.loaded_version or loaded_ver
    return UpdateApplyResult(
        outcome=OutcomeState.SUCCEEDED,
        slot_id=ptr.current,
        previous_slot_id=ptr.previous,
        version=ver,
        channel_revision=ptr.channel_revision,
        probe=None,
        gc=None,
        pointers=ptr,
        exit_code=ExitCode.OK,
        message=f"Reused active local runtime slot {ptr.current} (v{ver}).",
    )


def _is_pip_installed_env() -> bool:
    """Return True iff mindie_agent is running from an installed site-packages/dist-packages env."""
    parts = {p.lower() for p in Path(__file__).resolve().parts}
    return "site-packages" in parts or "dist-packages" in parts


def _bootstrap_local_pip_slot(
    *,
    data_home: Path,
    config_home: Path | None,
    signed_python: Path,
    platform_kind: PlatformKind,
    deadline: Deadline,
) -> UpdateApplyResult | None:
    """Create a local shim-compatible runtime slot backed by the already pip-installed environment (RT-LIVE-012)."""
    import hashlib

    from mindie_agent import __version__ as loaded_ver
    from mindie_agent.core.io import retire_to_trash, sweep_trash
    from mindie_agent.core.process import ProcessSpec, run_owned
    from mindie_agent.core.runtime import platform_abi_key
    from mindie_agent.install.updater import (
        UpdateApplyResult,
        cas_switch_pointers,
        probe_candidate_slot,
        slot_python_path,
    )

    pkg_parent = Path(__file__).resolve().parents[2]
    if not (pkg_parent / "mindie_agent" / "__init__.py").is_file():
        return None

    runtimes_dir = data_home / "runtime" / "runtimes"
    trash_dir = data_home / "runtime" / ".trash"
    runtimes_dir.mkdir(parents=True, exist_ok=True)
    h8 = hashlib.sha256(f"local|{loaded_ver}|{os.getpid()}|{time.time_ns()}".encode()).hexdigest()[:8]
    slot_id = f"{platform_abi_key()}-{loaded_ver}-local-{h8}"
    slot_dir = runtimes_dir / slot_id
    venv_dir = slot_dir / ".venv"
    slot_dir.mkdir(parents=True, exist_ok=False)
    try:
        venv_res = run_owned(
            ProcessSpec(
                argv=(os.path.abspath(str(signed_python)), "-m", "venv", "--without-pip", os.path.abspath(str(venv_dir))),
                deadline=deadline,
            )
        )
        if venv_res.outcome is not OutcomeState.SUCCEEDED:
            retire_to_trash(slot_dir, trash_dir)
            sweep_trash(trash_dir)
            return None
        sp_dirs = sorted(venv_dir.rglob("site-packages"))
        if not sp_dirs:
            retire_to_trash(slot_dir, trash_dir)
            sweep_trash(trash_dir)
            return None
        atomic_write_text(sp_dirs[0] / "mindie_local_env.pth", str(pkg_parent) + "\n")
        atomic_write_text(slot_dir / ".inuse", "", mode=0o644)
        cand_py = slot_python_path(slot_dir, platform_kind=platform_kind)
        if not cand_py.is_file():
            retire_to_trash(slot_dir, trash_dir)
            sweep_trash(trash_dir)
            return None
        probe = probe_candidate_slot(slot_dir, expected_version=loaded_ver, platform_kind=platform_kind)
        if not probe.ok:
            retire_to_trash(slot_dir, trash_dir)
            sweep_trash(trash_dir)
            return None
        write_shim_and_wrapper(
            data_home=data_home,
            signed_python=signed_python,
            platform_kind=platform_kind,
            config_home=config_home,
        )
        expose_posix_user_bin_symlinks(data_home, platform_kind=platform_kind)
        ptrs = cas_switch_pointers(
            data_home=data_home,
            new_current=slot_id,
            channel_revision=1,
            expected_current=None,
            deadline=deadline,
        )
        return UpdateApplyResult(
            outcome=OutcomeState.SUCCEEDED,
            slot_id=ptrs.current,
            previous_slot_id=ptrs.previous,
            version=loaded_ver,
            channel_revision=ptrs.channel_revision,
            probe=probe,
            gc=None,
            pointers=ptrs,
            exit_code=ExitCode.OK,
            message=f"Linked active pip-installed environment into local slot {slot_id} (v{loaded_ver}).",
        )
    except BaseException:
        if slot_dir.exists():
            retire_to_trash(slot_dir, trash_dir)
            sweep_trash(trash_dir)
        raise


def install_mindie_agent(
    options: InstallOptions,
    *,
    host_installers: _HostRegistryInput = None,
    receipt_writer: _ReceiptWriter | None = None,
) -> InstallReceipt:
    """Execute the one-step install state machine (or short-circuit cleanly on `--dry-run`)."""
    plan = plan_install(options, host_installers=host_installers)
    if options.dry_run:
        return InstallReceipt(
            outcome=OutcomeState.SUCCEEDED,
            dry_run=True,
            plan=plan,
            update=None,
            host_receipts=(),
            privacy_initialized=False,
            exit_code=ExitCode.OK,
            message="Dry-run plan computed with zero disk writes.",
        )

    from mindie_agent.install.updater import apply_update

    budget = Deadline.from_timeout(options.timeout_s, cleanup_grace_s=5.0)
    has_local_src = plan.wheelhouse_dir is not None or options.bundle_dir is not None
    persisted_cfg = (
        plan.config_home
        if (options.config_home is not None or os.environ.get("MINDIE_CONFIG_HOME", "").strip())
        else None
    )

    update_res: UpdateApplyResult | None = None
    if not options.upgrade and not has_local_src and options.channel_url is None:
        update_res = _try_reuse_active_slot(
            data_home=plan.data_home,
            config_home=persisted_cfg,
            signed_python=plan.signed_python,
            platform_kind=plan.platform,
            probe_a_budget_s=options.probe_a_budget_s,
        )
        if (
            update_res is None
            and _is_pip_installed_env()
            and not os.environ.get("MINDIE_CHANNEL_URL", "").strip()
            and not options.airgap
        ):
            update_res = _bootstrap_local_pip_slot(
                data_home=plan.data_home,
                config_home=persisted_cfg,
                signed_python=plan.signed_python,
                platform_kind=plan.platform,
                deadline=budget,
            )

    if update_res is None:
        update_res = apply_update(
            data_home=plan.data_home,
            cache_home=plan.cache_home,
            config_home=persisted_cfg,
            wheelhouse_dir=plan.wheelhouse_dir,
            channel_url=None if has_local_src else plan.effective_channel_url,
            allow_file_url=options.allow_file_url,
            allow_same_version=True,
            reuse_offline=has_local_src and not options.upgrade,
            refresh_hosts=False,
            expected_version=options.expected_version,
            channel_revision=options.channel_revision,
            signed_python=plan.signed_python,
            probe_a_budget_s=options.probe_a_budget_s,
            probe_b_budget_s=options.probe_b_budget_s,
            deadline=budget,
            platform_kind=plan.platform,
            bundle_dir=options.bundle_dir,
            corpora_source=options.corpora_path,
            ca_bundle=options.ca_bundle,
            index_url=options.index_url,
            airgap=options.airgap,
            no_uv=options.no_uv,
            skip_corpora=options.skip_corpora,
        )
    if update_res.outcome is not OutcomeState.SUCCEEDED:
        return InstallReceipt(
            outcome=update_res.outcome,
            dry_run=False,
            plan=plan,
            update=update_res,
            host_receipts=(),
            privacy_initialized=False,
            exit_code=update_res.exit_code,
            error_code=update_res.error_code,
            message=update_res.message,
        )

    if options.channel_url and not options.airgap:
        _persist_channel_url(options.channel_url, config_home=plan.config_home)

    privacy_initialized = False
    existing_consent = read_consent(config_home=plan.config_home)
    if existing_consent.record is None and existing_consent.state is not ConsentState.UNAVAILABLE:
        write_consent(
            tier=options.privacy_tier or ConsentTier.LOCAL_ONLY,
            updated_by="install",
            config_home=plan.config_home,
            deadline=budget,
        )
        privacy_initialized = True
    elif existing_consent.record is not None and options.privacy_tier not in (None, existing_consent.record.tier):
        write_consent(
            tier=options.privacy_tier,
            updated_by="install",
            config_home=plan.config_home,
            deadline=budget,
        )

    host_receipts: list[HostInstallReceipt] = []
    skipped_by_host: dict[HostId, HostInstallReceipt] = {}
    active_host_ids: list[HostId] = []
    for hp in plan.host_plans:
        skipped = _host_skip_receipt(hp, _host_tokens(options.hosts))
        if skipped is not None:
            skipped_by_host[hp.host_id] = skipped
        else:
            active_host_ids.append(hp.host_id)

    delegated_receipts: dict[HostId, HostInstallReceipt] | None = None
    if host_installers is None and active_host_ids and update_res.slot_id is not None:
        from mindie_agent.install.updater import apply_install_hosts_in_slot

        slot_receipts = apply_install_hosts_in_slot(
            data_home=plan.data_home,
            slot_id=update_res.slot_id,
            host_ids=tuple(active_host_ids),
            shim_path=plan.shim_path,
            signed_python=plan.signed_python,
            surface=normalize_surface_spec(options.surface),
            platform_kind=plan.platform,
            deadline=budget,
        )
        if slot_receipts is not None:
            delegated_receipts = {hr.host_id: hr for hr in slot_receipts}

    if delegated_receipts is not None:
        for hp in plan.host_plans:
            if hp.host_id in skipped_by_host:
                host_receipts.append(skipped_by_host[hp.host_id])
            elif hp.host_id in delegated_receipts:
                host_receipts.append(delegated_receipts[hp.host_id])
            else:
                host_receipts.append(
                    HostInstallReceipt(
                        hp.host_id,
                        OutcomeState.FAILED,
                        (),
                        False,
                        f"Active slot {update_res.slot_id} omitted receipt for host '{hp.host_id}'.",
                    )
                )
    else:
        drivers = load_host_installers(host_installers, platform_kind=plan.platform)
        for hp in plan.host_plans:
            if hp.host_id in skipped_by_host:
                host_receipts.append(skipped_by_host[hp.host_id])
                continue
            drv = drivers[hp.host_id]
            try:
                host_receipts.append(drv.apply(hp, deadline=budget))
            except TimeoutError as exc:
                record_degraded("INSTALL_HOST_REGISTRATION_TIMEOUT", f"{hp.host_id}: {exc}")
                host_receipts.append(HostInstallReceipt(hp.host_id, OutcomeState.UNKNOWN, (), False, str(exc)))
            except (OSError, MindieCoreError) as exc:
                host_receipts.append(HostInstallReceipt(hp.host_id, OutcomeState.FAILED, (), False, str(exc)))
    for missing_hid in plan.missing_drivers:
        host_receipts.append(
            HostInstallReceipt(
                host_id=missing_hid,
                outcome=OutcomeState.FAILED,
                written_paths=(),
                verified=False,
                message=f"No HostInstaller driver registered for host '{missing_hid}'",
            )
        )

    shell_rc_updated: tuple[Path, ...] = ()
    if not options.no_shell_rc:
        rc_res = ensure_managed_bin_in_shell_rc(plan.data_home, platform_kind=plan.platform)
        shell_rc_updated = rc_res.updated_files
    shadow_audit = detect_cli_path_shadows(plan.data_home, platform_kind=plan.platform)
    shadow_cleanup_dict: dict[str, Any] | None = None
    if options.clean_shadow and shadow_audit.shadows:
        cleaned = clean_shadowed_cli_installs(shadow_audit)
        shadow_cleanup_dict = cleaned.to_dict()
        shadow_audit = detect_cli_path_shadows(plan.data_home, platform_kind=plan.platform)
    path_shadows = tuple(item.to_dict() for item in shadow_audit.shadows)

    failed_hosts = [hr for hr in host_receipts if hr.outcome is not OutcomeState.SUCCEEDED]
    receipt_path = plan.cache_home / "install-receipt.json"
    receipt = InstallReceipt(
        outcome=OutcomeState.FAILED if failed_hosts else OutcomeState.SUCCEEDED,
        dry_run=False,
        plan=plan,
        update=update_res,
        host_receipts=tuple(host_receipts),
        privacy_initialized=privacy_initialized,
        exit_code=ExitCode.RUNTIME_ERROR if failed_hosts else ExitCode.OK,
        error_code="HOST_REGISTRATION_FAILED" if failed_hosts else None,
        message=(
            f"Runtime installed ({update_res.slot_id}), but host registration failed for: "
            + ", ".join(f"{hr.host_id}: {hr.message}" for hr in failed_hosts)
            if failed_hosts else f"Installed mindie-agent {update_res.version} ({update_res.slot_id})."
        ),
        receipt_path=receipt_path,
        shell_rc_updated=shell_rc_updated,
        path_shadows=path_shadows,
        shadow_cleanup=shadow_cleanup_dict,
    )
    writer = _default_receipt_writer if receipt_writer is None else receipt_writer
    receipt_payload = {
        **receipt.to_dict(),
        "installed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slot_id": update_res.slot_id,
        "previous_slot_id": update_res.previous_slot_id,
        "version": update_res.version,
        "channel_revision": update_res.channel_revision,
        "hosts": [hr.host_id for hr in host_receipts if hr.outcome is OutcomeState.SUCCEEDED and not hr.skipped],
        "shim_path": str(plan.shim_path),
    }
    try:
        writer(receipt_path, receipt_payload)
    except TimeoutError:
        raise
    except OSError as exc:
        return replace(
            receipt,
            receipt_path=None,
            receipt_unconfirmed=True,
            receipt_warning=f"Local install receipt write failed ({receipt_path}): {exc}",
        )
    return receipt


@dataclass(frozen=True, slots=True)
class UninstallOptions:
    """Configuration for managed `mindie-agent uninstall`."""

    hosts: tuple[str, ...] = ("all",)
    purge_data: bool = False
    dry_run: bool = False
    data_home: Path | None = None
    config_home: Path | None = None
    platform_kind: PlatformKind | None = None


@dataclass(frozen=True, slots=True)
class UninstallReceipt:
    """Structured terminal receipt for `uninstall_mindie_agent()`."""

    outcome: OutcomeState
    dry_run: bool
    purge_data: bool
    data_home: Path
    config_home: Path
    host_receipts: tuple[HostInstallReceipt, ...]
    removed_paths: tuple[Path, ...]
    removed_slots: tuple[str, ...]
    skipped_in_use: tuple[str, ...]
    exit_code: ExitCode = ExitCode.OK
    error_code: str | None = None
    message: str = ""
    deferred_cleanup_slots: tuple[str, ...] = ()
    deferred_cleanup_command: str | None = None
    cleanup_errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "mindie-uninstall-receipt/1",
            "outcome": self.outcome.value,
            "dry_run": self.dry_run,
            "purge_data": self.purge_data,
            "data_home": str(self.data_home),
            "config_home": str(self.config_home),
            "exit_code": int(self.exit_code),
            "error_code": self.error_code,
            "message": self.message,
            "removed_paths": [str(p) for p in self.removed_paths],
            "removed_slots": list(self.removed_slots),
            "skipped_in_use": list(self.skipped_in_use),
            "deferred_cleanup_slots": list(self.deferred_cleanup_slots),
            "deferred_cleanup_command": self.deferred_cleanup_command,
            "cleanup_errors": list(self.cleanup_errors),
            "host_receipts": [
                {
                    "host_id": hr.host_id,
                    "outcome": hr.outcome.value,
                    "written_paths": [str(p) for p in hr.written_paths],
                    "verified": hr.verified,
                    "native_discovery": hr.native_discovery,
                    "message": hr.message,
                }
                for hr in self.host_receipts
            ],
        }


_WIN_SYNTAX_RE = re.compile(r"^(?:[A-Za-z]:|\\\\)")
_WIN_BROAD_TOP_DIRS: frozenset[str] = frozenset(
    {
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
        "users",
        "system volume information",
        "$recycle.bin",
        "temp",
        "tmp",
        "perflogs",
        "recovery",
        "boot",
        "inetpub",
    }
)
_MINDIE_CONFIG_JSON_KEYS: frozenset[str] = frozenset(
    {"channel_url", "privacy_tier", "default_host", "hosts", "remote_dev", "mindie", "update"}
)
_MINDIE_MACHINES_JSON_KEYS: frozenset[str] = frozenset({"machines"})
_MINDIE_CONFIG_DIRECT_MARKERS: tuple[str, ...] = (
    "privacy.json",
    "privacy.lock",
    "state/remote-dev",
)
_MINDIE_DATA_RECOGNIZERS: tuple[str, ...] = (
    SHIM_REL_PATH,
    LAUNCHER_HOMES_REL_PATH,
    POSIX_BIN_REL_PATH,
    POSIX_ALIAS_REL_PATH,
    WIN_CMD_REL_PATH,
    WIN_ALIAS_CMD_REL_PATH,
    f"bin/{WIN_LAUNCHER_JSON_NAME}",
    f"bin/{WIN_LAUNCHER_PS1_NAME}",
    "runtime/pointers.json",
    "runtime/pointers.lock",
    "runtime/update.lock",
    "runtime/runtimes",
    "runtime/.trash",
    "runtime/active.json",
    "runtime/staging",
    "cache/install-receipt.json",
    "cache/update-state.json",
    "cache/channel-cache.json",
    "kb/feeds/active-pointer.json",
    "kb/feeds",
    "campaigns",
    "exp-ledger.sqlite3",
    "exp-ledger.sqlite3-wal",
    "exp-ledger.sqlite3-shm",
    "exp-ledger.sqlite3-journal",
    "diagnostics/events.jsonl",
    "diagnostics/outbox",
    "diagnostics/bundles",
    "diagnostics/state.json",
    "plugins/mindie-agent",
)
_MINDIE_DATA_MANAGED_PURGE_SUBPATHS: tuple[str, ...] = (
    "kb",
    "cache",
    "campaigns",
    "diagnostics",
    "plugins",
    "uv-cache",
    "leases",
    "fleet",
    "exp-ledger.sqlite3",
    "exp-ledger.sqlite3-wal",
    "exp-ledger.sqlite3-shm",
    "exp-ledger.sqlite3-journal",
    "active.json",
)
_MINDIE_CACHE_MANAGED_PURGE_SUBPATHS = (
    "install-receipt.json",
    "update-state.json",
    "channel-cache.json",
    "channels",
)
_MINDIE_RUNTIME_METADATA_FILES: tuple[str, ...] = (
    "pointers.json",
    "pointers.lock",
    "update.lock",
    "active.json",
    "staging",
    ".trash",
)


def _is_windows_path_syntax(raw_str: str, plat: PlatformKind) -> bool:
    cleaned = strip_extended_path_prefix(raw_str).strip()
    return plat is PlatformKind.WIN32 or bool(_WIN_SYNTAX_RE.match(cleaned))


def _check_windows_broad_root(raw_str: str) -> str | None:
    cleaned = strip_extended_path_prefix(raw_str).strip().replace("/", "\\")
    win_p = PureWindowsPath(cleaned)
    parts = win_p.parts
    if len(parts) <= 1:
        return "Windows drive or UNC root"
    p1 = parts[1].lower()
    if p1 == "windows":
        return "Windows system directory"
    if len(parts) == 2 and p1 in _WIN_BROAD_TOP_DIRS:
        return f"broad Windows root directory ({parts[1]})"
    if len(parts) == 3 and p1 == "users":
        return "Windows user home directory"
    if len(parts) == 4 and p1 == "users" and parts[3].lower() == "appdata":
        return "Windows AppData container directory"
    if len(parts) == 5 and p1 == "users" and parts[3].lower() == "appdata" and parts[4].lower() in {"local", "roaming", "locallow"}:
        return "Windows AppData subfolder container"
    if (
        len(parts) == 6
        and p1 == "users"
        and parts[3].lower() == "appdata"
        and parts[4].lower() == "local"
        and parts[5].lower() == "temp"
    ):
        return "Windows user temp directory"
    return None


def _check_posix_broad_root(resolved: Path) -> str | None:
    parts = resolved.parts
    if len(parts) <= 1:
        return "filesystem root '/'"
    if len(parts) == 2:
        return f"top-level root directory ({resolved})"
    p1, p2 = parts[1], parts[2]
    if len(parts) == 3:
        if p1 == "private" and p2 in {"tmp", "var", "etc"}:
            return f"system directory ({resolved})"
        if p1 == "usr" and p2 in {"local", "bin", "lib", "lib64", "share", "sbin", "include", "libexec"}:
            return f"system directory ({resolved})"
        if p1 == "var" and p2 in {"tmp", "run", "log", "lib", "cache", "folders", "spool", "opt"}:
            return f"system directory ({resolved})"
        if p1 in {"home", "Users", "Volumes", "mnt", "media"}:
            return f"home/mount root directory ({resolved})"
        if p1 in {"System", "Library"}:
            return f"macOS system directory ({resolved})"
    if len(parts) == 4:
        if p1 in {"home", "Users"} and parts[3] in {".local", ".config", ".cache"}:
            return f"XDG container directory ({resolved})"
        if p1 == "mnt" and parts[3].lower() in {"users", "windows", "program files", "program files (x86)", "programdata"}:
            return f"WSL host system directory ({resolved})"
    if len(parts) == 5:
        if p1 in {"home", "Users"} and parts[3] == ".local" and parts[4] in {"share", "bin", "state", "lib"}:
            return f"XDG container directory ({resolved})"
        if p1 == "Users" and parts[3] == "Library" and parts[4] in {"Application Support", "Caches", "Preferences"}:
            return f"macOS user container directory ({resolved})"
    return None


def _collect_protected_env_roots() -> tuple[Path, ...]:
    homes: list[Path] = []
    candidates: list[Path] = []
    try:
        home_p = Path.home()
        homes.append(home_p)
        candidates.append(home_p)
    except TimeoutError:
        raise
    except (RuntimeError, OSError) as exc:
        record_degraded("protected_home_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
    if os.name != "nt" and importlib.util.find_spec("pwd") is not None:
        import pwd

        try:

            pw_dir = pwd.getpwuid(os.getuid()).pw_dir
            if pw_dir:
                pw_path = Path(pw_dir)
                homes.append(pw_path)
                candidates.append(pw_path)
        except TimeoutError:
            raise
        except (KeyError, OSError) as exc:
            record_degraded("protected_account_home_probe_failed", type(exc).__name__)
    try:
        candidates.append(Path(tempfile.gettempdir()))
    except TimeoutError:
        raise
    except (RuntimeError, OSError) as exc:
        record_degraded("protected_temp_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
    for key in ("HOME", "USERPROFILE"):
        raw = os.environ.get(key, "").strip()
        if raw:
            p = Path(raw).expanduser()
            homes.append(p)
            candidates.append(p)
    for key in (
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_DATA_HOME",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMDATA",
    ):
        raw = os.environ.get(key, "").strip()
        if raw:
            candidates.append(Path(raw).expanduser())
    for h in homes:
        for rel in (
            (".local",),
            (".local", "share"),
            (".local", "bin"),
            (".config",),
            (".cache",),
            ("AppData",),
            ("AppData", "Local"),
            ("AppData", "Roaming"),
        ):
            candidates.append(h.joinpath(*rel))

    dedup: dict[str, Path] = {}
    for cand in candidates:
        ident = path_identity(cand)
        if ident not in dedup:
            dedup[ident] = Path(strip_extended_path_prefix(os.path.realpath(strip_extended_path_prefix(cand))))
    return tuple(dedup.values())


def _is_junction_target(target: str) -> bool:
    """Return True if `target` is a Windows NTFS directory junction / reparse mount point."""
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction):
        try:
            if isjunction(target):
                return True
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("junction_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
    try:
        st = os.lstat(target)
    except TimeoutError:
        raise
    except FileNotFoundError:
        return False
    if os.path.islink(target):
        return False
    if getattr(st, "st_reparse_tag", 0) != 0:
        return True
    reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(getattr(st, "st_file_attributes", 0) & reparse_attr)


def _is_symlink_leaf(path: Path) -> bool:
    target = to_win_extended_path(path)
    return os.path.islink(target) or _is_junction_target(target)


def _has_git_marker(resolved: Path) -> bool:
    target = to_win_extended_path(resolved / ".git")
    try:
        os.lstat(target)
    except FileNotFoundError:
        return False
    return True


def _dir_has_entries(path: Path) -> bool:
    target = to_win_extended_path(path)
    if not os.path.isdir(target) or os.path.islink(target) or _is_junction_target(target):
        return False
    with os.scandir(target) as it:
        return next(it, None) is not None


def _is_mindie_json_file(
    path: Path,
    *,
    required_keys: frozenset[str],
    allow_corrupt: bool = False,
) -> bool:
    target = to_win_extended_path(path)
    try:
        if not os.path.isfile(target) or os.path.islink(target):
            return False
        with open(target, encoding="utf-8-sig", errors="replace") as fh:
            raw = fh.read(16384)
    except TimeoutError:
        raise
    except OSError:
        return allow_corrupt
    try:
        parsed = json.loads(raw)
    except ValueError:
        return allow_corrupt or ("mindie" in raw.lower())
    if not isinstance(parsed, dict):
        return allow_corrupt
    schema = parsed.get("schema")
    if isinstance(schema, str) and schema.startswith("mindie-"):
        return True
    if any(k in parsed for k in required_keys):
        return True
    return "mindie" in raw.lower()


def _has_mindie_config_artifacts(cfg_dir: Path) -> bool:
    for rel in _MINDIE_CONFIG_DIRECT_MARKERS:
        if os.path.lexists(to_win_extended_path(cfg_dir / rel)):
            return True
    if _is_mindie_json_file(cfg_dir / "config.json", required_keys=_MINDIE_CONFIG_JSON_KEYS):
        return True
    return _is_mindie_json_file(cfg_dir / "machines.json", required_keys=_MINDIE_MACHINES_JSON_KEYS)


def _has_mindie_data_artifacts(data_dir: Path) -> bool:
    for rel in _MINDIE_DATA_RECOGNIZERS:
        if os.path.lexists(to_win_extended_path(data_dir / rel)):
            return True
    return False


def _win_norm_parts(raw_str: str) -> tuple[str, ...]:
    cleaned = strip_extended_path_prefix(raw_str).strip().replace("/", "\\")
    return tuple(part.lower() for part in PureWindowsPath(cleaned).parts)


def _is_win_subpath(child_raw: str, root_raw: str) -> bool:
    child_parts = _win_norm_parts(child_raw)
    root_parts = _win_norm_parts(root_raw)
    return bool(root_parts) and len(child_parts) >= len(root_parts) and child_parts[: len(root_parts)] == root_parts


def _live_runtime_anchors() -> tuple[Path, ...]:
    anchors: list[Path] = []
    for raw in (sys.executable, sys.prefix, __file__):
        if not raw:
            continue
        p = Path(raw)
        anchors.append(Path(strip_extended_path_prefix(os.path.realpath(strip_extended_path_prefix(p)))))
        if raw == sys.executable:
            anchors.append(Path(strip_extended_path_prefix(os.path.realpath(strip_extended_path_prefix(p.parent)))))
    return tuple(anchors)


def _validate_single_uninstall_root(
    label: str,
    raw_input: Path | str,
    *,
    purge_data: bool,
    plat: PlatformKind,
    protected_roots: tuple[Path, ...],
) -> tuple[Path, bool]:
    raw_str = str(raw_input).strip()
    if not raw_str:
        raise PreconditionError(
            "UNSAFE_UNINSTALL_ROOT",
            f"Refusing uninstall with empty {label} path.",
            f"Pass an explicit dedicated MindIE directory for --{label.replace('_', '-')}.",
        )
    if _is_windows_path_syntax(raw_str, plat):
        reason = _check_windows_broad_root(raw_str)
        if reason is not None:
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"Refusing uninstall targeting {label}={raw_str!r}: {reason}.",
                "Point MindIE homes to dedicated directories (for example %LOCALAPPDATA%\\mindie-agent and %USERPROFILE%\\.mindie).",
            )
        if os.name != "nt":
            return Path(raw_str), True

    raw_path = Path(raw_str).expanduser()
    if purge_data and _is_symlink_leaf(raw_path):
        raise PreconditionError(
            "UNSAFE_UNINSTALL_ROOT",
            f"Refusing --purge-data on symlink {label}: {raw_path}",
            "Resolve the target directory explicitly instead of purging a symlink root.",
        )
    resolved = Path(strip_extended_path_prefix(os.path.realpath(strip_extended_path_prefix(raw_path))))
    posix_reason = _check_posix_broad_root(resolved)
    if posix_reason is not None:
        raise PreconditionError(
            "UNSAFE_UNINSTALL_ROOT",
            f"Refusing uninstall targeting {label}={resolved}: {posix_reason}.",
            "Point MindIE homes to dedicated directories (for example ~/.local/share/mindie-agent and ~/.mindie).",
        )
    if _has_git_marker(resolved):
        raise PreconditionError(
            "UNSAFE_UNINSTALL_ROOT",
            f"Refusing uninstall targeting Git repository root for {label}: {resolved}",
            "Move MindIE homes outside source repositories.",
        )
    for prot in protected_roots:
        if is_subpath(prot, resolved):
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"Refusing uninstall targeting protected directory or ancestor for {label}: {resolved} (protects {prot}).",
                "Point MindIE homes to dedicated subdirectories rather than home, temp, or XDG/AppData container roots.",
            )
    return resolved, False


def validate_uninstall_roots(
    data_home: Path | str,
    config_home: Path | str,
    *,
    purge_data: bool,
    platform_kind: PlatformKind | None = None,
) -> tuple[Path, Path]:
    """Validate `data_home` and `config_home` before uninstall mutates any files (P0-2)."""
    plat = current_platform() if platform_kind is None else platform_kind
    protected = _collect_protected_env_roots()
    data_resolved, data_win_synth = _validate_single_uninstall_root(
        "data_home", data_home, purge_data=purge_data, plat=plat, protected_roots=protected
    )
    cfg_resolved, cfg_win_synth = _validate_single_uninstall_root(
        "config_home", config_home, purge_data=purge_data, plat=plat, protected_roots=protected
    )

    if data_win_synth or cfg_win_synth:
        d_raw, c_raw = str(data_home), str(config_home)
        if _win_norm_parts(c_raw) == _win_norm_parts(d_raw):
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"config_home and data_home must be distinct directories: {d_raw}",
                "Use separate directories for --data-home and --config-home.",
            )
        if _is_win_subpath(d_raw, c_raw):
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"config_home ({c_raw}) must not be an ancestor of data_home ({d_raw}).",
                "Use non-overlapping directories for --data-home and --config-home.",
            )
        if _is_win_subpath(c_raw, f"{d_raw.rstrip(chr(92) + '/')}\\runtime"):
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"config_home ({c_raw}) must not overlap data_home\\runtime.",
                "Use non-overlapping directories for --data-home and --config-home.",
            )
        return data_resolved, cfg_resolved

    if path_identity(cfg_resolved) == path_identity(data_resolved):
        raise PreconditionError(
            "UNSAFE_UNINSTALL_ROOT",
            f"config_home and data_home must be distinct directories: {data_resolved}",
            "Use separate directories for --data-home and --config-home.",
        )
    if is_subpath(data_resolved, cfg_resolved):
        raise PreconditionError(
            "UNSAFE_UNINSTALL_ROOT",
            f"config_home ({cfg_resolved}) must not be an ancestor of data_home ({data_resolved}).",
            "Use non-overlapping directories for --data-home and --config-home.",
        )
    if is_subpath(cfg_resolved, data_resolved / "runtime"):
        raise PreconditionError(
            "UNSAFE_UNINSTALL_ROOT",
            f"config_home ({cfg_resolved}) must not overlap data_home/runtime.",
            "Use non-overlapping directories for --data-home and --config-home.",
        )

    managed_runtimes = data_resolved / "runtime" / "runtimes"
    for anchor in _live_runtime_anchors():
        if is_subpath(anchor, cfg_resolved):
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"config_home ({cfg_resolved}) contains live runtime path ({anchor}).",
                "Point --config-home to a dedicated MindIE config directory outside the active Python/source environment.",
            )
        if is_subpath(anchor, data_resolved) and not is_subpath(anchor, managed_runtimes):
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"data_home ({data_resolved}) contains live runtime path ({anchor}) outside runtime/runtimes/.",
                "Point --data-home to a dedicated MindIE data directory outside the active Python/source environment.",
            )

    if purge_data:
        if _dir_has_entries(cfg_resolved) and not _has_mindie_config_artifacts(cfg_resolved):
            raise PreconditionError(
                "UNOWNED_UNINSTALL_ROOT",
                f"Refusing --purge-data on non-empty config_home without recognizable MindIE files: {cfg_resolved}",
                "Verify --config-home / MINDIE_CONFIG_HOME points to a MindIE configuration directory.",
            )
        if _dir_has_entries(data_resolved) and not _has_mindie_data_artifacts(data_resolved):
            raise PreconditionError(
                "UNOWNED_UNINSTALL_ROOT",
                f"Refusing --purge-data on non-empty data_home without recognizable MindIE files: {data_resolved}",
                "Verify --data-home / MINDIE_DATA_HOME points to a MindIE data directory.",
            )

    return data_resolved, cfg_resolved


def _safe_rm_path(path: Path, *, dry_run: bool) -> bool:
    target = to_win_extended_path(path)
    try:
        exists = os.path.lexists(target)
    except TimeoutError:
        raise
    except OSError:
        exists = False
    if not exists:
        return False
    if not dry_run:
        if _is_junction_target(target):
            try:
                os.rmdir(target)
            except TimeoutError:
                raise
            except NotADirectoryError:
                os.unlink(target)
        elif os.path.islink(target):
            try:
                os.unlink(target)
            except TimeoutError:
                raise
            except (PermissionError, IsADirectoryError):
                os.rmdir(target)
        elif os.path.isfile(target):
            os.unlink(target)
        else:
            shutil.rmtree(target)
    return True


def _try_rmdir_if_empty(
    path: Path,
    *,
    dry_run: bool,
    planned_removed: set[str] | None = None,
) -> bool:
    target = to_win_extended_path(path)
    try:
        if not os.path.isdir(target) or os.path.islink(target) or _is_junction_target(target):
            return False
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("uninstall_directory_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return False
    if dry_run:
        try:
            with os.scandir(target) as it:
                for entry in it:
                    child_id = path_identity(path / entry.name)
                    if planned_removed is None or child_id not in planned_removed:
                        return False
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("uninstall_directory_scan_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            return False
        if planned_removed is not None:
            planned_removed.add(path_identity(path))
        return True
    try:
        os.rmdir(target)
        return True
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
            record_degraded("uninstall_rmdir_failed", f"errno={exc.errno}")
        return False


def _is_self_running_slot(slot_dir: Path, *, slot_name: str, data_home: Path) -> bool:
    active_slot_env = os.environ.get("MINDIE_SHIM_ACTIVE_SLOT", "").strip()
    if active_slot_env and active_slot_env == slot_name:
        env_data = os.environ.get("MINDIE_DATA_HOME", "").strip()
        if not env_data or path_identity(Path(env_data).expanduser()) == path_identity(data_home):
            return True
    return any(is_subpath(anchor, slot_dir) for anchor in _live_runtime_anchors())


def _remove_slot_if_unused(
    entry: Path,
    *,
    slot_name: str,
    data_home: Path,
    dry_run: bool,
) -> Literal["removed", "in_use", "missing"]:
    """Remove one runtime slot while holding a non-blocking exclusive `.inuse` lock (P1-2)."""
    if _is_self_running_slot(entry, slot_name=slot_name, data_home=data_home):
        return "in_use"
    if _is_symlink_leaf(entry):
        return "in_use"
    if dry_run:
        if is_generation_in_use(entry):
            return "in_use"
        return "removed" if _safe_rm_path(entry, dry_run=True) else "missing"

    try:
        lease = try_acquire_generation_retirement_lease(entry)
    except FileNotFoundError:
        return "missing"
    except TimeoutError:
        raise
    except OSError:
        return "in_use"
    if lease is None:
        return "in_use"
    try:
        with lease:
            retired = retire_to_trash(entry, data_home / "runtime" / ".trash")
        _safe_rm_path(retired, dry_run=False)
        return "removed"
    except PermissionError:
        return "in_use"


def _format_deferred_cleanup_command(
    *,
    data_home: Path,
    deferred_slots: Sequence[str],
    platform_kind: PlatformKind,
) -> str | None:
    if not deferred_slots:
        return None
    runtime_dir = data_home.absolute() / "runtime"
    targets = [str(runtime_dir / "runtimes" / slot_id) for slot_id in deferred_slots]
    pointers_path = runtime_dir / "pointers.json"
    if os.path.lexists(to_win_extended_path(pointers_path)):
        targets.append(str(pointers_path))
    if platform_kind is PlatformKind.WIN32:
        quoted = ", ".join("'" + target.replace("'", "''") + "'" for target in targets)
        return f"Remove-Item -LiteralPath {quoted} -Recurse -Force"
    return shlex.join(("rm", "-rf", "--", *targets))


def _purge_managed_config_home(
    config_home: Path,
    *,
    dry_run: bool,
    removed_paths: list[Path],
    planned_removed: set[str],
) -> None:
    """Remove ONLY known MindIE-managed paths inside `config_home`, then `rmdir` if empty."""
    direct_targets = (
        config_home / "privacy.json",
        config_home / "privacy.lock",
        config_home / "state" / "remote-dev",
        config_home / "ssh" / "id_ed25519",
        config_home / "ssh" / "id_ed25519.pub",
        config_home / "ssh" / "known_hosts",
    )
    for target in direct_targets:
        if _safe_rm_path(target, dry_run=dry_run):
            removed_paths.append(target)
            planned_removed.add(path_identity(target))

    cfg_json = config_home / "config.json"
    if _is_mindie_json_file(cfg_json, required_keys=_MINDIE_CONFIG_JSON_KEYS, allow_corrupt=True) and _safe_rm_path(
        cfg_json, dry_run=dry_run
    ):
        removed_paths.append(cfg_json)
        planned_removed.add(path_identity(cfg_json))

    machines_json = config_home / "machines.json"
    if _is_mindie_json_file(
        machines_json, required_keys=_MINDIE_MACHINES_JSON_KEYS, allow_corrupt=True
    ) and _safe_rm_path(machines_json, dry_run=dry_run):
        removed_paths.append(machines_json)
        planned_removed.add(path_identity(machines_json))

    for subdir in (config_home / "state", config_home / "ssh"):
        if _try_rmdir_if_empty(subdir, dry_run=dry_run, planned_removed=planned_removed):
            removed_paths.append(subdir)

    if _try_rmdir_if_empty(config_home, dry_run=dry_run, planned_removed=planned_removed):
        removed_paths.append(config_home)


def _purge_managed_data_home(
    data_home: Path,
    *,
    dry_run: bool,
    has_in_use_slots: bool,
    removed_paths: list[Path],
    planned_removed: set[str],
) -> None:
    """Remove ONLY known MindIE-managed subpaths inside `data_home`, then `rmdir` if empty."""
    for rel in _MINDIE_DATA_MANAGED_PURGE_SUBPATHS:
        sub_path = data_home / rel
        identity = path_identity(sub_path)
        if identity not in planned_removed and _safe_rm_path(sub_path, dry_run=dry_run):
            removed_paths.append(sub_path)
            planned_removed.add(identity)

    for empty_dir in (data_home / "bin", data_home / "current"):
        if _try_rmdir_if_empty(empty_dir, dry_run=dry_run, planned_removed=planned_removed):
            removed_paths.append(empty_dir)

    if not has_in_use_slots:
        runtime_dir = data_home / "runtime"
        for name in _MINDIE_RUNTIME_METADATA_FILES:
            meta_path = runtime_dir / name
            if _safe_rm_path(meta_path, dry_run=dry_run):
                removed_paths.append(meta_path)
                planned_removed.add(path_identity(meta_path))
        for rt_sub in (runtime_dir / "runtimes", runtime_dir):
            if _try_rmdir_if_empty(rt_sub, dry_run=dry_run, planned_removed=planned_removed):
                removed_paths.append(rt_sub)
        if _try_rmdir_if_empty(data_home, dry_run=dry_run, planned_removed=planned_removed):
            removed_paths.append(data_home)


def _remove_shims_and_slots(
    data_home: Path,
    *,
    plat: PlatformKind,
    dry_run: bool,
    removed_paths: list[Path],
    planned_removed: set[str],
) -> tuple[list[str], list[str], tuple[str, ...]]:
    """Remove `~/.local/bin` symlinks, shims/launchers, inactive slots, `.trash`, and `pointers.json`."""
    links, cleanup_errors = remove_posix_user_bin_symlinks(data_home, platform_kind=plat, dry_run=dry_run)
    for link_path in links:
        removed_paths.append(link_path)
        planned_removed.add(path_identity(link_path))
    _, rc_errors = remove_managed_bin_from_shell_rc(data_home, platform_kind=plat, dry_run=dry_run)
    cleanup_errors = (*cleanup_errors, *rc_errors)

    shim_files = (
        data_home / SHIM_REL_PATH,
        data_home / LAUNCHER_HOMES_REL_PATH,
        data_home / POSIX_BIN_REL_PATH,
        data_home / POSIX_ALIAS_REL_PATH,
        data_home / WIN_CMD_REL_PATH,
        data_home / WIN_ALIAS_CMD_REL_PATH,
        data_home / "bin" / WIN_LAUNCHER_JSON_NAME,
        data_home / "bin" / WIN_LAUNCHER_PS1_NAME,
    )
    for fp in shim_files:
        if _safe_rm_path(fp, dry_run=dry_run):
            removed_paths.append(fp)
            planned_removed.add(path_identity(fp))

    removed_slots: list[str] = []
    skipped_in_use: list[str] = []
    runtimes_dir = data_home / "runtime" / "runtimes"
    if runtimes_dir.is_dir():
        for entry in sorted(runtimes_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            slot_status = _remove_slot_if_unused(
                entry,
                slot_name=entry.name,
                data_home=data_home,
                dry_run=dry_run,
            )
            if slot_status == "in_use":
                skipped_in_use.append(entry.name)
            elif slot_status == "removed":
                removed_slots.append(entry.name)
                removed_paths.append(entry)
                planned_removed.add(path_identity(entry))

    trash_dir = data_home / "runtime" / ".trash"
    if _safe_rm_path(trash_dir, dry_run=dry_run):
        removed_paths.append(trash_dir)
        planned_removed.add(path_identity(trash_dir))
    if not skipped_in_use:
        ptrs = data_home / "runtime" / "pointers.json"
        if _safe_rm_path(ptrs, dry_run=dry_run):
            removed_paths.append(ptrs)
            planned_removed.add(path_identity(ptrs))
    return removed_slots, skipped_in_use, cleanup_errors


def uninstall_mindie_agent(
    options: UninstallOptions,
    *,
    host_installers: _HostRegistryInput = None,
) -> UninstallReceipt:
    """Cleanly unregister MindIE from hosts, remove shims & inactive slots respecting `.inuse`, preserving `~/.mindie` unless `--purge-data`."""
    plat = current_platform() if options.platform_kind is None else options.platform_kind
    data_home = resolve_data_home() if options.data_home is None else Path(options.data_home)
    config_home = resolve_config_home() if options.config_home is None else Path(options.config_home)
    if is_wsl_drvfs(data_home):
        raise DrvFSUnsupportedError(data_home, "drvfs")

    tokens = _host_tokens(options.hosts or ("all",)) or ("all",)
    requested = parse_host_selection(tokens)
    is_full_uninstall = "all" in tokens
    if not is_full_uninstall and options.purge_data:
        raise PreconditionError(
            "SCOPED_HOST_PURGE_FORBIDDEN",
            "Cannot combine --purge-data with a scoped --host selection.",
            "Re-run with `--host all --purge-data` to purge shared runtime and user data, or omit `--purge-data` to unregister only the selected host(s).",
        )

    resolved_data, resolved_config = validate_uninstall_roots(
        data_home,
        config_home,
        purge_data=options.purge_data,
        platform_kind=plat,
    )
    diagnostics_root = None
    external_cache = None
    if options.purge_data:
        cache_home = resolve_effective_cache_home(data_home)
        protected_roots = (
            *_collect_protected_env_roots(), *_live_runtime_anchors(), resolved_data, resolved_config,
        )
        if cache_home.absolute() != (data_home / "cache").absolute():
            external_cache, _ = _validate_single_uninstall_root(
                "cache_home", cache_home, purge_data=True, plat=plat, protected_roots=protected_roots,
            )
            if is_subpath(external_cache, resolved_data / "runtime"):
                raise PreconditionError(
                    "UNSAFE_UNINSTALL_ROOT",
                    f"Cache home overlaps runtime slots: {external_cache}",
                    "Set MINDIE_CACHE_HOME to a dedicated cache directory.",
                )
        diagnostics_root, _ = _validate_single_uninstall_root(
            "diagnostics_root",
            resolve_diagnostics_root(data_home, diagnostics_root=os.environ.get("MINDIE_DIAGNOSTICS_ROOT") or None),
            purge_data=True, plat=plat,
            protected_roots=protected_roots,
        )
        if is_subpath(diagnostics_root, resolved_data / "runtime"):
            raise PreconditionError(
                "UNSAFE_UNINSTALL_ROOT",
                f"Diagnostics root overlaps runtime slots: {diagnostics_root}",
                "Set MINDIE_DIAGNOSTICS_ROOT to a dedicated diagnostics directory.",
            )

    drivers = load_host_installers(host_installers, platform_kind=plat)
    host_receipts: list[HostInstallReceipt] = []
    detections = {hid: drv.detect() for hid, drv in drivers.items() if "auto" in requested}
    selected_hosts = _selected_hosts(requested, detections)
    for hid in selected_hosts:
        drv = drivers.get(hid)
        if drv is None:
            continue
        uninstall_fn = getattr(drv, "uninstall", None)
        if callable(uninstall_fn):
            try:
                det = detections[hid] if hid in detections else drv.detect()
                host_receipts.append(uninstall_fn(det, dry_run=options.dry_run))
            except TimeoutError:
                raise
            except (OSError, PreconditionError) as exc:
                host_receipts.append(
                    HostInstallReceipt(
                        host_id=hid,
                        outcome=OutcomeState.FAILED,
                        written_paths=(),
                        verified=False,
                        message=f"Host uninstall failed for '{hid}': {exc}",
                    )
                )

    failed_hosts = [hr for hr in host_receipts if hr.outcome is not OutcomeState.SUCCEEDED]
    if failed_hosts:
        return UninstallReceipt(
            outcome=OutcomeState.FAILED,
            dry_run=options.dry_run,
            purge_data=options.purge_data,
            data_home=data_home,
            config_home=config_home,
            host_receipts=tuple(host_receipts),
            removed_paths=(),
            removed_slots=(),
            skipped_in_use=(),
            exit_code=ExitCode.RUNTIME_ERROR,
            error_code="HOST_UNINSTALL_FAILED",
            message="Host unregistration failed for: " + ", ".join(hr.host_id for hr in failed_hosts),
        )

    if not is_full_uninstall:
        prefix = "Dry-run host uninstall plan" if options.dry_run else "Unregistered MindIE-Agent host(s)"
        return UninstallReceipt(
            outcome=OutcomeState.SUCCEEDED,
            dry_run=options.dry_run,
            purge_data=False,
            data_home=data_home,
            config_home=config_home,
            host_receipts=tuple(host_receipts),
            removed_paths=(),
            removed_slots=(),
            skipped_in_use=(),
            exit_code=ExitCode.OK,
            message=f"{prefix}: {', '.join(selected_hosts)} (shared shims, runtime slots, and user data preserved).",
        )

    removed_paths: list[Path] = []
    planned_removed: set[str] = set()
    removed_slots, skipped_in_use, cleanup_errors = _remove_shims_and_slots(
        data_home,
        plat=plat,
        dry_run=options.dry_run,
        removed_paths=removed_paths,
        planned_removed=planned_removed,
    )

    if options.purge_data:
        if diagnostics_root is not None and _safe_rm_path(diagnostics_root, dry_run=options.dry_run):
            removed_paths.append(diagnostics_root)
            planned_removed.add(path_identity(diagnostics_root))
        if external_cache is not None:
            for name in _MINDIE_CACHE_MANAGED_PURGE_SUBPATHS:
                path = external_cache / name
                if _safe_rm_path(path, dry_run=options.dry_run):
                    removed_paths.append(path)
                    planned_removed.add(path_identity(path))
            if _try_rmdir_if_empty(external_cache, dry_run=options.dry_run, planned_removed=planned_removed):
                removed_paths.append(external_cache)
                planned_removed.add(path_identity(external_cache))
        _purge_managed_config_home(
            config_home,
            dry_run=options.dry_run,
            removed_paths=removed_paths,
            planned_removed=planned_removed,
        )
        _purge_managed_data_home(
            data_home,
            dry_run=options.dry_run,
            has_in_use_slots=bool(skipped_in_use),
            removed_paths=removed_paths,
            planned_removed=planned_removed,
        )

        # The outer CLI dispatch flushes after this handler returns.
        trace = get_active_trace()
        if not options.dry_run and trace is not None and trace.surface == "cli" and trace.command_or_tool == "uninstall":
            register_trace_sink(None)

    deferred_slots = tuple(skipped_in_use)
    deferred_cmd = _format_deferred_cleanup_command(
        data_home=data_home,
        deferred_slots=deferred_slots,
        platform_kind=plat,
    )
    prefix = "Dry-run uninstall plan" if options.dry_run else "Uninstalled MindIE-Agent"
    inuse_note = f" ({len(skipped_in_use)} in-use slot(s) deferred)" if skipped_in_use else ""
    purge_note = " (user data purged)" if options.purge_data else " (user config & data preserved)"
    cleanup_note = (
        f" Incomplete launcher cleanup: {'; '.join(cleanup_errors)}. Check permissions and retry uninstall."
        if cleanup_errors
        else ""
    )
    return UninstallReceipt(
        outcome=OutcomeState.FAILED if cleanup_errors else OutcomeState.SUCCEEDED,
        dry_run=options.dry_run,
        purge_data=options.purge_data,
        data_home=data_home,
        config_home=config_home,
        host_receipts=tuple(host_receipts),
        removed_paths=tuple(removed_paths),
        removed_slots=tuple(removed_slots),
        skipped_in_use=tuple(skipped_in_use),
        exit_code=ExitCode.RUNTIME_ERROR if cleanup_errors else ExitCode.OK,
        error_code="UNINSTALL_CLEANUP_INCOMPLETE" if cleanup_errors else None,
        message=(
            f"{prefix}: {len(host_receipts)} host(s), {len(removed_slots)} slot(s) removed"
            f"{inuse_note}{purge_note}.{cleanup_note}"
        ),
        deferred_cleanup_slots=deferred_slots,
        deferred_cleanup_command=deferred_cmd,
        cleanup_errors=cleanup_errors,
    )


def _main(argv: Sequence[str] | None = None) -> int:
    """Internal helper entrypoint used by standalone `scripts/install.py` for host registration."""
    parser = argparse.ArgumentParser(prog="mindie_agent.install.installer")
    parser.add_argument("--apply-hosts-only", action="store_true")
    parser.add_argument("--host", action="append", default=[])
    parser.add_argument("--data-home", type=Path, default=None)
    parser.add_argument("--signed-python", type=Path, default=None)
    parser.add_argument("--surface", default="all")
    parser.add_argument("--json", action="store_true", dest="as_json")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    if not args.apply_hosts_only:
        sys.stderr.write("Use scripts/install.py or mindie-agent install for full installation.\n")
        return int(ExitCode.USAGE_ERROR)

    receipts = apply_hosts_only(
        hosts=tuple(args.host) or ("auto",),
        data_home=args.data_home,
        signed_python=args.signed_python,
        surface=args.surface,
    )
    failed = [hr for hr in receipts if hr.outcome is not OutcomeState.SUCCEEDED]
    if scan_cli_modes(raw_argv, honor_env=False)[0]:
        payload = [
            {
                "host_id": hr.host_id,
                "outcome": "skipped" if hr.skipped else hr.outcome.value,
                "written_paths": [str(p) for p in hr.written_paths],
                "verified": hr.verified,
                "native_discovery": hr.native_discovery,
                "message": hr.message,
                "receipt_unconfirmed": hr.receipt_unconfirmed,
                "receipt_warning": hr.receipt_warning,
                "skipped": hr.skipped,
            }
            for hr in receipts
        ]
        emit_raw_json(payload)
    return int(ExitCode.RUNTIME_ERROR if failed else ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(_main())
