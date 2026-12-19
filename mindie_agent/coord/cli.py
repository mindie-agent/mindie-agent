# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] First-class CLI (`mindie-agent {host, probe, container, lease}`) and pure facade entry points.

[Invariants]
- Exit codes are STRICTLY confined to `{0, 1, 2, 10, 11, 130}` — NEVER returns `3` or `4`
  (globally reserved for `profiler compare` comparability/regression gates).
- Supports first-class human flags, `--json`, and `--input-file <path|->` across all subcommands.
- Structured JSON outputs exceeding OUTPUT_SPILL_THRESHOLD_BYTES (16,384 B) use the shared
  spill boundary and emit a trimmed summary.
- Triggers bounded lazy hygiene cleanup before exit without ever mutating active/uncertain state.
- NEVER calls raw `subprocess.*` or `os.kill(pid, 0)`.
[Timeouts & Locks] Delegates timeouts to underlying coord modules; machines default_alias update
uses FileLock + atomic_write_text; zero long blocking locks in CLI dispatch.
[Side-Effect Policy] Writes stdout/stderr, optional spilled output JSON, and delegated coord actions.
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal, TextIO, cast

from mindie_agent.coord.api import (
    DEFAULT_ESTIMATED_DURATION_S,
    DEFAULT_HEARTBEAT_INTERVAL_S,
    DEFAULT_HEARTBEAT_TTL_S,
    DEFAULT_HOST_STATE_DIR,
    GANG_RESERVATION_TTL_S,
    MACHINES_SCHEMA_VERSION,
    MAX_HEARTBEAT_TTL_S,
    OUTPUT_SPILL_THRESHOLD_BYTES,
    PROBE_GLOBAL_DEADLINE_S,
    SERVICE_PORT_MAX,
    SERVICE_PORT_MIN,
    ChipFamily,
    CompileLeaseSpec,
    ContainerMode,
    ContainerProvisionSpec,
    FleetProbeSnapshot,
    FrameworkName,
    GangLeaseSpec,
    HostQueueLeaseMode,
    LeaseReceipt,
    LeaseRequest,
    MachineRecord,
    TopologyStrategy,
    redact_canonical_host_id,
)
from mindie_agent.coord.compile_lease import (
    acquire_compile_lease,
    dispatch_compile_lease,
)
from mindie_agent.coord.container_provision import (
    CommandRunner,
    ContainerProvisionError,
    bind_container,
    inspect_container,
    list_containers,
    provision_container,
    remove_container,
    setup_host_mesh,
    unbind_container,
)
from mindie_agent.coord.continuation import lazy_cleanup_stale_files
from mindie_agent.coord.fleet_probe import (
    ProbeRunner,
    default_probe_cache_path,
    probe_hosts,
    recommend_capacity,
)
from mindie_agent.coord.gang_lease import GangLeaseError, acquire_gang_lease
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
)
from mindie_agent.coord.identity import resolve_owner
from mindie_agent.coord.image_resolver import ImageResolutionError
from mindie_agent.coord.lease_index import (
    list_lease_entries,
    lookup_lease_entry,
)
from mindie_agent.coord.lease_manager import (
    ManagedJobBridge,
    ManagedLeaseReleaseError,
    RemoteManagedJobBridge,
    _confirm_job_cleanup,
    resolve_lease_target,
    run_with_managed_lease,
)
from mindie_agent.coord.machines import (
    MachinesRegistry,
    MachinesRegistryError,
    default_legacy_endpoints_path,
    default_machines_path,
    inspect_legacy_endpoints,
    load_machines,
    machine_to_dict,
    machine_to_target_spec,
    migrate_legacy_endpoints,
    remove_machine,
    upsert_machine,
)
from mindie_agent.coord.topology_planner import (
    PlacementConstraints,
    TopologyPlanError,
    plan_topology,
    recommend_topology_capacity,
)
from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    FileLock,
    MindieCoreError,
    PreconditionError,
    atomic_write_text,
    generate_op_id,
    record_degraded,
)
from mindie_agent.core.ascend_env import parse_visible_devices
from mindie_agent.core.cli_kit import (
    AGENT_TEXT_MAX_BYTES,
    AgentArgumentParser,
    InputPayloadError,
    bound_agent_text_output,
    emit_raw_json,
    generic_summarize_payload,
    load_json_input_file,
    output_artifact_path,
    scan_cli_modes,
    to_json_compatible,
)
from mindie_agent.core.outcome import normalize_exit_code
from mindie_agent.core.result import build_error_result
from mindie_agent.core.task_target import resolve_task_target
from mindie_agent.remote.api import RemoteError
from mindie_agent.remote.auth import setup_access
from mindie_agent.remote.target import resolve_ssh_config, validate_proxy_jump

__all__ = (
    "ALLOWED_COORD_EXIT_CODES",
    "CoordCliDeps",
    "acquire_or_manage_lease",
    "build_coord_parser",
    "main",
    "normalize_coord_exit_code",
    "probe_fleet",
)

ALLOWED_COORD_EXIT_CODES: frozenset[int] = frozenset({0, 1, 2, 10, 11, 130})
normalize_coord_exit_code = partial(normalize_exit_code, allowed=ALLOWED_COORD_EXIT_CODES)

_USAGE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "MACHINES_JSON_CORRUPT",
        "MACHINES_SCHEMA_INVALID",
        "MACHINE_NOT_FOUND",
        "MACHINE_ALIAS_INVALID",
        "LEGACY_ENDPOINTS_NOT_FOUND",
        "LEGACY_ENDPOINTS_CORRUPT",
        "image_invalid",
        "image_auto_banned",
        "image_latest_banned",
        "image_untagged_banned",
        "image_chip_mismatch",
        "image_cann_mismatch",
        "local_image_not_found",
        "container_config_conflict",
        "container_not_bound",
        "container_not_running",
        "invalid_compat_sshd_port",
        "mesh_requires_two_hosts",
        "reclaim_confirmation_required",
        "reserved_env_override",
        "invalid_topology_strategy",
        "invalid_dual_die_count",
        "invalid_pd_counts",
        "invalid_pd_total_count",
        "invalid_device_count",
        "invalid_reservation_ttl",
        "invalid_service_port_count",
        "invalid_argument",
    }
)

_PRECONDITION_ERROR_CODES: frozenset[str] = frozenset(
    {
        "host_state_dir_sticky_protected_regular",
        "protocol_version_unsupported",
        "schema_version_mismatch",
        "interactive_ssh_refused",
        "permission_denied",
    }
)

_UNCERTAIN_ERROR_CODES: frozenset[str] = frozenset(
    {
        "gang_rollback_incomplete",
        "subreaper_go_uncertain",
        "compile_acquire_uncertain",
        "container_provision_timeout",
        "submit_acquire_timeout",
    }
)


class _CliArgumentError(Exception):
    """Internal exception converting argparse failures into exit code 2 without SystemExit."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class _NoExitArgumentParser(AgentArgumentParser):
    """AgentArgumentParser subclass raising `_CliArgumentError` for Coord’s error format."""

    def error(self, message: str) -> Any:
        raise _CliArgumentError(message)


@dataclass(frozen=True, slots=True)
class CoordCliDeps:
    """Injectable runtime dependencies for deterministic testing and host embedding."""

    config_home: Path | None = None
    data_home: Path | None = None
    machines_path: Path | None = None
    probe_runner: ProbeRunner | None = None
    command_runner: CommandRunner | None = None
    host_queue_client: HostQueueClient | None = None
    subreaper_bridge: ManagedJobBridge | None = field(default_factory=RemoteManagedJobBridge)
    auth_setup_fn: Callable[..., Any] | None = None
    stdout: TextIO | None = None
    stderr: TextIO | None = None
    stdin: TextIO | None = None


def _exit_code_for_error(exc: Exception) -> int:
    if isinstance(exc, (_CliArgumentError, ValueError, ImageResolutionError)):
        return int(ExitCode.USAGE_ERROR)
    if isinstance(exc, TopologyPlanError):
        return int(ExitCode.USAGE_ERROR if exc.is_usage_error else ExitCode.RUNTIME_ERROR)
    if isinstance(exc, PreconditionError):
        return int(ExitCode.PRECONDITION_DENIED)
    if isinstance(exc, MindieCoreError):
        if exc.error_code in _USAGE_ERROR_CODES:
            return int(ExitCode.USAGE_ERROR)
        if exc.error_code in _PRECONDITION_ERROR_CODES:
            return int(ExitCode.PRECONDITION_DENIED)
        if exc.error_code in _UNCERTAIN_ERROR_CODES:
            return int(ExitCode.UNCERTAIN)
        return normalize_coord_exit_code(int(exc.exit_code))
    return int(ExitCode.RUNTIME_ERROR)


def _redact_host_ids(value: Any) -> Any:
    """Project canonical host IDs to their public form in JSON-compatible output."""
    if isinstance(value, dict):
        alias = str(value.get("alias") or value.get("host_alias") or "")
        return {
            key: redact_canonical_host_id(item, alias=alias)
            if key == "canonical_host_id" and isinstance(item, str)
            else _redact_host_ids(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_host_ids(item) for item in value]
    return value


_DFX_PRESERVED_KEYS: tuple[str, ...] = (
    "op_id",
    "timing_summary",
    "degraded",
    "degraded_reasons",
    "effect_state",
    "original_error",
    "native_escape_hint",
    "reconcile_command",
    "retryable",
)
_INLINE_SNAPSHOT_MAX_BYTES = 8192


def _project_bounded_snapshot(raw_snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Build a bounded <=8 KiB inline snapshot projection preserving key host/device fields (RTA-10)."""
    hosts_raw = raw_snapshot.get("hosts")
    projected_hosts: list[dict[str, Any]] = []
    if isinstance(hosts_raw, list):
        for h in hosts_raw:
            if not isinstance(h, Mapping):
                continue
            hw = h.get("hardware") if isinstance(h.get("hardware"), Mapping) else {}
            chip = h.get("chip_family") or (hw.get("machine_type") if isinstance(hw, Mapping) else None)
            devs_proj: list[dict[str, Any]] = []
            for d in h.get("devices") or ():
                if not isinstance(d, Mapping):
                    continue
                total_mb = int(d.get("hbm_total_mb", 0) or 0)
                used_mb = int(d.get("hbm_used_mb", 0) or 0)
                free_mb = d.get("hbm_free_mb")
                if free_mb is None:
                    free_mb = max(0, total_mb - used_mb)
                devs_proj.append(
                    {
                        "phy_id": d.get("phy_id"),
                        "hbm_free_mb": int(free_mb),
                        "busy": bool(d.get("busy_exclusive", d.get("busy", False))),
                    }
                )
            host_item: dict[str, Any] = {
                "alias": h.get("alias"),
                "reachable": bool(h.get("reachable", False)),
                "error_code": h.get("error_code"),
                "docker_error_code": h.get("docker_error_code"),
                "scoped_phy_ids": h.get("scoped_phy_ids"),
                "hardware": h.get("hardware"),
                "chip_family": chip,
                "devices": devs_proj,
            }
            candidate = {
                "probed_at": raw_snapshot.get("probed_at"),
                "hosts": [*projected_hosts, host_item],
                "details_spilled": True,
                "hosts_total": len(hosts_raw),
            }
            if len(json.dumps(candidate, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > _INLINE_SNAPSHOT_MAX_BYTES:
                break
            projected_hosts.append(host_item)
    return {
        "probed_at": raw_snapshot.get("probed_at"),
        "hosts": projected_hosts,
        "hosts_total": len(hosts_raw) if isinstance(hosts_raw, list) else 0,
        "details_spilled": True,
    }


def _build_spill_summary(
    payload_bytes: int,
    payload_obj: dict[str, Any],
    *,
    spill_path: str | None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "ok": bool(payload_obj.get("ok", False)),
        "truncated": True,
        "full_output_bytes": payload_bytes,
    }
    if spill_path is not None:
        summary["full_output_path"] = spill_path
    selected = {key: payload_obj[key] for key in (
        "command",
        "lease_id",
        "exit_code",
        "state",
        "error_code",
        "host_alias",
        "count",
        "registered",
        "probe",
        "job_id",
        "job_state",
        "workload_exit_code",
        "released",
        "drained_clean",
        "allow_blind_resubmit",
        "submission_state",
        *_DFX_PRESERVED_KEYS,
    ) if key in payload_obj}
    fields, _ = generic_summarize_payload(selected, max_bytes=4096)
    summary.update(fields)
    for key in ("receipt", "release_receipt", "exit_hooks_receipt"):
        if key in payload_obj:
            evidence = payload_obj[key]
            if isinstance(evidence, dict):
                evidence, _ = generic_summarize_payload(evidence, max_bytes=8192)
            summary[key] = evidence
    if isinstance(payload_obj.get("snapshot"), Mapping):
        summary["snapshot"] = _project_bounded_snapshot(payload_obj["snapshot"])
    return summary


def _emit_result(
    payload: dict[str, Any],
    *,
    as_json: bool,
    human_text: str,
    stdout: TextIO,
    data_home: Path | None,
) -> None:
    if as_json:
        clean = _redact_host_ids(to_json_compatible(payload))
        encoded = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
        encoded_bytes = len(encoded.encode("utf-8"))
        if encoded_bytes > OUTPUT_SPILL_THRESHOLD_BYTES:
            try:
                bounded = bound_agent_text_output(
                    encoded, max_bytes=512, op_id=clean.get("op_id"),
                    artifact_path=output_artifact_path(clean), data_home=data_home,
                )
                trimmed = _build_spill_summary(encoded_bytes, clean, spill_path=bounded.full_output_path)
                trimmed.update(
                    ephemeral_spill=bounded.ephemeral_spill, preview=bounded.text,
                    continuation_hint="Open full_output_path for the full output.",
                )
                emit_raw_json(trimmed, stdout=stdout)
                return
            except TimeoutError:
                raise
            except OSError as exc:
                degraded_summary = _build_spill_summary(encoded_bytes, clean, spill_path=None)
                degraded_summary["degraded"] = True
                reasons = list(degraded_summary.get("degraded_reasons") or ())
                reasons.append(
                    {
                        "code": "spill_write_failed",
                        "component": "coord.cli",
                        "fallback_used": "inline_bounded_summary",
                        "original_error": f"{type(exc).__name__}: {exc}",
                        "impact": "full JSON output was not persisted to spill file",
                    }
                )
                degraded_summary["degraded_reasons"] = reasons
                degraded_summary["receipt_warning"] = f"spill_write_failed:{exc}"
                emit_raw_json(degraded_summary, stdout=stdout)
                return
        stdout.write(encoded)
    else:
        text = human_text.rstrip("\n") + "\n"
        if len(text.encode("utf-8")) > AGENT_TEXT_MAX_BYTES:
            try:
                text = bound_agent_text_output(
                    text, op_id=payload.get("op_id"), artifact_path=output_artifact_path(payload),
                    data_home=data_home,
                ).text
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("COORD_OUTPUT_SPILL_FAILED", f"{type(exc).__name__}: {exc}")
                text = bound_agent_text_output(text, read_only=True).text
        stdout.write(text)


def _machines_file_path(deps: CoordCliDeps) -> Path:
    return (
        deps.machines_path
        if deps.machines_path is not None
        else default_machines_path(config_home=deps.config_home)
    )


def _read_default_alias(machines_path: Path) -> str | None:
    if not machines_path.exists():
        return None
    try:
        doc = json.loads(machines_path.read_text(encoding="utf-8-sig"))
        if isinstance(doc, dict) and isinstance(doc.get("default_alias"), str):
            return doc["default_alias"]
    except TimeoutError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        record_degraded("coord_machines_default_alias_read_failed", f"{machines_path}: {exc}")
        return None
    return None


def _set_default_alias(machines_path: Path, alias: str | None) -> str | None:
    lock_path = machines_path.with_suffix(machines_path.suffix + ".lock")
    with FileLock(lock_path, deadline=Deadline.from_timeout(10.0)):
        if not machines_path.exists():
            raise MachinesRegistryError(
                "MACHINE_NOT_FOUND",
                f"Cannot set default alias {alias!r}: {machines_path} does not exist.",
                f"Add host first with `mindie-agent host add {alias} --host <ip>`.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        raw = machines_path.read_text(encoding="utf-8-sig")
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MachinesRegistryError(
                "MACHINES_JSON_CORRUPT",
                f"Corrupt JSON in {machines_path}: {exc}",
                f"Repair {machines_path} before updating default_alias.",
                exit_code=ExitCode.USAGE_ERROR,
            ) from exc
        if not isinstance(doc, dict) or doc.get("schema_version") != MACHINES_SCHEMA_VERSION:
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Invalid schema in {machines_path}; expected {MACHINES_SCHEMA_VERSION!r}.",
                f"Migrate {machines_path} to {MACHINES_SCHEMA_VERSION!r}.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        machines_map = doc.get("machines")
        if not isinstance(machines_map, dict):
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Missing 'machines' object in {machines_path}.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        if alias is not None and alias not in machines_map:
            raise MachinesRegistryError(
                "MACHINE_NOT_FOUND",
                f"Alias {alias!r} is not registered in {machines_path}.",
                f"Add it first with `mindie-agent host add {alias} --host <ip>`.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        new_doc = dict(doc)
        new_doc["default_alias"] = alias
        atomic_write_text(
            machines_path,
            json.dumps(new_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )
        return alias


def _resolve_alias_or_default(alias: str, machines_path: Path) -> str:
    if alias == "default":
        default_a = _read_default_alias(machines_path)
        if not default_a:
            raise MachinesRegistryError(
                "MACHINE_NOT_FOUND",
                f"No default_alias configured in {machines_path}.",
                "Run `mindie-agent host set-default <alias>` first.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        return default_a
    return alias


def _resolve_lease_target(
    raw_alias: str,
    reg: MachinesRegistry,
    machines_path: Path,
    *,
    container_flag: str | None = None,
    host_only_flag: bool = False,
) -> tuple[str, str | None, bool]:
    """Parse `<alias>`, `<alias>-host`, `<alias>/<container>`, or `default` (`MINDIE_TASK_TARGET`)."""
    token = raw_alias.strip()
    if token == "default":
        task_bound = resolve_task_target(None)
        token = task_bound if task_bound else _resolve_alias_or_default("default", machines_path)

    parsed_container: str | None = None
    parsed_host_only = False
    if "/" in token:
        host_part, c_part = token.split("/", 1)
        host_part = host_part.strip()
        c_part = c_part.strip()
        if not host_part or not c_part or "/" in c_part or ":" in c_part or "\x00" in c_part or any(ch.isspace() for ch in c_part):
            raise _CliArgumentError(
                f"Invalid container target {raw_alias!r}; expected `<alias>/<container>`."
            )
        if host_part.endswith("-host") and reg.get(host_part) is None and reg.get(host_part[:-5]) is not None:
            host_part = host_part[:-5]
        host_alias = host_part
        parsed_container = c_part
    elif token.endswith("-host") and reg.get(token) is None and reg.get(token[:-5]) is not None:
        host_alias = token[:-5]
        parsed_host_only = True
    else:
        host_alias = token

    flag_container: str | None = None
    if container_flag is not None:
        cleaned = container_flag.strip()
        if not cleaned or "/" in cleaned or ":" in cleaned or "\x00" in cleaned or any(ch.isspace() for ch in cleaned):
            raise _CliArgumentError(f"Invalid --container name {container_flag!r}.")
        flag_container = cleaned

    if host_only_flag and (flag_container is not None or parsed_container is not None):
        raise _CliArgumentError("Cannot combine `--host-only` with `--container` or `<alias>/<container>`.")
    if flag_container is not None and parsed_container is not None and flag_container != parsed_container:
        raise _CliArgumentError(
            f"Conflicting containers {parsed_container!r} (target) and {flag_container!r} (--container)."
        )
    if parsed_host_only and flag_container is not None:
        parsed_host_only = False

    final_container = flag_container or parsed_container
    use_container = not (host_only_flag or parsed_host_only)
    return (host_alias, final_container, use_container)


def _requested_device_ids(raw: str | Sequence[int] | None, *, flag_name: str) -> tuple[int, ...]:
    selection = raw.strip() if isinstance(raw, str) else raw
    try:
        return parse_visible_devices(selection or (), duplicates="keep")
    except ValueError as exc:
        raise _CliArgumentError(f"Invalid selection for {flag_name}: {exc}") from exc


def _add_lease_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--host-state-dir",
        default=argparse.SUPPRESS,
        help=(
            "Override remote HostQueue state directory "
            f"(default: $MINDIE_COORD_HOST_STATE_DIR or {DEFAULT_HOST_STATE_DIR})"
        ),
    )
    _add_common_flags(parser)


def _add_lease_heartbeat_args(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(action="heartbeat")
    parser.add_argument("lease_id", help="Lease ID")
    parser.add_argument("--target", default=None, help="Host alias override")
    parser.add_argument("--fence-token", type=int, default=None, help="Lease monotonic fence token")
    parser.add_argument("--epoch", default=None, help="HostQueue coordination epoch UUID")
    parser.add_argument("--ttl", type=float, help=f"New heartbeat TTL in seconds (max {MAX_HEARTBEAT_TTL_S:g}s)")
    _add_lease_common_flags(parser)


def _resolve_host_state_dir(explicit: str | None = None) -> str:
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    env_val = os.environ.get("MINDIE_COORD_HOST_STATE_DIR", "").strip()
    if env_val:
        return env_val
    return DEFAULT_HOST_STATE_DIR


def _add_common_flags(
    parser: argparse.ArgumentParser,
    *,
    suppress_defaults: bool = False,
) -> None:
    if suppress_defaults:
        parser.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            default=argparse.SUPPRESS,
            help="Emit JSON output",
        )
        parser.add_argument(
            "--input-file",
            default=argparse.SUPPRESS,
            help="Read JSON parameter overrides from file path or '-' (stdin)",
        )
    else:
        parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
        parser.add_argument(
            "--input-file",
            default=None,
            help="Read JSON parameter overrides from file path or '-' (stdin)",
        )


def build_coord_parser(
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> argparse.ArgumentParser:
    """[Cohesive-Pipeline] Build top-level `mindie-agent {host, probe, container, lease}` parser."""
    root = _NoExitArgumentParser(prog="mindie-agent", add_help=True, stdout=stdout, stderr=stderr)
    sub = root.add_subparsers(dest="group")

    # ---- host ----
    p_host = sub.add_parser("host", help="Manage Ascend host registry, auth, and mesh")
    host_sub = p_host.add_subparsers(dest="action")

    p_h_add = host_sub.add_parser("add", help="Add or update a registered host")
    p_h_add.add_argument("alias", help="Host alias (auto-imports from ~/.ssh/config if --host omitted)")
    p_h_add.add_argument(
        "--host",
        dest="ssh_host",
        default=None,
        help="SSH hostname, IP, or ~/.ssh/config alias (optional if alias exists in ~/.ssh/config)",
    )
    p_h_add.add_argument(
        "--port",
        dest="ssh_port",
        type=int,
        default=None,
        help="SSH port (default: from ~/.ssh/config or 22)",
    )
    p_h_add.add_argument(
        "--user",
        dest="ssh_user",
        default=None,
        help="SSH username (default: from ~/.ssh/config or current local user)",
    )
    p_h_add.add_argument("--auth-ref", default=None, help="Existing remote auth profile reference ID")
    p_h_add.add_argument("--identity-file", default=None, help="Path to SSH private key file")
    p_h_add.add_argument(
        "--proxy-jump",
        default=None,
        help="SSH ProxyJump bastion specification (e.g. user@bastion or bastion-alias)",
    )
    p_h_add.add_argument(
        "--machine-type",
        choices=("A2", "A3", "A5", "310P", "unknown"),
        default="unknown",
        help="Ascend chip family hint (A2, A3, A5, 310P, or unknown)",
    )
    p_h_add.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=[],
        help="Host classification tag (repeatable, e.g. --tag rack-a)",
    )
    p_h_add.add_argument(
        "--default",
        action="store_true",
        dest="set_default",
        help="Set this host as default_alias (first registered host auto-promotes)",
    )
    p_h_add.add_argument(
        "--no-probe",
        action="store_true",
        dest="no_probe",
        help="Skip best-effort 1-RTT hardware probe after registration",
    )
    p_h_add.add_argument("--timeout", type=float, default=None, help="Probe timeout in seconds (default: 10)")
    _add_common_flags(p_h_add)

    p_h_list = host_sub.add_parser("list", help="List registered hosts")
    _add_common_flags(p_h_list)

    p_h_show = host_sub.add_parser("show", help="Show a registered host")
    p_h_show.add_argument("alias", help="Registered host alias or 'default'")
    _add_common_flags(p_h_show)

    p_h_rm = host_sub.add_parser("remove", help="Remove a registered host")
    p_h_rm.add_argument("alias", help="Registered host alias to remove")
    _add_common_flags(p_h_rm)

    p_h_def = host_sub.add_parser("set-default", help="Set default host alias")
    p_h_def.add_argument("alias", help="Registered host alias to mark as default")
    _add_common_flags(p_h_def)

    p_h_auth = host_sub.add_parser("auth", help="Bootstrap SSH auth via remote.auth")
    p_h_auth.add_argument("alias", help="Registered host alias, 'default', or target spec")
    p_h_auth.add_argument("--password-env", default=None, help="Environment variable holding SSH password")
    p_h_auth.add_argument(
        "--prompt",
        action="store_true",
        help="Prompt interactively for SSH password via getpass (no echo)",
    )
    p_h_auth.add_argument(
        "--password-stdin",
        action="store_true",
        help="Read SSH password from a single line on stdin",
    )
    p_h_auth.add_argument(
        "--auto-repair",
        action="store_true",
        help="Persist encrypted fallback secret for automatic key re-installation",
    )
    p_h_auth.add_argument(
        "--force-password",
        action="store_true",
        help="Skip existing key verification and force password-based key installation",
    )
    p_h_auth.add_argument(
        "--discover",
        action="store_true",
        help="Collect remote host hardware/OS metadata during auth handshake",
    )
    p_h_auth.add_argument("--timeout", type=float, default=45.0, help="SSH auth timeout in seconds")
    _add_common_flags(p_h_auth)

    p_h_mesh = host_sub.add_parser("mesh", help="Establish N-node 2-round parallel SSH mesh")
    p_h_mesh.add_argument("aliases", nargs="+", help="Two or more registered host aliases")
    mesh_mode = p_h_mesh.add_mutually_exclusive_group()
    mesh_mode.add_argument(
        "--container",
        action="store_const",
        const="container",
        dest="target_mode",
        help="Establish SSH mesh between bound containers (default)",
    )
    mesh_mode.add_argument(
        "--host",
        action="store_const",
        const="host",
        dest="target_mode",
        help="Establish SSH mesh directly between host OS accounts",
    )
    p_h_mesh.set_defaults(target_mode="container")
    p_h_mesh.add_argument("--timeout", type=float, default=30.0, help="Per-round mesh timeout in seconds")
    _add_common_flags(p_h_mesh)

    p_h_mig = host_sub.add_parser(
        "migrate",
        help="Migrate legacy v0.1 endpoints.json into mindie-machines/2 machines.json",
    )
    p_h_mig.add_argument("--source", type=Path, default=None, help="Override legacy endpoints.json path")
    p_h_mig.add_argument("--overwrite", action="store_true", help="Overwrite existing aliases in machines.json")
    p_h_mig.add_argument("--dry-run", action="store_true", help="Preview migration without writing machines.json")
    _add_common_flags(p_h_mig)

    # ---- probe ----
    p_probe = sub.add_parser("probe", help="Probe Ascend fleet capacity, HBM, and host hardware")
    p_probe.add_argument("--all", action="store_true", dest="scan_all", help="Probe all registered hosts")
    p_probe.add_argument("--devices", metavar="PHY_ID[,PHY_ID...]", help="Probe only the specified physical NPU IDs")
    p_probe.add_argument("--refresh", action="store_true", help="Bypass 30s probe cache and run fresh SSH probe")
    p_probe.add_argument(
        "--timeout",
        type=float,
        default=PROBE_GLOBAL_DEADLINE_S,
        help="Global fleet probe deadline in seconds",
    )
    _add_common_flags(p_probe)
    probe_sub = p_probe.add_subparsers(dest="action")
    p_p_cap = probe_sub.add_parser("capacity", help="Recommend or plan NPU/PD placement across hosts")
    p_p_cap.add_argument("--count", type=int, default=None, help="Number of NPU dies required")
    p_p_cap.add_argument(
        "--chip",
        choices=("A2", "A3", "A5", "310P"),
        default=None,
        help="Restrict placement to chip family",
    )
    p_p_cap.add_argument("--min-hbm-mb", type=int, default=0, help="Minimum free HBM per die in MiB")
    p_p_cap.add_argument(
        "--topology",
        choices=(
            "same_npu_dual_die",
            "intra_node_hccs",
            "disaggregated_pd_pair",
            "multi_node_roce",
        ),
        default=None,
        help="Topology placement constraint strategy",
    )
    p_p_cap.add_argument("--prefill-count", type=int, default=0, help="Prefill die count for PD planning")
    p_p_cap.add_argument("--decode-count", type=int, default=0, help="Decode die count for PD planning")
    p_p_cap.add_argument("--hosts", default=None, help="Comma-separated host aliases to include")
    p_p_cap.add_argument(
        "--refresh",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Bypass 30s probe cache before planning",
    )
    p_p_cap.add_argument(
        "--timeout",
        type=float,
        default=argparse.SUPPRESS,
        help="Global fleet probe deadline in seconds",
    )
    _add_common_flags(p_p_cap, suppress_defaults=True)

    # ---- container ----
    p_cont = sub.add_parser("container", help="Provision, reuse, inspect, bind, or remove containers")
    cont_sub = p_cont.add_subparsers(dest="action")

    p_c_create = cont_sub.add_parser("create", help="Create or 1-RTT fast-reuse an Ascend container")
    p_c_create.add_argument("alias", help="Target registered host alias or 'default'")
    p_c_create.add_argument("--image", default=None, help="Container image ref or 'local-latest'")
    p_c_create.add_argument("--name", default=None, help="Explicit container name override")
    p_c_create.add_argument(
        "--mode",
        choices=("docker_exec",),
        default="docker_exec",
        help="Container execution transport mode",
    )
    p_c_create.add_argument(
        "--framework",
        choices=("vllm-ascend", "mindie", "mindie-sd", "xllm", "generic"),
        default="generic",
        help="Framework mount/env preset for container creation",
    )
    p_c_create.add_argument("--shm-size", default="500g", help="Container /dev/shm size (e.g. 500g)")
    p_c_create.add_argument(
        "--privileged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run container with --privileged (use --no-privileged to disable)",
    )
    p_c_create.add_argument("--device-ids", default=None, help="Comma-separated NPU device IDs to map")
    p_c_create.add_argument(
        "--device-test",
        action="store_true",
        help="Run quick NPU visibility check after container startup",
    )
    p_c_create.add_argument(
        "--fresh-cache",
        action="store_true",
        help="Bypass cached host preflight inspection before creating container",
    )
    p_c_create.add_argument(
        "--mount",
        "-v",
        action="append",
        default=[],
        dest="mounts",
        help="Bind mount HOST:CONTAINER[:ro|rw] into the container (repeatable)",
    )
    p_c_create.add_argument(
        "--no-bind",
        action="store_true",
        default=False,
        help="Create or reuse container without updating the host's default bound container",
    )
    p_c_create.add_argument("--owner", default="", help="Owner label attached to managed container")
    p_c_create.add_argument("--timeout", type=float, default=120.0, help="Provisioning timeout in seconds")
    _add_common_flags(p_c_create)

    p_c_bind = cont_sub.add_parser("bind", help="Bind an existing running container")
    p_c_bind.add_argument("alias", help="Target registered host alias or 'default'")
    p_c_bind.add_argument("container", help="Existing container name or ID")
    p_c_bind.add_argument(
        "--mode",
        choices=("docker_exec", "ssh"),
        default="docker_exec",
        help="Container execution transport mode",
    )
    p_c_bind.add_argument("--ssh-port", type=int, default=None, help="Container SSH port (for --mode ssh)")
    p_c_bind.add_argument(
        "--python",
        dest="python_path",
        default=None,
        help="Verified Python interpreter path inside container (auto-detected if omitted)",
    )
    _add_common_flags(p_c_bind)

    p_c_unbind = cont_sub.add_parser(
        "unbind",
        help="Clear the default container binding in machines.json without removing any container",
    )
    p_c_unbind.add_argument("alias", help="Target registered host alias or 'default'")
    _add_common_flags(p_c_unbind)

    p_c_list = cont_sub.add_parser("list", help="List running Docker containers on a host")
    p_c_list.add_argument("alias", nargs="?", default="default", help="Registered host alias or 'default'")
    _add_common_flags(p_c_list)

    p_c_insp = cont_sub.add_parser("inspect", help="Read-only 1-RTT container inspect")
    p_c_insp.add_argument("alias", help="Target registered host alias or 'default'")
    p_c_insp.add_argument("--name", default=None, help="Container name override (defaults to bound container)")
    _add_common_flags(p_c_insp)

    p_c_rm = cont_sub.add_parser("remove", help="Remove container and unbind machines.json")
    p_c_rm.add_argument("alias", help="Target registered host alias or 'default'")
    p_c_rm.add_argument("--name", default=None, help="Container name override (defaults to bound container)")
    _add_common_flags(p_c_rm)

    # ---- lease ----
    p_lease = sub.add_parser("lease", help="Manage HostQueue NPU, compile, and gang leases")
    p_lease.add_argument(
        "--host-state-dir",
        default=None,
        help=(
            "Override remote HostQueue state directory "
            f"(default: $MINDIE_COORD_HOST_STATE_DIR or {DEFAULT_HOST_STATE_DIR})"
        ),
    )
    p_lease.set_defaults(host_state_dir=None)
    lease_sub = p_lease.add_subparsers(dest="action")

    p_l_acq = lease_sub.add_parser("acquire", help="Acquire a 1-RTT single-host NPU lease")
    p_l_acq.add_argument("alias", help="Target registered host alias or 'default'")
    p_l_acq.add_argument("--count", type=int, default=None, help="Number of NPU dies to allocate")
    p_l_acq.add_argument("--devices", default=None, help="Explicit comma-separated physical NPU IDs")
    p_l_acq.add_argument("--per-die-hbm-mb", type=int, default=0, help="Required free HBM per die in MiB")
    p_l_acq.add_argument(
        "--service-port",
        default=None,
        help=f"Service port ('auto', 'auto:N', or comma-separated integers in {SERVICE_PORT_MIN}..{SERVICE_PORT_MAX})",
    )
    p_l_acq.add_argument("--shared", action="store_true", help="Acquire a shared (non-exclusive) NPU lease")
    p_l_acq.add_argument("--ttl", type=float, default=DEFAULT_HEARTBEAT_TTL_S, help=f"Lease heartbeat TTL in seconds (max {MAX_HEARTBEAT_TTL_S:g}s; prefer `lease run`)")
    p_l_acq.add_argument(
        "--estimated-duration",
        type=float,
        default=DEFAULT_ESTIMATED_DURATION_S,
        help="Estimated workload duration in seconds for queue ordering",
    )
    p_l_acq.add_argument("--wait", type=float, default=0.0, help="Maximum seconds to wait in FIFO queue")
    p_l_acq.add_argument("--owner", default="", help="Lease owner identity string")
    _add_lease_common_flags(p_l_acq)

    p_l_st = lease_sub.add_parser("status", help="Read-only HostQueue lease status (active/queued by default)")
    p_l_st.add_argument("alias_or_lease_id", help="Host alias, 'default', or lease ID")
    p_l_st.add_argument("--lease-id", default=None, help="Filter status to a specific lease ID")
    p_l_st.add_argument("--target", default=None, help="Host alias override when querying by lease ID")
    p_l_st.add_argument(
        "--all",
        "--include-history",
        dest="include_history",
        action="store_true",
        help="Include historical released/expired leases in status output",
    )
    _add_lease_common_flags(p_l_st)

    p_l_list = lease_sub.add_parser(
        "list",
        help="List locally indexed live/unreleased leases (pass --all for history or --include-expired)",
    )
    p_l_list.add_argument("--active-only", action="store_true", help="Show only non-expired active leases")
    p_l_list.add_argument(
        "--include-expired",
        action="store_true",
        help="Include expired leases (reported with state='expired') in list output",
    )
    p_l_list.add_argument(
        "--all",
        "--include-history",
        dest="include_history",
        action="store_true",
        help="Include historical released and expired leases in list output",
    )
    p_l_list.add_argument(
        "--host",
        "--target",
        dest="host_alias",
        default=None,
        help="Filter leases to a specific registered host alias",
    )
    _add_lease_common_flags(p_l_list)

    _add_lease_heartbeat_args(lease_sub.add_parser("heartbeat", help="Renew lease heartbeat TTL"))
    _add_lease_heartbeat_args(lease_sub.add_parser("renew", help="Renew lease heartbeat TTL"))

    p_l_rel = lease_sub.add_parser("release", help="Release an active or queued lease")
    p_l_rel.add_argument("lease_id", help="Lease ID")
    p_l_rel.add_argument("--target", default=None, help="Host alias override")
    p_l_rel.add_argument("--fence-token", type=int, default=None, help="Lease monotonic fence token")
    p_l_rel.add_argument("--epoch", default=None, help="HostQueue coordination epoch UUID")
    p_l_rel.add_argument("--quiet", action="store_true", help="Treat already-released leases as success")
    p_l_rel.add_argument("--settle", action="store_true", help="Wait for remote NPU memory settle after release")
    _add_lease_common_flags(p_l_rel)

    p_l_run = lease_sub.add_parser(
        "run",
        help="Run a command under a managed NPU lease (`lease run <target> --count N [--background] -- <cmd>`)",
    )
    p_l_run.add_argument(
        "alias",
        help="Target host alias, `<alias>-host`, `<alias>/<container>`, or 'default'",
    )
    p_l_run.add_argument("--container", default=None, help="Run inside a specific Docker container without changing machines.json")
    p_l_run.add_argument("--host-only", action="store_true", help="Run directly on the bare host, ignoring any bound container")
    p_l_run.add_argument("--lease-id", help="Adopt an existing active NPU lease")
    p_l_run.add_argument("--count", type=int, help="Number of NPU dies to allocate")
    p_l_run.add_argument("--devices", default=None, help="Explicit comma-separated physical NPU IDs")
    p_l_run.add_argument("--per-die-hbm-mb", type=int, help="Required free HBM per die in MiB")
    p_l_run.add_argument(
        "--service-port",
        default=None,
        help=f"Service port ('auto', 'auto:N', or comma-separated integers in {SERVICE_PORT_MIN}..{SERVICE_PORT_MAX})",
    )
    p_l_run.add_argument("--wait", type=float, default=None, help="Maximum seconds to wait in FIFO queue")
    p_l_run.add_argument("--shared", action="store_true", default=None, help="Acquire a shared (non-exclusive) NPU lease")
    p_l_run.add_argument(
        "--background",
        action="store_true",
        help="Start command in background with automatic lease heartbeat",
    )
    p_l_run.add_argument("--cwd", default=None, help="Remote working directory")
    p_l_run.add_argument("--ttl", type=float, help=f"Lease heartbeat TTL in seconds (max {MAX_HEARTBEAT_TTL_S:g}s; auto-renewed while running)")
    p_l_run.add_argument(
        "--heartbeat-interval",
        type=float,
        default=DEFAULT_HEARTBEAT_INTERVAL_S,
        help="Background heartbeat renewal interval in seconds",
    )
    p_l_run.add_argument("--timeout", type=float, default=3600.0, help="Command execution timeout in seconds")
    p_l_run.add_argument("--owner", default="", help="Lease owner identity string")
    _add_lease_common_flags(p_l_run)
    p_l_run.add_argument("command", nargs="*", help="Command and arguments to execute under the lease")

    p_l_comp = lease_sub.add_parser("compile", help="Acquire 0-NPU compile slot lease")
    p_l_comp.add_argument(
        "alias",
        help="Target host alias, `<alias>-host`, `<alias>/<container>`, or 'default'",
    )
    p_l_comp.add_argument("--container", default=None, help="Run compile inside a specific Docker container without changing machines.json")
    p_l_comp.add_argument("--host-only", action="store_true", help="Run compile on the bare host, ignoring any bound container")
    p_l_comp.add_argument("--slots", type=int, default=1, help="Number of host compile slots to acquire")
    p_l_comp.add_argument("--max-jobs", type=int, default=None, help="Override parallel build job count (-j)")
    p_l_comp.add_argument("--wait", type=float, default=0.0, help="Maximum seconds to wait for compile slot")
    p_l_comp.add_argument("--background", action="store_true", help="Dispatch compile command in background and return immediately without waiting for exit")
    p_l_comp.add_argument("--timeout", type=float, default=3600.0, help="Compile execution wait timeout in seconds (default 3600)")
    p_l_comp.add_argument("--cwd", default=None, help="Remote build working directory")
    p_l_comp.add_argument("--owner", default="", help="Lease owner identity string")
    _add_lease_common_flags(p_l_comp)
    p_l_comp.add_argument("command", nargs="*", help="Optional compile command to run under the slot")

    p_l_gang = lease_sub.add_parser("gang", help="Acquire daemonless multi-host gang lease")
    p_l_gang.add_argument("--hosts", default=None, help="Comma-separated candidate host aliases")
    p_l_gang.add_argument("--count", type=int, default=0, help="Total NPU dies required across gang")
    p_l_gang.add_argument(
        "--topology",
        choices=(
            "same_npu_dual_die",
            "intra_node_hccs",
            "disaggregated_pd_pair",
            "multi_node_roce",
        ),
        default="multi_node_roce",
        help="Multi-host gang placement topology strategy",
    )
    p_l_gang.add_argument("--prefill-count", type=int, default=0, help="Prefill die count for PD gang")
    p_l_gang.add_argument("--decode-count", type=int, default=0, help="Decode die count for PD gang")
    p_l_gang.add_argument("--per-die-hbm-mb", type=int, default=0, help="Required free HBM per die in MiB")
    p_l_gang.add_argument(
        "--service-port",
        default="auto",
        help="Service port count per node ('auto' for 1, or positive integer count)",
    )
    p_l_gang.add_argument("--ttl", type=float, default=GANG_RESERVATION_TTL_S, help=f"Gang reservation TTL in seconds (max {MAX_HEARTBEAT_TTL_S:g}s)")
    p_l_gang.add_argument("--owner", default="", help="Lease owner identity string")
    p_l_gang.add_argument("--refresh", action="store_true", help="Refresh fleet probe before gang planning")
    _add_lease_common_flags(p_l_gang)

    p_l_rec = lease_sub.add_parser("reclaim", help="Force-reclaim SQLite lease state")
    p_l_rec.add_argument("lease_id", help="Lease ID")
    p_l_rec.add_argument("--target", default=None, help="Host alias override")
    p_l_rec.add_argument("--epoch", default=None, help="HostQueue coordination epoch UUID")
    p_l_rec.add_argument("--force", action="store_true", help="Force reclaim active lease state")
    p_l_rec.add_argument("--yes", action="store_true", help="Confirm destructive force reclaim")
    _add_lease_common_flags(p_l_rec)

    return root


def _build_probe_scan_parser(
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> argparse.ArgumentParser:
    p = _NoExitArgumentParser(prog="mindie-agent probe", stdout=stdout, stderr=stderr)
    p.add_argument("alias", nargs="?", default=None, help="Optional registered host alias or 'default'")
    p.add_argument("--all", action="store_true", dest="scan_all", help="Probe all registered hosts")
    p.add_argument("--devices", metavar="PHY_ID[,PHY_ID...]", help="Probe only the specified physical NPU IDs")
    p.add_argument("--refresh", action="store_true", help="Bypass 30s probe cache and run fresh SSH probe")
    p.add_argument(
        "--timeout",
        type=float,
        default=PROBE_GLOBAL_DEADLINE_S,
        help="Global fleet probe deadline in seconds",
    )
    _add_common_flags(p)
    return p


def _is_probe_capacity_invocation(sub_argv: Sequence[str]) -> bool:
    """Return True when the first positional token after parent `probe` flags is `capacity`."""
    i = 0
    total = len(sub_argv)
    while i < total:
        tok = sub_argv[i]
        if tok == "--":
            return False
        if tok in ("--timeout", "--input-file"):
            i += 2
            continue
        if tok.startswith(("--timeout=", "--input-file=")) or tok in ("--all", "--refresh", "--json"):
            i += 1
            continue
        if tok.startswith("-"):
            return False
        return tok == "capacity"
    return False


def _merge_input_overrides(ns: argparse.Namespace, stdin: TextIO) -> None:
    path = getattr(ns, "input_file", None)
    if not path:
        return
    try:
        overrides = load_json_input_file(path, stdin=stdin)
    except InputPayloadError as exc:
        raise _CliArgumentError(str(exc)) from exc
    if not isinstance(overrides, dict):
        raise _CliArgumentError(f"--input-file {path!r} must contain a JSON object.")
    for key, val in overrides.items():
        attr = key.replace("-", "_")
        if not hasattr(ns, attr):
            continue
        cur = getattr(ns, attr)
        if cur in (None, "", 0, False, []):
            setattr(ns, attr, val)


def _get_hq_client(
    deps: CoordCliDeps,
    registry: Any,
    *,
    host_state_dir: str | None = None,
) -> HostQueueClient:
    if deps.host_queue_client is not None:
        return deps.host_queue_client
    return HostQueueClient(
        registry=registry,
        host_state_dir=_resolve_host_state_dir(host_state_dir),
        data_home=deps.data_home,
    )


def _rebind_hq_client_if_needed(
    client: HostQueueClient,
    deps: CoordCliDeps,
    registry: Any,
    host_state_dir: str | None,
) -> HostQueueClient:
    """Re-bind HostQueueClient when resolved.host_state_dir differs from current client state dir."""
    target_dir = host_state_dir.strip() if isinstance(host_state_dir, str) else ""
    if not target_dir or target_dir == client.host_state_dir:
        return client
    if deps.host_queue_client is not None and type(deps.host_queue_client) is HostQueueClient:
        return HostQueueClient(
            registry=registry,
            transport=deps.host_queue_client._transport,
            host_state_dir=target_dir,
            shared_group=deps.host_queue_client._shared_group,
            data_home=(
                deps.data_home if deps.data_home is not None else deps.host_queue_client._data_home
            ),
        )
    if deps.host_queue_client is None:
        return _get_hq_client(deps, registry, host_state_dir=target_dir)
    raise HostQueueError(
        "lease_target_invalid", f"The supplied client cannot address queue {target_dir!r}"
    )


def _attach_receipt_honesty(payload: dict[str, Any], receipt: LeaseReceipt) -> None:
    if receipt.receipt_unconfirmed or receipt.receipt_warning:
        payload["receipt_unconfirmed"] = True
        if receipt.receipt_warning:
            payload["receipt_warning"] = receipt.receipt_warning
    if receipt.health_warnings:
        payload["health_warnings"] = list(receipt.health_warnings)


# ---------------------------------------------------------------------------
# Pure Optional-MCP Facade Functions (0 MCP tools by default; §6.3)
# ---------------------------------------------------------------------------
def _probe_device_ids(selection: str | Sequence[int] | None) -> tuple[int, ...]:
    devices = _requested_device_ids(selection, flag_name="--devices")
    if selection is not None and not devices:
        raise _CliArgumentError("--devices requires at least one physical NPU ID.")
    return devices


def _probe_error(snapshot: FleetProbeSnapshot) -> str | None:
    if not snapshot.hosts:
        return "no_hosts_probed"
    if snapshot.deadline_exceeded:
        return "probe_deadline_exceeded"
    return next(
        (host.error_code or "npu_smi_invalid_response" for host in snapshot.hosts
         if not host.reachable or host.hardware is None or host.error_code is not None),
        None,
    )


def probe_fleet(
    hosts: str | Sequence[str] | None = None,
    *,
    refresh: bool = False,
    timeout_s: float = PROBE_GLOBAL_DEADLINE_S,
    devices: str | Sequence[int] | None = None,
    deps: CoordCliDeps | None = None,
) -> dict[str, Any]:
    """Pure facade for `mindie_probe` (usable by CLI or explicit opt-in MCP wrapper)."""
    d = deps if deps is not None else CoordCliDeps()
    mpath = _machines_file_path(d)
    reg = load_machines(path=mpath, config_home=d.config_home)
    cache_path = (
        default_probe_cache_path(data_home=d.data_home)
        if d.data_home is not None
        else None
    )
    snap = probe_hosts(
        hosts,
        registry=reg,
        runner=d.probe_runner,
        refresh=refresh,
        timeout_s=timeout_s,
        cache_path=cache_path,
        devices=_probe_device_ids(devices),
    )
    error = _probe_error(snap)
    return {
        **cast(dict[str, Any], _redact_host_ids(to_json_compatible(snap))),
        "ok": error is None, "error_code": error,
    }


def acquire_or_manage_lease(
    action: Literal["acquire", "status", "heartbeat", "release", "reclaim"],
    host_alias: str,
    *,
    request: LeaseRequest | None = None,
    lease_id: str | None = None,
    coordination_epoch: str | None = None,
    fence_token: int | None = None,
    quiet: bool = False,
    settle: bool = False,
    force: bool = False,
    yes: bool = False,
    deps: CoordCliDeps | None = None,
) -> dict[str, Any]:
    """Pure facade for `mindie_lease` (usable by CLI or explicit opt-in MCP wrapper)."""
    d = deps if deps is not None else CoordCliDeps()
    mpath = _machines_file_path(d)
    reg = load_machines(path=mpath, config_home=d.config_home)
    client = _get_hq_client(d, reg)
    resolved_alias = _resolve_alias_or_default(host_alias, mpath)

    if action == "status":
        return client.status(resolved_alias, lease_id=lease_id)
    if action == "acquire":
        if request is None:
            raise ValueError("action='acquire' requires a LeaseRequest")
        receipt = client.submit_acquire(request)
        return receipt.to_receipt_dict()
    if action == "heartbeat":
        if not lease_id or not coordination_epoch or fence_token is None:
            raise ValueError("action='heartbeat' requires lease_id, coordination_epoch, and fence_token")
        return client.heartbeat(
            resolved_alias,
            lease_id=lease_id,
            coordination_epoch=coordination_epoch,
            fence_token=fence_token,
        ).to_receipt_dict()
    if action == "release":
        if not lease_id or not coordination_epoch:
            raise ValueError("action='release' requires lease_id and coordination_epoch")
        return client.release(
            resolved_alias,
            lease_id=lease_id,
            coordination_epoch=coordination_epoch,
            fence_token=fence_token,
            quiet=quiet,
            settle=settle,
        ).to_receipt_dict()
    if action == "reclaim":
        if not lease_id or not coordination_epoch:
            raise ValueError("action='reclaim' requires lease_id and coordination_epoch")
        return client.reclaim(
            resolved_alias,
            lease_id=lease_id,
            coordination_epoch=coordination_epoch,
            force=force,
            yes=yes,
        ).to_receipt_dict()
    raise ValueError(f"Unsupported lease action {action!r}")


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------
def _handle_host(
    ns: argparse.Namespace,
    deps: CoordCliDeps,
    stdout: TextIO,
) -> int:
    """[Cohesive-Pipeline] Dispatch `host {add,list,show,remove,set-default,auth,mesh}`."""
    mpath = _machines_file_path(deps)
    action = ns.action

    if action == "add":
        existing_reg = load_machines(path=mpath, config_home=deps.config_home)
        was_empty = len(existing_reg.machines) == 0
        existing_default = _read_default_alias(mpath)

        resolved_ssh_host = ns.ssh_host or ns.alias
        if ns.proxy_jump is not None:
            try:
                validate_proxy_jump(ns.proxy_jump)
            except RemoteError as exc:
                raise _CliArgumentError(str(exc)) from exc
        ssh_config, configured, _ = resolve_ssh_config(
            resolved_ssh_host, port=ns.ssh_port, user=ns.ssh_user, proxy_jump=ns.proxy_jump,
        )
        if not ns.ssh_host and not configured:
            raise _CliArgumentError(
                "host add requires `--host <ip/dns>` or a destination matched by SSH configuration."
            )
        resolved_ssh_port = ns.ssh_port if ns.ssh_port is not None else int(ssh_config.get("port", "22"))
        resolved_ssh_user = ns.ssh_user or ssh_config.get("user") or getpass.getuser()
        extra_fields = (("proxy_jump", ns.proxy_jump),) if ns.proxy_jump is not None else ()

        rec = MachineRecord(
            alias=ns.alias,
            ssh_host=resolved_ssh_host,
            ssh_port=resolved_ssh_port,
            ssh_user=resolved_ssh_user,
            auth_ref=str(ns.auth_ref) if ns.auth_ref else None,
            identity_file=ns.identity_file,
            machine_type=cast(ChipFamily, ns.machine_type),
            tags=tuple(str(t) for t in (ns.tags or ())),
            extra_fields=extra_fields,
        )
        saved = upsert_machine(rec, path=mpath, config_home=deps.config_home)
        promoted_default = bool(ns.set_default or (was_empty and not existing_default))
        if promoted_default:
            _set_default_alias(mpath, saved.alias)

        probe_summary: dict[str, Any] = {"attempted": False, "skipped": True, "reachable": None}
        error = None
        if not ns.no_probe:
            try:
                reg_after = load_machines(path=mpath, config_home=deps.config_home)
                snap = probe_hosts(
                    [saved.alias], registry=reg_after, runner=deps.probe_runner, refresh=True,
                    timeout_s=10.0 if ns.timeout is None else float(ns.timeout),
                    cache_path=default_probe_cache_path(data_home=deps.data_home),
                )
                error = _probe_error(snap)
                probe_summary = {"attempted": True, "reachable": None, "error_code": error}
                if snap.hosts:
                    (observed,) = snap.hosts
                    saved = load_machines(path=mpath, config_home=deps.config_home).machines[saved.alias]
                    probe_summary.update(
                        reachable=observed.reachable, latency_ms=observed.latency_ms,
                        error_message=observed.error_message,
                        npu_count=observed.hardware.npu_count if observed.hardware else None,
                        machine_type=observed.hardware.machine_type if observed.hardware else saved.machine_type,
                        os_family=dict(saved.extra_fields).get("os_family"),
                    )
            except TimeoutError as exc:
                error = "probe_deadline_exceeded"
                probe_summary = {"attempted": True, "reachable": None, "error_code": error, "error_message": str(exc)}
            except (OSError, MindieCoreError, ValueError) as exc:
                error = "probe_failed"
                probe_summary = {"attempted": True, "reachable": None, "error_code": error, "error_message": str(exc)}

        payload = {
            "ok": error is None,
            "command": "host add",
            "registered": True,
            "alias": saved.alias,
            "default": promoted_default,
            "probe": probe_summary,
            "machine": machine_to_dict(saved),
        }
        message = f"Registered host {saved.alias} ({saved.ssh_user}@{saved.ssh_host}:{saved.ssh_port})"
        if error is not None:
            payload["error_code"] = error
            message += f"; probe failed [{error}] {probe_summary.get('error_message') or ''}"
        _emit_result(payload, as_json=ns.as_json, human_text=message, stdout=stdout, data_home=deps.data_home)
        return int(ExitCode.OK if error is None else ExitCode.RUNTIME_ERROR)

    if action == "list":
        reg = load_machines(path=mpath, config_home=deps.config_home)
        default_a = _read_default_alias(mpath)
        items = [
            {
                "alias": a,
                "default": a == default_a,
                "canonical_host_id": reg.machines[a].canonical_host_id,
                **machine_to_dict(reg.machines[a]),
            }
            for a in sorted(reg.machines)
        ]
        payload = {
            "ok": True,
            "command": "host list",
            "default_alias": default_a,
            "count": len(items),
            "machines": items,
        }
        legacy_notice: str | None = None
        if not items:
            legacy_path = default_legacy_endpoints_path(
                config_home=deps.config_home,
                machines_path=mpath,
            )
            legacy_info = inspect_legacy_endpoints(legacy_path)
            if legacy_info is not None:
                sample = ", ".join(legacy_info.aliases[:5])
                sample_suffix = f" ({sample})" if sample else ""
                legacy_notice = (
                    f"Found legacy v0.1 endpoints.json at {legacy_info.path} with "
                    f"{len(legacy_info.aliases)} alias(es){sample_suffix}. "
                    "Run `mindie-agent host migrate` to import into mindie-machines/2 machines.json."
                )
                legacy_block: dict[str, Any] = {
                    "path": str(legacy_info.path),
                    "count": len(legacy_info.aliases),
                    "default_alias": legacy_info.default_alias,
                    "aliases": list(legacy_info.aliases),
                    "remediation": "mindie-agent host migrate",
                }
                if legacy_info.skipped_aliases:
                    legacy_block["skipped_aliases"] = list(legacy_info.skipped_aliases)
                if legacy_info.parse_error:
                    legacy_block["parse_error"] = legacy_info.parse_error
                payload["migration_notice"] = legacy_notice
                payload["legacy_endpoints"] = legacy_block
        lines = [
            f"{'*' if it['default'] else ' '} {it['alias']}: {it['ssh_user']}@{it['ssh_host']}:{it['ssh_port']} ({it['machine_type']})"
            for it in items
        ]
        human_text = (
            "\n".join(lines)
            if lines
            else (f"No hosts registered.\nWarning: {legacy_notice}" if legacy_notice else "No hosts registered.")
        )
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=human_text,
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "show":
        resolved_a = _resolve_alias_or_default(ns.alias, mpath)
        reg = load_machines(path=mpath, config_home=deps.config_home)
        rec = reg.get(resolved_a)
        if rec is None:
            raise MachinesRegistryError(
                "MACHINE_NOT_FOUND",
                f"Host alias {ns.alias!r} not found in {mpath}.",
                f"Register it with `mindie-agent host add {ns.alias} --host <ip>`.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        payload = {
            "ok": True,
            "command": "host show",
            "alias": rec.alias,
            "machine": machine_to_dict(rec),
        }
        human_lines = [f"{rec.alias}: {rec.ssh_user}@{rec.ssh_host}:{rec.ssh_port} ({rec.machine_type})"]
        if rec.container is not None:
            ct = rec.container
            human_lines.append(
                f"  container: {ct.name} (mode={ct.mode}, privileged={ct.privileged}, image={ct.image})"
            )
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text="\n".join(human_lines),
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "remove":
        removed = remove_machine(ns.alias, path=mpath, config_home=deps.config_home)
        if not removed:
            raise MachinesRegistryError(
                "MACHINE_NOT_FOUND",
                f"Host alias {ns.alias!r} not found in {mpath}.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        payload = {"ok": True, "command": "host remove", "alias": ns.alias, "removed": True}
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Removed host {ns.alias}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "set-default":
        _set_default_alias(mpath, ns.alias)
        payload = {"ok": True, "command": "host set-default", "default_alias": ns.alias}
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Default host set to {ns.alias}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "auth":
        if bool(getattr(ns, "prompt", False)) and bool(getattr(ns, "password_stdin", False)):
            raise _CliArgumentError("Pass at most one of `--prompt` or `--password-stdin`.")
        resolved_a = _resolve_alias_or_default(ns.alias, mpath)
        reg = load_machines(path=mpath, config_home=deps.config_home)
        rec = reg.get(resolved_a)

        supplied_password: str | None = None
        if bool(getattr(ns, "password_stdin", False)):
            in_stream = deps.stdin if deps.stdin is not None else sys.stdin
            raw_line = in_stream.readline()
            supplied_password = raw_line.rstrip("\r\n")
            if not supplied_password:
                raise _CliArgumentError("--password-stdin received an empty password on stdin.")
        elif bool(getattr(ns, "prompt", False)):
            supplied_password = getpass.getpass(f"SSH password for {resolved_a}: ")
            if not supplied_password:
                raise _CliArgumentError("Interactive password prompt returned an empty password.")

        auth_fn = deps.auth_setup_fn if deps.auth_setup_fn is not None else setup_access
        res = auth_fn(
            resolved_a,
            password=supplied_password,
            password_env=ns.password_env,
            identity_file=rec.identity_file if rec is not None else None,
            auto_repair=bool(ns.auto_repair),
            force_password=bool(ns.force_password),
            discover=bool(ns.discover),
            save_alias=rec.alias if rec is not None else None,
            timeout_s=float(ns.timeout),
            machines_path=mpath,
        )
        payload = {"ok": True, "command": "host auth", "alias": resolved_a, "result": res}
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Authenticated host {resolved_a}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "mesh":
        reg = load_machines(path=mpath, config_home=deps.config_home)
        mesh_res = setup_host_mesh(
            ns.aliases,
            target_mode=ns.target_mode,
            registry=reg,
            runner=deps.command_runner,
            machines_path=mpath,
            config_home=deps.config_home,
            timeout_s=float(ns.timeout),
        )
        payload = {"ok": mesh_res.ok, "command": "host mesh", "mesh": mesh_res}
        human = (
            f"SSH mesh ready across {len(mesh_res.nodes)} nodes in {mesh_res.rounds} rounds"
            if mesh_res.ok
            else f"SSH mesh partial failure; retryable={','.join(mesh_res.retryable_aliases)}"
        )
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=human,
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK if mesh_res.ok else ExitCode.RUNTIME_ERROR)

    if action == "migrate":
        src_path = Path(ns.source) if ns.source is not None else None
        res = migrate_legacy_endpoints(
            endpoints_path=src_path,
            machines_path=mpath,
            config_home=deps.config_home,
            overwrite=bool(ns.overwrite),
            dry_run=bool(ns.dry_run),
        )
        payload = {
            "ok": True,
            "command": "host migrate",
            "dry_run": res.dry_run,
            "source_path": str(res.source_path),
            "target_path": str(res.target_path),
            "migrated_count": len(res.migrated_aliases),
            "migrated_aliases": list(res.migrated_aliases),
            "skipped_existing": list(res.skipped_existing),
            "skipped_invalid": list(res.skipped_invalid),
            "default_alias": res.default_alias,
        }
        prefix = "[dry-run] Would migrate" if res.dry_run else "Migrated"
        human = (
            f"{prefix} {len(res.migrated_aliases)} host(s) from {res.source_path} -> {res.target_path}"
            + (f" (skipped existing: {len(res.skipped_existing)})" if res.skipped_existing else "")
        )
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=human,
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    raise _CliArgumentError(
        "Missing `host` subcommand (add|list|show|remove|set-default|auth|mesh|migrate)."
    )


def _handle_probe(
    sub_argv: Sequence[str],
    deps: CoordCliDeps,
    stdout: TextIO,
    stdin: TextIO,
) -> int:
    mpath = _machines_file_path(deps)
    cache_path = (
        default_probe_cache_path(data_home=deps.data_home)
        if deps.data_home is not None
        else None
    )

    if _is_probe_capacity_invocation(sub_argv):
        parser = build_coord_parser(stdout=stdout, stderr=deps.stderr)
        ns = parser.parse_args(["probe", *sub_argv])
        _merge_input_overrides(ns, stdin)
        if ns.count is None and not (ns.topology == "disaggregated_pd_pair" and ns.prefill_count and ns.decode_count):
            raise _CliArgumentError("probe capacity requires `--count <N>` (or `--prefill-count` + `--decode-count`).")
        reg = load_machines(path=mpath, config_home=deps.config_home)
        host_specs = [h.strip() for h in ns.hosts.split(",") if h.strip()] if ns.hosts else None
        snap = probe_hosts(
            host_specs,
            registry=reg,
            runner=deps.probe_runner,
            refresh=bool(ns.refresh),
            timeout_s=float(ns.timeout),
            cache_path=cache_path,
        )
        if ns.topology is not None:
            strat = cast(TopologyStrategy, ns.topology)
            if strat in ("disaggregated_pd_pair", "multi_node_roce"):
                plan = plan_topology(
                    snap,
                    strategy=strat,
                    total_count=int(ns.count or (ns.prefill_count + ns.decode_count)),
                    prefill_count=int(ns.prefill_count),
                    decode_count=int(ns.decode_count),
                    constraints=PlacementConstraints(
                        chip_family=cast(ChipFamily | None, ns.chip),
                        min_hbm_mb=int(ns.min_hbm_mb),
                    ),
                    machines=reg.machines,
                )
                payload: dict[str, Any] = {
                    "ok": True,
                    "command": "probe capacity",
                    "topology": strat,
                    "plan": plan,
                }
                _emit_result(
                    payload,
                    as_json=ns.as_json,
                    human_text=f"Planned {strat} across {len(plan.nodes)} node(s)",
                    stdout=stdout,
                    data_home=deps.data_home,
                )
                return int(ExitCode.OK)
            recs = recommend_topology_capacity(
                snap,
                count=int(ns.count),
                chip_family=cast(ChipFamily | None, ns.chip),
                min_hbm_mb=int(ns.min_hbm_mb),
                strategy=strat,
            )
        else:
            recs = recommend_capacity(
                snap,
                count=int(ns.count),
                chip_family=cast(ChipFamily | None, ns.chip),
                per_die_hbm_mb=int(ns.min_hbm_mb),
            )
        has_match = any(r.shortfall_reason is None for r in recs)
        payload = {
            "ok": has_match,
            "command": "probe capacity",
            "count": int(ns.count or 0),
            "recommendations": recs,
        }
        if not has_match:
            payload["error_code"] = "resource_unavailable"
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=(
                f"Top recommendation: {recs[0].alias} ({recs[0].ascend_rt_visible_devices})"
                if has_match
                else "No host satisfies requested capacity."
            ),
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK if has_match else ExitCode.RUNTIME_ERROR)

    parser = _build_probe_scan_parser(stdout=stdout, stderr=deps.stderr)
    ns = parser.parse_args(list(sub_argv))
    _merge_input_overrides(ns, stdin)
    if ns.alias and ns.scan_all:
        raise _CliArgumentError("Specify a probe alias or --all.")
    reg = load_machines(path=mpath, config_home=deps.config_home)
    target: str | None = None
    if not ns.scan_all and ns.alias:
        target = _resolve_alias_or_default(ns.alias, mpath)
    snap = probe_hosts(
        target,
        registry=reg,
        runner=deps.probe_runner,
        refresh=bool(ns.refresh),
        timeout_s=float(ns.timeout),
        cache_path=cache_path,
        devices=_probe_device_ids(ns.devices),
    )
    error = _probe_error(snap)
    payload = {"ok": error is None, "command": "probe", "snapshot": snap, "error_code": error}
    lines = [
        f"{h.alias}: {h.error_code or 'OK'} ({len(h.devices)} dies)"
        + (f" Docker [{h.docker_error_code}]" if h.docker_error_code else "")
        for h in snap.hosts
    ]
    _emit_result(
        payload,
        as_json=ns.as_json,
        human_text="\n".join(lines) if lines else "No hosts probed [no_hosts_probed].",
        stdout=stdout,
        data_home=deps.data_home,
    )
    return int(ExitCode.OK if error is None else ExitCode.RUNTIME_ERROR)


def _handle_container(
    ns: argparse.Namespace,
    deps: CoordCliDeps,
    stdout: TextIO,
) -> int:
    mpath = _machines_file_path(deps)
    reg = load_machines(path=mpath, config_home=deps.config_home)
    action = ns.action

    if action == "list":
        alias = _resolve_alias_or_default(ns.alias, mpath)
        containers = list_containers(alias, registry=reg, runner=deps.command_runner)
        _emit_result(
            {"ok": True, "command": "container list", "host_alias": alias, "containers": containers},
            as_json=ns.as_json, stdout=stdout, data_home=deps.data_home,
            human_text="\n".join(f"{row.container_id}  {row.name}  {row.image}  {row.status}" for row in containers)
            or f"No running containers on {alias}.",
        )
        return int(ExitCode.OK)

    if action == "create":
        if not ns.image:
            raise _CliArgumentError("container create requires `--image <ref|local-latest>`.")
        resolved_a = _resolve_alias_or_default(ns.alias, mpath)
        dev_ids = _requested_device_ids(ns.device_ids, flag_name="--device-ids")
        spec = ContainerProvisionSpec(
            host_alias=resolved_a,
            image=str(ns.image),
            name=ns.name,
            framework=cast(FrameworkName, ns.framework),
            shm_size=str(ns.shm_size),
            privileged=bool(ns.privileged),
            device_ids=dev_ids,
            fresh_cache=bool(ns.fresh_cache),
            device_test=bool(ns.device_test),
            extra_mounts=tuple(ns.mounts or ()),
            owner=str(ns.owner or ""),
            bind=not bool(ns.no_bind),
        )
        receipt = provision_container(
            spec,
            registry=reg,
            runner=deps.command_runner,
            machines_path=mpath,
            config_home=deps.config_home,
            timeout_s=float(ns.timeout),
        )
        payload = {"ok": True, "command": "container create", "receipt": receipt}
        verb = "Reused" if receipt.reused else "Created"
        bind_suffix = "" if receipt.bound else " [no-bind]"
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"{verb} container {receipt.container_name} on {receipt.host_alias} ({receipt.mode}){bind_suffix}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "bind":
        resolved_a = _resolve_alias_or_default(ns.alias, mpath)
        receipt = bind_container(
            resolved_a,
            ns.container,
            mode=cast(ContainerMode, ns.mode),
            ssh_port=ns.ssh_port,
            python_path=ns.python_path,
            registry=reg,
            runner=deps.command_runner,
            machines_path=mpath,
            config_home=deps.config_home,
        )
        payload = {"ok": True, "command": "container bind", "receipt": receipt}
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Bound container {receipt.container_name} on {receipt.host_alias}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "unbind":
        resolved_a = _resolve_alias_or_default(ns.alias, mpath)
        unbind_res = unbind_container(
            resolved_a,
            registry=reg,
            machines_path=mpath,
            config_home=deps.config_home,
        )
        payload = {"ok": True, "command": "container unbind", "receipt": unbind_res}
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=(
                f"Unbound container {unbind_res.container_name} from {unbind_res.host_alias}"
                if unbind_res.binding_cleared
                else f"No container was bound on {unbind_res.host_alias}"
            ),
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action in ("inspect", "remove"):
        raw_alias = str(ns.alias or "").strip()
        target_name = ns.name
        if "/" in raw_alias:
            alias_part, _, ctr_part = raw_alias.partition("/")
            ctr_part = ctr_part.strip()
            if not alias_part.strip() or not ctr_part:
                raise _CliArgumentError(f"Invalid container target {raw_alias!r}; expected <alias>/<container>.")
            if target_name is not None and str(target_name).strip() != ctr_part:
                raise _CliArgumentError(
                    f"Conflicting container names: target {raw_alias!r} specifies {ctr_part!r} "
                    f"but --name specifies {target_name!r}."
                )
            raw_alias = alias_part.strip()
            target_name = ctr_part
        resolved_a = _resolve_alias_or_default(raw_alias, mpath)
        if action == "inspect":
            res = inspect_container(
                resolved_a,
                container_name=target_name,
                registry=reg,
                runner=deps.command_runner,
                machines_path=mpath,
                config_home=deps.config_home,
            )
            payload = {"ok": res.exists, "command": "container inspect", "container": res}
            _emit_result(
                payload,
                as_json=ns.as_json,
                human_text=(
                    f"{res.container_name}: running={res.running} image={res.image} mode={res.mode}"
                    if res.exists
                    else f"{res.container_name}: not found"
                ),
                stdout=stdout,
                data_home=deps.data_home,
            )
            return int(ExitCode.OK if res.exists else ExitCode.RUNTIME_ERROR)
        rm_res = remove_container(
            resolved_a,
            container_name=target_name,
            registry=reg,
            runner=deps.command_runner,
            machines_path=mpath,
            config_home=deps.config_home,
        )
        payload = {"ok": True, "command": "container remove", "receipt": rm_res}
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Removed container {rm_res.container_name} from {rm_res.host_alias}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    raise _CliArgumentError("Missing `container` subcommand (create|bind|unbind|list|inspect|remove).")


def _require_positive_finite(value: float, *, flag: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise _CliArgumentError(f"{flag} must be a finite number > 0 (got {value!r}).")
    return float(value)


def _require_heartbeat_ttl(value: float, *, flag: str = "--ttl") -> float:
    ttl = _require_positive_finite(value, flag=flag)
    if ttl > MAX_HEARTBEAT_TTL_S:
        raise _CliArgumentError(
            f"{flag} must be <= {MAX_HEARTBEAT_TTL_S:g}s (got {value!r}). "
            "Do not hoard long manual leases; use `mindie-agent lease run --count K --timeout S -- <cmd>` "
            "for automatic heartbeat renewal and release on exit."
        )
    return ttl


def _require_nonnegative_finite(value: float, *, flag: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise _CliArgumentError(f"{flag} must be a finite number >= 0 (got {value!r}).")
    return float(value)


def _parse_service_port_spec(raw: str | None) -> tuple[int, tuple[int, ...]]:
    if raw is None:
        return (0, ())
    sp = str(raw).strip().lower()
    if sp == "auto":
        return (1, ())
    if sp.startswith("auto:"):
        count_s = sp[5:].strip()
        if not count_s.isdigit():
            raise _CliArgumentError(f"Invalid --service-port {raw!r}; use `auto`, `auto:N`, or port number(s).")
        n = int(count_s)
        if not (1 <= n <= 64):
            raise _CliArgumentError(f"--service-port count {n} outside [1, 64].")
        return (n, ())
    parts = [part.strip() for part in sp.split(",") if part.strip()]
    if not parts or not all(part.isdigit() for part in parts):
        raise _CliArgumentError(f"Invalid --service-port {raw!r}; use `auto`, `auto:N`, or port number(s).")
    ports: list[int] = []
    for part in parts:
        port_val = int(part)
        if not (SERVICE_PORT_MIN <= port_val <= SERVICE_PORT_MAX):
            raise _CliArgumentError(
                f"--service-port {port_val} outside [{SERVICE_PORT_MIN}, {SERVICE_PORT_MAX}]."
            )
        if port_val in ports:
            raise _CliArgumentError(f"Duplicate port {port_val} in --service-port {raw!r}.")
        ports.append(port_val)
    return (0, tuple(ports))


def _handle_lease(
    ns: argparse.Namespace,
    deps: CoordCliDeps,
    stdout: TextIO,
) -> int:
    """[Cohesive-Pipeline] Dispatch `lease {acquire,status,heartbeat,release,compile,gang,reclaim}`."""
    mpath = _machines_file_path(deps)
    reg = load_machines(path=mpath, config_home=deps.config_home)
    explicit_state_dir = ns.host_state_dir
    client = _get_hq_client(deps, reg, host_state_dir=explicit_state_dir)
    if explicit_state_dir is not None:
        client = _rebind_hq_client_if_needed(client, deps, reg, explicit_state_dir)
    action = ns.action

    if action == "acquire":
        resolved_a, container_override, _ = _resolve_lease_target(ns.alias, reg, mpath)
        devices = _requested_device_ids(ns.devices, flag_name="--devices")
        if devices and ns.count is not None and int(ns.count) != len(devices):
            raise _CliArgumentError(
                f"--count ({ns.count}) disagrees with --devices ({len(devices)} device(s)); "
                "pass either --count or --devices."
            )
        count = int(ns.count) if ns.count is not None else len(devices)
        if count <= 0 and not devices:
            raise _CliArgumentError("lease acquire requires `--count <N>` or `--devices <id,id>`.")
        service_port_count, requested_ports = _parse_service_port_spec(ns.service_port)

        ttl_s = _require_heartbeat_ttl(float(ns.ttl), flag="--ttl")
        est_s = _require_positive_finite(float(ns.estimated_duration), flag="--estimated-duration")
        wait_s = _require_nonnegative_finite(float(ns.wait), flag="--wait")
        mode: HostQueueLeaseMode = "shared" if ns.shared else "exclusive"
        req = LeaseRequest(
            host_alias=resolved_a,
            owner=resolve_owner(ns.owner or None, config_home=deps.config_home),
            mode=mode,
            requested_count=count,
            requested_devices=devices,
            per_die_hbm_mb=int(ns.per_die_hbm_mb),
            service_port_count=service_port_count,
            requested_ports=requested_ports,
            allow_external_busy=bool(ns.shared),
            heartbeat_ttl_s=ttl_s,
            estimated_duration_s=est_s,
            expected_epoch="auto",
            wait_s=wait_s,
            allow_queue=wait_s > 0.0,
            container_name=container_override,
        )
        receipt = client.submit_acquire(req)
        code = _exit_code_for_receipt(receipt)
        payload = {
            "ok": code == int(ExitCode.OK),
            "command": "lease acquire",
            "receipt": receipt.to_receipt_dict(),
        }
        _attach_receipt_honesty(payload, receipt)
        if code != int(ExitCode.OK):
            payload["error_code"] = (
                "submit_acquire_timeout" if receipt.submission_state == "uncertain" else "resource_unavailable"
            )
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"lease {receipt.lease_id} state={receipt.state} devices={receipt.ascend_rt_visible_devices}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return code

    if action == "list":
        now = datetime.now(tz=UTC)
        include_history = bool(ns.include_history)
        include_expired = include_history or bool(ns.include_expired)
        host_filter = str(ns.host_alias).strip() if ns.host_alias else None
        state_dir_filter = str(explicit_state_dir).strip() if explicit_state_dir else None
        entries = list_lease_entries(
            active_only=bool(ns.active_only),
            include_released=include_history,
            include_expired=include_expired,
            host_alias=host_filter,
            host_state_dir=state_dir_filter,
            now=now,
            data_home=deps.data_home,
        )
        history_count = 0
        if not include_history:
            all_scoped = list_lease_entries(
                host_alias=host_filter,
                host_state_dir=state_dir_filter,
                now=now,
                data_home=deps.data_home,
            )
            visible_ids = {e.lease_id for e in entries}
            history_count = sum(
                1
                for e in all_scoped
                if e.lease_id not in visible_ids and e.state in ("released", "expired", "reclaimed", "cancelled")
            )
        items = [e.to_dict() for e in entries]
        list_payload: dict[str, Any] = {"ok": True, "command": "lease list", "count": len(items), "leases": items}
        if host_filter is not None:
            list_payload["host_alias"] = host_filter
        if state_dir_filter is not None:
            list_payload["host_state_dir"] = state_dir_filter
        if not include_history and history_count > 0:
            list_payload["history_count"] = history_count
        lines = [
            (
                f"{e.lease_id} host={e.host_alias} state={e.state} npus={list(e.npu_ids)}"
                + (f" owner={e.owner}" if e.owner else "")
                + (f" container={e.container_name}" if e.container_name else "")
            )
            for e in entries
        ]
        hist_suffix = (
            f" ({history_count} historical omitted; pass --all for history)"
            if history_count > 0
            else " (pass --all for history)"
        )
        if host_filter and not include_history:
            empty_msg = f"No active/unreleased leases indexed for host '{host_filter}'{hist_suffix}."
        elif host_filter:
            empty_msg = f"No locally indexed leases for host '{host_filter}'."
        elif not include_history:
            empty_msg = f"No active/unreleased leases indexed{hist_suffix}."
        else:
            empty_msg = "No locally indexed leases."
        _emit_result(
            list_payload,
            as_json=ns.as_json,
            human_text="\n".join(lines) if lines else empty_msg,
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "status":
        raw_arg = str(ns.alias_or_lease_id)
        explicit_target = getattr(ns, "target", None)
        explicit_lid = ns.lease_id
        explicit_dir = ns.host_state_dir
        if explicit_dir is not None:
            client = _rebind_hq_client_if_needed(client, deps, reg, explicit_dir)
        # 1-arg `lease status <lease_id>` when arg is not a known machine alias and no --lease-id given.
        normalized_arg = raw_arg
        if raw_arg != "default":
            candidate_host, _, _ = _resolve_lease_target(raw_arg, reg, mpath)
            if reg.get(candidate_host) is not None:
                normalized_arg = candidate_host
        if explicit_lid is None and raw_arg != "default" and reg.get(normalized_arg) is None:
            explicit_host = _resolve_lease_target(explicit_target, reg, mpath)[0] if explicit_target else None
            resolved = resolve_lease_target(
                raw_arg,
                host_alias=explicit_host,
                host_state_dir=explicit_dir,
                client=client,
                registry=reg,
                data_home=deps.data_home,
            )
            client = _rebind_hq_client_if_needed(client, deps, reg, resolved.host_state_dir)
            resolved_a = resolved.host_alias
            lid_query: str | None = resolved.lease_id
        else:
            resolved_a = _resolve_lease_target(explicit_target or normalized_arg, reg, mpath)[0]
            lid_query = explicit_lid
            if explicit_lid is not None and explicit_dir is None:
                idx_entry = lookup_lease_entry(explicit_lid, data_home=deps.data_home)
                if idx_entry is not None:
                    if idx_entry.host_alias != resolved_a:
                        raise HostQueueError(
                            "lease_target_invalid",
                            f"Lease {explicit_lid!r} is indexed on {idx_entry.host_alias}, not {resolved_a}",
                        )
                    client = _rebind_hq_client_if_needed(client, deps, reg, idx_entry.host_state_dir)
        active_only = lid_query is None and not bool(ns.include_history)
        st = client.status(resolved_a, lease_id=lid_query, active_only=active_only)
        if not isinstance(st, Mapping) or type(st.get("ok")) is not bool:
            raise HostQueueError("host_queue_invalid_response", "Lease status requires a boolean ok field")
        leases = st.get("leases")
        if st["ok"] and not isinstance(leases, list):
            raise HostQueueError("host_queue_invalid_response", "Successful lease status requires a lease list")
        if st["ok"]:
            client.project_status(resolved_a, st, lease_id=lid_query)
        payload = {"command": "lease status", **st}
        hist_count = st.get("history_count")
        hist_note = f" ({hist_count} historical omitted; pass --all)" if isinstance(hist_count, int) and hist_count > 0 else ""
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=(
                f"HostQueue {resolved_a}: {len(leases)} {'active/queued' if active_only else ''} lease(s){hist_note}".replace("  ", " ")
                if st["ok"] else f"HostQueue {resolved_a} status failed ({st.get('error_code')})"
            ),
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK if st["ok"] else ExitCode.RUNTIME_ERROR)

    if action == "heartbeat":
        ttl = _require_heartbeat_ttl(float(ns.ttl), flag="--ttl") if ns.ttl is not None else None
        alias_in = _resolve_alias_or_default(ns.target, mpath) if ns.target else None
        resolved = resolve_lease_target(
            ns.lease_id,
            host_alias=alias_in,
            coordination_epoch=ns.epoch,
            fence_token=ns.fence_token,
            host_state_dir=ns.host_state_dir,
            client=client,
            registry=reg,
            purpose="heartbeat",
            data_home=deps.data_home,
        )
        client = _rebind_hq_client_if_needed(client, deps, reg, resolved.host_state_dir)
        eff_epoch = resolved.coordination_epoch
        eff_fence = resolved.fence_token
        if eff_epoch is None:
            raise HostQueueError("lease_meta_refresh_failed", "Lease resolution omitted the coordination epoch")
        if eff_fence is None:
            raise HostQueueError("lease_meta_refresh_failed", "Lease heartbeat requires the active fence token")
        receipt = client.heartbeat(
            resolved.host_alias,
            lease_id=resolved.lease_id,
            coordination_epoch=str(eff_epoch),
            fence_token=int(eff_fence),
            ttl_s=ttl,
        )
        payload = {"ok": True, "command": "lease heartbeat", "receipt": receipt.to_receipt_dict()}
        _attach_receipt_honesty(payload, receipt)
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Renewed lease {receipt.lease_id} (expires_at={receipt.expires_at})",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    if action == "release":
        alias_in = _resolve_alias_or_default(ns.target, mpath) if ns.target else None
        resolved = resolve_lease_target(
            ns.lease_id,
            host_alias=alias_in,
            coordination_epoch=ns.epoch,
            fence_token=ns.fence_token,
            host_state_dir=ns.host_state_dir,
            client=client,
            registry=reg,
            purpose="release",
            data_home=deps.data_home,
        )
        client = _rebind_hq_client_if_needed(client, deps, reg, resolved.host_state_dir)
        eff_epoch = resolved.coordination_epoch
        eff_fence = resolved.fence_token
        if eff_epoch is None:
            raise HostQueueError("lease_meta_refresh_failed", "Lease resolution omitted the coordination epoch")
        receipt = client.release(
            resolved.host_alias,
            lease_id=resolved.lease_id,
            coordination_epoch=str(eff_epoch),
            fence_token=eff_fence,
            quiet=bool(ns.quiet),
            settle=bool(ns.settle),
        )
        payload = {"ok": receipt.resources_released, "command": "lease release", "receipt": receipt.to_receipt_dict()}
        _attach_receipt_honesty(payload, receipt)
        if not receipt.resources_released:
            payload["error_code"] = receipt.state
        _emit_result(
            payload, as_json=ns.as_json,
            human_text=f"Lease {receipt.lease_id} state={receipt.state}",
            stdout=stdout, data_home=deps.data_home,
        )
        return int(ExitCode.OK if receipt.resources_released else ExitCode.RUNTIME_ERROR)

    if action == "run":
        resolved_a, container_override, use_container = _resolve_lease_target(
            ns.alias,
            reg,
            mpath,
            container_flag=ns.container,
            host_only_flag=bool(ns.host_only),
        )
        if ns.lease_id is not None:
            if any(value is not None for value in (ns.count, ns.devices, ns.per_die_hbm_mb, ns.service_port, ns.wait, ns.shared, ns.ttl)):
                raise _CliArgumentError("--lease-id cannot be combined with --count, --devices, --per-die-hbm-mb, --service-port, --wait, --shared, or --ttl.")
            indexed = lookup_lease_entry(ns.lease_id, data_home=deps.data_home)
            if indexed is not None and explicit_state_dir is None:
                client = _rebind_hq_client_if_needed(client, deps, reg, indexed.host_state_dir)
        devices = _requested_device_ids(ns.devices, flag_name="--devices")
        service_port_count, requested_ports = _parse_service_port_spec(ns.service_port)
        run_wait_s = 0.0 if ns.wait is None else _require_nonnegative_finite(float(ns.wait), flag="--wait")
        cmd_tokens = list(ns.command or [])
        if cmd_tokens and cmd_tokens[0] == "--":
            cmd_tokens = cmd_tokens[1:]
        ttl_s = (
            DEFAULT_HEARTBEAT_TTL_S if ns.ttl is None
            else _require_heartbeat_ttl(float(ns.ttl), flag="--ttl")
        )
        hb_interval_s = _require_positive_finite(float(ns.heartbeat_interval), flag="--heartbeat-interval")
        timeout_s = _require_positive_finite(float(ns.timeout), flag="--timeout")
        if devices and ns.count is not None and int(ns.count) != len(devices):
            raise _CliArgumentError(
                f"--count ({ns.count}) disagrees with --devices ({len(devices)} device(s)); "
                "pass either --count or --devices."
            )
        run_res = run_with_managed_lease(
            resolved_a,
            cmd_tokens,
            lease_id=ns.lease_id,
            count=len(devices) if (ns.count is None and devices) else (1 if ns.count is None else int(ns.count)),
            devices=devices,
            per_die_hbm_mb=int(ns.per_die_hbm_mb or 0),
            service_port_count=service_port_count,
            requested_ports=requested_ports,
            shared=bool(ns.shared),
            background=bool(ns.background),
            cwd=ns.cwd,
            wait_s=run_wait_s,
            timeout_s=timeout_s,
            heartbeat_ttl_s=ttl_s,
            heartbeat_interval_s=hb_interval_s,
            owner=resolve_owner(ns.owner or None, config_home=deps.config_home),
            client=client,
            registry=reg,
            subreaper_bridge=deps.subreaper_bridge,
            host_state_dir=ns.host_state_dir,
            data_home=deps.data_home,
            use_container=use_container,
            container_override=container_override,
        )
        payload = {
            "ok": run_res.ok,
            "command": "lease run",
            "exit_code": run_res.exit_code,
            "background": run_res.background,
            "released": run_res.released,
            "job_id": run_res.job_id,
            "submission_state": "confirmed",
            "drained_clean": run_res.drained_clean,
            "exit_hooks_receipt": run_res.exit_hooks_receipt,
            "release_receipt": run_res.release_receipt.to_receipt_dict() if run_res.release_receipt else None,
            "allow_blind_resubmit": run_res.released,
            "stdout": run_res.stdout,
            "stderr": run_res.stderr,
            "receipt": run_res.lease.to_receipt_dict(),
        }
        if run_res.background and run_res.job_id:
            host_target = f"{resolved_a}-host"
            wait_cmd = f"mindie-agent remote job wait --target {shlex.quote(host_target)} --job-id {shlex.quote(run_res.job_id)} --json"
            payload["automatic_notification"] = False
            payload["host_wakeup"] = False
            payload["wait_command"] = wait_cmd
            payload["wakeup_note"] = (
                "Remote background jobs do NOT auto-wake an ended agent turn. "
                "Run wait_command inside your host's native background shell for automatic host wakeup "
                "(or omit --background and run `mindie-agent lease run` inside your host's native background shell)."
            )
        if run_res.receipt_warning:
            payload["receipt_warning"] = run_res.receipt_warning
            payload["receipt_unconfirmed"] = True
        if run_res.lease.health_warnings:
            payload["health_warnings"] = list(run_res.lease.health_warnings)
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=run_res.stdout or f"lease run completed (rc={run_res.exit_code}, released={run_res.released})",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return normalize_coord_exit_code(run_res.exit_code)

    if action == "compile":
        resolved_a, container_override, use_container = _resolve_lease_target(
            ns.alias,
            reg,
            mpath,
            container_flag=ns.container,
            host_only_flag=bool(ns.host_only),
        )
        cmd_tokens = list(ns.command or [])
        if cmd_tokens and cmd_tokens[0] == "--":
            cmd_tokens = cmd_tokens[1:]
        comp_wait_s = _require_nonnegative_finite(float(ns.wait), flag="--wait")
        spec = CompileLeaseSpec(
            host_alias=resolved_a,
            command=tuple(cmd_tokens),
            slots=int(ns.slots),
            owner=str(ns.owner or ""),
            cwd=ns.cwd,
            user_max_jobs=ns.max_jobs,
            wait_s=comp_wait_s,
            allow_queue=comp_wait_s > 0.0,
            use_container=use_container,
            container_override=container_override,
        )
        if cmd_tokens:
            if deps.subreaper_bridge is None:
                raise HostQueueError(
                    "compile_dispatch_unavailable",
                    "Compile command requires a remote managed-job bridge.",
                    "Run `mindie-agent lease compile` with the default remote job bridge enabled.",
                )
            dispatched = dispatch_compile_lease(
                spec,
                subreaper=deps.subreaper_bridge,
                client=client,
                registry=reg,
            )
            host_target = f"{resolved_a}-host"
            wait_cmd = f"mindie-agent remote job wait --target {shlex.quote(host_target)} --job-id {shlex.quote(dispatched.job_id)} --json"
            if ns.background:
                payload = {
                    "ok": True,
                    "command": "lease compile",
                    "background": True,
                    "job_id": dispatched.job_id,
                    "submission_state": "confirmed",
                    "released": False,
                    "automatic_notification": False,
                    "host_wakeup": False,
                    "wait_command": wait_cmd,
                    "wakeup_note": (
                        "Remote background compile jobs do NOT auto-wake an ended agent turn. "
                        "Run wait_command inside your host's native background shell for automatic host wakeup "
                        "(or omit --background and run `mindie-agent lease compile` directly inside your host's native background shell)."
                    ),
                    "clamped_jobs": dispatched.clamped_jobs,
                    "compile_env": dict(dispatched.compile_env),
                    "receipt": dispatched.receipt.to_receipt_dict(),
                }
                _emit_result(
                    payload,
                    as_json=ns.as_json,
                    human_text=f"Dispatched background compile job {dispatched.job_id} (MAX_JOBS={dispatched.clamped_jobs}; await via: {wait_cmd})",
                    stdout=stdout,
                    data_home=deps.data_home,
                )
                return int(ExitCode.OK)

            comp_timeout_s = _require_nonnegative_finite(float(ns.timeout), flag="--timeout")
            rec_for_wait = reg.get(resolved_a)
            if rec_for_wait is None:
                raise HostQueueError(
                    "compile_host_missing",
                    f"Host {resolved_a!r} disappeared from machines registry before awaiting compile job {dispatched.job_id}.",
                    wait_cmd,
                    exit_code=ExitCode.UNCERTAIN,
                )
            wait_target = machine_to_target_spec(rec_for_wait, cwd=ns.cwd or "/tmp")
            try:
                obs = deps.subreaper_bridge.wait_with_receipt(
                    wait_target, dispatched.job_id, timeout_s=comp_timeout_s
                )
            except TimeoutError as exc:
                raise HostQueueError(
                    "compile_wait_timeout",
                    f"Timed out waiting for compile job {dispatched.job_id} after {comp_timeout_s:.1f}s.",
                    wait_cmd,
                    exit_code=ExitCode.UNCERTAIN,
                    details={
                        "job_id": dispatched.job_id,
                        "submission_state": "confirmed",
                        "released": False,
                        "timed_out": True,
                        "automatic_notification": False,
                        "host_wakeup": False,
                        "wait_command": wait_cmd,
                        "receipt": dispatched.receipt.to_receipt_dict(),
                    },
                ) from exc
            obs_rc = obs.exit_code if obs.exit_code is not None else int(ExitCode.RUNTIME_ERROR)
            try:
                release_receipt = _confirm_job_cleanup(
                    obs,
                    dispatched.job_id,
                    client,
                    rec_for_wait,
                    dispatched.receipt,
                )
            except ManagedLeaseReleaseError as exc:
                record_degraded(
                    "compile_lease_release_observe_failed",
                    f"lease_id={dispatched.receipt.lease_id}: {exc.original_error}",
                )
                raise
            payload = {
                "ok": obs_rc == 0,
                "command": "lease compile",
                "background": False,
                "exit_code": obs_rc,
                "job_id": dispatched.job_id,
                "submission_state": "confirmed",
                "released": release_receipt.resources_released,
                "drained_clean": obs.drained_clean,
                "exit_hooks_receipt": obs.exit_hooks_receipt,
                "release_receipt": release_receipt.to_receipt_dict(),
                "stdout": obs.stdout,
                "stderr": obs.stderr,
                "clamped_jobs": dispatched.clamped_jobs,
                "compile_env": dict(dispatched.compile_env),
                "receipt": dispatched.receipt.to_receipt_dict(),
            }
            _emit_result(
                payload,
                as_json=ns.as_json,
                human_text=obs.stdout or f"Compile job {dispatched.job_id} finished (rc={obs_rc}, MAX_JOBS={dispatched.clamped_jobs})",
                stdout=stdout,
                data_home=deps.data_home,
            )
            return normalize_coord_exit_code(obs_rc)

        acq = acquire_compile_lease(spec, client=client, registry=reg)
        code = _exit_code_for_receipt(acq.receipt)
        payload = {
            "ok": code == int(ExitCode.OK),
            "command": "lease compile",
            "clamped_jobs": acq.clamped_jobs,
            "compile_env": dict(acq.compile_env),
            "receipt": acq.receipt.to_receipt_dict(),
        }
        if code != int(ExitCode.OK):
            payload["error_code"] = (
                "compile_acquire_uncertain"
                if acq.receipt.submission_state == "uncertain"
                else "compile_budget_insufficient"
            )
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Compile lease {acq.receipt.lease_id} state={acq.receipt.state} MAX_JOBS={acq.clamped_jobs}",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return code

    if action == "gang":
        raw_hosts = ns.hosts
        if isinstance(raw_hosts, str):
            hosts_tuple = tuple(h.strip() for h in raw_hosts.split(",") if h.strip())
        elif isinstance(raw_hosts, Sequence):
            hosts_tuple = tuple(str(h).strip() for h in raw_hosts if str(h).strip())
        else:
            hosts_tuple = ()
        if not hosts_tuple:
            raise _CliArgumentError("lease gang requires `--hosts <a1,a2,...>`.")
        sp_raw = str(ns.service_port or "auto").strip().lower()
        if sp_raw == "auto":
            sp_per_node = 1
        elif sp_raw.isdigit():
            sp_per_node = int(sp_raw)
        else:
            raise _CliArgumentError(f"Invalid --service-port {ns.service_port!r} for lease gang.")

        gang_ttl_s = _require_heartbeat_ttl(float(ns.ttl), flag="--ttl")
        spec = GangLeaseSpec(
            hosts=hosts_tuple,
            total_count=int(ns.count),
            topology=cast(TopologyStrategy, ns.topology),
            prefill_count=int(ns.prefill_count),
            decode_count=int(ns.decode_count),
            per_die_hbm_mb=int(ns.per_die_hbm_mb),
            service_port_per_node=sp_per_node,
            owner=str(ns.owner or ""),
            reservation_ttl_s=gang_ttl_s,
        )
        receipt = acquire_gang_lease(
            spec,
            client=client,
            registry=reg,
            probe_runner=deps.probe_runner,
            refresh=bool(ns.refresh),
        )
        code = _exit_code_for_receipt(receipt)
        payload = {
            "ok": code == int(ExitCode.OK),
            "command": "lease gang",
            "receipt": receipt.to_receipt_dict(),
        }
        _attach_receipt_honesty(payload, receipt)
        if code != int(ExitCode.OK):
            payload["error_code"] = (
                "gang_rollback_incomplete"
                if receipt.submission_state == "uncertain"
                else "resource_unavailable"
            )
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=(
                f"Gang lease {receipt.lease_id} active ({receipt.nnodes} nodes, master={receipt.master_addr}:{receipt.master_port})"
                if code == int(ExitCode.OK)
                else f"Gang lease {receipt.lease_id} failed (state={receipt.state}, released={receipt.resources_released})"
            ),
            stdout=stdout,
            data_home=deps.data_home,
        )
        return code

    if action == "reclaim":
        alias_in = _resolve_alias_or_default(ns.target, mpath) if ns.target else None
        resolved = resolve_lease_target(
            ns.lease_id,
            host_alias=alias_in,
            coordination_epoch=ns.epoch,
            host_state_dir=ns.host_state_dir,
            client=client,
            registry=reg,
            purpose="reclaim",
            data_home=deps.data_home,
        )
        client = _rebind_hq_client_if_needed(client, deps, reg, resolved.host_state_dir)
        epoch = resolved.coordination_epoch
        if epoch is None:
            raise HostQueueError("lease_meta_refresh_failed", "Lease reclaim requires the coordination epoch")
        receipt = client.reclaim(
            resolved.host_alias,
            lease_id=resolved.lease_id,
            coordination_epoch=epoch,
            force=bool(ns.force),
            yes=bool(ns.yes),
        )
        payload = {"ok": True, "command": "lease reclaim", "receipt": receipt.to_receipt_dict()}
        _attach_receipt_honesty(payload, receipt)
        _emit_result(
            payload,
            as_json=ns.as_json,
            human_text=f"Reclaimed lease {receipt.lease_id} (state={receipt.state})",
            stdout=stdout,
            data_home=deps.data_home,
        )
        return int(ExitCode.OK)

    raise _CliArgumentError(
        "Missing `lease` subcommand (acquire|status|list|heartbeat|renew|release|run|compile|gang|reclaim)."
    )


def _exit_code_for_receipt(receipt: LeaseReceipt) -> int:
    if receipt.submission_state == "uncertain":
        return int(ExitCode.UNCERTAIN)
    if receipt.next is not None and receipt.next.unreleased_leases:
        return int(ExitCode.UNCERTAIN)
    if receipt.state == "active":
        return int(ExitCode.OK)
    return int(ExitCode.RUNTIME_ERROR)


def _emit_coord_failure(
    exc: Exception,
    *,
    as_json: bool,
    exit_code: int,
    stdout: TextIO,
    stderr: TextIO,
    data_home: Path | None,
) -> None:
    result = build_error_result(exc, op_id=generate_op_id())
    match exc:
        case RemoteError():
            error_code = exc.code
        case MindieCoreError():
            error_code = result.error_code
        case _:
            error_code = "invalid_argument" if exit_code == ExitCode.USAGE_ERROR else "runtime_error"
    payload: dict[str, Any] = {
        "ok": False, "error_code": error_code, "message": result.message, "exit_code": exit_code,
    }
    remediation = result.remediation
    if remediation:
        payload["remediation"] = remediation
    match exc:
        case GangLeaseError() if exc.shortfalls:
            payload["shortfalls"] = to_json_compatible(exc.shortfalls)
        case ManagedLeaseReleaseError():
            payload.update(exc.evidence())
        case HostQueueError():
            payload.update({key: exc.details[key] for key in (
                "receipt", "release_receipt", "job_id", "released", "submission_state", "allow_blind_resubmit", "next",
                "timed_out", "automatic_notification", "host_wakeup", "wait_command",
            ) if key in exc.details})
            if "submission_state" in exc.details:
                payload["submission"] = exc.details["submission_state"]
        case ContainerProvisionError() if exc.error_code == "container_list_failed":
            payload.update(exc.details)
    if as_json:
        _emit_result(payload, as_json=True, human_text="", stdout=stdout, data_home=data_home)
    else:
        stderr.write(f"error[{error_code}]: {exc}\n")
        if remediation:
            stderr.write(f"hint: {remediation}\n")


def main(
    argv: Sequence[str] | None = None,
    *,
    deps: CoordCliDeps | None = None,
) -> int:
    """Execute `mindie-agent {host, probe, container, lease}` and return a global exit code."""
    d = deps if deps is not None else CoordCliDeps()
    stdout = d.stdout if d.stdout is not None else sys.stdout
    stderr = d.stderr if d.stderr is not None else sys.stderr
    stdin = d.stdin if d.stdin is not None else sys.stdin
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json, wants_schema = scan_cli_modes(raw_argv, honor_env=False)

    try:
        if not raw_argv:
            raise _CliArgumentError("Expected a coord subcommand group: host | probe | container | lease.")

        group = raw_argv[0]
        if group in ("-h", "--help"):
            build_coord_parser().print_help(file=stdout)
            return int(ExitCode.OK)

        if group == "probe":
            if wants_schema:
                build_coord_parser(stdout=stdout, stderr=stderr).parse_args(raw_argv)
            code = _handle_probe(raw_argv[1:], d, stdout, stdin)
            return normalize_coord_exit_code(code)

        parser = build_coord_parser(stdout=stdout, stderr=stderr)
        trailing_cmd: list[str] = []
        parse_argv = list(raw_argv)
        if (
            len(parse_argv) >= 2
            and parse_argv[0] == "lease"
            and parse_argv[1] in ("compile", "run")
            and "--" in parse_argv
        ):
            dash_idx = parse_argv.index("--")
            trailing_cmd = parse_argv[dash_idx + 1 :]
            parse_argv = parse_argv[:dash_idx]
        ns = parser.parse_args(parse_argv)
        if trailing_cmd:
            ns.command = list(getattr(ns, "command", []) or []) + trailing_cmd
        wants_json = bool(getattr(ns, "as_json", wants_json))
        _merge_input_overrides(ns, stdin)

        if ns.group == "host":
            code = _handle_host(ns, d, stdout)
        elif ns.group == "container":
            code = _handle_container(ns, d, stdout)
        elif ns.group == "lease":
            code = _handle_lease(ns, d, stdout)
        else:
            raise _CliArgumentError(f"Unknown coord command group {ns.group!r}.")
        return normalize_coord_exit_code(code)

    except KeyboardInterrupt:
        return int(ExitCode.CANCELLED)
    except SystemExit as exc:
        # Handle --help and --schema exit(0) cleanly while never leaking exit codes 3/4.
        raw_code = exc.code if isinstance(exc.code, int) else int(ExitCode.RUNTIME_ERROR)
        return normalize_coord_exit_code(raw_code)
    except TimeoutError:
        raise
    except (
        _CliArgumentError,
        ValueError,
        ImageResolutionError,
        TopologyPlanError,
        GangLeaseError,
        ContainerProvisionError,
        HostQueueError,
        ManagedLeaseReleaseError,
        MachinesRegistryError,
        PreconditionError,
        MindieCoreError,
        RemoteError,
        OSError,
    ) as exc:
        code = normalize_coord_exit_code(_exit_code_for_error(exc))
        _emit_coord_failure(exc, as_json=wants_json, exit_code=code, stdout=stdout, stderr=stderr, data_home=d.data_home)
        return code
    finally:
        try:
            state_dir = (d.data_home / "state") if d.data_home is not None else None
            lazy_cleanup_stale_files(state_dir=state_dir)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("coord_lazy_cleanup_failed", f"{type(exc).__name__}: {exc}")
