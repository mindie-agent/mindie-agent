# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] 3-client fleet topology, lossless remote transports, and sanitized dashboard merge.

[Invariants]
- Strictly models the 3-client fleet (`work-mini`, `4090`, `lenovo`); unknown aliases are rejected.
- `4090` (WSL2 `Ubuntu-24.04`) uses lossless UTF-8 base64 piping with `env.sh` bootstrap.
- `lenovo` (Windows 11) uses UTF-16LE `-EncodedCommand` with UTF-8 console headers and `env.ps1`.
- Clean-dir guards assert real `~/.mindie` / `%USERPROFILE%\\.mindie` remains absent where set.
- Dashboard JSON and Markdown outputs recursively sanitize IPv4 addresses, PEM keys, and secrets.
[Timeouts & Locks] Pure stdlib topology, command synthesis, and report aggregation (no I/O).
[Side-Effect Policy] Zero filesystem, network, subprocess, or host-configuration side effects.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from .core import SCHEMA_VERSION, HostId, OsTag, sanitize_text

__all__ = (
    "DEFAULT_FLEET_NODES",
    "FleetAlias",
    "FleetNodeConfig",
    "FleetTransport",
    "NpuRouteMode",
    "VALID_FLEET_ALIASES",
    "WIN_ENV_BOOTSTRAP",
    "WIN_UTF8_HEADER",
    "WSL2_ENV_BOOTSTRAP",
    "build_clean_mindie_guard_script",
    "build_ephemeral_npu_seed",
    "build_fleet_ssh_argv",
    "decode_win_ps_utf16le_b64",
    "decode_wsl2_b64_payload",
    "encode_win_ps_utf16le_b64",
    "encode_wsl2_b64_payload",
    "get_fleet_node",
    "list_fleet_nodes",
    "merge_fleet_dashboard",
    "render_fleet_markdown",
)

FleetAlias = Literal["work-mini", "4090", "lenovo"]
FleetTransport = Literal["local", "ssh_wsl2_b64", "ssh_win_ps_enc"]
NpuRouteMode = Literal["direct_tailscale", "proxyjump_work_mini"]

VALID_FLEET_ALIASES: tuple[FleetAlias, ...] = ("work-mini", "4090", "lenovo")
_VALID_FLEET_ALIAS_SET: frozenset[str] = frozenset(VALID_FLEET_ALIASES)
_VALID_TRANSPORTS: frozenset[str] = frozenset({"local", "ssh_wsl2_b64", "ssh_win_ps_enc"})
_VALID_ROUTE_MODES: frozenset[str] = frozenset({"direct_tailscale", "proxyjump_work_mini"})

_MACHINES_SCHEMA_VERSION = "mindie-machines/2"
_MACHINE_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_IPV4_LITERAL_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_SEVERITY_TAG_RE = re.compile(r"\b(P[012])\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# 1. Exact 3-Client Fleet Topology (`work-mini`, `4090`, `lenovo`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FleetNodeConfig:
    """Immutable resource, transport, and isolation configuration for one fleet client node."""

    alias: FleetAlias
    os_tag: OsTag
    transport: FleetTransport
    ssh_config: Path = Path("~/.ssh/config_fleet")
    wsl_distro: str | None = None
    max_headless_workers: int = 2
    max_minimal_workers: int = 3
    min_avail_ram_gib: float = 1.5
    rss_watchdog_gib: float = 1.5
    npu_route_mode: NpuRouteMode = "direct_tailscale"
    preserve_clean_mindie_dir: bool = True
    immediate_sandbox_cleanup: bool = True
    assigned_hosts: tuple[HostId, ...] = ()
    assigned_cases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.alias not in _VALID_FLEET_ALIAS_SET:
            raise ValueError(f"Unsupported fleet node alias: {self.alias!r}")
        if self.transport not in _VALID_TRANSPORTS:
            raise ValueError(f"Unsupported fleet transport: {self.transport!r}")
        if self.npu_route_mode not in _VALID_ROUTE_MODES:
            raise ValueError(f"Unsupported NPU route mode: {self.npu_route_mode!r}")
        if self.max_headless_workers < 1 or self.max_minimal_workers < 1:
            raise ValueError("Fleet worker limits must be >= 1")
        if self.min_avail_ram_gib <= 0 or self.rss_watchdog_gib <= 0:
            raise ValueError("Fleet RAM/RSS guard thresholds must be > 0")


DEFAULT_FLEET_NODES: Mapping[FleetAlias, FleetNodeConfig] = MappingProxyType(
    {
        "work-mini": FleetNodeConfig(
            alias="work-mini",
            os_tag="macos",
            transport="local",
            ssh_config=Path("~/.ssh/config_fleet"),
            wsl_distro=None,
            max_headless_workers=2,
            max_minimal_workers=3,
            min_avail_ram_gib=1.2,
            rss_watchdog_gib=1.5,
            npu_route_mode="direct_tailscale",
            preserve_clean_mindie_dir=False,
            immediate_sandbox_cleanup=True,
            assigned_hosts=("codex", "dsh", "agy", "wb"),
        ),
        "4090": FleetNodeConfig(
            alias="4090",
            os_tag="wsl2",
            transport="ssh_wsl2_b64",
            ssh_config=Path("~/.ssh/config_fleet"),
            wsl_distro="Ubuntu-24.04",
            max_headless_workers=6,
            max_minimal_workers=10,
            min_avail_ram_gib=2.0,
            rss_watchdog_gib=1.5,
            npu_route_mode="direct_tailscale",
            preserve_clean_mindie_dir=True,
            immediate_sandbox_cleanup=True,
            assigned_hosts=("codex", "dsh", "cc", "oc", "kimi", "omp"),
        ),
        "lenovo": FleetNodeConfig(
            alias="lenovo",
            os_tag="win11",
            transport="ssh_win_ps_enc",
            ssh_config=Path("~/.ssh/config_fleet"),
            wsl_distro=None,
            max_headless_workers=2,
            max_minimal_workers=4,
            min_avail_ram_gib=1.5,
            rss_watchdog_gib=1.5,
            npu_route_mode="direct_tailscale",
            preserve_clean_mindie_dir=True,
            immediate_sandbox_cleanup=True,
            assigned_hosts=("dsh", "cc", "kimi", "omp"),
        ),
    }
)


def get_fleet_node(alias: str) -> FleetNodeConfig:
    """Look up a fleet node by canonical alias; strictly reject any unlisted alias."""
    if alias not in _VALID_FLEET_ALIAS_SET:
        raise KeyError(f"Unknown fleet node alias: {alias!r}")
    return DEFAULT_FLEET_NODES[cast(FleetAlias, alias)]


def list_fleet_nodes() -> tuple[FleetNodeConfig, ...]:
    """Return all registered fleet nodes in canonical order (`work-mini`, `4090`, `lenovo`)."""
    return tuple(DEFAULT_FLEET_NODES[alias] for alias in VALID_FLEET_ALIASES)


# ---------------------------------------------------------------------------
# 2. Lossless Remote Transports (WSL2 Base64 & Windows UTF-16LE EncodedCommand)
# ---------------------------------------------------------------------------

WSL2_ENV_BOOTSTRAP = (
    '[ -f "$HOME/.cache/mindie-qa-runs/env.sh" ] && . "$HOME/.cache/mindie-qa-runs/env.sh"'
)
WIN_UTF8_HEADER = (
    "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
    "$OutputEncoding = [Text.Encoding]::UTF8"
)
WIN_ENV_BOOTSTRAP = (
    "$__mindieEnvPs1 = Join-Path $env:LOCALAPPDATA 'mindie-qa-runs\\env.ps1'; "
    "if (Test-Path $__mindieEnvPs1) { . $__mindieEnvPs1 }"
)


def encode_wsl2_b64_payload(script: str) -> str:
    """Encode a POSIX shell script to ASCII base64 for lossless WSL2 stdin piping."""
    return base64.b64encode(script.encode("utf-8")).decode("ascii")


def decode_wsl2_b64_payload(encoded: str) -> str:
    """Decode an ASCII base64 WSL2 shell payload back into its exact UTF-8 script."""
    return base64.b64decode(encoded.encode("ascii")).decode("utf-8")


def encode_win_ps_utf16le_b64(
    script: str,
    *,
    ensure_utf8_header: bool = True,
    source_env_ps1: bool = True,
) -> str:
    """Encode a PowerShell script as UTF-16LE base64 for `powershell -EncodedCommand`."""
    parts: list[str] = []
    has_console_utf8 = "[Console]::OutputEncoding = [Text.Encoding]::UTF8" in script
    has_output_utf8 = "$OutputEncoding = [Text.Encoding]::UTF8" in script
    if ensure_utf8_header and not (has_console_utf8 and has_output_utf8):
        parts.append(WIN_UTF8_HEADER)
    if source_env_ps1 and "mindie-qa-runs\\env.ps1" not in script:
        parts.append(WIN_ENV_BOOTSTRAP)
    parts.append(script)
    full_script = "\n".join(parts)
    return base64.b64encode(full_script.encode("utf-16-le")).decode("ascii")


def decode_win_ps_utf16le_b64(encoded: str) -> str:
    """Decode a PowerShell `-EncodedCommand` UTF-16LE base64 payload back into text."""
    return base64.b64decode(encoded.encode("ascii")).decode("utf-16-le")


def build_fleet_ssh_argv(node: FleetNodeConfig, script: str) -> tuple[str, ...]:
    """Synthesize the exact local or SSH argv to execute `script` losslessly on `node`."""
    if node.transport == "local":
        return ("bash", "-euo", "pipefail", "-c", script)

    if node.transport == "ssh_wsl2_b64":
        payload = script if WSL2_ENV_BOOTSTRAP in script else f"{WSL2_ENV_BOOTSTRAP}\n{script}"
        b64 = encode_wsl2_b64_payload(payload)
        distro = node.wsl_distro or "Ubuntu-24.04"
        remote_cmd = f'wsl -d {distro} -e bash -c "echo {b64} | base64 -d | bash"'
        return (
            "ssh",
            "-F",
            str(node.ssh_config),
            "-o",
            "BatchMode=yes",
            node.alias,
            remote_cmd,
        )

    if node.transport == "ssh_win_ps_enc":
        b64 = encode_win_ps_utf16le_b64(
            script,
            ensure_utf8_header=True,
            source_env_ps1=True,
        )
        remote_cmd = (
            "powershell -NoProfile -NonInteractive "
            f"-ExecutionPolicy Bypass -EncodedCommand {b64}"
        )
        return (
            "ssh",
            "-F",
            str(node.ssh_config),
            "-o",
            "BatchMode=yes",
            node.alias,
            remote_cmd,
        )

    raise ValueError(f"Unsupported fleet transport: {node.transport!r}")


# ---------------------------------------------------------------------------
# 3. Zero-Pollution NPU Credential Seeding & Clean `~/.mindie` Guard
# ---------------------------------------------------------------------------


def build_clean_mindie_guard_script(node: FleetNodeConfig) -> str:
    """Emit a shell or PowerShell assertion verifying the user's real `.mindie` dir is absent."""
    if node.os_tag == "win11" or node.transport == "ssh_win_ps_enc":
        return (
            "if (-not (Test-Path (Join-Path $env:USERPROFILE '.mindie'))) {\n"
            "  Write-Output 'CLEAN_MINDIE_OK'\n"
            "} else {\n"
            "  Write-Error 'DIRTY_MINDIE_DIR: %USERPROFILE%\\.mindie must remain absent'\n"
            "  exit 1\n"
            "}"
        )
    return (
        'if test ! -d "$HOME/.mindie"; then\n'
        "  printf '%s\\n' 'CLEAN_MINDIE_OK'\n"
        "else\n"
        "  printf '%s\\n' 'DIRTY_MINDIE_DIR: $HOME/.mindie must remain absent' >&2\n"
        "  exit 1\n"
        "fi"
    )


def build_ephemeral_npu_seed(
    aliases: Sequence[str],
    *,
    route_mode: NpuRouteMode = "direct_tailscale",
) -> dict[str, Any]:
    """Create a sanitized single-run `mindie-machines/2` template with zero raw IPv4s/secrets."""
    if route_mode not in _VALID_ROUTE_MODES:
        raise ValueError(f"Unsupported NPU route mode: {route_mode!r}")

    machines: dict[str, dict[str, Any]] = {}
    for raw_alias in aliases:
        stripped = raw_alias.strip()
        if _IPV4_LITERAL_RE.fullmatch(stripped):
            raise ValueError(
                "Ephemeral NPU seed requires SSH config aliases, never raw IPv4 addresses."
            )
        clean_alias = sanitize_text(stripped)
        if not _MACHINE_ALIAS_RE.fullmatch(clean_alias):
            raise ValueError(f"Invalid NPU alias for ephemeral seed: {clean_alias!r}")
        if clean_alias in machines:
            continue
        entry: dict[str, Any] = {
            "ssh_host": clean_alias,
            "ssh_port": 22,
            "ssh_user": "root",
            "auth_ref": f"ssh-config:{clean_alias}",
            "machine_type": "unknown",
            "soc_name": "",
            "hardware": None,
            "mounts": [],
            "container": None,
            "tags": ["ephemeral-patrol", f"route:{route_mode}"],
            "updated_at": "",
        }
        if route_mode == "proxyjump_work_mini":
            entry["proxy_jump"] = "work-mini"
        machines[clean_alias] = entry

    template: dict[str, Any] = {
        "schema_version": _MACHINES_SCHEMA_VERSION,
        "route_mode": route_mode,
        "ephemeral": True,
        "machines": machines,
    }
    return cast(dict[str, Any], _sanitize_recursive(template))


# ---------------------------------------------------------------------------
# 4. Unified Sanitized Release Dashboard (`mindie-live-patrol/2`)
# ---------------------------------------------------------------------------


def _sanitize_recursive(obj: Any) -> Any:
    """Recursively sanitize every string key and value across nested dicts/lists/tuples."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, Path):
        return sanitize_text(str(obj))
    if isinstance(obj, Mapping):
        return {
            (sanitize_text(k) if isinstance(k, str) else k): _sanitize_recursive(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_recursive(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_recursive(item) for item in obj)
    if isinstance(obj, set):
        return {_sanitize_recursive(item) for item in obj}
    if isinstance(obj, frozenset):
        return frozenset(_sanitize_recursive(item) for item in obj)
    return obj


def _extract_node_counts(report: Mapping[str, Any]) -> tuple[int, int]:
    """Extract `(passed, total)` counts from a node report across supported summary shapes."""
    summary = report.get("summary")
    if isinstance(summary, Mapping):
        passed = int(summary.get("passed", summary.get("total_passed", 0)))
        total = int(summary.get("total", summary.get("total_cases", passed)))
        return passed, total

    cases = report.get("cases")
    if isinstance(cases, list | tuple):
        passed = sum(
            1
            for item in cases
            if isinstance(item, Mapping) and str(item.get("status", "")).upper() == "PASS"
        )
        return passed, len(cases)

    groups = report.get("groups")
    if isinstance(groups, Mapping):
        passed = 0
        total = 0
        for grp in groups.values():
            if isinstance(grp, Mapping):
                grp_passed = int(grp.get("passed", 0))
                grp_total = int(grp.get("total", grp_passed))
                passed += grp_passed
                total += grp_total
        return passed, total

    return 0, 0


def _extract_severity(defect: Mapping[str, Any] | str) -> str:
    """Normalize a defect severity label to `P0`, `P1`, `P2`, or `UNKNOWN`."""
    if isinstance(defect, Mapping):
        raw = str(defect.get("severity", "")).strip().upper()
        if raw in ("P0", "P1", "P2"):
            return raw
        text = str(defect.get("title") or defect.get("summary") or defect.get("message") or "")
    else:
        text = defect
    match = _SEVERITY_TAG_RE.search(text)
    return match.group(1).upper() if match is not None else "UNKNOWN"


def _defect_dedup_key(defect: Mapping[str, Any] | str) -> str:
    """Build a stable deduplication key for an open defect entry."""
    if isinstance(defect, Mapping):
        explicit_id = str(defect.get("defect_id") or defect.get("id") or "").strip()
        if explicit_id:
            return f"id:{explicit_id}"
        sev = _extract_severity(defect)
        case_id = str(defect.get("case_id", "")).strip()
        summary = str(
            defect.get("title") or defect.get("summary") or defect.get("message") or ""
        ).strip()
        return f"anon:{sev}:{case_id}:{summary}"
    return f"str:{defect.strip()}"


def _normalize_defect_entry(alias: FleetAlias, raw: Any) -> dict[str, Any]:
    """Normalize a sanitized defect item into a structured mapping carrying observing `nodes`."""
    if isinstance(raw, Mapping):
        entry = dict(raw)
        entry["severity"] = _extract_severity(entry)
        existing_nodes = entry.get("nodes")
        node_set = {alias}
        if isinstance(existing_nodes, list | tuple):
            node_set.update(str(n) for n in existing_nodes if str(n) in _VALID_FLEET_ALIAS_SET)
        entry["nodes"] = sorted(node_set)
        return entry
    text = str(raw).strip()
    return {
        "severity": _extract_severity(text),
        "summary": text,
        "nodes": [alias],
    }


def _collect_node_defects(report: Mapping[str, Any]) -> list[Any]:
    """Gather raw defect entries from top-level `open_defects`/`defects` fields if present."""
    items: list[Any] = []
    for key in ("open_defects", "defects"):
        raw_list = report.get(key)
        if isinstance(raw_list, list | tuple):
            items.extend(raw_list)
    return items


def _build_os_host_entry(
    alias: FleetAlias,
    cfg: FleetNodeConfig,
    report: Mapping[str, Any],
    passed: int,
    total: int,
) -> dict[str, Any]:
    """Build the per-OS/host coverage entry for `os_host_matrix`."""
    hosts_section: dict[str, Any] = {}
    raw_groups = report.get("groups")
    raw_hosts = report.get("hosts")
    if isinstance(raw_groups, Mapping):
        for host_key, host_val in raw_groups.items():
            hosts_section[str(host_key)] = host_val
    elif isinstance(raw_hosts, Mapping):
        for host_key, host_val in raw_hosts.items():
            hosts_section[str(host_key)] = host_val
    else:
        default_status = "PASS" if total > 0 and passed == total else ("FAIL" if total > 0 else "REPORTED")
        for host_id in cfg.assigned_hosts:
            hosts_section[host_id] = {"status": default_status}

    return {
        "node": alias,
        "transport": cfg.transport,
        "passed": passed,
        "total": total,
        "hosts": hosts_section,
    }


def merge_fleet_dashboard(
    node_reports: Mapping[str, Mapping[str, Any]],
    *,
    target_tag: str = "HEAD",
    target_commit: str = "0" * 40,
) -> dict[str, Any]:
    """Merge per-node patrol reports into a sanitized `mindie-live-patrol/2` fleet dashboard."""
    for raw_alias in node_reports:
        if raw_alias not in _VALID_FLEET_ALIAS_SET:
            raise ValueError(f"Unknown fleet node alias in report: {raw_alias!r}")

    nodes: dict[str, dict[str, Any]] = {}
    os_host_matrix: dict[str, dict[str, Any]] = {}
    dedup_defects: dict[str, dict[str, Any]] = {}

    total_passed = 0
    total_cases = 0
    summary_only_p0 = 0
    summary_only_p1 = 0
    summary_only_p2 = 0

    for alias in VALID_FLEET_ALIASES:
        if alias not in node_reports:
            continue
        cfg = DEFAULT_FLEET_NODES[alias]
        sanitized_report = cast(dict[str, Any], _sanitize_recursive(dict(node_reports[alias])))
        passed, total = _extract_node_counts(sanitized_report)
        total_passed += passed
        total_cases += total

        node_entry = dict(sanitized_report)
        node_entry["node"] = alias
        node_entry.setdefault("os_tag", cfg.os_tag)
        node_entry.setdefault("transport", cfg.transport)
        node_entry.setdefault("preserve_clean_mindie_dir", cfg.preserve_clean_mindie_dir)
        node_entry["passed"] = passed
        node_entry["total"] = total
        nodes[alias] = node_entry

        os_tag = str(node_entry["os_tag"])
        os_host_matrix[os_tag] = _build_os_host_entry(alias, cfg, node_entry, passed, total)

        raw_defects = _collect_node_defects(node_entry)
        if raw_defects:
            for item in raw_defects:
                norm = _normalize_defect_entry(alias, item)
                key = _defect_dedup_key(norm)
                if key in dedup_defects:
                    merged_nodes = sorted(set(dedup_defects[key]["nodes"]) | set(norm["nodes"]))
                    dedup_defects[key]["nodes"] = merged_nodes
                else:
                    dedup_defects[key] = norm
        else:
            raw_summary = node_entry.get("summary")
            if isinstance(raw_summary, Mapping):
                summary_only_p0 += int(raw_summary.get("p0", 0))
                summary_only_p1 += int(raw_summary.get("p1", 0))
                summary_only_p2 += int(raw_summary.get("p2", 0))

    open_defects = list(dedup_defects.values())
    p0_count = sum(1 for d in open_defects if d.get("severity") == "P0") + summary_only_p0
    p1_count = sum(1 for d in open_defects if d.get("severity") == "P1") + summary_only_p1
    p2_count = sum(1 for d in open_defects if d.get("severity") == "P2") + summary_only_p2

    all_passed = total_cases > 0 and total_passed == total_cases
    verdict = "GO" if (p0_count == 0 and p1_count == 0 and all_passed) else "NO_GO"

    dashboard: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_tag": sanitize_text(target_tag),
        "target_commit": sanitize_text(target_commit),
        "fleet_aliases": list(VALID_FLEET_ALIASES),
        "nodes": nodes,
        "os_host_matrix": os_host_matrix,
        "open_defects": open_defects,
        "summary": {
            "nodes_reported": len(nodes),
            "nodes_expected": len(VALID_FLEET_ALIASES),
            "total_passed": total_passed,
            "total_cases": total_cases,
            "p0": p0_count,
            "p1": p1_count,
            "p2": p2_count,
        },
        "go_no_go_verdict": verdict,
    }
    return cast(dict[str, Any], _sanitize_recursive(dashboard))


def _format_notes_cell(raw_notes: Any) -> str:
    """Format node notes for a single-line Markdown table cell."""
    if raw_notes is None:
        return "-"
    if isinstance(raw_notes, list | tuple):
        joined = "; ".join(str(item).strip() for item in raw_notes if str(item).strip())
    else:
        joined = str(raw_notes).strip()
    if not joined:
        return "-"
    return " ".join(joined.splitlines()).replace("|", "\\|")


def render_fleet_markdown(dashboard: Mapping[str, Any]) -> str:
    """Render a sanitized Markdown release dashboard for the 3-client fleet."""
    safe = cast(dict[str, Any], _sanitize_recursive(dict(dashboard)))
    schema_version = str(safe.get("schema_version", SCHEMA_VERSION))
    target_tag = str(safe.get("target_tag", "HEAD"))
    target_commit = str(safe.get("target_commit", ""))
    verdict = str(safe.get("go_no_go_verdict", "NO_GO"))

    summary = safe.get("summary")
    summary_map = summary if isinstance(summary, Mapping) else {}
    total_passed = int(summary_map.get("total_passed", 0))
    total_cases = int(summary_map.get("total_cases", 0))
    p0 = int(summary_map.get("p0", 0))
    p1 = int(summary_map.get("p1", 0))
    p2 = int(summary_map.get("p2", 0))

    raw_nodes = safe.get("nodes")
    nodes_map = raw_nodes if isinstance(raw_nodes, Mapping) else {}

    lines: list[str] = [
        "# MindIE-Agent 3-Client Fleet Patrol Dashboard",
        "",
        f"- **Schema**: `{schema_version}`",
        f"- **Target**: `{target_tag}` (`{target_commit[:12]}`)" if target_commit else f"- **Target**: `{target_tag}`",
        f"- **Verdict**: **{verdict}**",
        f"- **Summary**: `{total_passed}/{total_cases}` passed | `P0={p0}`, `P1={p1}`, `P2={p2}`",
        "",
        "## Fleet Nodes",
        "",
        "| Node | OS | Transport | Passed / Total | Clean `~/.mindie` Guard | Notes |",
        "| --- | --- | --- | :---: | :---: | --- |",
    ]

    note_blocks: list[tuple[str, str]] = []
    for alias in VALID_FLEET_ALIASES:
        cfg = DEFAULT_FLEET_NODES[alias]
        entry = nodes_map.get(alias)
        if isinstance(entry, Mapping):
            os_tag = str(entry.get("os_tag", cfg.os_tag))
            transport = str(entry.get("transport", cfg.transport))
            passed, total = _extract_node_counts(entry)
            if "passed" in entry and "total" in entry:
                passed = int(entry["passed"])
                total = int(entry["total"])
            score = f"{passed}/{total}"
            guard = "enforced" if entry.get("preserve_clean_mindie_dir", cfg.preserve_clean_mindie_dir) else "exempt"
            notes_cell = _format_notes_cell(entry.get("notes"))
            if notes_cell != "-":
                note_blocks.append((alias, notes_cell))
        else:
            os_tag = cfg.os_tag
            transport = cfg.transport
            score = "NOT_REPORTED"
            guard = "enforced" if cfg.preserve_clean_mindie_dir else "exempt"
            notes_cell = "-"
        lines.append(
            f"| `{alias}` | `{os_tag}` | `{transport}` | `{score}` | `{guard}` | {notes_cell} |"
        )

    if note_blocks:
        lines.extend(["", "## Node Notes", ""])
        for alias, note_text in note_blocks:
            lines.append(f"- **`{alias}`**: {note_text}")

    raw_defects = safe.get("open_defects")
    defects_list = raw_defects if isinstance(raw_defects, list | tuple) else []
    lines.extend(["", "## Open Defects", ""])
    if not defects_list:
        lines.append("- None.")
    else:
        for item in defects_list:
            if isinstance(item, Mapping):
                sev = str(item.get("severity", "UNKNOWN"))
                defect_id = str(item.get("defect_id") or item.get("id") or "").strip()
                desc = str(
                    item.get("title") or item.get("summary") or item.get("message") or ""
                ).strip()
                seen_on = item.get("nodes")
                nodes_str = ", ".join(str(n) for n in seen_on) if isinstance(seen_on, list | tuple) else ""
                prefix = f"[{sev}] `{defect_id}`" if defect_id else f"[{sev}]"
                suffix = f" (nodes: {nodes_str})" if nodes_str else ""
                lines.append(f"- {prefix} {desc}{suffix}".rstrip())
            else:
                lines.append(f"- {item}")

    lines.append("")
    return sanitize_text("\n".join(lines))
