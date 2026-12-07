# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Single pure-stdlib npu-smi parser SSOT across Ascend A2, A3 dual-Die, A5 (26.2.0+), and 310P.

[Invariants]
- Imports only Python stdlib and mindie_agent.coord.api; zero runtime I/O or subprocess calls.
- Unified exclusive busy threshold is locked at EXCLUSIVE_HBM_BUSY_MB (4096 MB) for A2/A3/310P;
  A5 retains raw firmware HBM without subtraction and decides exclusive busy from errors/processes.
- A3 dual-Die cards (Phy-ID 0..15) ALWAYS parse HBM per Die and NEVER split whole-card totals evenly.
- Unobserved VRAM or failed HBM 0/0 fallback fails closed (vram_free_observed=False, busy_exclusive=True).
[Timeouts & Locks] Pure CPU text parsing (<1ms per host); holds no locks.
[Side-Effect Policy] Strictly pure functional parsing; zero side effects.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from mindie_agent.contracts.ascend_identity import detect_chip_family, normalize_soc_name
from mindie_agent.contracts.ascend_smi import parse_npu_smi_info, parse_npu_smi_usages
from mindie_agent.contracts.ascend_topology import card_chip_to_phy_id, phy_id_to_card_chip
from mindie_agent.coord.api import (
    EXCLUSIVE_AICORE_BUSY_PCT,
    EXCLUSIVE_HBM_BUSY_MB,
    ChipFamily,
    HardwareSummary,
    MountSpec,
    NpuDeviceState,
    NpuProcessInfo,
)

__all__ = (
    "HbmFallbackSample",
    "ProcInspectInfo",
    "detect_chip_family",
    "normalize_soc_name",
    "parse_df_mounts",
    "parse_hbm_usages_output",
    "parse_npu_smi",
    "parse_proc_npu_section",
    "summarize_hardware",
)

_INT_RE = re.compile(r"^\d+$")
_WEIGHT_MOUNT_RE = re.compile(
    r"(?i)/(data|weights?|models?|checkpoints?|ckpt|hub|llm|nas|shared|nfs|storage|cache)\b"
)
_CONTAINER_ID_RE = re.compile(
    r"(?:docker[-/]|containerd[-/]|cri-containerd[-/]|podman[-/]|libpod-)([0-9a-f]{64})"
)
_BARE_HEX64_RE = re.compile(r"/([0-9a-f]{64})(?:[/.]|$)")

_NETWORK_FS_TYPES: frozenset[str] = frozenset(
    {"nfs", "nfs4", "ceph", "lustre", "gpfs", "beegfs", "glusterfs"}
)
_PSEUDO_FS_TYPES: frozenset[str] = frozenset(
    {
        "tmpfs",
        "devtmpfs",
        "overlay",
        "squashfs",
        "proc",
        "sysfs",
        "cgroup",
        "cgroup2",
        "devpts",
        "mqueue",
        "hugetlbfs",
        "debugfs",
        "tracefs",
        "securityfs",
        "pstore",
        "autofs",
        "efivarfs",
        "fusectl",
        "configfs",
        "ramfs",
        "nsfs",
    }
)
_POWER_THROTTLE_FLOOR_W: dict[ChipFamily, float] = {
    "A2": 200.0,
    "A3": 250.0,
    "A5": 300.0,
    "310P": 35.0,
    "unknown": 150.0,
}
_UNHEALTHY_TOKENS: frozenset[str] = frozenset({"warning", "alarm", "critical", "fault", "error", "offline", "fail"})


_DC_SLOTS: dict[str, bool] = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(frozen=True, **_DC_SLOTS)
class ProcInspectInfo:
    """Parsed /proc/<pid> liveness, D-state wchan, and container ID metadata."""

    pid: int
    state: str = ""
    wchan: str = ""
    is_uninterruptible_io: bool = False
    container_id: str | None = None
    uid: int | None = None
    user: str | None = None


@dataclass(frozen=True, **_DC_SLOTS)
class HbmFallbackSample:
    """Result of an embedded `npu-smi info -t usages -i <npu_id>` fallback probe."""

    npu_id: int
    rc: int
    stdout: str


def _parse_proc_pid(token: str) -> int | None:
    cleaned = token.strip()
    return int(cleaned) if _INT_RE.fullmatch(cleaned) else None


def parse_proc_npu_section(text: str) -> dict[int, ProcInspectInfo]:
    """Parse `===PROC_NPU===` /proc/<pid>/stat, /wchan, and /cgroup lines."""
    states: dict[int, tuple[str, str]] = {}
    cgroups: dict[int, str] = {}

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("PID:"):
            continue
        if " STAT:" in stripped and " WCHAN:" in stripped:
            pid_part, rest = stripped[4:].split(" STAT:", 1)
            stat_part, wchan_part = rest.rsplit(" WCHAN:", 1)
            pid = _parse_proc_pid(pid_part)
            if pid is None:
                continue
            state_char = ""
            rparen = stat_part.rfind(")")
            if rparen >= 0:
                fields = stat_part[rparen + 2 :].split()
                if fields:
                    state_char = fields[0]
            wchan = wchan_part.strip()
            if wchan == "0":
                wchan = ""
            states[pid] = (state_char, wchan)
        elif " CGROUP:" in stripped:
            pid_part, cg_part = stripped[4:].split(" CGROUP:", 1)
            pid = _parse_proc_pid(pid_part)
            if pid is None:
                continue
            cid_match = _CONTAINER_ID_RE.search(cg_part) or _BARE_HEX64_RE.search(cg_part)
            if cid_match:
                cgroups[pid] = cid_match.group(1)

    out: dict[int, ProcInspectInfo] = {}
    for pid in sorted(set(states) | set(cgroups)):
        state_char, wchan = states.get(pid, ("", ""))
        out[pid] = ProcInspectInfo(
            pid=pid,
            state=state_char,
            wchan=wchan,
            is_uninterruptible_io=(state_char == "D"),
            container_id=cgroups.get(pid),
        )
    return out


def parse_df_mounts(text: str) -> tuple[MountSpec, ...]:
    """Parse `df -PT -BG` output and heuristically tag model weight storage disks."""
    mounts: list[MountSpec] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        if parts[0].lower() == "filesystem" and parts[1].lower() == "type":
            continue
        fstype = parts[1].strip()
        if fstype.lower() in _PSEUDO_FS_TYPES:
            continue
        total_raw = parts[2].rstrip("GgIiBb")
        avail_raw = parts[4].rstrip("GgIiBb")
        mount_path = " ".join(parts[6:])
        try:
            total_gb = float(total_raw)
            avail_gb = float(avail_raw)
        except ValueError:
            continue
        is_weight = total_gb >= 100.0 and (
            fstype.lower() in _NETWORK_FS_TYPES or bool(_WEIGHT_MOUNT_RE.search(mount_path))
        )
        mounts.append(
            MountSpec(
                path=mount_path,
                avail_gb=avail_gb,
                total_gb=total_gb,
                fstype=fstype,
                weight_candidate=is_weight,
            )
        )
    return tuple(mounts)


def _is_thermal_throttled(
    *,
    chip_family: ChipFamily,
    health: str,
    temp_c: int | None,
    power_w: float | None,
    aicore_util_pct: int | None,
) -> bool:
    if health.strip().lower() in _UNHEALTHY_TOKENS:
        return True
    if temp_c is not None and temp_c >= 85:
        return True
    return bool(
        aicore_util_pct is not None
        and aicore_util_pct >= 50
        and temp_c is not None
        and temp_c >= 80
        and power_w is not None
        and power_w < _POWER_THROTTLE_FLOOR_W[chip_family]
    )


def parse_hbm_usages_output(
    text: str, *, chip_family: ChipFamily = "unknown",
) -> dict[int, tuple[int, int]]:
    """Return per-die memory only when both capacity and usage were observed."""
    observations = parse_npu_smi_usages(text)
    scoped = any(row.chip_id is not None for row in observations)
    result: dict[int, tuple[int, int]] = {}
    for row in observations:
        if row.chip_id is None and (scoped or chip_family == "A3"):
            continue
        total, used, pct = row.hbm_capacity_mb, row.hbm_used_mb, row.hbm_usage_pct
        if not total and chip_family == "310P":
            total, used, pct = row.memory_capacity_mb, row.memory_used_mb, row.memory_usage_pct
        if total is None or total <= 0:
            continue
        if used is None and pct is not None and 0 <= pct <= 100:
            used = round(total * pct / 100)
        if used is not None and 0 <= used <= total:
            result[0 if row.chip_id is None else row.chip_id] = (used, total)
    return result


def parse_npu_smi(
    text: str,
    *,
    hbm_fallbacks: Mapping[int, HbmFallbackSample] | None = None,
    proc_inspect: Mapping[int, ProcInspectInfo] | None = None,
) -> tuple[NpuDeviceState, ...]:
    """Parse `npu-smi info` output into canonical NpuDeviceState records across all 4 chip families."""
    observations = parse_npu_smi_info(text)
    if not observations.devices:
        return ()

    # Generic 910 rows can inherit A3 identity from another card in this table.
    card_widths = Counter(device.npu_id for device in observations.devices)
    has_any_dual_die = any(width > 1 for width in card_widths.values())

    # Group processes by exact (npu_id, chip_id) or phy_id.
    procs_by_npu_chip: dict[tuple[int, int], list[NpuProcessInfo]] = {}
    procs_by_phy: dict[int, list[NpuProcessInfo]] = {}
    inspect_map = proc_inspect or {}
    for rp in observations.processes:
        extra = inspect_map.get(rp.pid)
        info = NpuProcessInfo(
            pid=rp.pid,
            process_name=rp.process_name,
            memory_mb=rp.memory_mb,
            uid=extra.uid if extra else None,
            user=extra.user if extra else None,
            container_id=extra.container_id if extra else None,
            state=extra.state if extra else "",
            wchan=extra.wchan if extra else "",
            is_uninterruptible_io=extra.is_uninterruptible_io if extra else False,
        )
        if rp.phy_id is not None:
            procs_by_phy.setdefault(rp.phy_id, []).append(info)
        else:
            procs_by_npu_chip.setdefault((rp.npu_id, rp.chip_id), []).append(info)

    # Pre-parse HBM 0/0 fallback samples per NPU ID.
    fallback_map = hbm_fallbacks or {}
    devices: list[NpuDeviceState] = []
    for raw in observations.devices:
        chip_family = detect_chip_family(
            raw.soc_name, has_dual_die=has_any_dual_die or raw.has_explicit_phy_id,
        )
        phy_id = raw.phy_id
        if chip_family == "A3" and not raw.has_explicit_phy_id and raw.chip_id < 2:
            phy_id = card_chip_to_phy_id(raw.npu_id, raw.chip_id)
        package_id = phy_id_to_card_chip(phy_id)[0] if chip_family == "A3" else phy_id

        hbm_used = raw.hbm_used_mb
        hbm_total = raw.hbm_total_mb
        hbm_error: str | None = None
        vram_observed = hbm_total is not None and hbm_used is not None and hbm_total > 0 and 0 <= hbm_used <= hbm_total

        if not vram_observed:
            sample = fallback_map.get(raw.npu_id)
            if sample is not None:
                if sample.rc != 0:
                    hbm_error = f"usages_rc_{sample.rc}"
                else:
                    parsed_usages = parse_hbm_usages_output(sample.stdout, chip_family=chip_family)
                    chip_hbm = parsed_usages.get(raw.chip_id)
                    if chip_hbm is not None and chip_hbm[1] > 0:
                        hbm_used, hbm_total = chip_hbm
                        vram_observed = True
                    else:
                        hbm_error = (
                            "usages_missing_per_die_hbm"
                            if chip_family == "A3"
                            else "usages_hbm_unobserved"
                        )

        dev_procs = tuple(
            procs_by_phy.get(phy_id, []) + procs_by_npu_chip.get((raw.npu_id, raw.chip_id), [])
        )
        foreign_pids = tuple(sorted({p.pid for p in dev_procs}))

        if chip_family == "A5":
            # A5 retains ~4.7 GiB static firmware HBM; do not misclassify firmware baseline as busy.
            busy_exclusive = (
                (hbm_error is not None) or (not vram_observed) or (len(dev_procs) > 0)
            )
        else:
            busy_exclusive = (
                (hbm_error is not None)
                or (not vram_observed)
                or (len(dev_procs) > 0)
                or (hbm_used >= EXCLUSIVE_HBM_BUSY_MB)
                or (raw.aicore_util_pct is not None and raw.aicore_util_pct >= EXCLUSIVE_AICORE_BUSY_PCT)
            )

        throttled = _is_thermal_throttled(
            chip_family=chip_family,
            health=raw.health,
            temp_c=raw.temp_c,
            power_w=raw.power_w,
            aicore_util_pct=raw.aicore_util_pct,
        )
        canonical_soc = normalize_soc_name(
            raw.soc_name,
            hbm_mb=hbm_total if vram_observed else None,
        )

        devices.append(
            NpuDeviceState(
                npu_id=raw.npu_id,
                chip_id=raw.chip_id,
                phy_id=phy_id,
                package_id=package_id,
                chip_family=chip_family,
                soc_name=canonical_soc,
                health=raw.health,
                temp_c=raw.temp_c,
                power_w=raw.power_w,
                thermal_throttle=throttled,
                aicore_util_pct=raw.aicore_util_pct,
                hbm_used_mb=hbm_used,
                hbm_total_mb=hbm_total,
                vram_free_observed=vram_observed,
                hbm_probe_error=hbm_error,
                processes=dev_procs,
                busy_exclusive=busy_exclusive,
                foreign_pids=foreign_pids,
            )
        )

    devices.sort(key=lambda d: (d.phy_id, d.npu_id, d.chip_id))
    return tuple(devices)


def summarize_hardware(
    devices: tuple[NpuDeviceState, ...],
    *,
    cpu_cores: int | None = None,
    memory_total_mb: int | None = None,
    memory_avail_mb: int | None = None,
) -> HardwareSummary:
    """Derive a concise HardwareSummary from parsed NpuDeviceState records."""
    chip_family: ChipFamily = "unknown"
    soc_name = ""
    hbm_per_die_mb = 0
    for dev in devices:
        if chip_family == "unknown" and dev.chip_family != "unknown":
            chip_family = dev.chip_family
        if not soc_name and dev.soc_name:
            soc_name = dev.soc_name
        if dev.hbm_total_mb > hbm_per_die_mb:
            hbm_per_die_mb = dev.hbm_total_mb

    package_ids = {d.package_id for d in devices}
    return HardwareSummary(
        machine_type=chip_family,
        soc_name=soc_name,
        npu_count=len(package_ids),
        die_count=len(devices),
        hbm_per_die_mb=hbm_per_die_mb,
        cpu_cores=cpu_cores,
        memory_total_mb=memory_total_mb,
        memory_avail_mb=memory_avail_mb,
    )
