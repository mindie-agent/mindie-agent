# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 zero-subprocess host hardware introspection, read-only capacity limits, and A3 dual-Die phy_id normalization.

[Role] Inspects local host CPU/RAM/container/WSL2/Ascend PCI state without spawning subprocesses.
[Invariants]
- Depends only on Tier-0 platform module.
- Zero subprocesses, zero SQLite writes, zero cgroup v2 mutations, zero torch/torch_npu imports.
- capacity_limits returns a pure read-only snapshot.
"""

from __future__ import annotations

import os
import platform as stdlib_platform
import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.core.ascend_env import match_davinci_device, normalize_a3_dual_die_phy_ids
from mindie_agent.core.platform import (
    PlatformKind,
    PlatformProbeError,
    _notify_degraded,
    _read_memory_bytes,
    current_platform,
)

__all__ = (
    "CapacityLimits",
    "HostSpec",
    "capacity_limits",
    "detect_host_spec",
    "normalize_a3_dual_die_phy_ids",
)

NpuArch = Literal["none", "a2", "a3", "a5", "310p", "unknown"]

_PCI_DEVICES_DIR = Path("/sys/bus/pci/devices")
_DEV_DIR = Path("/dev")
_CONTAINER_MARKERS = (Path("/.dockerenv"), Path("/run/.containerenv"))
_PROC_CGROUP_PATH = Path("/proc/1/cgroup")
_HUAWEI_PCI_VENDOR = "0x19e5"
_ASCEND_PCI_DEVICE_MAP: dict[str, NpuArch] = {
    "0xd500": "310p",
    "0xd801": "310p",
    "0xd802": "a2",
    "0xd803": "a3",
    "0xd805": "a5",
}


@dataclass(frozen=True, slots=True)
class HostSpec:
    os_name: PlatformKind
    arch: str
    cpu_count: int
    mem_total_bytes: int
    mem_available_bytes: int
    is_container: bool
    is_wsl2: bool
    hostname: str
    npu_arch: NpuArch = "none"
    phy_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class CapacityLimits:
    """Read-only capacity limits snapshot (never writes SQLite or cgroup v2)."""

    max_workers: int
    max_memory_bytes: int
    ram_circuit_breaker_min_bytes: int
    streaming_threshold_bytes: int = 50 * 1024 * 1024
    control_plane_idle_budget_bytes: int = 128 * 1024 * 1024
    control_plane_hard_cap_bytes: int = 512 * 1024 * 1024


def _normalized_arch() -> str:
    raw = stdlib_platform.machine().strip().lower()
    if raw == "amd64":
        return "x86_64"
    return raw or "unknown"


def _detect_is_container(
    plat: PlatformKind,
    *,
    container_markers: Sequence[Path] | None = None,
    proc_cgroup_path: Path | None = None,
) -> bool:
    if plat not in (PlatformKind.LINUX, PlatformKind.WSL2):
        return False
    markers = _CONTAINER_MARKERS if container_markers is None else container_markers
    cg_path = _PROC_CGROUP_PATH if proc_cgroup_path is None else proc_cgroup_path
    marker_error: OSError | None = None
    for marker in markers:
        try:
            marker.stat()
        except TimeoutError:
            raise
        except FileNotFoundError:
            continue
        except OSError as exc:
            marker_error = exc
        else:
            return True
    try:
        cgroup = cg_path.read_text(encoding="utf-8").lower()
        records = cgroup.splitlines()
        if not records:
            raise ValueError("Empty cgroup record")
        for record in records:
            fields = record.split(":", 2)
            if len(fields) != 3 or not fields[0].isdecimal() or not fields[2].startswith("/"):
                raise ValueError("Malformed cgroup record")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise PlatformProbeError(
            "CONTAINER_PROBE_UNAVAILABLE", f"Cannot read container cgroups: {exc}",
        ) from exc
    if any(token in cgroup for token in ("docker", "kubepods", "containerd", "podman", "lxc")):
        return True
    if marker_error is not None:
        raise PlatformProbeError(
            "CONTAINER_PROBE_UNAVAILABLE", f"Cannot inspect a container marker: {marker_error}",
        ) from marker_error
    return False


def _detect_local_npu(
    plat: PlatformKind,
    *,
    dev_dir: Path | None = None,
    pci_devices_dir: Path | None = None,
) -> tuple[NpuArch, tuple[int, ...]]:
    if plat is not PlatformKind.LINUX:
        return ("none", ())
    eff_dev_dir = _DEV_DIR if dev_dir is None else dev_dir
    eff_pci_dir = _PCI_DEVICES_DIR if pci_devices_dir is None else pci_devices_dir
    phy_ids: list[int] = []
    try:
        with os.scandir(eff_dev_dir) as devices:
            for entry in devices:
                if (phy_id := match_davinci_device(entry.name)) is not None:
                    phy_ids.append(phy_id)
    except TimeoutError:
        raise
    except OSError as exc:
        raise PlatformProbeError(
            "NPU_DEVICE_PROBE_UNAVAILABLE", f"Cannot enumerate {eff_dev_dir}: {exc}",
        ) from exc
    if not phy_ids:
        return ("none", ())
    sorted_ids = tuple(sorted(set(phy_ids)))
    detected_arch: NpuArch = "none"
    pci_err: str | None = None
    try:
        for dev_entry in eff_pci_dir.iterdir():
            vendor_file = dev_entry / "vendor"
            device_file = dev_entry / "device"
            try:
                vendor = vendor_file.read_text(encoding="ascii", errors="ignore").strip().lower()
                if vendor != _HUAWEI_PCI_VENDOR:
                    continue
                device_id = device_file.read_text(encoding="ascii", errors="ignore").strip().lower()
            except TimeoutError:
                raise
            except OSError as exc:
                _notify_degraded("pci_device_read_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue
            if device_id in _ASCEND_PCI_DEVICE_MAP:
                detected_arch = _ASCEND_PCI_DEVICE_MAP[device_id]
                break
    except TimeoutError:
        raise
    except OSError as exc:
        detected_arch = "none"
        pci_err = f"{type(exc).__name__}: {exc}"
    if detected_arch == "none":
        detail = (
            f"sysfs PCI scan failed ({pci_err}); davinci devices present={sorted_ids}"
            if pci_err is not None
            else f"no recognized Ascend PCI ID found in {eff_pci_dir}; davinci devices={sorted_ids}"
        )
        _notify_degraded("npu_arch_undetected", detail)
        return ("unknown", sorted_ids)
    return (detected_arch, sorted_ids)


def detect_host_spec(
    *,
    platform_override: PlatformKind | None = None,
    wsl_interop_path: Path | None = None,
    proc_version_path: Path | None = None,
    meminfo_path: Path | None = None,
    cgroup_path: Path | None = None,
    cgroup_root: Path | None = None,
    container_markers: Sequence[Path] | None = None,
    proc_cgroup_path: Path | None = None,
    dev_dir: Path | None = None,
    pci_devices_dir: Path | None = None,
    hostname_fn: Callable[[], str] | None = None,
) -> HostSpec:
    """Collect a local HostSpec snapshot without spawning subprocesses."""
    plat = (
        current_platform(interop_path=wsl_interop_path, proc_version_path=proc_version_path)
        if platform_override is None
        else platform_override
    )
    total_bytes, avail_bytes = _read_memory_bytes(
        plat,
        meminfo_path=meminfo_path,
        cgroup_path=cgroup_path,
        cgroup_root=cgroup_root,
    )
    cpu_count = os.cpu_count() or 1
    eff_hostname = socket.gethostname if hostname_fn is None else hostname_fn
    try:
        hostname = eff_hostname()
        if not hostname.strip():
            raise ValueError("empty hostname")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise PlatformProbeError(
            "HOST_IDENTITY_UNAVAILABLE", f"Cannot determine the local hostname: {exc}",
        ) from exc
    npu_arch, phy_ids = _detect_local_npu(plat, dev_dir=dev_dir, pci_devices_dir=pci_devices_dir)
    return HostSpec(
        os_name=plat,
        arch=_normalized_arch(),
        cpu_count=max(1, cpu_count),
        mem_total_bytes=total_bytes,
        mem_available_bytes=avail_bytes,
        is_container=_detect_is_container(
            plat,
            container_markers=container_markers,
            proc_cgroup_path=proc_cgroup_path,
        ),
        is_wsl2=plat is PlatformKind.WSL2,
        hostname=hostname,
        npu_arch=npu_arch,
        phy_ids=phy_ids,
    )


def capacity_limits(spec: HostSpec | None = None) -> CapacityLimits:
    """Compute read-only local execution capacity limits from a HostSpec snapshot."""
    resolved = detect_host_spec() if spec is None else spec
    max_workers = max(1, min(resolved.cpu_count, 16))
    hard_cap = 512 * 1024 * 1024
    base_mem = resolved.mem_available_bytes if resolved.mem_available_bytes > 0 else resolved.mem_total_bytes
    max_memory_bytes = max(hard_cap, int(base_mem * 0.5)) if base_mem > 0 else hard_cap
    if resolved.mem_total_bytes > 0:
        max_memory_bytes = min(max_memory_bytes, resolved.mem_total_bytes)
    return CapacityLimits(
        max_workers=max_workers,
        max_memory_bytes=max_memory_bytes,
        ram_circuit_breaker_min_bytes=2 * 1024 * 1024 * 1024,
    )
