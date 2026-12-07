# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Single-trip ~2.5 KiB fleet probe, embedded <=4s HBM 0/0 fallback, 8-way scan, and 30s atomic cache.

[Invariants]
- Single-trip probe script stays <= 3 KiB (~2.4 KiB) with 6 structured sections and embedded parallel
  HBM 0/0 fallback (`<=4s` wall clock, fail-closed, NEVER `|| true`).
- Fleet concurrency capped at PROBE_MAX_CONCURRENCY (8) with hard non-blocking global deadline
  (<= PROBE_GLOBAL_DEADLINE_S = 15s) and cascading CancellationToken.
- Probe cache at $MINDIE_DATA_HOME/state/probe_cache.json (30s TTL) is updated exclusively via
  core.io.atomic_write_text (same-volume mkstemp + fsync + os.replace; never fixed .json.tmp).
[Timeouts & Locks] Per-host timeout <= 12s, global deadline <= 15s, HBM fallback <= 4s; no blocking locks.
[Side-Effect Policy] Remote probe is strictly read-only; local writes only update probe_cache.json.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from mindie_agent.contracts.ascend_identity import detect_chip_family, normalize_soc_name
from mindie_agent.contracts.ascend_smi import (
    SmiMappingObservation,
    parse_npu_smi_mapping,
    parse_npu_smi_topology,
    parse_npu_smi_usages,
)
from mindie_agent.contracts.ascend_topology import (
    is_a3_dual_die_aligned,
    is_contiguous,
    is_power_of_two,
    partition_a3_siblings,
    phy_id_to_card_chip,
)
from mindie_agent.contracts.cann_abi import extract_cann_version_from_text
from mindie_agent.coord.api import (
    EXCLUSIVE_HBM_BUSY_MB,
    PROBE_CACHE_TTL_S,
    PROBE_GLOBAL_DEADLINE_S,
    PROBE_MAX_CONCURRENCY,
    PROBE_PER_HOST_TIMEOUT_S,
    CapacityRecommendation,
    ChipFamily,
    FleetProbeSnapshot,
    HardwareSummary,
    HostProbeResult,
    MachineRecord,
    MountSpec,
    NpuDeviceState,
    NpuProcessInfo,
    RunningContainer,
    redact_canonical_host_id,
)
from mindie_agent.coord.continuation import lazy_cleanup_stale_files, record_coord_event
from mindie_agent.coord.machines import (
    MachinesRegistry,
    MachinesRegistryError,
    expand_host_aliases,
    load_machines,
    upsert_machine,
)
from mindie_agent.coord.npu_smi_parser import (
    HbmFallbackSample,
    parse_df_mounts,
    parse_npu_smi,
    parse_proc_npu_section,
    summarize_hardware,
)
from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    LockContentionError,
    OutcomeState,
    atomic_write_text,
    new_cancellation_token,
    record_degraded,
    resolve_data_home,
)
from mindie_agent.remote.api import RemoteError
from mindie_agent.remote.ssh_pool import run_machine_ssh_command

__all__ = (
    "FLEET_PROBE_SCRIPT",
    "ProbeRunner",
    "default_probe_cache_path",
    "parse_fleet_probe_output",
    "persist_probe_metadata_to_machines",
    "probe_hosts",
    "read_probe_cache_entries",
    "recommend_capacity",
    "run_probe_via_ssh",
)

# Signature: (machine, probe_script, timeout_s, cancel_token) -> (exit_code, stdout, stderr)
ProbeRunner = Callable[[MachineRecord, str, float, CancellationToken], tuple[int, str, str]]

DOCKER_PS_COMMAND = "timeout 5 docker ps --no-trunc --format '{{.ID}}|{{.Names}}|{{.Image}}|{{.Status}}'"

FLEET_PROBE_SCRIPT: str = r"""#!/bin/sh
set +e
echo "===NPU_SMI==="
NPU_OUT=$(timeout 10 npu-smi info 2>&1)
NPU_RC=$?
printf '%s\n' "$NPU_OUT"
echo "===NPU_SMI_RC===$NPU_RC"

ZERO_NIDS=$(printf '%s\n' "$NPU_OUT" | awk -F '|' '
  function tr(s){ gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
  function bus(s){ return s ~ /^([[:xdigit:]]+:[[:xdigit:]]+:[[:xdigit:]]+\.[[:xdigit:]]+|N\/?A)$/ }
  tolower($0) ~ /process (id|name)/ { exit }
  { c2=tr($2); c3=tr($3); c4=tr($4) }
  c2 ~ /^[0-9]+[ \t]+[[:alnum:]_. -]*[[:alpha:]_.-][[:alnum:]_. -]*$/ { split(c2, w, /[ \t]+/); u=w[1] }
  c2 ~ /^[0-9]+$/ && c3 ~ /[[:alpha:]]/ && !bus(c3) { u=c2 }
  (bus(c2) || (c2 ~ /^[0-9]+([ \t]+[0-9]+)?$/ && bus(c3)) || (c2 == "" && c3 == "" && bus(c4))) &&
  /[ \t]0[ \t]*\/[ \t]*0[ \t]*\|[ \t]*$/ { if (u != "" && !seen[u]++) print u }
' | head -n 8)
if [ "$NPU_RC" -eq 0 ] && [ -n "$ZERO_NIDS" ]; then
  TMPD=$(mktemp -d "${TMPDIR:-/tmp}/mindie-hbm-XXXXXX")
  trap 'rm -rf "$TMPD"' EXIT INT TERM
  for nid in $ZERO_NIDS; do
    ( timeout 3 npu-smi info -t usages -i "$nid" >"$TMPD/$nid.out" 2>&1; echo $? >"$TMPD/$nid.rc" ) &
  done
  wait
  echo "===HBM_FALLBACK==="
  for nid in $ZERO_NIDS; do
    rc=$(cat "$TMPD/$nid.rc" 2>/dev/null || echo 125)
    echo "---NPU:$nid RC:$rc---"
    cat "$TMPD/$nid.out" 2>/dev/null
  done
fi

echo "===DOCKER_PS==="
DOCKER_ERR=$(mktemp) || exit 1
DOCKER_PS_COMMAND 2>"$DOCKER_ERR"
echo "===DOCKER_PS_RC===$?"
echo "===DOCKER_PS_STDERR==="
cat "$DOCKER_ERR"
rm -f "$DOCKER_ERR"
echo "===PROC_NPU==="
for pid in $(printf '%s\n' "$NPU_OUT" | awk -F '|' '
  function tr(s){ gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
  tolower($0) ~ /process (id|name)/ { p=1; next }
  p { c2=tr($2); c3=tr($3) }
  p && c3 ~ /^[0-9]+$/ { print c3; next }
  p && NF == 5 && c2 ~ /^[0-9]+[ \t]+[0-9]+$/ { split(c2, a, /[ \t]+/); print a[2] }
' | sort -u | head -n 64); do
  [ -r "/proc/$pid/stat" ] && printf 'PID:%s STAT:%s WCHAN:%s\n' "$pid" "$(cat /proc/$pid/stat 2>/dev/null)" "$(cat /proc/$pid/wchan 2>/dev/null)"
  [ -r "/proc/$pid/cgroup" ] && printf 'PID:%s CGROUP:%s\n' "$pid" "$(head -n 3 /proc/$pid/cgroup 2>/dev/null | tr '\n' ';')"
done
echo "===SYS==="
nproc 2>/dev/null || echo 0
cat /proc/loadavg 2>/dev/null
awk '/^(MemTotal|MemAvailable):/ {print $1, $2}' /proc/meminfo 2>/dev/null
uname -s 2>/dev/null | sed 's/^/OS_FAMILY=/'
echo "===DF==="
timeout 3 df -PT -BG 2>/dev/null | tail -n +2
echo "===TOP_CPU==="
ps -eo pid,pcpu,pmem,user,comm --sort=-pcpu 2>/dev/null | head -n 11
echo "===CANN_INFO==="
A=/usr/local/Ascend
for f in $A/ascend-toolkit/latest/version.cfg $A/cann/*/ascend_toolkit_install.info $A/cann/version.cfg /etc/ascend_install.info; do [ -r "$f" ] && head -n 8 "$f" && break; done
[ -e /dev/davinci_manager ] && [ -d $A/driver/lib64 ] && echo DRIVER_READY=1 || echo DRIVER_READY=0
echo "===NPU_TOPO==="
timeout 2 npu-smi info -t topo 2>/dev/null | head -n 20
""".replace("DOCKER_PS_COMMAND", DOCKER_PS_COMMAND)

_SECTION_MARKER_RE = re.compile(r"^===([A-Z0-9_]+)===(.*)$")
_FALLBACK_HDR_RE = re.compile(r"^---NPU:(\d+)\s+RC:(\d+)---$")
_PROBE_CACHE_VERSION = 2
_SSH_CONNECT_TIMEOUT_MAX_S = 10
_MAX_TRANSIENT_SSH_RETRIES = 1
_TRANSIENT_RETRY_BACKOFF_S = 0.2
_TRANSIENT_RETRY_MIN_REMAINING_S = 1.0
_TRANSIENT_RETRY_CLEANUP_GRACE_S = 0.25
_TRANSIENT_SSH_MARKERS: tuple[str, ...] = (
    "banner exchange",
    "kex_exchange_identification",
    "ssh_exchange_identification",
    "connection timed out",
    "operation timed out",
    "connection reset by peer",
    "connection closed by remote host",
    "broken pipe",
    "ssh probe timed out",
)
_NON_TRANSIENT_SSH_MARKERS: tuple[str, ...] = (
    "permission denied",
    "host key verification failed",
    "could not resolve hostname",
    "no route to host",
    "connection refused",
    "bad port",
)


def _is_transient_ssh_error(rc: int, stderr: str) -> bool:
    """Return True strictly for transient SSH banner/handshake/connect failures safe to retry."""
    if rc not in (124, 255):
        return False
    low = stderr.lower()
    if any(marker in low for marker in _NON_TRANSIENT_SSH_MARKERS):
        return False
    return any(marker in low for marker in _TRANSIENT_SSH_MARKERS)


def _sleep_backoff_interruptible(
    backoff_s: float,
    global_deadline: Deadline,
    cancel_token: CancellationToken,
) -> bool:
    """Sleep up to backoff_s without overshooting global_deadline; returns False if cancelled/expired."""
    wake_at = global_deadline.tighter(Deadline.from_timeout(max(0.0, backoff_s), cleanup_grace_s=0.0))
    while True:
        if cancel_token.is_cancelled:
            return False
        rem = wake_at.remaining_s()
        if rem <= 0.0:
            return not global_deadline.is_expired()
        time.sleep(min(rem, 0.02))


def _utc_now_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def default_probe_cache_path(*, data_home: Path | None = None) -> Path:
    """Return canonical `$MINDIE_DATA_HOME/state/probe_cache.json` path."""
    base = data_home if data_home is not None else resolve_data_home()
    return base / "state" / "probe_cache.json"


def _split_probe_sections(raw_output: str) -> tuple[dict[str, str], int | None]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    npu_rc: int | None = None
    npu_headers = npu_markers = 0

    for line in raw_output.splitlines():
        match = _SECTION_MARKER_RE.match(line.strip())
        if match:
            sec_name = match.group(1)
            trailing = match.group(2).strip()
            if sec_name == "NPU_SMI_RC":
                npu_markers += 1
                if current == "NPU_SMI" and re.fullmatch(r"[0-9]{1,3}", trailing):
                    rc = int(trailing)
                    if rc <= 255:
                        npu_rc = rc
                current = None
                continue
            if sec_name == "NPU_SMI":
                npu_headers += 1
                if trailing:
                    npu_headers += 1
            current = sec_name
            sections.setdefault(current, [])
            if trailing:
                sections[current].append(trailing)
            continue
        if current is not None:
            sections[current].append(line)

    return ({k: "\n".join(v) for k, v in sections.items()}, npu_rc if npu_headers == npu_markers == 1 else None)


def _parse_hbm_fallback_section(text: str) -> dict[int, HbmFallbackSample]:
    samples: dict[int, HbmFallbackSample] = {}
    cur_nid: int | None = None
    cur_rc = 125
    buf: list[str] = []

    def _flush() -> None:
        if cur_nid is not None:
            samples[cur_nid] = HbmFallbackSample(
                npu_id=cur_nid,
                rc=cur_rc,
                stdout="\n".join(buf),
            )

    for line in text.splitlines():
        match = _FALLBACK_HDR_RE.match(line.strip())
        if match:
            _flush()
            cur_nid = int(match.group(1))
            cur_rc = int(match.group(2))
            buf = []
        elif cur_nid is not None:
            buf.append(line)
    _flush()
    return samples


def parse_docker_ps(text: str) -> tuple[RunningContainer, ...]:
    """Decode Docker's formatted running inventory, where a valid empty result has no rows."""
    containers: dict[str, RunningContainer] = {}
    for row in text.splitlines():
        columns = row.split("|")
        if len(columns) != 4 or not all(columns):
            raise ValueError("Docker returned a malformed inventory row")
        container_id, name, image, status = columns
        if not re.fullmatch(r"[0-9a-f]{64}", container_id) or container_id in containers:
            raise ValueError("Docker returned an invalid or duplicate container ID")
        containers[container_id] = RunningContainer(container_id, name, image, status)
    return tuple(containers.values())


def _parse_cann_info_section(text: str) -> tuple[str | None, bool | None]:
    cann_version: str | None = None
    driver_ready: bool | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "DRIVER_READY=1":
            driver_ready = True
            continue
        if line == "DRIVER_READY=0":
            driver_ready = False
            continue
        if cann_version is None:
            cann_version = extract_cann_version_from_text(line)
    return (cann_version, driver_ready)


def _parse_npu_topo_hint(
    text: str,
    *,
    chip_family: ChipFamily,
    die_count: int,
) -> str | None:
    links = {link for row in parse_npu_smi_topology(text) for link in row.links}
    has_hccs_sw = bool(links & {"HCCS_SW", "SUPERPOD"})
    has_ub = "UB" in links
    has_hccs = has_hccs_sw or "HCCS" in links
    has_sio = "SIO" in links
    has_pcie = bool(links & {"PIX", "PHB", "SYS", "PXB", "NODE", "PCI", "PCIE"})

    if chip_family == "A3":
        if has_hccs_sw:
            return "a3_superpod"
        if has_hccs or has_sio:
            return "a3_16p" if die_count >= 16 else "a3_8p"
        if has_pcie:
            return "a3_pcie"
    elif chip_family == "A5":
        if has_ub or has_hccs_sw:
            return "a5_pod"
        if has_hccs:
            return "a5_server"
        if has_pcie:
            return "a5_pcie_16p" if die_count >= 16 else "a5_pcie"
    elif chip_family == "A2":
        if has_hccs:
            return "a2_standard"
        if has_pcie:
            return "a2_pcie"
    else:
        if has_hccs:
            return f"{chip_family.lower()}_hccs"
        if has_pcie:
            return f"{chip_family.lower()}_pcie"
    return None


def _parse_os_family(sections: Mapping[str, str]) -> str | None:
    for sec_key in ("SYS", "CPU_MEM"):
        text = sections.get(sec_key, "")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line.startswith("OS_FAMILY="):
                raw_val = line.split("=", 1)[1].strip().lower()
                if not raw_val:
                    continue
                if raw_val.startswith("linux"):
                    return "linux"
                if raw_val.startswith("darwin"):
                    return "darwin"
                if raw_val.startswith(("windows", "mingw", "msys", "cygwin")):
                    return "windows"
                return raw_val
    return None


def _parse_sys_section(
    text: str,
) -> tuple[int | None, tuple[float, float, float] | None, int | None, int | None]:
    cpu_cores: int | None = None
    load_avg: tuple[float, float, float] | None = None
    mem_total_mb: int | None = None
    mem_avail_mb: int | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("OS_FAMILY="):
            continue
        if line.startswith("CPU_CORES="):
            val_s = line.split("=", 1)[1].strip()
            if val_s.isdigit() and int(val_s) > 0:
                cpu_cores = int(val_s)
            continue
        if line.startswith("MEM_TOTAL_KB="):
            val_s = line.split("=", 1)[1].strip()
            if val_s.isdigit():
                mem_total_mb = int(val_s) // 1024
            continue
        if line.startswith("MEM_AVAIL_KB="):
            val_s = line.split("=", 1)[1].strip()
            if val_s.isdigit():
                mem_avail_mb = int(val_s) // 1024
            continue
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_total_mb = int(parts[1]) // 1024
            continue
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_avail_mb = int(parts[1]) // 1024
            continue
        if cpu_cores is None and line.isdigit():
            val = int(line)
            if val > 0:
                cpu_cores = val
            continue
        if load_avg is None:
            parts = line.split()
            if len(parts) >= 3:
                with contextlib.suppress(ValueError):
                    load_avg = (float(parts[0]), float(parts[1]), float(parts[2]))
    return (cpu_cores, load_avg, mem_total_mb, mem_avail_mb)


def _parse_top_cpu(text: str) -> tuple[str, ...]:
    rows: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper().startswith("PID "):
            continue
        rows.append(line)
        if len(rows) >= 10:
            break
    return tuple(rows)


def _sys_probe_text(sections: Mapping[str, str]) -> str:
    return "\n".join(sections[name] for name in ("SYS", "CPU_MEM") if name in sections)


def parse_fleet_probe_output(
    machine: MachineRecord,
    raw_output: str,
    *,
    latency_ms: int = 0,
    probed_at: str | None = None,
) -> HostProbeResult:
    """Parse 6-section single-trip remote probe output into an honest HostProbeResult."""
    ts_str = probed_at or _utc_now_iso()
    sections, npu_rc = _split_probe_sections(raw_output)

    docker_rc_text = sections.get("DOCKER_PS_RC", "")
    docker_rc = int(docker_rc_text) if re.fullmatch(r"[0-9]{1,3}", docker_rc_text) else None
    docker_stderr = sections.get("DOCKER_PS_STDERR", "")
    docker_error = None
    containers = ()
    if docker_rc != 0 or "DOCKER_PS" not in sections:
        docker_error = "container_list_failed"
    else:
        try:
            containers = parse_docker_ps(sections["DOCKER_PS"])
        except ValueError:
            docker_error = "container_list_failed"
    docker_containers = tuple(container.name for container in containers)
    local_images = tuple(dict.fromkeys(container.image for container in containers))[:32]
    cpu_cores, load_avg, mem_total_mb, mem_avail_mb = _parse_sys_section(_sys_probe_text(sections))
    mounts = parse_df_mounts(sections.get("DF", ""))
    top_cpu = _parse_top_cpu(sections.get("TOP_CPU", ""))
    cann_version, driver_ready = _parse_cann_info_section(sections.get("CANN_INFO", ""))
    topo_text = sections.get("NPU_TOPO", "")

    fallback_samples = _parse_hbm_fallback_section(sections.get("HBM_FALLBACK", ""))
    devices = ()
    error_code = error_message = None
    if npu_rc is None:
        error_code = "npu_smi_invalid_response"
        error_message = "Missing or malformed NPU_SMI section or return-code marker"
    elif npu_rc != 0:
        error_code = "npu_smi_failed"
        err_tail = sections["NPU_SMI"].strip().splitlines()
        error_message = err_tail[-1] if err_tail else f"npu-smi exited with code {npu_rc}"
    else:
        devices = parse_npu_smi(
            sections["NPU_SMI"],
            hbm_fallbacks=fallback_samples,
            proc_inspect=parse_proc_npu_section(sections.get("PROC_NPU", "")),
        )
        if not devices or len({device.phy_id for device in devices}) != len(devices):
            devices = ()
            error_code = "npu_smi_invalid_response"
            error_message = "Successful npu-smi response has missing or duplicate device rows"
    if fallback_samples and any(d.hbm_probe_error is not None for d in devices):
        record_coord_event(
            "probe_hbm_fallback_failure",
            host_alias=machine.alias,
            error_code="hbm_fallback_failed",
            detail=f"Failed HBM fallback on {machine.alias}",
        )

    hardware = summarize_hardware(
        devices,
        cpu_cores=cpu_cores,
        memory_total_mb=mem_total_mb,
        memory_avail_mb=mem_avail_mb,
    ) if error_code is None else None
    topo_hint = _parse_npu_topo_hint(
        topo_text,
        chip_family=(hardware.machine_type if hardware and hardware.machine_type != "unknown"
                     else machine.machine_type),
        die_count=hardware.die_count if hardware else 0,
    ) if hardware is not None else None
    return HostProbeResult(
        alias=machine.alias,
        canonical_host_id=machine.canonical_host_id,
        reachable=True,
        probed_at=ts_str,
        latency_ms=latency_ms,
        hardware=hardware,
        devices=devices,
        containers=docker_containers,
        docker_exit_code=docker_rc,
        docker_stderr=docker_stderr,
        docker_error_code=docker_error,
        mounts=mounts,
        load_avg=load_avg,
        top_cpu_processes=top_cpu,
        hbm_fallback_invoked=bool(fallback_samples),
        error_code=error_code,
        error_message=error_message,
        cann_version=cann_version,
        driver_ready=driver_ready,
        local_images=local_images,
        topology_preset_hint=topo_hint,
        cpu_cores=cpu_cores,
        memory_total_mb=mem_total_mb,
        memory_avail_mb=mem_avail_mb,
    )


def run_probe_via_ssh(
    machine: MachineRecord,
    probe_script: str,
    timeout_s: float,
    cancel_token: CancellationToken,
) -> tuple[int, str, str]:
    """Execute the single-trip read-only probe script over unified SSOT SSH via run_owned."""
    connect_timeout = max(
        1,
        min(int(timeout_s) - 1 if timeout_s >= 2.0 else 1, _SSH_CONNECT_TIMEOUT_MAX_S),
    )
    try:
        outcome = run_machine_ssh_command(
            machine,
            "sh -s",
            connect_timeout_s=float(connect_timeout),
            deadline=Deadline.from_timeout(max(0.1, timeout_s), cleanup_grace_s=0.0),
            stdin_bytes=probe_script.encode("utf-8"),
            max_capture_bytes=2 * 1024 * 1024,
            cancel_token=cancel_token,
        )
    except RemoteError as exc:
        return (127 if exc.code == "ssh_not_found" else 255, "", str(exc))
    stdout = outcome.stdout.decode("utf-8", errors="replace")
    stderr = outcome.stderr.decode("utf-8", errors="replace")
    if outcome.timed_out:
        return (124, stdout, stderr or "ssh probe timed out")
    if outcome.cancelled:
        return (130, stdout, stderr or "ssh probe cancelled")
    rc = 0 if outcome.outcome is OutcomeState.SUCCEEDED else (outcome.exit_code or 1)
    if outcome.stdout_truncated:
        return (1, stdout, "SSH probe output exceeded the capture limit")
    return (rc, stdout, stderr)


def _host_result_to_dict(res: HostProbeResult) -> dict[str, Any]:
    return {
        "alias": res.alias,
        "canonical_host_id": redact_canonical_host_id(res.canonical_host_id, alias=res.alias),
        "reachable": res.reachable,
        "probed_at": res.probed_at,
        "latency_ms": res.latency_ms,
        "cpu_cores": res.cpu_cores,
        "memory_total_mb": res.memory_total_mb,
        "memory_avail_mb": res.memory_avail_mb,
        "hardware": (
            {
                "machine_type": res.hardware.machine_type,
                "soc_name": res.hardware.soc_name,
                "npu_count": res.hardware.npu_count,
                "die_count": res.hardware.die_count,
                "hbm_per_die_mb": res.hardware.hbm_per_die_mb,
                "cpu_cores": res.hardware.cpu_cores,
                "memory_total_mb": res.hardware.memory_total_mb,
                "memory_avail_mb": res.hardware.memory_avail_mb,
            }
            if res.hardware is not None
            else None
        ),
        "devices": [
            {
                "npu_id": d.npu_id,
                "chip_id": d.chip_id,
                "phy_id": d.phy_id,
                "package_id": d.package_id,
                "chip_family": d.chip_family,
                "soc_name": d.soc_name,
                "health": d.health,
                "temp_c": d.temp_c,
                "power_w": d.power_w,
                "thermal_throttle": d.thermal_throttle,
                "aicore_util_pct": d.aicore_util_pct,
                "hbm_used_mb": d.hbm_used_mb,
                "hbm_total_mb": d.hbm_total_mb,
                "vram_free_observed": d.vram_free_observed,
                "hbm_probe_error": d.hbm_probe_error,
                "processes": [
                    {
                        "pid": p.pid,
                        "process_name": p.process_name,
                        "memory_mb": p.memory_mb,
                        "uid": p.uid,
                        "user": p.user,
                        "container_id": p.container_id,
                        "state": p.state,
                        "wchan": p.wchan,
                        "is_uninterruptible_io": p.is_uninterruptible_io,
                    }
                    for p in d.processes
                ],
                "busy_exclusive": d.busy_exclusive,
                "foreign_pids": list(d.foreign_pids),
            }
            for d in res.devices
        ],
        "containers": list(res.containers),
        "docker_exit_code": res.docker_exit_code,
        "docker_stderr": res.docker_stderr,
        "docker_error_code": res.docker_error_code,
        "mounts": [
            {
                "path": m.path,
                "avail_gb": m.avail_gb,
                "total_gb": m.total_gb,
                "fstype": m.fstype,
                "weight_candidate": m.weight_candidate,
            }
            for m in res.mounts
        ],
        "load_avg": list(res.load_avg) if res.load_avg is not None else None,
        "top_cpu_processes": list(res.top_cpu_processes),
        "hbm_fallback_invoked": res.hbm_fallback_invoked,
        "error_code": res.error_code,
        "error_message": res.error_message,
        "cann_version": res.cann_version,
        "driver_ready": res.driver_ready,
        "local_images": list(res.local_images),
        "topology_preset_hint": res.topology_preset_hint,
    }


def _host_result_from_dict(raw: dict[str, Any]) -> HostProbeResult:
    hw_raw = raw.get("hardware")
    hardware = (
        HardwareSummary(
            machine_type=cast(ChipFamily, hw_raw["machine_type"]),
            soc_name=str(hw_raw["soc_name"]),
            npu_count=int(hw_raw["npu_count"]),
            die_count=int(hw_raw["die_count"]),
            hbm_per_die_mb=int(hw_raw["hbm_per_die_mb"]),
            cpu_cores=hw_raw.get("cpu_cores"),
            memory_total_mb=hw_raw.get("memory_total_mb"),
            memory_avail_mb=hw_raw.get("memory_avail_mb"),
        )
        if isinstance(hw_raw, dict)
        else None
    )
    devices = tuple(
        NpuDeviceState(
            npu_id=int(d["npu_id"]),
            chip_id=int(d["chip_id"]),
            phy_id=int(d["phy_id"]),
            package_id=int(d["package_id"]),
            chip_family=cast(ChipFamily, d["chip_family"]),
            soc_name=str(d["soc_name"]),
            health=str(d["health"]),
            temp_c=d.get("temp_c"),
            power_w=d.get("power_w"),
            thermal_throttle=bool(d["thermal_throttle"]),
            aicore_util_pct=d.get("aicore_util_pct"),
            hbm_used_mb=int(d["hbm_used_mb"]),
            hbm_total_mb=int(d["hbm_total_mb"]),
            vram_free_observed=bool(d["vram_free_observed"]),
            hbm_probe_error=d.get("hbm_probe_error"),
            processes=tuple(
                NpuProcessInfo(
                    pid=int(p["pid"]),
                    process_name=str(p["process_name"]),
                    memory_mb=int(p["memory_mb"]),
                    uid=p.get("uid"),
                    user=p.get("user"),
                    container_id=p.get("container_id"),
                    state=str(p.get("state", "")),
                    wchan=str(p.get("wchan", "")),
                    is_uninterruptible_io=bool(p.get("is_uninterruptible_io", False)),
                )
                for p in d.get("processes", [])
            ),
            busy_exclusive=bool(d["busy_exclusive"]),
            foreign_pids=tuple(int(pid) for pid in d.get("foreign_pids", [])),
        )
        for d in raw.get("devices", [])
    )
    mounts = tuple(
        MountSpec(
            path=str(m["path"]),
            avail_gb=float(m["avail_gb"]),
            total_gb=float(m.get("total_gb", 0.0)),
            fstype=str(m.get("fstype", "")),
            weight_candidate=bool(m.get("weight_candidate", False)),
        )
        for m in raw.get("mounts", [])
    )
    load_raw = raw.get("load_avg")
    load_avg = (
        (float(load_raw[0]), float(load_raw[1]), float(load_raw[2]))
        if isinstance(load_raw, list) and len(load_raw) == 3
        else None
    )
    raw_alias = str(raw["alias"])
    raw_cann = raw.get("cann_version")
    raw_drv = raw.get("driver_ready")
    raw_imgs = raw.get("local_images")
    raw_topo = raw.get("topology_preset_hint")
    return HostProbeResult(
        alias=raw_alias,
        canonical_host_id=redact_canonical_host_id(str(raw["canonical_host_id"]), alias=raw_alias),
        reachable=bool(raw["reachable"]),
        probed_at=str(raw["probed_at"]),
        latency_ms=int(raw["latency_ms"]),
        cpu_cores=raw.get("cpu_cores", hardware.cpu_cores if hardware else None),
        memory_total_mb=raw.get("memory_total_mb", hardware.memory_total_mb if hardware else None),
        memory_avail_mb=raw.get("memory_avail_mb", hardware.memory_avail_mb if hardware else None),
        hardware=hardware,
        devices=devices,
        containers=tuple(str(c) for c in raw.get("containers", [])),
        docker_exit_code=raw.get("docker_exit_code"),
        docker_stderr=raw.get("docker_stderr", ""),
        docker_error_code=raw.get("docker_error_code"),
        mounts=mounts,
        load_avg=load_avg,
        top_cpu_processes=tuple(str(t) for t in raw.get("top_cpu_processes", [])),
        hbm_fallback_invoked=bool(raw.get("hbm_fallback_invoked", False)),
        error_code=raw.get("error_code"),
        error_message=raw.get("error_message"),
        cann_version=str(raw_cann).strip() if isinstance(raw_cann, str) and raw_cann.strip() else None,
        driver_ready=raw_drv if isinstance(raw_drv, bool) else None,
        local_images=(
            tuple(str(img).strip() for img in raw_imgs if isinstance(img, str) and img.strip())
            if isinstance(raw_imgs, list)
            else ()
        ),
        topology_preset_hint=(
            str(raw_topo).strip() if isinstance(raw_topo, str) and raw_topo.strip() else None
        ),
    )


def persist_probe_metadata_to_machines(
    results: Sequence[HostProbeResult],
    *,
    registry: MachinesRegistry,
    os_families: Mapping[str, str] | None = None,
    cpu_sections: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Persist observed reachability/hardware/OS/CANN/driver/image/topology probe fields onto MachineRecords."""
    if not registry.path.is_file():
        return ()
    persist_errors: list[str] = []
    for res in results:
        if res.alias not in registry.machines:
            continue
        existing_rec = registry.machines[res.alias]
        patch: dict[str, Any] = {}
        if not res.reachable:
            merged_tags = list(existing_rec.tags)
            if "unreachable" not in {t.strip().lower() for t in merged_tags}:
                merged_tags.append("unreachable")
            patch["reachable"] = False
            patch["probe_error_code"] = res.error_code or "unreachable"
            patch["last_probed_at"] = res.probed_at
            patch["tags"] = merged_tags
            if existing_rec.hardware is not None:
                patch["hardware"] = {"memory_avail_mb": None}
        else:
            patch["reachable"] = True
            patch["probe_error_code"] = res.error_code
            patch["last_probed_at"] = res.probed_at
            if res.hardware is not None and res.error_code is None:
                hw = res.hardware
                hw_dict: dict[str, Any] = {
                    "machine_type": hw.machine_type,
                    "soc_name": hw.soc_name,
                    "npu_count": hw.npu_count,
                    "die_count": hw.die_count,
                    "hbm_per_die_mb": hw.hbm_per_die_mb,
                    "memory_avail_mb": hw.memory_avail_mb,
                }
                if hw.cpu_cores is not None:
                    hw_dict["cpu_cores"] = hw.cpu_cores
                if hw.memory_total_mb is not None:
                    hw_dict["memory_total_mb"] = hw.memory_total_mb
                patch["hardware"] = hw_dict
                if "cpu_observation" in dict(existing_rec.extra_fields):
                    patch["cpu_observation"] = None
                if hw.machine_type != "unknown":
                    patch["machine_type"] = hw.machine_type
                if hw.soc_name:
                    patch["soc_name"] = hw.soc_name
            else:
                # A CPU-only observation must never construct or replace NPU inventory.
                sys_text = cpu_sections.get(res.alias, "") if cpu_sections is not None else ""
                cores, _, total, available = _parse_sys_section(sys_text)
                cpu_patch = {
                    key: value for key, value in (
                        ("cpu_cores", cores), ("memory_total_mb", total), ("memory_avail_mb", available),
                    ) if value is not None
                }
                if existing_rec.hardware is not None:
                    patch["hardware"] = {"memory_avail_mb": available, **cpu_patch}
                elif cpu_patch or "cpu_observation" in dict(existing_rec.extra_fields):
                    patch["cpu_observation"] = {
                        "probed_at": res.probed_at, "cpu_cores": cores,
                        "memory_total_mb": total, "memory_avail_mb": available,
                    }
            base_tags = [t for t in existing_rec.tags if t.strip().lower() != "unreachable"]
            tags_changed = len(base_tags) != len(existing_rec.tags)
            os_family = os_families.get(res.alias) if os_families else None
            if os_family:
                patch["os_family"] = os_family
                os_tag = f"os:{os_family}"
                base_tags = [t for t in base_tags if not t.startswith("os:")]
                base_tags.append(os_tag)
                tags_changed = True
            if tags_changed:
                patch["tags"] = base_tags
            if res.cann_version is not None:
                patch["cann_version"] = res.cann_version
            if res.driver_ready is not None:
                patch["driver_ready"] = res.driver_ready
            if res.local_images:
                existing_imgs = list(existing_rec.local_images)
                merged_imgs: list[str] = list(res.local_images)
                for img in existing_imgs:
                    if img not in merged_imgs and len(merged_imgs) < 32:
                        merged_imgs.append(img)
                patch["local_images"] = merged_imgs
            if res.topology_preset_hint is not None:
                patch["topology_preset_hint"] = res.topology_preset_hint
        try:
            upsert_machine(alias=res.alias, patch=patch, path=registry.path)
        except TimeoutError:
            raise
        except (OSError, LockContentionError, MachinesRegistryError) as exc:
            detail = f"alias={res.alias}: {exc}"
            record_degraded("probe_machines_persist_failed", detail)
            persist_errors.append(detail)
    return tuple(persist_errors)


def _read_probe_cache(cache_path: Path) -> dict[str, Any] | None:
    if not cache_path.is_file():
        return None
    try:
        doc = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        record_degraded("probe_cache_read_failed", f"cache_path={cache_path}: {exc}")
        return None
    if not isinstance(doc, dict) or doc.get("version") != _PROBE_CACHE_VERSION:
        record_degraded("probe_cache_read_failed", f"cache_path={cache_path}: invalid_schema_version")
        return None
    if not isinstance(doc.get("entries"), dict):
        record_degraded("probe_cache_read_failed", f"cache_path={cache_path}: missing_entries_mapping")
        return None
    return doc


def read_probe_cache_entries(
    cache_path: Path | None = None,
) -> tuple[dict[str, tuple[float, HostProbeResult]], tuple[str, ...], tuple[str, ...]]:
    """Read-only probe cache loader returning `(entries_by_alias, persist_errors, read_warnings)`."""
    resolved = cache_path if cache_path is not None else default_probe_cache_path()
    if not resolved.is_file():
        return {}, (), ()
    try:
        doc = json.loads(resolved.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        detail = f"cache_path={resolved}: {exc}"
        record_degraded("probe_cache_read_failed", detail)
        return {}, (), (f"probe_cache_read_failed:{type(exc).__name__}:{exc}",)
    if not isinstance(doc, dict) or doc.get("version") != _PROBE_CACHE_VERSION or not isinstance(doc.get("entries"), dict):
        detail = f"cache_path={resolved}: invalid_probe_cache_schema"
        record_degraded("probe_cache_read_failed", detail)
        return {}, (), ("probe_cache_read_failed:invalid_probe_cache_schema",)

    entries_out: dict[str, tuple[float, HostProbeResult]] = {}
    read_warnings: list[str] = []
    for alias_key, item in doc["entries"].items():
        if not isinstance(item, dict):
            read_warnings.append(f"probe_cache_entry_invalid:{alias_key}")
            continue
        cached_ts = item.get("cached_ts")
        raw_res = item.get("result")
        if not isinstance(cached_ts, (int, float)) or not isinstance(raw_res, dict):
            read_warnings.append(f"probe_cache_entry_invalid:{alias_key}")
            continue
        try:
            parsed_res = _host_result_from_dict(raw_res)
        except (KeyError, TypeError, ValueError) as exc:
            read_warnings.append(f"probe_cache_entry_invalid:{alias_key}:{type(exc).__name__}")
            continue
        entries_out[str(alias_key)] = (float(cached_ts), parsed_res)

    raw_persist_errors = doc.get("persist_errors")
    persist_errors: tuple[str, ...] = (
        tuple(str(err) for err in raw_persist_errors if isinstance(err, str) and err.strip())
        if isinstance(raw_persist_errors, list)
        else ()
    )
    return entries_out, persist_errors, tuple(read_warnings)


def _write_probe_cache(
    cache_path: Path,
    results: Sequence[HostProbeResult],
    now_ts: float,
    *,
    persist_errors: Sequence[str] = (),
) -> None:
    existing = _read_probe_cache(cache_path)
    entries: dict[str, Any] = dict(existing["entries"]) if existing else {}
    for res in results:
        entries[res.alias] = {
            "cached_ts": now_ts,
            "result": _host_result_to_dict(res),
        }
    doc = {
        "version": _PROBE_CACHE_VERSION,
        "updated_at": _utc_now_iso(now_ts),
        "entries": entries,
        "persist_errors": list(persist_errors),
    }
    atomic_write_text(
        cache_path,
        json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n",
        mode=0o600,
    )


_SCOPED_PROCESS = re.compile(
    r"Process id\s*:\s*(\d+)\s+Process name\s*:\s*(.+?)\s+Process memory\(MB\)\s*:\s*(\d+)",
    re.IGNORECASE,
)
_EMPTY_PROCESSES = re.compile(
    r"No (?:running processes found(?: in NPU \d+)?|process(?:es)? found|process(?:es)? in device(?: \d+)?|process is running(?: on device \d+)?)[.!]?",
    re.IGNORECASE,
)


def _scoped_processes(text: str) -> tuple[NpuProcessInfo, ...]:
    processes = []
    empty_observed = False
    for raw in text.splitlines():
        line = raw.strip().strip("|").strip()
        if not line or re.fullmatch(r"[+|= -]+", line):
            continue
        if _EMPTY_PROCESSES.fullmatch(line):
            empty_observed = True
            continue
        if re.fullmatch(r"(?:NPU ID|Chip ID|Chip Count|Process Count)\s*:\s*\d+", line, re.IGNORECASE):
            continue
        process = _SCOPED_PROCESS.fullmatch(line)
        if process is None or int(process[1]) <= 0:
            raise ValueError("Unrecognized scoped process response")
        processes.append(NpuProcessInfo(int(process[1]), process[2], int(process[3])))
    if not processes and not empty_observed:
        raise ValueError("Missing scoped process observation")
    if processes and empty_observed:
        raise ValueError("Conflicting scoped process observations")
    return tuple(processes)


def _scoped_topology_row(text: str, phy: int) -> SmiMappingObservation:
    fields = {
        key.strip().lower(): value.strip()
        for line in text.splitlines() if ":" in line
        for key, value in (line.split(":", 1),)
    }
    npu, chip, physical = (fields.get(key, "") for key in ("npu id", "chip id", "chip physical id"))
    if not (npu.isdecimal() and chip.isdecimal() and physical == str(phy)):
        raise ValueError(f"No driver topology mapping for physical device {phy}")
    return SmiMappingObservation(int(npu), int(chip), phy)


def _parse_scoped_device(
    sections: Mapping[str, str], row: SmiMappingObservation, dual_die: bool,
) -> NpuDeviceState:
    board = sections.get("BOARD", "")
    identity = re.search(r"^[ \t]*Chip Name[ \t]*:[ \t]*([^\r\n]+)", board, re.M | re.I)
    if identity is None:
        raise ValueError(f"Device {row.phy_id} identity is unavailable")
    soc = identity[1].strip()
    sku = re.search(r"^[ \t]*NPU Name[ \t]*:[ \t]*(\S+)", board, re.M | re.I)
    if soc.casefold() == "ascend" and sku:
        soc += sku[1]
    family = detect_chip_family(soc, has_dual_die=dual_die)
    if family == "unknown" and sku:
        family = detect_chip_family(f"{soc}_{sku[1]}", has_dual_die=dual_die)
    if family == "unknown":
        raise ValueError(f"Device {row.phy_id} has unrecognized identity {soc!r}")
    observed = tuple(
        usage for usage in parse_npu_smi_usages(sections.get("USAGES", ""))
        if usage.memory_capacity_mb is not None or usage.hbm_capacity_mb is not None
    )
    if len(observed) != 1 or observed[0].chip_id not in (None, row.chip_id):
        raise ValueError(f"Device {row.phy_id} has missing or ambiguous memory observations")
    (usage,) = observed
    if family == "310P":
        total, used, pct = usage.memory_capacity_mb, usage.memory_used_mb, usage.memory_usage_pct
    else:
        total, used, pct = usage.hbm_capacity_mb, usage.hbm_used_mb, usage.hbm_usage_pct
    if used is None and total and pct is not None and 0 <= pct <= 100:
        used = round(total * pct / 100)
    if not total or used is None or not 0 <= used <= total:
        raise ValueError(f"Device {row.phy_id} HBM is unobserved")
    processes = _scoped_processes(sections.get("PROCESSES", ""))
    return NpuDeviceState(
        npu_id=row.npu_id, chip_id=row.chip_id, phy_id=row.phy_id,
        package_id=phy_id_to_card_chip(row.phy_id)[0] if family == "A3" else row.phy_id,
        chip_family=family, soc_name=normalize_soc_name(soc, hbm_mb=total),
        health="Unknown", temp_c=None, power_w=None, thermal_throttle=False,
        aicore_util_pct=None, hbm_used_mb=used, hbm_total_mb=total,
        vram_free_observed=True, hbm_probe_error=None, processes=processes,
        busy_exclusive=bool(processes) or (family != "A5" and used >= EXCLUSIVE_HBM_BUSY_MB),
        foreign_pids=tuple(sorted({proc.pid for proc in processes})),
    )


def _probe_scoped_devices(
    machine: MachineRecord, runner: ProbeRunner, deadline: Deadline,
    cancel_token: CancellationToken, phy_ids: tuple[int, ...], now_ts: float,
) -> HostProbeResult:
    started = time.monotonic()
    reachable = False
    devices: list[NpuDeviceState] = []
    error_code = error_message = None

    def observe(script: str) -> tuple[int, str, str]:
        if deadline.is_expired() or cancel_token.is_cancelled:
            raise TimeoutError("Scoped probe exceeded the fleet deadline")
        result = runner(machine, script, deadline.remaining_s(), cancel_token)
        if deadline.is_expired() or cancel_token.is_cancelled:
            raise TimeoutError("Scoped probe exceeded the fleet deadline")
        return result

    try:
        rc, output, stderr = observe("echo ===TOPOLOGY===\nexec timeout 4 npu-smi info -m\n")
        sections, _ = _split_probe_sections(output)
        mapping_text = sections.get("TOPOLOGY")
        if mapping_text is None:
            error_code = "probe_ssh_failed"
            error_message = stderr or "SSH did not return a topology response"
        else:
            reachable = True
            mapping_rows = parse_npu_smi_mapping(mapping_text) if rc == 0 else ()
            mapping = {row.phy_id: row for row in mapping_rows}
            if len(mapping) != len(mapping_rows):
                raise ValueError("Driver returned duplicate physical device mappings")
            dual_die = len({row.npu_id for row in mapping_rows}) < len(mapping_rows)
            single_chip_driver = machine.machine_type == "A5" or (
                machine.machine_type == "unknown" and re.search(r"\b(?:Ascend\s*)?950", mapping_text, re.I)
            )
            for phy in phy_ids:
                row = mapping.get(phy)
                if row is None:
                    rc, remap, stderr = observe(f"exec timeout 4 npu-smi info -t phyid-remap -p {phy}\n")
                    if rc:
                        error_code, error_message = "npu_smi_failed", f"Device {phy} topology query failed: {stderr or remap}"
                        break
                    row = _scoped_topology_row(remap, phy)
                selector = f"-i {row.npu_id}"
                if not single_chip_driver or dual_die:
                    selector += f" -c {row.chip_id}"
                script = "set -e\n" + "\n".join(
                    f"echo ==={section}===\ntimeout 4 npu-smi info -t {command} {selector}"
                    for section, command in (("BOARD", "board"), ("USAGES", "usages"), ("PROCESSES", "proc-mem"))
                )
                rc, output, stderr = observe(script)
                if rc:
                    error_code = "probe_ssh_failed" if rc == 255 else "npu_smi_failed"
                    error_message = f"Device {phy} observation exited with code {rc}: {stderr or output}"
                    break
                sections, _ = _split_probe_sections(output)
                devices.append(_parse_scoped_device(sections, row, dual_die))
    except TimeoutError as exc:
        error_code, error_message = "probe_deadline_exceeded", str(exc)
    except ValueError as exc:
        error_code, error_message = "npu_smi_invalid_response", str(exc)

    return HostProbeResult(
        alias=machine.alias, canonical_host_id=machine.canonical_host_id, reachable=reachable,
        probed_at=_utc_now_iso(now_ts), latency_ms=int((time.monotonic() - started) * 1000),
        hardware=summarize_hardware(tuple(devices)) if error_code is None else None, devices=tuple(devices),
        scoped_phy_ids=phy_ids, error_code=error_code, error_message=error_message,
    )


def _probe_single_machine(
    machine: MachineRecord,
    runner: ProbeRunner,
    global_deadline: Deadline,
    cancel_token: CancellationToken,
    now_ts: float,
    *,
    devices: tuple[int, ...] = (),
    effective_deadline_s: float = PROBE_GLOBAL_DEADLINE_S,
    os_families_out: dict[str, str],
    cpu_sections_out: dict[str, str],
) -> HostProbeResult:
    started = time.monotonic()
    remaining = global_deadline.remaining_s(now=started)
    if remaining <= 0.0 or cancel_token.is_cancelled:
        return HostProbeResult(
            alias=machine.alias,
            canonical_host_id=machine.canonical_host_id,
            reachable=False,
            probed_at=_utc_now_iso(now_ts),
            latency_ms=0,
            error_code="probe_deadline_exceeded",
            error_message="Global probe deadline reached before dispatch",
        )

    if devices:
        return _probe_scoped_devices(machine, runner, global_deadline, cancel_token, devices, now_ts)

    min_retry_window = (
        _TRANSIENT_RETRY_MIN_REMAINING_S
        if effective_deadline_s >= 3.0
        else max(0.03, effective_deadline_s * 0.2)
    )
    grace_s = (
        _TRANSIENT_RETRY_CLEANUP_GRACE_S
        if effective_deadline_s >= 3.0
        else min(0.02, effective_deadline_s * 0.1)
    )

    last_rc = 124
    last_stderr = "Host probe timed out"
    last_timed_out_exc = False

    for attempt in range(_MAX_TRANSIENT_SSH_RETRIES + 1):
        rem_now = global_deadline.remaining_s()
        if rem_now <= 0.0 or cancel_token.is_cancelled:
            break
        if attempt == 0:
            per_attempt_timeout = min(PROBE_PER_HOST_TIMEOUT_S, max(0.05, rem_now))
        else:
            usable = rem_now - grace_s
            if usable <= 0.05:
                break
            per_attempt_timeout = min(PROBE_PER_HOST_TIMEOUT_S, usable)

        try:
            rc, stdout, stderr = runner(machine, FLEET_PROBE_SCRIPT, per_attempt_timeout, cancel_token)
            last_timed_out_exc = False
        except TimeoutError:
            last_rc = 124
            last_stderr = "Host probe timed out"
            last_timed_out_exc = True
            if attempt < _MAX_TRANSIENT_SSH_RETRIES and not cancel_token.is_cancelled:
                rem_after = global_deadline.remaining_s()
                backoff_s = min(_TRANSIENT_RETRY_BACKOFF_S, max(0.0, rem_after * 0.1))
                if rem_after - backoff_s - grace_s >= min_retry_window and _sleep_backoff_interruptible(
                    backoff_s, global_deadline, cancel_token
                ):
                    continue
            break
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            return HostProbeResult(
                alias=machine.alias,
                canonical_host_id=machine.canonical_host_id,
                reachable=False,
                probed_at=_utc_now_iso(now_ts),
                latency_ms=elapsed_ms,
                error_code="probe_transport_error",
                error_message=str(exc),
            )

        if rc == 0:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            sections_raw, _ = _split_probe_sections(stdout)
            detected_os = _parse_os_family(sections_raw)
            if detected_os:
                os_families_out[machine.alias] = detected_os
            cpu_sections_out[machine.alias] = _sys_probe_text(sections_raw)
            return parse_fleet_probe_output(
                machine,
                stdout,
                latency_ms=elapsed_ms,
                probed_at=_utc_now_iso(now_ts),
            )

        last_rc = rc
        last_stderr = stderr
        if (
            attempt < _MAX_TRANSIENT_SSH_RETRIES
            and not cancel_token.is_cancelled
            and _is_transient_ssh_error(rc, stderr)
        ):
            rem_after = global_deadline.remaining_s()
            backoff_s = min(_TRANSIENT_RETRY_BACKOFF_S, max(0.0, rem_after * 0.1))
            if rem_after - backoff_s - grace_s >= min_retry_window and _sleep_backoff_interruptible(
                backoff_s, global_deadline, cancel_token
            ):
                continue
        break

    elapsed_ms = int((time.monotonic() - started) * 1000)
    if last_timed_out_exc:
        return HostProbeResult(
            alias=machine.alias,
            canonical_host_id=machine.canonical_host_id,
            reachable=False,
            probed_at=_utc_now_iso(now_ts),
            latency_ms=elapsed_ms,
            error_code="probe_deadline_exceeded",
            error_message="Host probe timed out",
        )
    err_code: Literal["probe_deadline_exceeded", "probe_ssh_failed"] = (
        "probe_deadline_exceeded" if last_rc in (124, 130) else "probe_ssh_failed"
    )
    return HostProbeResult(
        alias=machine.alias,
        canonical_host_id=machine.canonical_host_id,
        reachable=False,
        probed_at=_utc_now_iso(now_ts),
        latency_ms=elapsed_ms,
        error_code=err_code,
        error_message=(last_stderr.strip() or f"remote probe exited with code {last_rc}"),
    )


def probe_hosts(
    hosts: str | Sequence[str] | Sequence[MachineRecord] | None = None,
    *,
    registry: MachinesRegistry | None = None,
    runner: ProbeRunner | None = None,
    refresh: bool = False,
    timeout_s: float = PROBE_GLOBAL_DEADLINE_S,
    cache_path: Path | None = None,
    cache_ttl_s: float = PROBE_CACHE_TTL_S,
    now_fn: Callable[[], float] | None = None,
    devices: Sequence[int] = (),
) -> FleetProbeSnapshot:
    """Concurrently probe target hosts (<=8 workers, <=15s global deadline) with 30s atomic cache."""
    device_scope = tuple(dict.fromkeys(devices))
    if any(type(phy) is not int or phy < 0 for phy in device_scope):
        raise ValueError("Physical device IDs must be nonnegative integers")
    clock = time.time if now_fn is None else now_fn
    now_ts = float(clock())
    resolved_cache = cache_path if cache_path is not None else default_probe_cache_path()

    reg_for_persist: MachinesRegistry | None = None
    if isinstance(hosts, Sequence) and not isinstance(hosts, str) and hosts and isinstance(hosts[0], MachineRecord):
        records = tuple(cast(Sequence[MachineRecord], hosts))
        reg_for_persist = registry
    else:
        reg = registry if registry is not None else load_machines()
        reg_for_persist = reg
        records = expand_host_aliases(cast(str | Sequence[str] | None, hosts), reg)

    if not records:
        return FleetProbeSnapshot(
            probed_at=_utc_now_iso(now_ts),
            from_cache=False,
            cache_age_s=0.0,
            deadline_exceeded=False,
            hosts=(),
        )

    # Fast cache hit path (<1ms)
    if not device_scope and not refresh and cache_ttl_s > 0.0:
        cached_doc = _read_probe_cache(resolved_cache)
        if cached_doc is not None:
            entries = cached_doc["entries"]
            cached_results: list[HostProbeResult] = []
            max_age = 0.0
            all_hit = True
            for rec in records:
                item = entries.get(rec.alias)
                if not isinstance(item, dict):
                    all_hit = False
                    break
                cached_ts = item.get("cached_ts")
                raw_res = item.get("result")
                if not isinstance(cached_ts, (int, float)) or not isinstance(raw_res, dict):
                    all_hit = False
                    break
                age = now_ts - float(cached_ts)
                if age < 0.0 or age > cache_ttl_s:
                    all_hit = False
                    break
                try:
                    parsed_res = _host_result_from_dict(raw_res)
                except (KeyError, TypeError, ValueError):
                    all_hit = False
                    break
                if parsed_res.canonical_host_id != rec.canonical_host_id:
                    all_hit = False
                    break
                max_age = max(max_age, age)
                cached_results.append(parsed_res)
            if all_hit:
                return FleetProbeSnapshot(
                    probed_at=_utc_now_iso(now_ts),
                    from_cache=True,
                    cache_age_s=round(max_age, 3),
                    deadline_exceeded=False,
                    hosts=tuple(cached_results),
                )

    effective_deadline_s = min(max(0.05, float(timeout_s)), PROBE_GLOBAL_DEADLINE_S)
    global_deadline = Deadline.from_timeout(effective_deadline_s, cleanup_grace_s=0.0)
    cancel_token = new_cancellation_token()
    active_runner = run_probe_via_ssh if runner is None else runner

    max_workers = min(PROBE_MAX_CONCURRENCY, len(records))
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="mindie-probe",
    )
    future_to_rec: dict[concurrent.futures.Future[HostProbeResult], MachineRecord] = {}
    deadline_exceeded = False
    results_by_alias: dict[str, HostProbeResult] = {}
    os_families: dict[str, str] = {}
    cpu_sections: dict[str, str] = {}

    try:
        for rec in records:
            fut = pool.submit(
                _probe_single_machine,
                rec,
                active_runner,
                global_deadline,
                cancel_token,
                now_ts,
                devices=device_scope,
                effective_deadline_s=effective_deadline_s,
                os_families_out=os_families,
                cpu_sections_out=cpu_sections,
            )
            future_to_rec[fut] = rec

        wait_budget = global_deadline.remaining_s()
        done, not_done = concurrent.futures.wait(future_to_rec.keys(), timeout=wait_budget)

        for fut in done:
            rec = future_to_rec[fut]
            try:
                results_by_alias[rec.alias] = fut.result()
            except Exception as exc:
                results_by_alias[rec.alias] = HostProbeResult(
                    alias=rec.alias,
                    canonical_host_id=rec.canonical_host_id,
                    reachable=False,
                    probed_at=_utc_now_iso(now_ts),
                    latency_ms=int(effective_deadline_s * 1000),
                    error_code="probe_transport_error",
                    error_message=str(exc),
                )

        if not_done:
            deadline_exceeded = True
            cancel_token.cancel("probe_deadline_exceeded")
            elapsed_ms = int(effective_deadline_s * 1000)
            for fut in not_done:
                fut.cancel()
                rec = future_to_rec[fut]
                results_by_alias[rec.alias] = HostProbeResult(
                    alias=rec.alias,
                    canonical_host_id=rec.canonical_host_id,
                    reachable=False,
                    probed_at=_utc_now_iso(now_ts),
                    latency_ms=elapsed_ms,
                    error_code="probe_deadline_exceeded",
                    error_message=f"Host probe exceeded {effective_deadline_s:.2f}s global deadline",
                )
    finally:
        # Never block on blackhole hosts past global deadline.
        pool.shutdown(wait=not deadline_exceeded, cancel_futures=True)

    ordered = tuple(results_by_alias[rec.alias] for rec in records)
    persist_errors: tuple[str, ...] = ()
    if not device_scope and reg_for_persist is not None:
        persist_errors = persist_probe_metadata_to_machines(
            ordered,
            registry=reg_for_persist,
            os_families=os_families,
            cpu_sections=cpu_sections,
        )
    if not device_scope:
        try:
            _write_probe_cache(resolved_cache, ordered, now_ts, persist_errors=persist_errors)
            lazy_cleanup_stale_files(state_dir=resolved_cache.parent, now=now_ts)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("probe_cache_persist_failed", f"cache_path={resolved_cache}: {exc}")

    return FleetProbeSnapshot(
        probed_at=_utc_now_iso(now_ts),
        from_cache=False,
        cache_age_s=0.0,
        deadline_exceeded=deadline_exceeded,
        hosts=ordered,
    )


def _pick_recommended_pool(
    eligible: Sequence[NpuDeviceState],
    count: int,
    chip_family: ChipFamily,
) -> tuple[tuple[int, ...], bool, bool]:
    """Select preferred contiguous power-of-2 / A3 dual-Die sibling aligned Phy-IDs within one health tier."""
    by_phy = {d.phy_id: d for d in eligible}
    phys = sorted(by_phy.keys())
    if len(phys) < count:
        return ((), False, False)

    # 1. Contiguous aligned power-of-2 block (prefer even-aligned on A3)
    if is_power_of_two(count):
        for start in phys:
            if start % count != 0:
                continue
            block = tuple(range(start, start + count))
            if all(p in by_phy for p in block):
                dual_aligned = chip_family != "A3" or is_a3_dual_die_aligned(block, allow_single=True)
                return (block, True, dual_aligned)

    # 2. A3 dual-Die sibling pairs preference
    if chip_family == "A3":
        pairs, singles = partition_a3_siblings(phys)
        if count == 1 and singles:
            return ((singles[0],), True, True)
        chosen: list[int] = []
        for a, b in pairs:
            if len(chosen) + 2 <= count:
                chosen.extend((a, b))
        for p in singles:
            if len(chosen) < count:
                chosen.append(p)
        for a, b in pairs:
            for p in (a, b):
                if len(chosen) < count and p not in chosen:
                    chosen.append(p)
        chosen.sort()
        chosen_t = tuple(chosen[:count])
        contiguous_pow2 = is_power_of_two(count) and is_contiguous(chosen_t)
        dual_aligned = is_a3_dual_die_aligned(chosen_t)
        return (chosen_t, contiguous_pow2, dual_aligned)

    # 3. Any contiguous run of length `count`
    for idx in range(len(phys) - count + 1):
        window = tuple(phys[idx : idx + count])
        if is_contiguous(window):
            return (window, is_power_of_two(count), True)

    return (tuple(phys[:count]), False, chip_family != "A3")


def _pick_recommended_devices(
    eligible: Sequence[NpuDeviceState],
    count: int,
    chip_family: ChipFamily,
) -> tuple[tuple[int, ...], bool, bool]:
    """Select preferred Phy-IDs prioritizing health tier OK > Warning > Alarm before topology."""
    if len(eligible) < count:
        return ((), False, False)
    chosen: list[int] = []
    for tier in (0, 1, 2):
        rem = count - len(chosen)
        if rem <= 0:
            break
        tier_devs = [d for d in eligible if d.health_tier == tier]
        if not tier_devs:
            continue
        if len(tier_devs) <= rem:
            chosen.extend(d.phy_id for d in tier_devs)
        else:
            picked, _, _ = _pick_recommended_pool(tier_devs, rem, chip_family)
            chosen.extend(picked)
    chosen_t = tuple(sorted(chosen[:count]))
    contiguous_pow2 = is_power_of_two(count) and is_contiguous(chosen_t)
    dual_aligned = chip_family != "A3" or is_a3_dual_die_aligned(chosen_t, allow_single=True)
    return (chosen_t, contiguous_pow2, dual_aligned)


def recommend_capacity(
    snapshot: FleetProbeSnapshot,
    *,
    count: int = 1,
    chip_family: ChipFamily | None = None,
    per_die_hbm_mb: int = 0,
    shared: bool = False,
) -> tuple[CapacityRecommendation, ...]:
    """Rank hosts by chip match, contiguous power-of-2, A3 dual-Die alignment, and free HBM."""
    if count <= 0:
        raise ValueError(f"count must be >= 1, got {count}")

    ranked: list[tuple[tuple[int, int, int, int, int, int, float], CapacityRecommendation]] = []
    for host in snapshot.hosts:
        host_chip: ChipFamily = host.hardware.machine_type if host.hardware else "unknown"
        if not host.reachable or host.error_code is not None:
            reason = host.error_message or host.error_code or "host_unreachable"
            rec = CapacityRecommendation(
                alias=host.alias,
                canonical_host_id=host.canonical_host_id,
                chip_family=host_chip,
                recommended_phy_ids=(),
                ascend_rt_visible_devices="",
                min_free_hbm_mb=0,
                is_contiguous_pow2=False,
                is_dual_die_aligned=False,
                score=0.0,
                shortfall_reason=reason,
            )
            ranked.append(((0, 0, 0, 0, 0, 0, 0.0), rec))
            continue

        eligible: list[NpuDeviceState] = []
        for dev in host.devices:
            if not dev.is_healthy:
                continue
            if shared:
                if dev.can_admit_shared(per_die_hbm_mb):
                    eligible.append(dev)
            else:
                if not dev.busy_exclusive and (
                    per_die_hbm_mb <= 0
                    or (dev.vram_free_observed and dev.hbm_free_mb >= per_die_hbm_mb)
                ):
                    eligible.append(dev)

        chip_match = 1 if (chip_family is None or host_chip == chip_family) else 0
        if len(eligible) < count:
            rec = CapacityRecommendation(
                alias=host.alias,
                canonical_host_id=host.canonical_host_id,
                chip_family=host_chip,
                recommended_phy_ids=(),
                ascend_rt_visible_devices="",
                min_free_hbm_mb=min((d.hbm_free_mb for d in eligible), default=0),
                is_contiguous_pow2=False,
                is_dual_die_aligned=False,
                score=0.0,
                shortfall_reason=f"only {len(eligible)}/{count} eligible dies available",
            )
            ranked.append(((0, chip_match, 0, 0, 0, 0, 0.0), rec))
            continue

        chosen_phys, is_contig_pow2, is_dual_aligned = _pick_recommended_devices(
            eligible, count, host_chip
        )
        by_phy = {d.phy_id: d for d in eligible}
        min_free = min(by_phy[p].hbm_free_mb for p in chosen_phys)
        # Measure fragmentation as number of gaps inside chosen range
        span = (chosen_phys[-1] - chosen_phys[0] + 1) - len(chosen_phys)
        alarm_count = sum(1 for p in chosen_phys if by_phy[p].health_tier >= 2)
        score = (
            (1000.0 if chip_match else 0.0)
            + (200.0 if is_contig_pow2 else 0.0)
            + (100.0 if is_dual_aligned else 0.0)
            + min(min_free / 1024.0, 256.0)
            - float(span * 10)
            - float(alarm_count * 250)
        )
        rec = CapacityRecommendation(
            alias=host.alias,
            canonical_host_id=host.canonical_host_id,
            chip_family=host_chip,
            recommended_phy_ids=chosen_phys,
            ascend_rt_visible_devices=",".join(str(p) for p in chosen_phys),
            min_free_hbm_mb=min_free,
            is_contiguous_pow2=is_contig_pow2,
            is_dual_die_aligned=is_dual_aligned,
            score=round(score, 2),
            shortfall_reason=None if chip_match else f"chip_family={host_chip} != {chip_family}",
        )
        sort_key = (
            1,
            chip_match,
            -alarm_count,
            1 if is_contig_pow2 else 0,
            1 if is_dual_aligned else 0,
            min_free,
            -float(span),
        )
        ranked.append((sort_key, rec))

    ranked.sort(key=lambda pair: (pair[0], pair[1].alias), reverse=True)
    return tuple(rec for _, rec in ranked)
