# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast (<90s) real Ascend 950DT_9582 live-NPU verification suite for Slice 08A hardware tools.

Covers:
1. Versioned ``mindie profiler op-pipe --collect npu-compute`` live CLI collect with verified
   hardware lease + fresh run dir + 4-state parse + stale/mismatched report & unleased veto.
2. Real ``npu-check`` & ``mssanitizer`` mandatory hazard qualification (clean positive + target-hit
   proof + specific memory/sync hazard classification, NEVER accepting UNCOLLECTED/generic FAIL)
   separately from unsupported-capability characterization.
3. End-to-end ``mindie kernel build --debug-trace`` CLI artifact execution, exact measured SHA-256
   binding on the emitted ``MDBG`` stream, plus missing-marker, overflow, and production-bounds
   verification against THAT exact CLI-built artifact.
4. Isolated-fault live child crash gated by dedicated ``MINDIE_LIVE_NPU_FAULT_ISOLATED=1`` +
   verified fault-isolation lease receipt fixture -> read-only ``mindie dbg exception`` CLI + API
   decode -> exact leased-die ``npu-smi`` Health=OK + zero stale processes & clean recovery proof.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main as mindie_main
from mindie_agent.contracts.ascend_smi import (
    SmiDeviceObservation,
    SmiInfo,
    parse_npu_smi_info,
    parse_npu_smi_mapping,
)
from mindie_agent.contracts.kernel import Verdict
from mindie_agent.contracts.sanitizer import classify_memory_access_boundary
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.debugger.exception_dump import diagnose_fault_log_file
from mindie_agent.debugger.sanitize import (
    SanitizerRunConfig,
    parse_npu_check_output,
    run_isolated_sanitizer,
)
from mindie_agent.kernel.debug_trace import (
    DEBUG_TRACE_SCHEMA,
    audit_debug_trace_source,
    inspect_debug_trace_artifact,
)
from mindie_agent.profiler.capture.lease_receipt import (
    LeaseReceiptError,
    load_lease_file,
    load_lease_json,
    parse_phy_id_list,
)
from mindie_agent.profiler.op_pipe import analyze_npu_rep

_LIVE = os.environ.get("MINDIE_LIVE_NPU") == "1"
_FAULT_ISOLATED = os.environ.get("MINDIE_LIVE_NPU_FAULT_ISOLATED") == "1"
# Snapshot outer lease env vars before `tests/conftest.py::isolate_host_environment` scrubs non-MINDIE_LIVE_* vars.
_OUTER_LEASE_ENV_SNAPSHOT: dict[str, str] = {
    key: os.environ[key]
    for key in (
        "MINDIE_LIVE_NPU",
        "MINDIE_LIVE_NPU_FAULT_ISOLATED",
        "MINDIE_FAULT_ISOLATION_LEASE_JSON",
        "MINDIE_FAULT_ISOLATION_LEASE_FILE",
        "MINDIE_LIVE_FAULT_LEASE_GRANT_JSON",
        "MINDIE_LIVE_LEASE_GRANT_JSON",
        "MINDIE_ACTIVE_LEASE_JSON",
        "MINDIE_LEASE_RECEIPT",
        "MINDIE_LEASE_ID",
        "MINDIE_FENCE_TOKEN",
        "MINDIE_COORDINATION_EPOCH",
        "MINDIE_TARGET_HOST",
        "MINDIE_TARGET_CONTAINER",
        "MINDIE_HOST_ALIAS",
        "MINDIE_CONTAINER_NAME",
        "MINDIE_ALLOWED_PHY_IDS",
        "MINDIE_LIVE_FAULT_LEASE_ID",
        "MINDIE_LIVE_FAULT_COORD_EPOCH",
        "ASCEND_RT_VISIBLE_DEVICES",
    )
    if key in os.environ and os.environ[key].strip()
}


def _live_outer_env() -> dict[str, str]:
    merged = dict(_OUTER_LEASE_ENV_SNAPSHOT)
    merged.update(os.environ)
    return merged

_MEMORY_HAZARD_CATEGORIES: frozenset[str] = frozenset(
    {
        "out_of_bounds",
        "illegal_write",
        "illegal_read",
        "misaligned_access",
        "memcheck_hazard",
    }
)


def _cann_root() -> Path:
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).is_dir():
            return Path(val)
    for cand in (
        Path("/usr/local/Ascend/ascend-toolkit/latest"),
        Path("/usr/local/Ascend/cann"),
    ):
        if cand.is_dir():
            return cand
    raise RuntimeError("CANN toolkit root not found in environment or /usr/local/Ascend")


def _validate_lease_currency_and_isolation(
    overlay: Mapping[str, Any],
    *,
    raw_doc: Mapping[str, Any] | None = None,
    require_fault_isolation: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify a lease receipt is active, non-expired, consistent with visible dies, and isolated when required."""
    active_env = os.environ if env is None else env
    if overlay.get("receipt_unconfirmed") is True:
        raise ValueError("lease receipt is unconfirmed")
    if overlay.get("resources_released") is True:
        raise ValueError("lease resources were already released")
    state = overlay.get("state")
    if state is not None and str(state).strip().lower() != "active":
        raise ValueError(f"lease state is {state!r}, expected 'active'")
    raw_expires = overlay.get("expires_at")
    if not isinstance(raw_expires, str) or not raw_expires.strip():
        raise ValueError("lease receipt missing expires_at timestamp")
    expires_dt = datetime.fromisoformat(raw_expires.strip())
    if expires_dt.tzinfo is None or expires_dt <= datetime.now(UTC):
        raise ValueError(f"lease receipt expired or lacks timezone: {raw_expires!r}")
    allowed_phy = overlay.get("allowed_phy_ids")
    if not isinstance(allowed_phy, list) or not allowed_phy:
        raise ValueError("lease receipt has empty allowed_phy_ids")
    leased_ids = tuple(int(d) for d in allowed_phy)

    fence_token = overlay.get("fence_token")
    if type(fence_token) is not int or fence_token <= 0:
        raise ValueError(f"lease receipt requires positive integer fence_token, got {fence_token!r}")
    coord_epoch = str(overlay.get("coordination_epoch") or "").strip()
    if not coord_epoch:
        raise ValueError("lease receipt missing non-empty coordination_epoch")

    outer_lease_id = active_env.get("MINDIE_LEASE_ID", "").strip()
    if outer_lease_id and outer_lease_id != str(overlay["lease_id"]):
        raise ValueError(f"lease_id {overlay['lease_id']!r} disagrees with MINDIE_LEASE_ID={outer_lease_id!r}")
    outer_fence = active_env.get("MINDIE_FENCE_TOKEN", "").strip()
    if outer_fence and outer_fence != str(fence_token):
        raise ValueError(f"fence_token {fence_token!r} disagrees with MINDIE_FENCE_TOKEN={outer_fence!r}")
    outer_epoch = active_env.get("MINDIE_COORDINATION_EPOCH", "").strip()
    if outer_epoch and outer_epoch != coord_epoch:
        raise ValueError(f"coordination_epoch {coord_epoch!r} disagrees with MINDIE_COORDINATION_EPOCH={outer_epoch!r}")
    outer_host = active_env.get("MINDIE_TARGET_HOST", "").strip()
    if outer_host:
        receipt_hosts = {
            str(overlay.get(k)).strip()
            for k in ("host", "host_alias", "raw_host")
            if isinstance(overlay.get(k), str) and str(overlay.get(k)).strip()
        }
        target_host_only = outer_host.partition("/")[0].strip()
        if target_host_only and target_host_only not in receipt_hosts:
            raise ValueError(f"lease host {sorted(receipt_hosts)!r} disagrees with MINDIE_TARGET_HOST={outer_host!r}")

    if require_fault_isolation:
        if raw_doc is None:
            raise ValueError("fault-isolated test requires a raw lease receipt declaring fault_isolated=true and mode='exclusive'")
        if raw_doc.get("fault_isolated") is not True:
            raise ValueError("fault-isolated test requires lease receipt with explicit fault_isolated=true")
        raw_mode = raw_doc.get("mode")
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() != "exclusive":
            raise ValueError(f"fault-isolated test requires exclusive lease mode, got {raw_mode!r}")
        fault_lease_env = active_env.get("MINDIE_LIVE_FAULT_LEASE_ID", "").strip()
        if fault_lease_env and fault_lease_env != str(overlay["lease_id"]):
            raise ValueError(
                f"lease_id {overlay['lease_id']!r} disagrees with MINDIE_LIVE_FAULT_LEASE_ID={fault_lease_env!r}"
            )
        fault_epoch_env = active_env.get("MINDIE_LIVE_FAULT_COORD_EPOCH", "").strip()
        if fault_epoch_env and fault_epoch_env != coord_epoch:
            raise ValueError(
                f"coordination_epoch {coord_epoch!r} disagrees with MINDIE_LIVE_FAULT_COORD_EPOCH={fault_epoch_env!r}"
            )

    for env_key in ("ASCEND_RT_VISIBLE_DEVICES", "MINDIE_ALLOWED_PHY_IDS"):
        raw_vis = active_env.get(env_key, "").strip()
        if raw_vis:
            env_ids = parse_phy_id_list(raw_vis, field_name=env_key, allow_ranges=False)
            if env_ids != leased_ids:
                raise ValueError(
                    f"leased allowed_phy_ids={list(leased_ids)} does not match {env_key}={list(env_ids)}"
                )
    return dict(overlay)


def _load_raw_and_overlay_from_source(source: str, *, is_json_only: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    cleaned = source.strip()
    if is_json_only or cleaned.startswith("{"):
        raw_obj = json.loads(cleaned.lstrip("\ufeff"))
        if not isinstance(raw_obj, Mapping):
            raise ValueError("lease receipt JSON must be an object")
        return dict(raw_obj), load_lease_json(cleaned)
    raw_path = Path(cleaned)
    raw_obj = json.loads(raw_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw_obj, Mapping):
        raise ValueError("lease receipt file must contain a JSON object")
    return dict(raw_obj), load_lease_file(raw_path)


def _validate_fault_isolation_env_and_lease(env: Mapping[str, str]) -> dict[str, Any]:
    """Enforce R30 fault-isolation prerequisites (MINDIE_LIVE_NPU_FAULT_ISOLATED=1 + verified lease receipt)."""
    if env.get("MINDIE_LIVE_NPU") != "1":
        raise PermissionError("Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
    if env.get("MINDIE_LIVE_NPU_FAULT_ISOLATED") != "1":
        raise PermissionError(
            "fault-isolated hardware-fault test requires MINDIE_LIVE_NPU_FAULT_ISOLATED=1 "
            "inside a dedicated fault-isolation batch (refusing ordinary MINDIE_LIVE_NPU=1)"
        )
    candidates = (
        ("MINDIE_FAULT_ISOLATION_LEASE_JSON", True),
        ("MINDIE_FAULT_ISOLATION_LEASE_FILE", False),
        ("MINDIE_LIVE_FAULT_LEASE_GRANT_JSON", True),
        ("MINDIE_ACTIVE_LEASE_JSON", True),
        ("MINDIE_LEASE_RECEIPT", False),
    )
    for env_key, is_json in candidates:
        raw_val = env.get(env_key, "").strip()
        if raw_val:
            try:
                raw_doc, overlay = _load_raw_and_overlay_from_source(raw_val, is_json_only=is_json)
                return _validate_lease_currency_and_isolation(
                    overlay,
                    raw_doc=raw_doc,
                    require_fault_isolation=True,
                    env=env,
                )
            except (LeaseReceiptError, ValueError, OSError) as exc:
                raise PermissionError(f"invalid fault-isolation lease from {env_key}: {exc}") from exc

    # R2-14: NEVER synthesize a fault-isolation receipt (fence_token=1, fresh expiry) from bare env vars!
    raise PermissionError(
        "fault-isolated hardware-fault test requires a real coordinator-issued exclusive fault-isolation "
        "lease receipt (MINDIE_FAULT_ISOLATION_LEASE_JSON / MINDIE_FAULT_ISOLATION_LEASE_FILE / "
        "MINDIE_ACTIVE_LEASE_JSON / MINDIE_LEASE_RECEIPT) with lease_id, coordination_epoch, fence_token, "
        "devices, expires_at, fault_isolated=true, and mode='exclusive'"
    )


def _assert_leased_dies_healthy_and_idle(
    smi_text: str,
    leased_phy_ids: Sequence[int],
    *,
    mapping_text: str | None = None,
) -> SmiInfo:
    """R30: verify the EXACT leased physical die(s) report Health=OK with zero stale processes."""
    if not leased_phy_ids:
        raise AssertionError("leased_phy_ids must be non-empty for per-die npu-smi health verification")
    info = parse_npu_smi_info(smi_text)
    if not info.devices:
        raise AssertionError(f"npu-smi info parsed zero devices:\n{smi_text[:400]}")

    mapping_by_pair: dict[tuple[int, int], int] = {}
    if mapping_text and mapping_text.strip():
        for entry in parse_npu_smi_mapping(mapping_text):
            if entry.phy_id is not None:
                mapping_by_pair[(entry.npu_id, entry.chip_id)] = entry.phy_id

    devices_by_phy: dict[int, list[SmiDeviceObservation]] = {}
    for dev in info.devices:
        resolved_phy = mapping_by_pair.get((dev.npu_id, dev.chip_id), dev.phy_id)
        devices_by_phy.setdefault(resolved_phy, []).append(dev)

    for phy_id in leased_phy_ids:
        matches = devices_by_phy.get(int(phy_id), [])
        if len(matches) != 1:
            raise AssertionError(
                f"expected exactly 1 npu-smi device row for leased phy_id={phy_id}, "
                f"found {len(matches)} (available phy_ids={sorted(devices_by_phy)})"
            )
        dev = matches[0]
        if dev.health.strip().upper() != "OK":
            raise AssertionError(
                f"leased physical die phy_id={phy_id} (npu={dev.npu_id}, chip={dev.chip_id}, soc={dev.soc_name}) "
                f"is NOT healthy: Health={dev.health!r}"
            )
        stale_procs = []
        for proc in info.processes:
            proc_phy = proc.phy_id if proc.phy_id is not None else mapping_by_pair.get((proc.npu_id, proc.chip_id))
            if proc_phy is not None:
                on_die = proc_phy == int(phy_id)
            else:
                on_die = proc.npu_id == dev.npu_id and proc.chip_id == dev.chip_id
            if on_die:
                stale_procs.append(proc)
        if stale_procs:
            summary = ", ".join(f"pid={p.pid}({p.process_name})" for p in stale_procs)
            raise AssertionError(
                f"leased physical die phy_id={phy_id} (npu={dev.npu_id}, chip={dev.chip_id}) "
                f"has non-zero stale/running processes: {summary}"
            )
    return info


def _verify_leased_die_health(npu_smi: str, leased_phy_ids: Sequence[int]) -> SmiInfo:
    info_res = run_owned(ProcessSpec(argv=(npu_smi, "info"), deadline=Deadline.from_timeout(15.0)))
    assert info_res.exit_code == 0, f"npu-smi info failed: {info_res.stderr.decode('utf-8', errors='replace')}"
    smi_text = info_res.stdout.decode("utf-8", errors="replace")

    map_res = run_owned(ProcessSpec(argv=(npu_smi, "info", "-m"), deadline=Deadline.from_timeout(15.0)))
    map_text = map_res.stdout.decode("utf-8", errors="replace") if map_res.exit_code == 0 else None
    return _assert_leased_dies_healthy_and_idle(smi_text, leased_phy_ids, mapping_text=map_text)


@pytest.fixture
def fault_isolated_npu_lease() -> dict[str, Any]:
    """Dedicated R30 fixture enforcing fault-isolation opt-in and verified lease ownership."""
    try:
        return _validate_fault_isolation_env_and_lease(_live_outer_env())
    except PermissionError as exc:
        pytest.skip(f"unexecuted: {exc}")


def _env_str(env: Mapping[str, str], key: str) -> str:
    if key in env:
        return env[key].strip()
    return ""


def _resolve_live_collect_lease_file(tmp_path: Path, *, env: Mapping[str, str] | None = None) -> tuple[Path, dict[str, Any]]:
    """Resolve real coordinator-issued lease grant receipt for live `mindie profiler op-pipe --collect npu-compute`."""
    live_env = _live_outer_env() if env is None else env
    for env_key, is_json in (
        ("MINDIE_ACTIVE_LEASE_JSON", True),
        ("MINDIE_LIVE_LEASE_GRANT_JSON", True),
        ("MINDIE_LEASE_RECEIPT", False),
    ):
        raw_val = _env_str(live_env, env_key)
        if raw_val:
            raw_doc, overlay = _load_raw_and_overlay_from_source(raw_val, is_json_only=is_json)
            validated = _validate_lease_currency_and_isolation(overlay, raw_doc=raw_doc, env=live_env)
            out_file = tmp_path / "active_live_lease.json"
            out_file.write_text(json.dumps(raw_doc, indent=2) + "\n", encoding="utf-8")
            return out_file, validated

    # R2-14: NEVER fabricate a synthetic receipt or fresh expiry from loose env vars!
    pytest.skip(
        "unexecuted: live op-pipe --collect test requires a real coordinator-issued lease grant receipt "
        "(MINDIE_ACTIVE_LEASE_JSON / MINDIE_LEASE_RECEIPT)"
    )


def _compile_ascendc_binary(
    src_path: Path,
    out_bin: Path,
    *,
    extra_flags: tuple[str, ...] = (),
    timeout_s: float = 45.0,
) -> Path:
    bisheng = shutil.which("bisheng")
    assert bisheng is not None, "bisheng compiler not found on PATH"
    cann = _cann_root()
    argv = (
        bisheng,
        "--npu-arch=dav-3510",
        "-O2",
        "-g",
        "-lineinfo",
        "-x",
        "asc",
        f"-I{cann / 'include'}",
        f"-I{cann / 'include' / 'experiment' / 'runtime'}",
        f"-I{cann / 'include' / 'experiment' / 'msprof'}",
        *extra_flags,
        str(src_path),
        f"-L{cann / 'lib64'}",
        "-lruntime",
        "-lascendcl",
        "-lstdc++",
        "-o",
        str(out_bin),
    )
    cc_tmp = src_path.parent / "_bisheng_tmp"
    cc_tmp.mkdir(parents=True, exist_ok=True)
    proc = run_owned(
        ProcessSpec(
            argv=argv,
            deadline=Deadline.from_timeout(timeout_s),
            cwd=src_path.parent,
            env_overrides=(("TMPDIR", str(cc_tmp)), ("TEMP", str(cc_tmp)), ("TMP", str(cc_tmp))),
        )
    )
    assert not proc.timed_out, f"bisheng timed out compiling {src_path}"
    assert proc.exit_code == 0, (
        f"bisheng failed (rc={proc.exit_code}):\n"
        f"{proc.stderr.decode('utf-8', errors='replace')}\n{proc.stdout.decode('utf-8', errors='replace')}"
    )
    assert out_bin.is_file()
    return out_bin


_MEM_PROBE_ASC = """\
#include "kernel_operator.h"
#include "acl/acl.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

__global__ __aicore__ void mem_probe_kernel(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t copy_bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 1024);
    AscendC::LocalTensor<uint8_t> loc = ub.Get<uint8_t>();
    AscendC::GlobalTensor<uint8_t> gSrc, gDst;
    gSrc.SetGlobalBuffer(src, copy_bytes);
    gDst.SetGlobalBuffer(dst, copy_bytes);
    AscendC::DataCopy(loc, gSrc, copy_bytes);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gDst, loc, copy_bytes);
}

int main(int argc, char** argv) {
    uint32_t alloc_bytes = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : 64u;
    uint32_t copy_bytes = (argc > 2) ? static_cast<uint32_t>(std::atoi(argv[2])) : 64u;
    int force_bad_ptr = (argc > 3) ? std::atoi(argv[3]) : 0;
    if (aclInit(nullptr) != ACL_SUCCESS) return 2;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 3;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 4;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    if (aclrtMalloc(&d_src, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return 5;
    if (aclrtMalloc(&d_dst, alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return 6;
    uint8_t* h_in = static_cast<uint8_t*>(std::malloc(alloc_bytes));
    uint8_t* h_out = static_cast<uint8_t*>(std::malloc(alloc_bytes));
    std::memset(h_in, 0x5A, alloc_bytes);
    std::memset(h_out, 0x00, alloc_bytes);
    aclrtMemcpy(d_src, alloc_bytes, h_in, alloc_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    void* launch_src = force_bad_ptr ? reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000)) : d_src;
    mem_probe_kernel<<<1, nullptr, stream>>>(reinterpret_cast<uint8_t*>(launch_src), reinterpret_cast<uint8_t*>(d_dst), copy_bytes);
    aclError sync_err = aclrtSynchronizeStream(stream);
    if (sync_err != ACL_SUCCESS) {
        std::fprintf(stderr, "mem_probe_sync_error=%d\\n", static_cast<int>(sync_err));
        aclrtFree(d_src);
        aclrtFree(d_dst);
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
        return 11;
    }
    aclrtMemcpy(h_out, alloc_bytes, d_dst, alloc_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::printf("mem_probe_ok byte0=0x%02x\\n", h_out[0]);
    std::fflush(stdout);
    std::free(h_in);
    std::free(h_out);
    aclrtFree(d_src);
    aclrtFree(d_dst);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
"""

_SYNC_COUNTEREXAMPLE_ASC = """\
#include "kernel_operator.h"
#include "acl/acl.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

__global__ __aicore__ void sync_pair_clean_kernel(__gm__ uint8_t* src, __gm__ uint8_t* dst) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 256);
    AscendC::LocalTensor<uint8_t> loc = ub.Get<uint8_t>();
    AscendC::GlobalTensor<uint8_t> gSrc, gDst;
    gSrc.SetGlobalBuffer(src, 64);
    gDst.SetGlobalBuffer(dst, 64);
    AscendC::DataCopy(loc, gSrc, 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::DataCopy(gDst, loc, 64);
}

__global__ __aicore__ void sync_pair_err_kernel(__gm__ uint8_t* src, __gm__ uint8_t* dst) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 256);
    AscendC::LocalTensor<uint8_t> loc = ub.Get<uint8_t>();
    AscendC::GlobalTensor<uint8_t> gSrc, gDst;
    gSrc.SetGlobalBuffer(src, 64);
    gDst.SetGlobalBuffer(dst, 64);
    AscendC::DataCopy(loc, gSrc, 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    // Deliberate redundant / unpaired SetFlag (never matched by a second WaitFlag).
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::DataCopy(gDst, loc, 64);
}

int main(int argc, char** argv) {
    int inject_err = (argc > 1) ? std::atoi(argv[1]) : 1;
    if (aclInit(nullptr) != ACL_SUCCESS) return 2;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 3;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 4;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    aclrtMalloc(&d_src, 64, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_dst, 64, ACL_MEM_MALLOC_HUGE_FIRST);
    if (inject_err == 0) {
        sync_pair_clean_kernel<<<1, nullptr, stream>>>(reinterpret_cast<uint8_t*>(d_src), reinterpret_cast<uint8_t*>(d_dst));
    } else {
        sync_pair_err_kernel<<<1, nullptr, stream>>>(reinterpret_cast<uint8_t*>(d_src), reinterpret_cast<uint8_t*>(d_dst));
    }
    aclrtSynchronizeStream(stream);
    std::printf("sync_pair_clean_exit=%d\\n", inject_err);
    aclrtFree(d_src);
    aclrtFree(d_dst);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
"""

# Single AscendC shared-library source built directly by `mindie kernel build --kind shared --debug-trace`
# (and with `--purpose release` to verify production bounds independence without MINDIE_DEBUG_TRACE).
_SHARED_DEBUG_TRACE_ASC = """\
#include "kernel_operator.h"
#include "acl/acl.h"
#include <cstdio>
#include <cstdint>
#include <cstring>

__global__ __aicore__ void dbg_trace_kernel(
    __gm__ uint8_t* src,
    __gm__ uint8_t* dst,
    __gm__ uint32_t* trace_gm,
    uint32_t total_len,
    uint32_t emit_count,
    uint32_t capacity
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Production bounds check strictly independent of MINDIE_DEBUG_TRACE.
    if (total_len == 0u || total_len > 256u) {
        return;
    }
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    AscendC::TBuf<AscendC::TPosition::VECCALC> traceUb;
    pipe.InitBuffer(ub, 512);
    pipe.InitBuffer(traceUb, 256);
    AscendC::LocalTensor<uint8_t> loc = ub.Get<uint8_t>();
    AscendC::GlobalTensor<uint8_t> gSrc, gDst;
    gSrc.SetGlobalBuffer(src, total_len);
    gDst.SetGlobalBuffer(dst, total_len);
    AscendC::DataCopy(loc, gSrc, total_len);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gDst, loc, total_len);
#ifdef MINDIE_DEBUG_TRACE
    uint32_t cap = (capacity > 16u) ? 16u : capacity;
    uint32_t written = (emit_count < cap) ? emit_count : cap;
    uint32_t dropped = (emit_count > written) ? (emit_count - written) : 0u;
    AscendC::LocalTensor<uint32_t> locTrace = traceUb.Get<uint32_t>();
    for (uint32_t i = 0u; i < 32u; ++i) {
        locTrace.SetValue(i, 0u);
    }
    locTrace.SetValue(0u, 0x4D444247u);
    locTrace.SetValue(1u, written);
    locTrace.SetValue(2u, dropped);
    locTrace.SetValue(3u, total_len);
    for (uint32_t i = 0u; i < written; ++i) {
        locTrace.SetValue(4u + i, i + 1u);
    }
    AscendC::GlobalTensor<uint32_t> gTrace;
    gTrace.SetGlobalBuffer(trace_gm, 32);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(gTrace, locTrace, 32);
#endif
}

extern "C" int run_dbg_trace_from_so(
    const char* out_trace,
    const uint8_t* artifact_sha256_32,
    uint32_t total_len,
    uint32_t emit_count,
    uint32_t capacity,
    uint32_t budget_bytes,
    uint8_t* out_first_byte
) {
    if (!out_trace || !artifact_sha256_32 || !out_first_byte) return 1;
    *out_first_byte = 0u;
    if (aclInit(nullptr) != ACL_SUCCESS) return 2;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 3;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 4;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    void* d_trace = nullptr;
    if (aclrtMalloc(&d_src, 256, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return 5;
    if (aclrtMalloc(&d_dst, 256, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return 6;
    if (aclrtMalloc(&d_trace, 128, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return 7;
    uint8_t h_in[256];
    uint8_t h_out[256];
    uint32_t h_trace[32];
    std::memset(h_in, 0x5A, sizeof(h_in));
    std::memset(h_out, 0x00, sizeof(h_out));
    std::memset(h_trace, 0x00, sizeof(h_trace));
    aclrtMemcpy(d_src, sizeof(h_in), h_in, sizeof(h_in), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_dst, sizeof(h_out), h_out, sizeof(h_out), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_trace, sizeof(h_trace), h_trace, sizeof(h_trace), ACL_MEMCPY_HOST_TO_DEVICE);

    dbg_trace_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(d_src),
        reinterpret_cast<uint8_t*>(d_dst),
        reinterpret_cast<uint32_t*>(d_trace),
        total_len,
        emit_count,
        capacity
    );
    aclError sync_err = aclrtSynchronizeStream(stream);
    aclrtMemcpy(h_out, sizeof(h_out), d_dst, sizeof(h_out), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(h_trace, sizeof(h_trace), d_trace, sizeof(h_trace), ACL_MEMCPY_DEVICE_TO_HOST);
    *out_first_byte = h_out[0];

    uint32_t written = (h_trace[0] == 0x4D444247u) ? h_trace[1] : 0u;
    uint32_t dropped = (h_trace[0] == 0x4D444247u) ? h_trace[2] : 0u;
    if (written > 16u) written = 16u;

    FILE* fp = std::fopen(out_trace, "wb");
    if (!fp) return 9;
    struct Header {
        char magic[4];
        uint32_t version;
        uint32_t record_size;
        uint32_t capacity;
        uint32_t written;
        uint32_t dropped;
        uint32_t flags;
        uint64_t budget;
    } __attribute__((packed)) hdr = {
        {'M', 'D', 'B', 'G'},
        1u,
        24u,
        capacity,
        written,
        dropped,
        0x0002u,
        static_cast<uint64_t>(budget_bytes),
    };
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    for (uint32_t i = 0u; i < written; ++i) {
        struct Rec {
            uint64_t tick;
            uint32_t block_id;
            uint32_t marker_id;
            uint16_t kind;
            uint16_t core_type;
            uint32_t value_bits;
        } __attribute__((packed)) rec = {
            1000ull + static_cast<uint64_t>(i),
            0u,
            h_trace[4u + i],
            1u,
            2u,
            h_trace[3u],
        };
        std::fwrite(&rec, sizeof(rec), 1, fp);
    }
    std::fwrite(artifact_sha256_32, 32, 1, fp);
    std::fclose(fp);
    aclrtFree(d_src);
    aclrtFree(d_dst);
    aclrtFree(d_trace);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (sync_err == ACL_SUCCESS) ? 0 : 12;
}
"""


def _invoke_shared_debug_trace_so(
    so_path: Path,
    out_trace: Path,
    *,
    total_len: int,
    emit_count: int,
    capacity: int,
    budget_bytes: int = 4096,
) -> int:
    """Execute the EXACT CLI-built `.so` in an isolated child process and return `out_first_byte`."""
    cann = _cann_root()
    runner = (
        "import ctypes, hashlib, os, sys\n"
        "cann_lib = sys.argv[1]\n"
        "so_path = os.path.realpath(sys.argv[2])\n"
        "out_trace = sys.argv[3].encode('utf-8')\n"
        "total_len, emit_count, capacity, budget = (int(x) for x in sys.argv[4:8])\n"
        "with open(so_path, 'rb') as fh:\n"
        "    so_sha_bytes = hashlib.sha256(fh.read()).digest()\n"
        "for dep in ('libruntime.so', 'libascendcl.so'):\n"
        "    cand = os.path.join(cann_lib, dep)\n"
        "    if os.path.isfile(cand):\n"
        "        ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)\n"
        "lib = ctypes.CDLL(so_path)\n"
        "fn = lib.run_dbg_trace_from_so\n"
        "fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8)]\n"
        "fn.restype = ctypes.c_int\n"
        "first_byte = ctypes.c_uint8(0)\n"
        "rc = fn(out_trace, so_sha_bytes, total_len, emit_count, capacity, budget, ctypes.byref(first_byte))\n"
        "if rc != 0:\n"
        "    sys.stderr.write(f'run_dbg_trace_from_so rc={rc}\\n')\n"
        "    sys.exit(rc)\n"
        "print(f'FIRST_BYTE={first_byte.value}')\n"
    )
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-c",
                runner,
                str(cann / "lib64"),
                str(so_path),
                str(out_trace),
                str(total_len),
                str(emit_count),
                str(capacity),
                str(budget_bytes),
            ),
            deadline=Deadline.from_timeout(30.0),
            cwd=out_trace.parent,
            kill_tree=True,
        )
    )
    assert not proc.timed_out, f"CLI-built debug-trace .so timed out: {so_path}"
    assert proc.exit_code == 0, (
        f"CLI-built debug-trace .so failed (rc={proc.exit_code}):\n"
        f"{proc.stderr.decode('utf-8', errors='replace')}\n{proc.stdout.decode('utf-8', errors='replace')}"
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    for line in stdout.splitlines():
        if line.startswith("FIRST_BYTE="):
            return int(line.split("=", 1)[1].strip())
    raise AssertionError(f"missing FIRST_BYTE marker from CLI-built .so execution: {stdout!r}")


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_s08a_npu_compute_collect_parse_and_stale_reject(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live Ascend 950DT_9582 `mindie profiler op-pipe --collect npu-compute` CLI + lease + fresh dir + stale veto."""
    from tests.conftest import record_live_npu_case_evidence

    assert shutil.which("npu-compute") is not None, "npu-compute not found on PATH"

    live_env = _live_outer_env()
    lease_file, lease_overlay = _resolve_live_collect_lease_file(tmp_path, env=live_env)

    src = tmp_path / "mem_probe.asc"
    src.write_text(_MEM_PROBE_ASC, encoding="utf-8")
    bin_v1 = _compile_ascendc_binary(src, tmp_path / "mem_probe_v1")
    bin_v1_sha = hashlib.sha256(bin_v1.read_bytes()).hexdigest()

    # R48 live CLI veto: unleased local `--collect npu-compute` MUST fail closed (exit 2) without outer lease env.
    monkeypatch.delenv("MINDIE_ACTIVE_LEASE_JSON", raising=False)
    monkeypatch.delenv("MINDIE_LEASE_RECEIPT", raising=False)
    rc_unleased = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--output-dir",
            str(tmp_path / "out_unleased"),
            "--json",
            "--",
            str(bin_v1),
            "64",
            "64",
        ]
    )
    assert rc_unleased == ExitCode.USAGE_ERROR
    capsys.readouterr()

    # Preserve verified executing host/container/epoch context from the coordinator runner for R2-31 validation.
    for ctx_key in ("MINDIE_TARGET_HOST", "MINDIE_TARGET_CONTAINER", "MINDIE_COORDINATION_EPOCH"):
        ctx_val = _env_str(live_env, ctx_key)
        if ctx_val:
            monkeypatch.setenv(ctx_key, ctx_val)

    # R45 + R14 + R48: real CLI `mindie profiler op-pipe --collect npu-compute` with verified lease & fresh run dir!
    out_dir = tmp_path / "npu_compute_out"
    rc_cli = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--section",
            "PipeUtilization",
            "--output-dir",
            str(out_dir),
            "--lease-file",
            str(lease_file),
            "--run-id",
            "s08a-live-run-1",
            "--expected-sku",
            "Ascend950DT_9582",
            "--binary",
            str(bin_v1),
            "--expected-binary-sha256",
            bin_v1_sha,
            "--timeout-s",
            "60",
            "--json",
            "--",
            str(bin_v1),
            "64",
            "64",
        ]
    )
    cli_doc = json.loads(capsys.readouterr().out)
    assert rc_cli == ExitCode.OK, f"CLI op-pipe --collect failed: {cli_doc}"
    assert cli_doc["verdict"] == "pass"
    coll = cli_doc["collection"]
    assert coll["verdict"] == "pass"
    assert coll["lease_id"] == lease_overlay["lease_id"]
    assert str(coll["tool_version"]).startswith("npu-compute/cann-9.3")
    assert coll["sku"] == "Ascend950DT_9582"
    assert coll["product"] is not None and "Ascend950DT_9582" in coll["product"]
    assert coll["binary_sha256"] == bin_v1_sha

    fresh_run_dir = Path(coll["output_dir"]).resolve()
    rep_path = Path(coll["report_path"]).resolve()
    prov_path = Path(coll["provenance_path"]).resolve()
    assert fresh_run_dir.parent == out_dir.resolve()
    assert rep_path.is_file() and rep_path.is_relative_to(fresh_run_dir)
    assert prov_path.is_file() and prov_path.is_relative_to(fresh_run_dir)

    unpacked = coll["unpacked_analysis"]
    assert unpacked is not None
    assert unpacked["provenance_verified"] is True
    assert len(unpacked["sub_results"]) >= 1

    # Verify real 4-state semantics on Ascend 950 AIV kernel (aic_*=not_applicable + real AIV metrics).
    all_metrics = [m for sr in unpacked["sub_results"] for m in sr["metrics"]]
    states = {m["state"] for m in all_metrics}
    assert "not_applicable" in states
    assert "value" in states or "measured_zero" in states
    assert all(m["product"] is not None and m["section"] == "PipeUtilization" for m in all_metrics)

    # Anti-stale verification via BOTH API and real CLI dispatcher:
    rebuilt_sha = hashlib.sha256(b"different-rebuilt-binary-bytes").hexdigest()
    stale_bin = analyze_npu_rep(rep_path, expected_binary_sha256=rebuilt_sha)
    assert stale_bin.verdict == "fail" and stale_bin.status == "stale_or_mismatched_report"

    stale_run = analyze_npu_rep(rep_path, expected_run_id="s08a-live-run-2")
    assert stale_run.verdict == "fail" and stale_run.status == "stale_or_mismatched_report"

    wrong_sku = analyze_npu_rep(rep_path, expected_sku="Ascend910_9382")
    assert wrong_sku.verdict == "fail" and wrong_sku.status == "stale_or_mismatched_report"

    rc_cli_stale = mindie_main(
        ["profiler", "op-pipe", "--npu-rep", str(rep_path), "--run-id", "s08a-live-run-stale", "--json"]
    )
    assert rc_cli_stale != ExitCode.OK
    cli_stale_doc = json.loads(capsys.readouterr().out)
    assert cli_stale_doc["verdict"] == "fail" and cli_stale_doc["status"] == "stale_or_mismatched_report"
    record_live_npu_case_evidence(request, execution_mode="eager", backend="npu_compute", cli_invoked=True)


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_s08a_npu_check_and_mssanitizer_counterexamples(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R44 + R2-29: mandatory hazard qualification via CLI & API requiring target-hit proof and specific hazard class."""
    from tests.conftest import record_live_npu_case_evidence

    assert shutil.which("npu-check") is not None, "npu-check not found on PATH"
    assert shutil.which("mssanitizer") is not None, "mssanitizer not found on PATH"

    mem_src = tmp_path / "mem_probe_san.asc"
    mem_src.write_text(_MEM_PROBE_ASC, encoding="utf-8")
    sync_src = tmp_path / "sync_err.asc"
    sync_src.write_text(_SYNC_COUNTEREXAMPLE_ASC, encoding="utf-8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_mem = pool.submit(
            _compile_ascendc_binary,
            mem_src,
            tmp_path / "mem_probe_san",
            extra_flags=("--cce-enable-sanitizer",),
        )
        fut_sync = pool.submit(
            _compile_ascendc_binary,
            sync_src,
            tmp_path / "sync_err_san",
            extra_flags=("--cce-enable-sanitizer",),
        )
        mem_bin = fut_mem.result()
        sync_bin = fut_sync.result()

    # 1. Real 3-tier boundary counterexamples verified on live A5 silicon with mssanitizer memcheck:
    # (i) logical OOB inside larger aligned driver allocation (logical=64, alloc=256, copy=128) -> clean PASS + hit proof
    tier_i = classify_memory_access_boundary(
        logical_bytes=64, driver_alloc_bytes=256, access_offset=64, access_bytes=64
    )
    assert tier_i.tier == "logical_oob_within_aligned_alloc" and tier_i.requires_logical_bounds_check is True
    rep_i = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(str(mem_bin), "256", "128"),
            target_kernel="mem_probe_kernel",
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
            timeout_s=30.0,
        ),
        log_dir=tmp_path / "san_logs",
    )
    assert rep_i.verdict is Verdict.PASS and rep_i.verified_kernel_hits >= 1
    assert rep_i.qualification_scope == "target_entry_qualified"
    assert rep_i.target_entry_qualified is True and rep_i.process_level_clean_completion is True

    # (ii) alignment padding region [48, 64) inside 64B allocation (logical=48, alloc=64, copy=64) -> clean PASS + hit proof
    tier_ii = classify_memory_access_boundary(
        logical_bytes=48, driver_alloc_bytes=64, access_offset=48, access_bytes=16
    )
    assert tier_ii.tier == "alignment_padding_region" and tier_ii.requires_logical_bounds_check is True
    rep_ii = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(str(mem_bin), "64", "64"),
            target_kernel="mem_probe_kernel",
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
            timeout_s=30.0,
        ),
        log_dir=tmp_path / "san_logs",
    )
    assert rep_ii.verdict is Verdict.PASS and rep_ii.verified_kernel_hits >= 1
    assert rep_ii.qualification_scope == "target_entry_qualified"
    assert rep_ii.target_entry_qualified is True and rep_ii.process_level_clean_completion is True

    # (iii) beyond driver allocation (logical=64, alloc=64, copy=128) -> specific memory hazard FAIL on rc=0!
    tier_iii = classify_memory_access_boundary(
        logical_bytes=64, driver_alloc_bytes=64, access_offset=64, access_bytes=64
    )
    assert tier_iii.tier == "beyond_driver_allocation" and tier_iii.expected_mssanitizer_detects is True
    rep_iii = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="memcheck",
            command=(str(mem_bin), "64", "128"),
            target_kernel="mem_probe_kernel",
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
            timeout_s=30.0,
        ),
        log_dir=tmp_path / "san_logs",
    )
    assert rep_iii.verdict is Verdict.FAIL
    assert rep_iii.qualification_scope == "unqualified" and rep_iii.target_entry_qualified is False
    assert rep_iii.exit_code == 0
    assert rep_iii.verified_kernel_hits >= 1
    assert "silent_rc0_hazard_detected" in rep_iii.failure_reasons
    assert any(f.category in _MEMORY_HAZARD_CATEGORIES for f in rep_iii.findings), (
        f"expected specific memory hazard finding from mssanitizer memcheck, got: {rep_iii.findings}"
    )

    # 2. Real clean-exit rc=0 sync pairing counterexample -> specific sync_hazard FAIL by mssanitizer synccheck!
    rep_sync = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="synccheck",
            command=(str(sync_bin),),
            target_kernel="sync_pair_err_kernel",
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
            timeout_s=30.0,
        ),
        log_dir=tmp_path / "san_logs",
    )
    assert rep_sync.verdict is Verdict.FAIL
    assert rep_sync.qualification_scope == "unqualified" and rep_sync.target_entry_qualified is False
    assert rep_sync.exit_code == 0
    assert rep_sync.verified_kernel_hits >= 1
    assert "silent_rc0_hazard_detected" in rep_sync.failure_reasons
    assert any(f.category == "sync_hazard" for f in rep_sync.findings)

    # 3. R44 + R2-20 mandatory hazard qualification for npu-check via REAL `mindie dbg sanitize` CLI
    #    (standalone_binary on Ascend950DT_9582): NEVER accept UNCOLLECTED or generic FAIL!
    rc_npu_mem = mindie_main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "npu-check",
            "--tool",
            "memcheck",
            "--execution-mode",
            "standalone_binary",
            "--sku",
            "Ascend950DT_9582",
            "--target-kernel",
            "mem_probe_kernel",
            "--timeout",
            "30",
            "--log-dir",
            str(tmp_path / "npu_check_logs"),
            "--json",
            "--",
            str(mem_bin),
            "64",
            "128",
        ]
    )
    npu_mem_oob = json.loads(capsys.readouterr().out)["payload"]
    assert rc_npu_mem == ExitCode.DOMAIN_GATE_3
    assert npu_mem_oob["backend"] == "npu-check"
    assert npu_mem_oob["tool_version"] is not None and str(npu_mem_oob["tool_version"]).startswith("npu-check/cann-9.3")
    assert npu_mem_oob["verdict"] == "fail", (
        f"npu-check memcheck OOB must return FAIL with memory hazard, never UNCOLLECTED: {npu_mem_oob}"
    )
    assert npu_mem_oob["qualification_scope"] == "unqualified"
    assert npu_mem_oob["target_entry_qualified"] is False
    assert npu_mem_oob["exit_code"] == 0
    assert npu_mem_oob["sync_completed"] is True
    assert npu_mem_oob["verified_kernel_hits"] >= 1, f"expected verified target hit on mem_probe_kernel: {npu_mem_oob}"
    assert any(
        f["category"] in _MEMORY_HAZARD_CATEGORIES and f["kernel_name"] == "mem_probe_kernel"
        for f in npu_mem_oob["findings"]
    ), f"npu-check memcheck OOB must classify specific memory hazard in mem_probe_kernel, got: {npu_mem_oob['findings']}"

    npu_sync_err = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="npu-check",
            tool="synccheck",
            command=(str(sync_bin), "1"),
            target_kernel="sync_pair_err_kernel",
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
            timeout_s=30.0,
        ),
        log_dir=tmp_path / "npu_check_logs",
    )
    assert npu_sync_err.backend == "npu-check"
    assert npu_sync_err.verdict is Verdict.FAIL, (
        f"npu-check synccheck counterexample must return FAIL with sync_hazard, never UNCOLLECTED: {npu_sync_err}"
    )
    assert npu_sync_err.qualification_scope == "unqualified" and npu_sync_err.target_entry_qualified is False
    assert npu_sync_err.exit_code == 0
    assert npu_sync_err.sync_completed is True
    assert npu_sync_err.verified_kernel_hits >= 1, f"expected verified target hit on sync_pair_err_kernel: {npu_sync_err}"
    assert any(
        f.category == "sync_hazard" and f.kernel_name == "sync_pair_err_kernel"
        for f in npu_sync_err.findings
    ), f"npu-check synccheck must classify sync_hazard in sync_pair_err_kernel, got: {npu_sync_err.findings}"
    record_live_npu_case_evidence(request, execution_mode="eager", backend="npu_check", cli_invoked=True)


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_s08a_npu_check_unsupported_capability_characterization(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R44 + R2-29: separate process_level_clean_completion vs target_entry_qualified + unsupported capability characterization."""
    from tests.conftest import record_live_npu_case_evidence

    mem_src = tmp_path / "mem_probe_clean.asc"
    mem_src.write_text(_MEM_PROBE_ASC, encoding="utf-8")
    sync_src = tmp_path / "sync_clean.asc"
    sync_src.write_text(_SYNC_COUNTEREXAMPLE_ASC, encoding="utf-8")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_mem = pool.submit(
            _compile_ascendc_binary,
            mem_src,
            tmp_path / "mem_probe_clean",
            extra_flags=("--cce-enable-sanitizer",),
        )
        fut_sync = pool.submit(
            _compile_ascendc_binary,
            sync_src,
            tmp_path / "sync_clean",
            extra_flags=("--cce-enable-sanitizer",),
        )
        mem_bin = fut_mem.result()
        sync_bin = fut_sync.result()

    # 1. R2-29: Clean CANN 9.3 npu-check memcheck establishes process_level_clean_completion (NOT target_entry_qualified)!
    #    Reparsing the same log with an explicit target_kernel MUST stay UNCOLLECTED with target_entry_qualified=False!
    rc_clean_mem = mindie_main(
        [
            "dbg",
            "sanitize",
            "--backend",
            "npu-check",
            "--tool",
            "memcheck",
            "--execution-mode",
            "standalone_binary",
            "--sku",
            "Ascend950DT_9582",
            "--timeout",
            "30",
            "--log-dir",
            str(tmp_path / "npu_check_clean_logs"),
            "--json",
            "--",
            str(mem_bin),
            "64",
            "64",
        ]
    )
    npu_clean_mem = json.loads(capsys.readouterr().out)["payload"]
    assert rc_clean_mem == ExitCode.OK
    assert npu_clean_mem["backend"] == "npu-check"
    assert npu_clean_mem["tool_version"] is not None and str(npu_clean_mem["tool_version"]).startswith("npu-check/cann-9.3")
    assert npu_clean_mem["verdict"] == "pass", (
        f"npu-check memcheck clean positive failed/uncollected: {npu_clean_mem}"
    )
    assert npu_clean_mem["qualification_scope"] == "process_level_clean_completion"
    assert npu_clean_mem["process_level_clean_completion"] is True
    assert npu_clean_mem["target_entry_qualified"] is False
    assert npu_clean_mem["sync_completed"] is True and npu_clean_mem["verified_kernel_hits"] >= 1
    assert npu_clean_mem["raw_log_path"] is not None
    reparse_target_clean = parse_npu_check_output(
        Path(npu_clean_mem["raw_log_path"]).read_text(encoding="utf-8"),
        tool="memcheck",
        target_kernel="mem_probe_kernel",
        exit_code=0,
    )
    assert reparse_target_clean.verdict is Verdict.UNCOLLECTED
    assert reparse_target_clean.verified_kernel_hits == 0
    assert reparse_target_clean.target_entry_qualified is False
    assert reparse_target_clean.process_level_clean_completion is True
    assert reparse_target_clean.qualification_scope == "process_level_clean_completion"
    assert "target_entry_not_qualified_by_process_summary" in reparse_target_clean.failure_reasons

    # 2. Clean npu-check synccheck (process_level_clean_completion) vs mssanitizer synccheck (target_entry_qualified)!
    npu_clean_sync = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="npu-check",
            tool="synccheck",
            command=(str(sync_bin), "0"),
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
            timeout_s=30.0,
        ),
        log_dir=tmp_path / "npu_check_clean_logs",
    )
    assert npu_clean_sync.backend == "npu-check"
    assert npu_clean_sync.verdict is Verdict.PASS, (
        f"npu-check synccheck clean positive failed/uncollected: {npu_clean_sync}"
    )
    assert npu_clean_sync.qualification_scope == "process_level_clean_completion"
    assert npu_clean_sync.process_level_clean_completion is True
    assert npu_clean_sync.target_entry_qualified is False
    assert npu_clean_sync.sync_completed is True and npu_clean_sync.verified_kernel_hits >= 1

    ms_clean_sync = run_isolated_sanitizer(
        SanitizerRunConfig(
            backend="mssanitizer",
            tool="synccheck",
            command=(str(sync_bin), "0"),
            target_kernel="sync_pair_clean_kernel",
            execution_mode="standalone_binary",
            sku="Ascend950DT_9582",
            timeout_s=30.0,
        ),
        log_dir=tmp_path / "npu_check_clean_logs",
    )
    assert ms_clean_sync.verdict is Verdict.PASS and ms_clean_sync.verified_kernel_hits >= 1
    assert ms_clean_sync.qualification_scope == "target_entry_qualified"
    assert ms_clean_sync.target_entry_qualified is True
    assert ms_clean_sync.process_level_clean_completion is True

    # 3. Explicit characterization of unsupported npu-check modes/tools/SKUs (zero silent fallback).
    for tool_name, mode, sku in (
        ("racecheck", "standalone_binary", "Ascend950DT_9582"),
        ("memcheck", "direct_elf", "Ascend950DT_9582"),
        ("memcheck", "python_script", "Ascend950DT_9582"),
        ("memcheck", "standalone_binary", None),
    ):
        unavail = run_isolated_sanitizer(
            SanitizerRunConfig(
                backend="npu-check",
                tool=tool_name,
                command=(sys.executable, "-c", "print('noop')"),
                execution_mode=mode,
                sku=sku,
                timeout_s=15.0,
            ),
            log_dir=tmp_path / "npu_check_unavail_logs",
        )
        assert unavail.backend == "npu-check"
        assert unavail.verdict is Verdict.TOOL_UNAVAILABLE
        assert unavail.passed is False
        assert unavail.qualification_scope == "unqualified"
    record_live_npu_case_evidence(request, execution_mode="eager", backend="npu_check", cli_invoked=True)


@pytest.mark.live_npu
@pytest.mark.skipif(not _LIVE, reason="Set MINDIE_LIVE_NPU=1 on a leased Ascend NPU target")
@pytest.mark.case_timeout(85)
def test_live_s08a_debug_trace_build_run_and_inspect(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R45: execute the EXACT `mindie kernel build --debug-trace` artifact, bind MDBG to its SHA, test all bounds."""
    from tests.conftest import record_live_npu_case_evidence
    # 1. Audit the exact source built by `mindie kernel build --debug-trace`.
    audit = audit_debug_trace_source(_SHARED_DEBUG_TRACE_ASC)
    assert audit.passed is True
    assert audit.uses_debug_trace_macro is True
    assert audit.production_bounds_independent is True

    cann = _cann_root()
    shared_src = tmp_path / "debug_marker_lib.asc"
    shared_src.write_text(_SHARED_DEBUG_TRACE_ASC, encoding="utf-8")
    out_cache = tmp_path / "dbg_cache"
    rc = mindie_main(
        [
            "kernel",
            "build",
            "--kind",
            "shared",
            "--source",
            str(shared_src),
            "--output",
            str(out_cache),
            "--sku",
            "Ascend950DT_9582",
            "--include",
            str(cann / "include"),
            "--include",
            str(cann / "include" / "experiment" / "runtime"),
            "--include",
            str(cann / "include" / "experiment" / "msprof"),
            "--debug-trace",
            "--json",
        ]
    )
    assert rc == ExitCode.OK
    cli_payload = json.loads(capsys.readouterr().out)["payload"]
    assert cli_payload["purpose"] == "debug_trace"
    assert cli_payload["is_release_eligible"] is False
    cli_so = Path(cli_payload["shared_lib"])
    assert cli_so.is_file()
    measured_so_sha = hashlib.sha256(cli_so.read_bytes()).hexdigest()
    assert measured_so_sha == cli_payload["artifact_sha256"]

    # 2. Execute THAT EXACT CLI-built `.so` for normal emission & bind MDBG stream to measured SHA-256.
    trace_ok = tmp_path / "live_trace_ok.mdbg"
    first_byte_ok = _invoke_shared_debug_trace_so(
        cli_so, trace_ok, total_len=64, emit_count=2, capacity=16, budget_bytes=4096
    )
    assert first_byte_ok == 0x5A
    assert trace_ok.is_file()

    rep_ok = inspect_debug_trace_artifact(
        trace_ok,
        max_budget_bytes=4096,
        sample_limit=16,
        artifact_path=cli_so,
        expected_artifact_sha256=measured_so_sha,
    )
    assert rep_ok.schema == DEBUG_TRACE_SCHEMA
    assert rep_ok.verdict is Verdict.PASS
    assert rep_ok.artifact_sha_verified is True
    assert rep_ok.artifact_sha256 == measured_so_sha
    assert rep_ok.markers_emitted is True
    assert rep_ok.overflow_detected is False
    assert rep_ok.records_parsed == 2
    assert [r.marker_id for r in rep_ok.records] == [1, 2]
    assert all(r.value_bits == 64 for r in rep_ok.records)

    # Wrong expected SHA against THAT exact trace MUST fail closed!
    wrong_sha = hashlib.sha256(b"other-artifact").hexdigest()
    rep_wrong_sha = inspect_debug_trace_artifact(
        trace_ok,
        max_budget_bytes=4096,
        sample_limit=16,
        artifact_path=cli_so,
        expected_artifact_sha256=wrong_sha,
    )
    assert rep_wrong_sha.verdict is Verdict.FAIL
    assert rep_wrong_sha.status == "artifact_sha256_mismatch"
    assert rep_wrong_sha.artifact_sha_verified is False

    # 3. Missing-marker test against THAT EXACT CLI-built `.so` (emit_count=0 -> no_markers_emitted).
    trace_empty = tmp_path / "live_trace_empty.mdbg"
    first_byte_empty = _invoke_shared_debug_trace_so(
        cli_so, trace_empty, total_len=64, emit_count=0, capacity=16, budget_bytes=4096
    )
    assert first_byte_empty == 0x5A
    rep_empty = inspect_debug_trace_artifact(
        trace_empty,
        max_budget_bytes=4096,
        sample_limit=16,
        artifact_path=cli_so,
        expected_artifact_sha256=measured_so_sha,
    )
    assert rep_empty.verdict is Verdict.FAIL
    assert rep_empty.status == "no_markers_emitted"
    assert rep_empty.markers_emitted is False
    assert rep_empty.artifact_sha_verified is True

    # 4. Overflow test against THAT EXACT CLI-built `.so` (emit_count=6 into capacity=2 -> dropped=4).
    trace_ovf = tmp_path / "live_trace_overflow.mdbg"
    first_byte_ovf = _invoke_shared_debug_trace_so(
        cli_so, trace_ovf, total_len=64, emit_count=6, capacity=2, budget_bytes=4096
    )
    assert first_byte_ovf == 0x5A
    rep_ovf = inspect_debug_trace_artifact(
        trace_ovf,
        max_budget_bytes=4096,
        sample_limit=16,
        artifact_path=cli_so,
        expected_artifact_sha256=measured_so_sha,
    )
    assert rep_ovf.verdict is Verdict.FAIL
    assert rep_ovf.status == "buffer_overflow"
    assert rep_ovf.overflow_detected is True
    assert rep_ovf.dropped_count == 4
    assert rep_ovf.records_parsed == 2
    assert rep_ovf.artifact_sha_verified is True

    # 5. Production-bounds check on THAT EXACT `--debug-trace` `.so` (total_len=512 > 256 -> early return, no write).
    trace_oob = tmp_path / "live_trace_bounds.mdbg"
    first_byte_oob = _invoke_shared_debug_trace_so(
        cli_so, trace_oob, total_len=512, emit_count=2, capacity=16, budget_bytes=4096
    )
    assert first_byte_oob == 0x00
    rep_oob = inspect_debug_trace_artifact(
        trace_oob,
        max_budget_bytes=4096,
        sample_limit=16,
        artifact_path=cli_so,
        expected_artifact_sha256=measured_so_sha,
    )
    assert rep_oob.verdict is Verdict.FAIL and rep_oob.status == "no_markers_emitted"

    # 6. Release build of the SAME source without `--debug-trace`: production bounds remain active, zero markers emitted.
    rel_cache = tmp_path / "rel_cache"
    rc_rel = mindie_main(
        [
            "kernel",
            "build",
            "--kind",
            "shared",
            "--source",
            str(shared_src),
            "--output",
            str(rel_cache),
            "--sku",
            "Ascend950DT_9582",
            "--include",
            str(cann / "include"),
            "--include",
            str(cann / "include" / "experiment" / "runtime"),
            "--include",
            str(cann / "include" / "experiment" / "msprof"),
            "--purpose",
            "release",
            "--json",
        ]
    )
    assert rc_rel == ExitCode.OK
    rel_payload = json.loads(capsys.readouterr().out)["payload"]
    assert rel_payload["purpose"] == "release" and rel_payload["is_release_eligible"] is True
    rel_so = Path(rel_payload["shared_lib"])
    rel_so_sha = hashlib.sha256(rel_so.read_bytes()).hexdigest()
    assert rel_so_sha == rel_payload["artifact_sha256"]

    trace_rel_ok = tmp_path / "live_trace_rel_ok.mdbg"
    assert _invoke_shared_debug_trace_so(rel_so, trace_rel_ok, total_len=64, emit_count=2, capacity=16) == 0x5A
    rep_rel = inspect_debug_trace_artifact(
        trace_rel_ok, artifact_path=rel_so, expected_artifact_sha256=rel_so_sha
    )
    assert rep_rel.markers_emitted is False and rep_rel.artifact_sha_verified is True

    trace_rel_oob = tmp_path / "live_trace_rel_oob.mdbg"
    assert _invoke_shared_debug_trace_so(rel_so, trace_rel_oob, total_len=512, emit_count=2, capacity=16) == 0x00

    # Cross-binary `.mdbg` swap veto: trace emitted by `cli_so` inspected against `rel_so` + `rel_so_sha` MUST fail!
    assert rel_so_sha != measured_so_sha
    rep_swapped = inspect_debug_trace_artifact(
        trace_ok,
        max_budget_bytes=4096,
        sample_limit=16,
        artifact_path=rel_so,
        expected_artifact_sha256=rel_so_sha,
    )
    assert rep_swapped.verdict is Verdict.FAIL
    assert rep_swapped.status == "artifact_sha256_mismatch"
    assert rep_swapped.artifact_sha_verified is False
    record_live_npu_case_evidence(request, execution_mode="eager", backend="shared_lib", cli_invoked=True)


@pytest.mark.live_npu
@pytest.mark.skipif(
    not (_LIVE and _FAULT_ISOLATED),
    reason="unexecuted: requires MINDIE_LIVE_NPU=1 and MINDIE_LIVE_NPU_FAULT_ISOLATED=1 with a verified fault-isolation lease",
)
@pytest.mark.case_timeout(85)
def test_live_s08a_isolated_fault_exception_decode_and_recovery(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    fault_isolated_npu_lease: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R30 + R2-14 isolated-fault batch: real exclusive grant -> exact die Health=OK -> fault -> dbg exception CLI -> recovery."""
    from tests.conftest import record_live_npu_case_evidence
    npu_smi = shutil.which("npu-smi")
    assert npu_smi is not None, "npu-smi not found on PATH"
    leased_phy_ids = tuple(int(d) for d in fault_isolated_npu_lease["allowed_phy_ids"])
    assert leased_phy_ids, "verified fault-isolation lease must specify non-empty allowed_phy_ids"

    # 1. Pre-check EXACT leased physical die health (Health=OK, zero stale processes) + clean baseline execution.
    _verify_leased_die_health(npu_smi, leased_phy_ids)
    src = tmp_path / "fault_probe.asc"
    src.write_text(_MEM_PROBE_ASC, encoding="utf-8")
    probe_bin = _compile_ascendc_binary(src, tmp_path / "fault_probe_bin")

    pre_ok = run_owned(
        ProcessSpec(argv=(str(probe_bin), "64", "64", "0"), deadline=Deadline.from_timeout(28.0), cwd=tmp_path)
    )
    assert pre_ok.exit_code == 0, (
        f"rc={pre_ok.exit_code} timed_out={pre_ok.timed_out} elapsed_ms={pre_ok.elapsed_ms:.1f} "
        f"stdout={pre_ok.stdout.decode('utf-8', errors='replace')!r} "
        f"stderr={pre_ok.stderr.decode('utf-8', errors='replace')!r}"
    )
    assert "mem_probe_ok byte0=0x5a" in pre_ok.stdout.decode("utf-8", errors="replace")

    # 2. Trigger real device exception inside strictly isolated child process (invalid GM pointer 0x1000).
    fault_env = (
        ("ASCEND_SLOG_PRINT_TO_STDOUT", "1"),
        ("ASCEND_GLOBAL_LOG_LEVEL", "3"),
        ("ASCEND_PROCESS_LOG_PATH", str(tmp_path / "fault_plogs")),
    )
    fault_run = run_owned(
        ProcessSpec(
            argv=(str(probe_bin), "64", "64", "1"),
            deadline=Deadline.from_timeout(25.0),
            cwd=tmp_path,
            env_overrides=fault_env,
            kill_tree=True,
        )
    )
    assert fault_run.exit_code != 0, "expected real device fault from unmapped GM address 0x1000"
    combined_fault_log = (
        fault_run.stdout.decode("utf-8", errors="replace")
        + "\n"
        + fault_run.stderr.decode("utf-8", errors="replace")
    )
    plog_dir = tmp_path / "fault_plogs"
    if plog_dir.is_dir():
        for plog_file in sorted(plog_dir.rglob("*.log"))[:4]:
            combined_fault_log += "\n" + plog_file.read_text(encoding="utf-8", errors="replace")

    fault_log_path = tmp_path / "captured_fault.log"
    fault_log_path.write_text(combined_fault_log, encoding="utf-8")

    # 3. Read-only dbg exception decode (API + complete CLI path) on real captured fault log + compiled fat binary.
    diag = diagnose_fault_log_file(
        probe_bin,
        fault_log_path,
        product="Ascend950DT_9582",
        timeout_s=20.0,
    )
    assert diag.read_only is True
    assert diag.register_decode is not None
    assert diag.register_decode.decoder_family == "david_v120"
    assert diag.error_codes or diag.faults or diag.register_decode.runtime_error_codes, (
        f"live isolated fault decode must capture real device fault/error evidence, got: {diag}"
    )
    for fault in diag.faults:
        assert fault.pc_hex.startswith("0x")
        assert (not fault.symbolization_incomplete) or fault.frames == ()

    rc_exc_cli = mindie_main(
        [
            "dbg",
            "exception",
            "--fault-log",
            str(fault_log_path),
            "--binary",
            str(probe_bin),
            "--product",
            "Ascend950DT_9582",
            "--json",
        ]
    )
    exc_cli_doc = json.loads(capsys.readouterr().out)
    assert rc_exc_cli in (ExitCode.OK, ExitCode.DOMAIN_GATE_3)
    assert exc_cli_doc["payload"]["read_only"] is True
    assert exc_cli_doc["payload"]["register_decode"]["decoder_family"] == "david_v120"

    # 4. Post-check EXACT leased physical die health (Health=OK, zero stale processes) + clean recovery execution!
    _verify_leased_die_health(npu_smi, leased_phy_ids)
    post_ok = run_owned(
        ProcessSpec(argv=(str(probe_bin), "64", "64", "0"), deadline=Deadline.from_timeout(28.0), cwd=tmp_path)
    )
    assert post_ok.exit_code == 0, f"post-fault recovery failed: {post_ok.stderr.decode('utf-8', errors='replace')}"
    assert "mem_probe_ok byte0=0x5a" in post_ok.stdout.decode("utf-8", errors="replace")
    record_live_npu_case_evidence(request, execution_mode="fault_isolated", backend="direct_elf", cli_invoked=True)
