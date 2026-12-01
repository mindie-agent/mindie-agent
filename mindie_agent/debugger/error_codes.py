# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-dependency Ascend CANN & RTS error-code decoder (`debug decode-code`).

[Role] Provide sub-millisecond pure-stdlib lookup for CANN, RTS, and Ascend runtime error codes
with inferred subsystem support for undocumented valid formats and deduplicated
canonical `next_actions`.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports and zero I/O.
- Curated codes have subsystem-specific summaries and remediation.
- Single canonical `next_actions: tuple[str, ...]` field with order-preserving deduplication.
[Timeouts & Locks] Pure O(1) in-memory table lookup (<1 ms).
[Side-Effect Policy] None.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from mindie_agent.debugger.api import ErrorCodeDecodeResult

__all__ = (
    "CANN_CODES",
    "RTS_CODES",
    "ErrorCodeSpec",
    "decode_cann_error_code",
    "deduplicate_actions",
)


@dataclass(frozen=True, slots=True)
class ErrorCodeSpec:
    """Internal static specification for a documented CANN/RTS error code."""

    subsystem: str
    summary: str
    next_actions: tuple[str, ...]


_CANN_PREFIX_SUBSYSTEM: dict[str, str] = {
    "EZ": "AscendCL/Runtime",
    "EL": "HCCL",
    "E8": "TBE/AICore-Compiler",
    "EI": "HCCL/Transport",
    "EE": "AscendCL/Execution",
    "EA": "AscendCL/Memory",
    "EH": "GE/Host-Framework",
    "E1": "GE/Graph-IR",
    "E3": "FE/Fusion-Engine",
    "E4": "TBE/Operator-Build",
    "EC": "CANN/Driver",
}

CANN_CODES: dict[str, ErrorCodeSpec] = {
    # EZ* (4)
    "EZ1001": ErrorCodeSpec(
        subsystem="AscendCL/Runtime",
        summary="AscendCL or operator parameter validation failed (invalid shape, dtype, or null pointer).",
        next_actions=(
            "Inspect failing operator input shapes, dtypes, and contiguous memory layout in plog.",
            "Verify tensor alignment (32B UB stride) and model config parameters before launch.",
        ),
    ),
    "EZ3002": ErrorCodeSpec(
        subsystem="AscendCL/Runtime",
        summary="Operator type or attribute is unsupported on the current Ascend SoC architecture.",
        next_actions=(
            "Verify SoC compatibility (A2/A3/A5) and CANN version against the operator prototype.",
            "Run `mindie-agent check env` to confirm ASCEND_CUSTOM_OPP_PATH and LD_LIBRARY_PATH.",
        ),
    ),
    "EZ3003": ErrorCodeSpec(
        subsystem="AscendCL/Runtime",
        summary="No supported binary kernel found for the requested op format, dtype, or tiling key.",
        next_actions=(
            "Check CANN opp/kernel package installation and matching torch_npu ABI version.",
            "Check whether custom AscendC kernels require ASCEND_CUSTOM_OPP_PATH and op_api/lib.",
        ),
    ),
    "EZ9999": ErrorCodeSpec(
        subsystem="AscendCL/Runtime",
        summary="AscendCL inner execution error (often wraps an upstream AICore 507015 or RTS stream fault).",
        next_actions=(
            "Scan preceding plog lines on the earliest failing rank for root RTS codes (e.g. 507015, 107003).",
            "Temporarily enable ASCEND_LAUNCH_BLOCKING=1 in eager mode to pinpoint the exact failing op.",
        ),
    ),
    # EL* (7)
    "EL0001": ErrorCodeSpec(
        subsystem="HCCL",
        summary="HCCL invalid parameter or mismatched rank/world_size configuration.",
        next_actions=(
            "Verify RANK, LOCAL_RANK, WORLD_SIZE, and MASTER_ADDR/MASTER_PORT across all nodes.",
            "Ensure all ranks participate in identical collective group sizes and order.",
        ),
    ),
    "EL0002": ErrorCodeSpec(
        subsystem="HCCL",
        summary="HCCL communication domain or collective group initialization failed.",
        next_actions=(
            "Check HCCL_SOCKET_IFNAME and HCCL_IF_IP point to a routable non-loopback cluster NIC.",
            "Inspect /dev/shm/hccl* for stale shared-memory entries via `mindie-agent check env --check-shm`.",
        ),
    ),
    "EL0003": ErrorCodeSpec(
        subsystem="HCCL",
        summary="HCCL socket or RoCE/RDMA transport connection setup failed.",
        next_actions=(
            "Run `mindie-agent check env --multi-node` to verify HCCL/GLOO/TP socket interface alignment.",
            "Validate inter-node RoCE/Ethernet reachability, firewall rules, and hccn_tool link status.",
        ),
    ),
    "EL0004": ErrorCodeSpec(
        subsystem="HCCL",
        summary="HCCL collective operation exceeded HCCL_EXEC_TIMEOUT waiting on a peer rank.",
        next_actions=(
            "Identify the earliest non-timeout fault across all ranks; peer timeouts are usually cascading symptoms.",
            "Check for rank stragglers, control-flow divergence, or NIC link drops via hccn_tool.",
        ),
    ),
    "EL0005": ErrorCodeSpec(
        subsystem="HCCL",
        summary="HCCL rank table parsing or root-info broadcast exchange failed.",
        next_actions=(
            "Verify rank table JSON schema, device IP bindings, and TCPStore connectivity to rank 0.",
            "Check that no stale worker processes are holding MASTER_PORT or HCCL control ports.",
        ),
    ),
    "EL0006": ErrorCodeSpec(
        subsystem="HCCL",
        summary="HCCL buffer allocation or RDMA memory registration exhausted.",
        next_actions=(
            "Check HCCL_BUFFSIZE and per-Die HBM headroom (avoid setting HCCL_BUFFSIZE excessively high).",
            "Inspect ulimit -l (locked memory) and RDMA MR limits on the host.",
        ),
    ),
    "EL9999": ErrorCodeSpec(
        subsystem="HCCL",
        summary="HCCL internal communication error during collective execution.",
        next_actions=(
            "Inspect device-side plog and host dmesg for RoCE link flaps or device reset events.",
            "Check earliest failing rank before any cascading peer timeouts.",
        ),
    ),
    # E8* (4)
    "E80000": ErrorCodeSpec(
        subsystem="TBE/AICore-Compiler",
        summary="TBE / AscendC operator compilation failed during graph build or JIT.",
        next_actions=(
            "Inspect the compiler traceback in plog for unsupported shape/dtype or missing bisheng/CANN toolchain.",
            "Verify CANN toolkit and custom op build versions match the runtime container.",
        ),
    ),
    "E80001": ErrorCodeSpec(
        subsystem="TBE/AICore-Compiler",
        summary="Operator argument or tensor shape validation failed in TBE/AscendC check_supported.",
        next_actions=(
            "Check input tensor dimensions, head_dim 32B UB alignment, and dynamic-shape range bounds.",
            "Run `mindie-agent check checkpoint` to confirm head_dim and dtype alignment.",
        ),
    ),
    "E80012": ErrorCodeSpec(
        subsystem="TBE/AICore-Compiler",
        summary="AICore Unified Buffer (UB) or L1 scratchpad overflow during tiling or compilation.",
        next_actions=(
            "Reduce block/tile size, sequence chunk, or batch token budget to fit AICore UB capacity.",
            "Verify head_dim 32B UB alignment and upgrade CANN kernels if hitting known tiling bugs.",
        ),
    ),
    "E89999": ErrorCodeSpec(
        subsystem="TBE/AICore-Compiler",
        summary="TBE operator compiler or auto-tune internal error.",
        next_actions=(
            "Clear stale kernel_meta compilation cache and retry with clean build directory.",
            "Inspect plog for the exact failing op_type and CANN toolkit version.",
        ),
    ),
    # EI* (5)
    "EI0001": ErrorCodeSpec(
        subsystem="HCCL/Transport",
        summary="HCCL notify wait timed out waiting for remote rank completion signal.",
        next_actions=(
            "Triage all ranks to find the earliest non-timeout root failure (OOM, AICore fault, or hang).",
            "Verify HCCL_EXEC_TIMEOUT and check for uneven collective calls across ranks.",
        ),
    ),
    "EI0002": ErrorCodeSpec(
        subsystem="HCCL/Transport",
        summary="HCCL P2P or RoCE link connection refused or peer unreachable.",
        next_actions=(
            "Check `hccn_tool -i <id> -link -g` and inter-node TLS/subnet routing configuration.",
            "Ensure HCCL_SOCKET_IFNAME matches the active cluster network interface on every node.",
        ),
    ),
    "EI0004": ErrorCodeSpec(
        subsystem="HCCL/Transport",
        summary="HCCL RDMA queue-pair (QP) error, link down, or transport packet timeout.",
        next_actions=(
            "Inspect NIC/switch PFC/ECN counters and `hccn_tool` link/optical diagnostics.",
            "Check dmesg for RoCE link flap or PCIe/HCCS hardware errors.",
        ),
    ),
    "EI0006": ErrorCodeSpec(
        subsystem="HCCL/Transport",
        summary="HCCL timed out while obtaining a communication socket for a peer rank.",
        next_actions=(
            "Check the earliest failing rank for an exit or a collective it did not enter.",
            "Verify peer rank addresses, HCCL_SOCKET_IFNAME, and reachability between ranks.",
        ),
    ),
    "EI9999": ErrorCodeSpec(
        subsystem="HCCL/Transport",
        summary="HCCL transport layer internal device communication error.",
        next_actions=(
            "Correlate plog timestamps across ranks with `npu-smi info` health status.",
            "Verify HCCL/CANN firmware and driver compatibility across all nodes.",
        ),
    ),
    # EE* (3)
    "EE1001": ErrorCodeSpec(
        subsystem="AscendCL/Execution",
        summary="AscendCL or GE model/context handle is invalid or already destroyed.",
        next_actions=(
            "Verify device/context lifecycle and avoid sharing contexts across forked worker processes.",
            "Ensure aclrtSetDevice is called in each worker thread before invoking NPU ops.",
        ),
    ),
    "EE8888": ErrorCodeSpec(
        subsystem="AscendCL/Execution",
        summary="AscendCL stream synchronize failed due to an asynchronous device task error.",
        next_actions=(
            "Inspect earlier plog entries for the underlying RTS code (507015/507011/507018) on the same stream.",
            "Reproduce in eager mode with ASCEND_LAUNCH_BLOCKING=1 to localize the failing op.",
        ),
    ),
    "EE9999": ErrorCodeSpec(
        subsystem="AscendCL/Execution",
        summary="AscendCL runtime execution inner error.",
        next_actions=(
            "Check preceding ERROR entries in plog on the same device/rank for the primary root cause.",
            "Verify CANN driver, firmware, and torch_npu package versions match.",
        ),
    ),
    # EA* (1)
    "EA0000": ErrorCodeSpec(
        subsystem="AscendCL/Memory",
        summary="Device HBM allocation failed (Ascend NPU Out-Of-Memory).",
        next_actions=(
            "Run `mindie-agent check checkpoint <model_spec> --per-die-hbm-gb <GB>` to verify per-Die weight footprint and MoE quantization.",
            "Check PYTORCH_NPU_ALLOC_CONF=expandable_segments:True for dynamic-shape fragmentation (unless sleep mode is active).",
        ),
    ),
    # EH* (1)
    "EH9999": ErrorCodeSpec(
        subsystem="GE/Host-Framework",
        summary="Graph Engine (GE) host-side framework internal error.",
        next_actions=(
            "Inspect plog for GE graph compilation/partition errors or dynamic-shape guard mismatches.",
            "Try reproducing with --enforce-eager to isolate graph-mode vs eager-mode behavior.",
        ),
    ),
    # E1* (1)
    "E10001": ErrorCodeSpec(
        subsystem="GE/Graph-IR",
        summary="GE graph IR or operator prototype validation error (mismatched inputs or attributes).",
        next_actions=(
            "Check operator input count, dtype promotion, and shape inference constraints in plog.",
            "Ensure model framework and torch_npu/CANN operator signatures are aligned.",
        ),
    ),
    # E3* (1)
    "E30001": ErrorCodeSpec(
        subsystem="FE/Fusion-Engine",
        summary="Fusion Engine (FE) graph fusion or UB fusion pass failed.",
        next_actions=(
            "Identify the fused op pattern in plog and check CANN fusion pass compatibility.",
            "Temporarily disable the specific fusion pass or test with eager mode to confirm root cause.",
        ),
    ),
    "ERR99999": ErrorCodeSpec(
        subsystem="PyTorch/Ascend",
        summary="Generic torch_npu application exception wrapper.",
        next_actions=(
            "Inspect preceding plog entries and the traceback for the specific error on the failing rank.",
        ),
    ),
}

RTS_CODES: dict[str, ErrorCodeSpec] = {
    "107000": ErrorCodeSpec(
        subsystem="RTS",
        summary="RTS invalid parameter or illegal runtime API state.",
        next_actions=(
            "Verify runtime stream, event, and device pointer arguments in the failing call.",
            "Check plog immediately above code 107000 for the triggering API call.",
        ),
    ),
    "107002": ErrorCodeSpec(
        subsystem="RTS",
        summary="RTS device context not created or already destroyed on the current thread.",
        next_actions=(
            "Call torch.npu.set_device(rank) / aclrtSetDevice in every worker thread before NPU operations.",
            "Avoid calling NPU APIs after process teardown or across uninitialized forked children.",
        ),
    ),
    "107003": ErrorCodeSpec(
        subsystem="RTS",
        summary="RTS stream or context cross-thread access conflict (multi-thread safety violation).",
        next_actions=(
            "Bind each thread explicitly to its NPU context via aclrtSetCurrentContext / torch.npu.set_device.",
            "Avoid concurrently sharing a single NPU stream or mutating context ownership across threads.",
        ),
    ),
    "107006": ErrorCodeSpec(
        subsystem="RTS",
        summary="RTS event synchronize timeout or invalid event handle.",
        next_actions=(
            "Inspect whether the stream recording the event hung or faulted earlier in plog.",
            "Verify event lifetime exceeds all asynchronous stream waits referencing it.",
        ),
    ),
    "107010": ErrorCodeSpec(
        subsystem="RTS/Memory",
        summary="RTS device memory allocation (`rtMalloc`) failed due to HBM exhaustion or fragmentation.",
        next_actions=(
            "Run `mindie-agent check checkpoint <model_spec> --per-die-hbm-gb <GB>` to audit weight footprint and fake-quant traps.",
            "Tune PYTORCH_NPU_ALLOC_CONF, batch size, or KV cache memory utilization.",
        ),
    ),
    "161001": ErrorCodeSpec(
        subsystem="RTS/ACLGraph",
        summary="ACLGraph stream capture violation (forbidden host sync, dynamic allocation, or unsupported op during capture).",
        next_actions=(
            "Run `mindie-agent check env` to confirm ASCEND_LAUNCH_BLOCKING=0 when graph mode is enabled.",
            "Use ACLGraphCaptureGuard to locate forbidden .item()/.tolist()/host-sync calls during capture.",
        ),
    ),
    "207000": ErrorCodeSpec(
        subsystem="RTS/Driver",
        summary="RTS driver or device communication ioctl failed.",
        next_actions=(
            "Check `npu-smi info` and host `dmesg` for Ascend driver or PCIe bus errors.",
            "Verify container device mounts (/dev/davinci*, /dev/davinci_manager, /dev/hisi_hdc).",
        ),
    ),
    "207001": ErrorCodeSpec(
        subsystem="RTS/Driver",
        summary="RTS memory copy (`rtMemcpy`) failed due to invalid device/host address or size mismatch.",
        next_actions=(
            "Check for freed/rebound tensor storage pointers (especially in ACLGraph replay buffers).",
            "Validate host/device pointer validity and copy byte length bounds.",
        ),
    ),
    "207008": ErrorCodeSpec(
        subsystem="RTS/Hardware",
        summary="Ascend device reset, HBM ECC uncorrectable error, or chip hardware fault detected.",
        next_actions=(
            "Run `npu-smi info -t health -i <id>` and inspect host `dmesg` / BMC logs for HBM ECC or reset events.",
            "Drain workloads from the affected NPU/node before retrying; do not rely on software retry alone.",
        ),
    ),
    "507001": ErrorCodeSpec(
        subsystem="RTS/TaskScheduler",
        summary="Task Scheduler (TS) queue full or task submission timeout.",
        next_actions=(
            "Inspect plog and device health for stalled AICore/AICPU tasks blocking the TS queue.",
            "Check for deadlocked collective operations or excessive asynchronous kernel queueing.",
        ),
    ),
    "507011": ErrorCodeSpec(
        subsystem="RTS/TaskScheduler",
        summary="RTS task wait timeout (stream, kernel, or notify execution hung on device).",
        next_actions=(
            "Correlate timestamps across ranks to distinguish root hang from cascading HCCL peer timeouts.",
            "Inspect the active kernel/collective name in plog and verify NPU health with `npu-smi info`.",
        ),
    ),
    "507015": ErrorCodeSpec(
        subsystem="RTS/AICore",
        summary="AICore execution exception (illegal HBM/UB address, out-of-bounds index, or vector/cube fault).",
        next_actions=(
            "Decode the AICore err_type/subunit (MTE1-3/VEC/CUBE/BIU/CCU/IFU/FIXP) from plog to pinpoint memory vs compute fault.",
            "Reproduce in eager mode with ASCEND_LAUNCH_BLOCKING=1 and inspect out-of-bounds indices or unaligned shapes.",
        ),
    ),
    "507018": ErrorCodeSpec(
        subsystem="RTS/AICPU",
        summary="AICPU operator execution failed on device.",
        next_actions=(
            "Check device-side AICPU plog for out-of-bounds indices, invalid tensor metadata, or unsupported input values.",
            "Verify CANN AICPU kernel package matches host CANN runtime version.",
        ),
    ),
    "561000": ErrorCodeSpec(
        subsystem="RTS/HCCL",
        summary="RTS HCCL collective notify wait timeout (561000-561999 family).",
        next_actions=(
            "Identify the earliest non-timeout fault on any rank; peer 561xxx timeouts are usually cascading.",
            "Inspect HCCL_SOCKET_IFNAME, HCCL_EXEC_TIMEOUT, and RoCE link health across participating ranks.",
        ),
    ),
}

_CANN_CODE_RE = re.compile(r"^(EZ|EL|E8|EI|EE|EA|EH|E1|E3|E4|EC)[0-9A-Z]{4}$")
_RTS_CODE_RE = re.compile(r"^(107|161|207|507|561)\d{3}$")


def deduplicate_actions(actions: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Return non-empty action strings deduplicated while preserving order."""
    seen: dict[str, None] = {}
    for action in actions:
        cleaned = action.strip()
        if cleaned and cleaned not in seen:
            seen[cleaned] = None
    return tuple(seen.keys())


def decode_cann_error_code(code: str) -> ErrorCodeDecodeResult:
    """Decode an Ascend CANN or RTS error code in O(1) time with zero I/O."""
    raw = code if isinstance(code, str) else str(code)
    normalized = raw.strip().upper()
    if not normalized:
        return ErrorCodeDecodeResult(
            code=raw,
            normalized_code="",
            subsystem="unknown",
            recognized=False,
            documented=False,
            summary="Empty error code provided.",
            next_actions=(
                "Provide a valid CANN error code (e.g. EZ9999, EL0004) or 6-digit RTS code (e.g. 507015).",
            ),
        )

    spec = CANN_CODES.get(normalized) or RTS_CODES.get(normalized)
    if spec is not None:
        return ErrorCodeDecodeResult(
            code=raw,
            normalized_code=normalized,
            subsystem=spec.subsystem,
            recognized=True,
            documented=True,
            summary=spec.summary,
            next_actions=deduplicate_actions(spec.next_actions),
        )

    cann_match = _CANN_CODE_RE.match(normalized)
    if cann_match is not None:
        prefix = cann_match.group(1)
        subsystem = _CANN_PREFIX_SUBSYSTEM.get(prefix, "CANN")
        return ErrorCodeDecodeResult(
            code=raw,
            normalized_code=normalized,
            subsystem=subsystem,
            recognized=True,
            documented=False,
            summary=(
                f"Recognized {subsystem} CANN code format ({prefix}*), "
                "not in the built-in curated table."
            ),
            next_actions=deduplicate_actions(
                (
                    f"Run `mindie-agent debug triage` on plog around {normalized} to capture root-cause context.",
                    "Check CANN release documentation for exact code semantics and version-specific remedies.",
                )
            ),
        )

    rts_match = _RTS_CODE_RE.match(normalized)
    if rts_match is not None:
        prefix = rts_match.group(1)
        subsystem = "RTS/HCCL" if prefix == "561" else "RTS"
        return ErrorCodeDecodeResult(
            code=raw,
            normalized_code=normalized,
            subsystem=subsystem,
            recognized=True,
            documented=False,
            summary=(
                f"Recognized {subsystem} 6-digit runtime code range ({prefix}xxx), "
                "not in the built-in 14-code curated table."
            ),
            next_actions=deduplicate_actions(
                (
                    f"Run `mindie-agent debug triage` on plog around RTS {normalized} to locate the earliest failing rank.",
                    "Correlate with `npu-smi info` and adjacent CANN EZ/EL/EE error codes.",
                )
            ),
        )

    return ErrorCodeDecodeResult(
        code=raw,
        normalized_code=normalized,
        subsystem="unknown",
        recognized=False,
        documented=False,
        summary=f"Unrecognized Ascend CANN/RTS error code format: {normalized!r}.",
        next_actions=(
            "Verify the code matches CANN format (e.g. EZ9999, EL0004, E80012) or 6-digit RTS format (e.g. 507015).",
        ),
    )
