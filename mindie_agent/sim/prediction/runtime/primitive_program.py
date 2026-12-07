# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure primitive schedule construction for leaf producers."""

from collections.abc import Collection
from dataclasses import dataclass
from math import isfinite

from mindie_agent.sim.ir import FabricPortKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, align_up

SORT_BLOCK_ELEMS = 32
MERGE_FAN_IN = 4
UB_BLOCK_BYTES = 32


def _ceil(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


@dataclass(frozen=True, slots=True)
class Sort32MrgSort4Plan:
    """Native padded/tail AscendC ``Sort32`` + ``MrgSort4`` schedule plan."""

    raw_n: int
    padded_n: int
    sort32_blocks: int
    merge_passes: int
    mrgsort4_beats: float
    needs_copyback: bool
    tail_passes: int
    pass_specs: tuple[tuple[int, int, int, int], ...]
    raw_row_bytes: Slot[int] = EMPTY_SLOT
    aligned_row_bytes: Slot[int] = EMPTY_SLOT
    sub_32b_aligned: bool = False


def plan_sort32_mrgsort4(n: int, *, elem_bytes: Slot[int] = EMPTY_SLOT) -> Sort32MrgSort4Plan:
    """Compute exact native ``Sort32`` + ``MrgSort4`` rounds for any width ``n >= 1``."""
    if type(n) is not int or n <= 0:
        raise ModelingError("primitive_sortall_length_unsupported")
    if elem_bytes.present and (type(elem_bytes.value) is not int or elem_bytes.value <= 0):
        raise ModelingError("primitive_sort_elem_bytes_invalid")
    sort32_blocks = _ceil(n, SORT_BLOCK_ELEMS)
    padded_n = sort32_blocks * SORT_BLOCK_ELEMS
    groups = sort32_blocks
    pass_specs: list[tuple[int, int, int, int]] = []
    tail_passes = 0
    while groups > 1:
        full_merges = groups // MERGE_FAN_IN
        tail_blocks = groups % MERGE_FAN_IN
        groups_out = _ceil(groups, MERGE_FAN_IN)
        if tail_blocks:
            tail_passes += 1
        pass_specs.append((groups, full_merges, tail_blocks, groups_out))
        groups = groups_out
    merge_passes = len(pass_specs)
    mrgsort4_beats = (padded_n / float(MERGE_FAN_IN)) * float(merge_passes)
    needs_copyback = merge_passes > 0 and merge_passes % 2 == 0
    raw_row_bytes = Slot.of(n * elem_bytes.value) if elem_bytes.present else EMPTY_SLOT
    aligned_row_bytes = (
        Slot.of(align_up(raw_row_bytes.value, UB_BLOCK_BYTES))
        if raw_row_bytes.present else EMPTY_SLOT
    )
    sub_32b_aligned = raw_row_bytes.present and raw_row_bytes.value < UB_BLOCK_BYTES
    return Sort32MrgSort4Plan(
        raw_n=n,
        padded_n=padded_n,
        sort32_blocks=sort32_blocks,
        merge_passes=merge_passes,
        mrgsort4_beats=mrgsort4_beats,
        needs_copyback=needs_copyback,
        tail_passes=tail_passes,
        pass_specs=tuple(pass_specs),
        raw_row_bytes=raw_row_bytes,
        aligned_row_bytes=aligned_row_bytes,
        sub_32b_aligned=sub_32b_aligned,
    )


def primitive_work(
    terms: ResourceWorkTerms, hw: ResolvedHardwareEnv, *, resources: Collection[str] = (),
    fabric_port: Slot[FabricPortKey] = EMPTY_SLOT,
) -> dict[str, float]:
    fabric_name = fabric_port.value.engine_resource_name if fabric_port.present else "link"
    fabric_row = fabric_name if fabric_name in resources else "link"
    aicpu_row = "aicpu" if "aicpu" in resources else "host"
    vector_ops = terms.aiv_ops
    if not vector_ops and terms.aiv_ops_by_dtype:
        peaks = dict(hw.vector_peaks_tflops)
        fp32_peak = peaks.get("fp32") or peaks.get("vector") or 1.0
        vector_ops = sum(
            ops * (fp32_peak / (peaks.get(dtype) or fp32_peak))
            for dtype, ops in terms.aiv_ops_by_dtype
            if ops
        )
    # Precision-specific service times share the same physical Cube row.
    return {name: value for name, value in (
        ("cube", sum(flops / (hw.native_cube_peak_tflops(precision) * 1e9) for precision, flops in terms.aic_flops if flops)),
        ("vector", vector_ops), ("mte1", terms.mte1_bytes), ("mte2_aic", terms.mte2_aic_bytes),
        ("mte2_aiv", terms.mte2_aiv_bytes), ("mte3", terms.mte3_bytes), ("fixpipe", terms.fixpipe_bytes),
        ("l2", terms.l2_bytes), (fabric_row, terms.hccl_bytes), (aicpu_row, terms.aicpu_ms),
    ) if value}


def _require_p15_dispatch_metrics(*metrics: tuple[str, float | None]) -> None:
    missing = ",".join(
        f"P15_rts_stars:{metric}"
        for metric, value in metrics
        if value is None or not isfinite(value) or value <= 0.0
    )
    if missing:
        raise ModelingError(f"dispatch_envelope_metrics_required:{missing}")


def invocation_dispatch_ms(hw: ResolvedHardwareEnv, capture: CaptureEligibility) -> float:
    """Duration of the host boundary declared by the invocation lineage."""
    envelope = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
    boundary = capture.host_launch_boundary
    if boundary == "aclgraph_replay":
        if capture.requires_mutable_task_update and envelope is None:
            _require_p15_dispatch_metrics(("graph_task_update_ns", None))
        if envelope is not None:
            replay_metric = ("npugraph_issue_ns", envelope.npugraph_issue_ms)
            if capture.requires_mutable_task_update:
                _require_p15_dispatch_metrics(
                    replay_metric, ("graph_task_update_ns", envelope.graph_task_update_ms),
                )
            else:
                _require_p15_dispatch_metrics(replay_metric)
        return max(capture.captured_replay_launch_us / 1000,
                   envelope.npugraph_issue_ms if envelope is not None else 0.0)
    if boundary == "aicpu_host_sync":
        floor = envelope.aicpu_launch_floor_ms if envelope is not None else None
        if floor is None or not isfinite(floor) or floor <= 0.0:
            raise ModelingError("aicpu_host_sync_dispatch_cost_required")
        return floor
    if boundary != "eager_host_dispatch":
        return 0.0
    declared = capture.eager_host_launch_us / 1000
    if envelope is None:
        return declared
    _require_p15_dispatch_metrics(("host_submit_ns", envelope.host_submit_ms))
    host = max(declared, envelope.host_submit_ms)
    level = hw.runtime_env.value.task_queue_level if hw.runtime_env.present else envelope.task_queue_level
    if level == 0:
        issue = envelope.issue_interval_ms
        if envelope.issue_interval_includes_min_kernel:
            _require_p15_dispatch_metrics(("min_kernel_floor_ns", envelope.min_kernel_floor_ms))
            issue = max(0.0, issue - envelope.min_kernel_floor_ms)
        host += issue
    return host
