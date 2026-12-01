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

from dataclasses import dataclass

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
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
    raw_row_bytes: int | None = None
    aligned_row_bytes: int | None = None
    sub_32b_aligned: bool = False


def plan_sort32_mrgsort4(n: int, *, elem_bytes: int | None = None) -> Sort32MrgSort4Plan:
    """Compute exact native ``Sort32`` + ``MrgSort4`` rounds for any width ``n >= 1``."""
    if type(n) is not int or n <= 0:
        raise ModelingError("primitive_sortall_length_unsupported")
    if elem_bytes is not None and (type(elem_bytes) is not int or elem_bytes <= 0):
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
    raw_row_bytes = n * elem_bytes if elem_bytes is not None else None
    aligned_row_bytes = (
        align_up(raw_row_bytes, UB_BLOCK_BYTES) if raw_row_bytes is not None else None
    )
    sub_32b_aligned = bool(raw_row_bytes is not None and raw_row_bytes < UB_BLOCK_BYTES)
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


def primitive_work(terms: ResourceWorkTerms, hw: ResolvedHardwareEnv) -> dict[str, float]:
    # Precision-specific service times share the same physical Cube row.
    return {name: value for name, value in (
        ("cube", sum(flops / (hw.native_cube_peak_tflops(precision) * 1e9) for precision, flops in terms.aic_flops if flops)),
        ("vector", terms.aiv_ops), ("mte1", terms.mte1_bytes), ("mte2_aic", terms.mte2_aic_bytes),
        ("mte2_aiv", terms.mte2_aiv_bytes), ("mte3", terms.mte3_bytes), ("fixpipe", terms.fixpipe_bytes),
        ("l2", terms.l2_bytes), ("link", terms.hccl_bytes), ("host", terms.aicpu_ms),
    ) if value}


def invocation_dispatch_ms(hw: ResolvedHardwareEnv, capture: CaptureEligibility) -> float:
    """Duration of the host boundary declared by the invocation lineage."""
    envelope = hw.dispatch_envelope
    boundary = capture.host_launch_boundary
    if boundary == "aclgraph_replay":
        return max(capture.captured_replay_launch_us / 1000,
                   envelope.npugraph_issue_ms if envelope is not None else 0.0)
    if boundary == "aicpu_host_sync" and envelope is not None:
        return envelope.aicpu_launch_floor_ms
    if boundary != "eager_host_dispatch":
        return 0.0
    declared = capture.eager_host_launch_us / 1000
    if envelope is None:
        return declared
    host = max(declared, envelope.host_submit_ms)
    level = hw.runtime_env.task_queue_level if hw.runtime_env is not None else envelope.task_queue_level
    if level == 0:
        issue = envelope.issue_interval_ms
        if envelope.issue_interval_includes_min_kernel:
            issue = max(0.0, issue - envelope.min_kernel_floor_ms)
        host += issue
    return host
