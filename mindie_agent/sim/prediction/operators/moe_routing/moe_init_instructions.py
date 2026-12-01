# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source macro, logical SIMT inventory, and CANN 9.3 MoE init-routing planner.

[Role] Separate known MXFP8 source counts from unobserved SDK/compiler expansion
  and bind unquantized/static ``aclnnMoeInitRoutingV3`` / ``npu_moe_init_routing_v2``
  to the final emitted CANN 9.3 tiling mode and multi-stage AIV/HBM pipeline.
[Invariants] Sort blocks normalize one whole macro, never independent sorts.
  SIMT loads/stores count valid thread elements, not warps or cache misses.
  Emitted CANN tiling mode strictly follows ordinary full-load early exit,
  counting-sort full-load priority, cut-origin threshold guards, and the final
  ``persistent + max(phaseA, phaseB) <= availUbSize`` UB check.
  GatherOut HBM work is conserved on the Engine so ``pred >= L*`` holds without
  clamping.
[Timeouts & Locks] O(active AIVs) arithmetic; no I/O, locks or device work.
[Side-Effect Policy] Pure counts and immutable operator plans; no side effects.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

from mindie_agent.sim.prediction.instructions import PrimitiveInventory
from mindie_agent.sim.prediction.mechanism import OperatorPlan, PlannedRecipe, Work
from mindie_agent.sim.prediction.program import KernelProgram, Stage
from mindie_agent.sim.primitives.loader import resolve_dispatch_envelope, resolve_gather_cold_bw
from mindie_agent.sim.schema.common import align_up, dtype_bytes
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    OwnerMemoryResidency,
    OwnerScheduleSpec,
    SerialPhaseSpec,
)

SORT_BLOCK_ROWS = 32
INDEX_BYTES = int(dtype_bytes("int32"))
_SOURCE_LAUNCH_THREADS = 2048

# CANN 9.3 ops-transformer/moe/moe_init_routing_v3/op_host/moe_init_routing_v3_tiling_arch35.{h,cpp}
SIMT_DCACHE_BYTES = 64 * 1024
SORT_API_MAX_REPEATS = 255
SORT_API_MAX_ELEM = SORT_BLOCK_ROWS * SORT_API_MAX_REPEATS
SORT_LOOP_UB_BYTES_PER_ELEM = 32
UB_BLOCK_BYTES = 32
SINGLE_CORE_SORT_BUFFERS = 6
ROW_IDX_UB_BUFFERS = 3
EXPERT_COUNT_UB_BUFFERS = 3
INT64_ELEM_BYTES = 8
FP32_ELEM_BYTES = 4
UINT16_ELEM_BYTES = 2
FULLLOAD_UB_RESERVE_BYTES = 1024
STATIC_QUANT_FULLLOAD_COLS_BUFFERS = 5
DYNAMIC_QUANT_FULLLOAD_COLS_BUFFERS = 9
INT4_DYNAMIC_SMOOTH_SCALE_BUFFERS = 2
BF16_TO_FP32_SCALE_FACTOR = 2
DOUBLE_COUTSORT_FILTER_CHUNK_SIZE = 8192
COUTSORT_FILTER_CHUNK_SIZE = 4096
HALF_COUTSORT_FILTER_CHUNK_SIZE = 2048
COUTSORT_MAX_ACTUAL_EXPERT_NUM = 256
COUTSORT_ALIGN_BLOCK_ELEMENTS = 8
COUTSORT_HIST_U8_REPEAT = 256
COUTSORT_HIST_BIN_NUM = 256
COUTSORT_UB_MARGIN_BYTES = 1024
COUTSORT_FULLLOAD_MAX_EXPERTS = 32
COUTSORT_CUTORIGIN_MAX_EXPERTS = 128
COUTSORT_FULLLOAD_AGGR_MAX_EXPERTS = 128
COUTSORT_MAX_EXPERT_NUM = 1024
COUTSORT_DROPPAD_MIN_TOKENS = 512
AGGR_BUF_BYTES_A5 = 10 * 1024
MASK_STRIDE_ELEMS = 64
CUTORIGIN_XDATA_SCALE = 2
CUTORIGIN_UB_SCALE = 3
MRG_SORT_FAN_IN = 4
EXPERT_TOKENS_TYPE_CUMSUM = 0
EXPERT_TOKENS_TYPE_KEY_VALUE = 2
DROP_PAD_MODE_DROPLESS = 0
DROP_PAD_MODE_DROPPAD = 1
QUANT_MODE_UNQUANT = -1
QUANT_MODE_STATIC = 0
QUANT_MODE_DYNAMIC = 1
QUANT_MODE_INT4_DYNAMIC = 13
_COUNTING_SORT_FULLLOAD_DTYPES = frozenset({"int8", "fp16", "float16", "bf16", "bfloat16", "fp32", "float32"})
_ARCH35_IDS = frozenset({"npu_arch_3510", "dav_3510", "arch35"})
_DEFAULT_ARCH35_AIV_UNITS = 64
_DEFAULT_ARCH22_AIV_UNITS = 40
_DEFAULT_ARCH35_UB_BYTES = 253_952
_DEFAULT_ARCH22_UB_BYTES = 196_608
_ARCH35_VECTOR_FP32_LANES_PER_AIV = 64.0
_ARCH22_VECTOR_FP32_LANES_PER_AIV = 32.0
_MS_PER_SECOND = 1000.0
_ARCH22_V3_SMALL_ELEMS = 256
_ARCH35_SMALL_ELEMS = 256

# Clock-scaled multi-stage pipeline cycle parameters grounded in CANN 9.3 V3/V2 kernels
# (VBS/CountingSort + ExpertTokensCount + RowIdxGather + SyncAll before GatherOut).
_ARCH35_V3_SMALL_SETUP_CYCLES = 4_950.0
_ARCH35_V3_SETUP_CYCLES = 12_375.0
_ARCH35_VBS_ONE_CORE_CYCLES_PER_ELEM = 8.0
_ARCH35_COUNTING_SORT_CYCLES_PER_ELEM = 4.2
_ARCH35_MULTICORE_SYNC_CYCLES = 13_200.0
# CANN 9.3 MoeSortMultiCore 4-way merge tree (moe_v3_sort_multi_core_arch35.h +
# moe_v3_mrgsort_arch35.h): critical-path 4/3*N merge bounded by P10 MrgSort4 + GM copy.
_ARCH35_VBS_MERGE_CYCLES_PER_ELEM = 1.85
_ARCH35_V2_SMALL_SETUP_CYCLES = 4_950.0
_ARCH35_V2_SETUP_CYCLES = 10_230.0
_ARCH35_V2_CYCLES_PER_ELEM = 5.35
_ARCH22_V3_SMALL_SETUP_CYCLES = 16_500.0
_ARCH22_V3_SETUP_CYCLES = 46_200.0
_ARCH22_V3_MERGE_SYNC_CYCLES = 29_700.0
_ARCH22_V3_CYCLES_PER_ELEM = 12.2
_ARCH22_V2_SETUP_CYCLES = 15_675.0
_ARCH22_V2_CYCLES_PER_ELEM = 7.59
_PHASE_A_INT32_BUFFERS = 3
_PHASE_A_MASK_BUFFERS = 3
_FULLLOAD_MASK_BUFFERS = 3
_FULLLOAD_INDEX_BUFFERS = 3
_DEFAULT_GATHER_EFFICIENCY_ARCH35 = 0.72
_DEFAULT_GATHER_EFFICIENCY_ARCH22 = 0.68
_ROUTING_GATHER_CAP_RECIPES = frozenset({"route_pack", "moe_init_routing_v3", "moe_init_routing_v2"})


@dataclass(frozen=True)
class MoeInitRoutingTilingDecision:
    """Final emitted CANN 9.3 host tiling decision for ``MoeInitRoutingV3`` / ``V2``."""

    arch_family: str
    api_version: str
    emitted_mode: str
    is_fullload: bool
    counting_sort_mode: str
    counting_sort_rejected_reason: str
    sort_core_num: int
    gather_core_num: int
    total_ub_bytes: int
    avail_ub_bytes: int
    sort_loop_max_elements: int
    cutorigin_ub_required_bytes: int
    ub_live_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_family": self.arch_family,
            "api_version": self.api_version,
            "emitted_mode": self.emitted_mode,
            "is_fullload": self.is_fullload,
            "counting_sort_mode": self.counting_sort_mode,
            "counting_sort_rejected_reason": self.counting_sort_rejected_reason,
            "sort_core_num": self.sort_core_num,
            "gather_core_num": self.gather_core_num,
            "total_ub_bytes": self.total_ub_bytes,
            "avail_ub_bytes": self.avail_ub_bytes,
            "sort_loop_max_elements": self.sort_loop_max_elements,
            "cutorigin_ub_required_bytes": self.cutorigin_ub_required_bytes,
            "ub_live_bytes": self.ub_live_bytes,
        }


def source_operations(assignments, per_owner, active, experts):
    blocks = (assignments + SORT_BLOCK_ROWS - 1) // SORT_BLOCK_ROWS
    sort = {name: PrimitiveInventory({f"source_{name}32_blocks": blocks})
            for name in ("concat", "sort", "extract")}
    count, inverse = [], []
    for owner in range(active):
        rows = min(per_owner, assignments - owner * per_owner)
        # Full-range GATHER: both passes visit every valid element; each
        # adjacent read skips one boundary. No data-dependent warp is inferred.
        count.append(PrimitiveInventory({"source_simt_gm_load32": 2 * (rows + (rows - 1))}))
        inverse.append(PrimitiveInventory({"source_simt_gm_load32": rows,
                                           "source_simt_gm_store32": rows}))
    return sort, tuple(count), tuple(inverse)


def diagnostics(sort, count, inverse, *, experts, declared_roles):
    return {
        "sort": {key: item.to_dict(declared_roles) for key, item in sort.items()},
        "count_by_owner": [item.to_dict(declared_roles) for item in count],
        "inverse_by_owner": [item.to_dict(declared_roles) for item in inverse],
        "sort_domain": "one whole Concat/Sort<float,true>/Extract macro; input_blocks32 is normalization only",
        "sort_limitation": "cross-size merge cost is not established by a constant per-input-block rate",
        "simt_domain": "full-range dropless GATHER; logical INT32 thread accesses, not warp instructions or cache transactions",
        "source_launch_threads": _SOURCE_LAUNCH_THREADS,
        "atomic_count": {"mechanism": "SetAtomicAdd<int32_t>; one DataCopyPad per active owner",
                         "payload_bytes_per_owner": experts * INDEX_BYTES,
                         "shared_target": "all owners address the same expertCountTempGm array",
                         "unpriced": "128-byte transaction count/alignment and shared-line RMW serialization not inferred"},
        "excluded": ("SDK Sort merge expansion", "compiled SIMT warp/branch/address instructions",
                     "data-dependent expert-boundary UB accesses", "SIMT cache/coalescing policy"),
    }


def _align_elements(count: int, elem_size: int) -> int:
    """Mirror CANN ``Align(count, elem_size)`` to 32-byte UB blocks."""
    elems_per_block = max(1, UB_BLOCK_BYTES // max(1, elem_size))
    return align_up(max(0, int(count)), elems_per_block)


def _align_bytes(count: int, elem_size: int) -> int:
    """Mirror CANN ``AlignBytes(count, elem_size)`` to 32-byte UB blocks."""
    return align_up(max(0, int(count)) * max(1, int(elem_size)), UB_BLOCK_BYTES)


def _is_dynamic_quant_mode(quant_mode: int) -> bool:
    return quant_mode >= QUANT_MODE_DYNAMIC


def _calc_arch35_fullload_remain_ub(
    *,
    total_length: int,
    cols: int,
    experts: int,
    elem_bytes: int,
    per_core_tokens: int,
    avail_ub_bytes: int,
    quant_mode: int,
) -> tuple[int, int]:
    """Mirror ``MoeInitRoutingV3TilingArch35::CalcFullLoadRemainUb`` (`L2017-2055`)."""
    tile_length = _align_elements(total_length, INDEX_BYTES)
    sort_num = align_up(tile_length, SORT_BLOCK_ROWS)
    sort_space = sort_num * INDEX_BYTES * SINGLE_CORE_SORT_BUFFERS
    row_idx_space = sort_num * INDEX_BYTES * ROW_IDX_UB_BUFFERS
    expert_space = align_up(experts * INT64_ELEM_BYTES, UB_BLOCK_BYTES) * EXPERT_COUNT_UB_BUFFERS
    gather_space = align_up(cols * elem_bytes, UB_BLOCK_BYTES) * per_core_tokens
    used = sort_space + row_idx_space + expert_space + FULLLOAD_UB_RESERVE_BYTES
    if quant_mode == QUANT_MODE_UNQUANT:
        used += gather_space + UB_BLOCK_BYTES
    elif quant_mode == QUANT_MODE_STATIC:
        x_aligned_count = _align_elements(cols, 1)
        quant_space = x_aligned_count * STATIC_QUANT_FULLLOAD_COLS_BUFFERS * per_core_tokens
        used += gather_space + quant_space
    elif _is_dynamic_quant_mode(quant_mode):
        if quant_mode == QUANT_MODE_INT4_DYNAMIC:
            in_space = (
                _align_bytes(cols, FP32_ELEM_BYTES)
                if elem_bytes == FP32_ELEM_BYTES
                else BF16_TO_FP32_SCALE_FACTOR * _align_bytes(cols, elem_bytes)
            ) * INT4_DYNAMIC_SMOOTH_SCALE_BUFFERS
            smooth_space = _align_bytes(cols, FP32_ELEM_BYTES)
            out_space = _align_bytes(math.ceil(cols / 2), 1)
            calc_space = _align_bytes(cols, FP32_ELEM_BYTES)
            scale_space = UB_BLOCK_BYTES * INT4_DYNAMIC_SMOOTH_SCALE_BUFFERS
            used += in_space + smooth_space + calc_space + out_space + scale_space
        else:
            x_aligned_count = _align_elements(cols, UB_BLOCK_BYTES)
            quant_space = x_aligned_count * DYNAMIC_QUANT_FULLLOAD_COLS_BUFFERS
            scale_space = UB_BLOCK_BYTES * INT4_DYNAMIC_SMOOTH_SCALE_BUFFERS
            used += quant_space + scale_space
    return avail_ub_bytes - used, used


def _estimate_arch35_counting_sort_fullload_ub(
    *,
    per_core_tokens: int,
    top_k: int,
    cols: int,
    experts: int,
    actual_expert_num: int,
    elem_bytes: int,
    aiv_core_num: int,
    quant_mode: int,
    expert_tokens_num_type: int,
    is_input_scale: bool,
) -> int:
    """Mirror ``EstimateArch35CountingSortFullLoadUB`` (`L2145-2220`)."""
    if per_core_tokens <= 0:
        return -1
    core_entries = per_core_tokens * top_k
    entries_aligned = align_up(core_entries, MASK_STRIDE_ELEMS)
    mask_bytes = align_up(math.ceil(entries_aligned / COUTSORT_ALIGN_BLOCK_ELEMENTS), UB_BLOCK_BYTES)
    expert_count_stride = align_up(actual_expert_num, COUTSORT_ALIGN_BLOCK_ELEMENTS)
    cols_aligned = align_up(cols * elem_bytes, UB_BLOCK_BYTES) // max(1, elem_bytes)

    total = align_up(per_core_tokens * cols_aligned * elem_bytes, UB_BLOCK_BYTES)
    total += align_up(core_entries * INDEX_BYTES, UB_BLOCK_BYTES)
    if is_input_scale and quant_mode == QUANT_MODE_UNQUANT:
        total += align_up(per_core_tokens * UB_BLOCK_BYTES, UB_BLOCK_BYTES)
    total += align_up(expert_count_stride * INDEX_BYTES, UB_BLOCK_BYTES)
    total += align_up(aiv_core_num * expert_count_stride * INDEX_BYTES, UB_BLOCK_BYTES)
    if expert_tokens_num_type == EXPERT_TOKENS_TYPE_KEY_VALUE:
        et_elems = min(actual_expert_num + 1, experts) * 2
        et_bytes = align_up(et_elems * INT64_ELEM_BYTES, UB_BLOCK_BYTES)
    else:
        et_bytes = align_up(actual_expert_num * INT64_ELEM_BYTES, UB_BLOCK_BYTES)
        intlv_bytes = align_up((COUTSORT_HIST_BIN_NUM // 2) * INDEX_BYTES, UB_BLOCK_BYTES)
        et_bytes = max(et_bytes, intlv_bytes)
    total += et_bytes
    total += align_up(expert_count_stride * INDEX_BYTES, UB_BLOCK_BYTES)
    total += align_up(entries_aligned * 2 * INDEX_BYTES, UB_BLOCK_BYTES)
    total += align_up(entries_aligned * FP32_ELEM_BYTES, UB_BLOCK_BYTES)
    total += mask_bytes * _FULLLOAD_MASK_BUFFERS
    total += align_up(entries_aligned * INDEX_BYTES, UB_BLOCK_BYTES) * _FULLLOAD_INDEX_BUFFERS
    total += align_up(core_entries + COUTSORT_HIST_U8_REPEAT, UB_BLOCK_BYTES)
    total += align_up(COUTSORT_HIST_BIN_NUM * UINT16_ELEM_BYTES, UB_BLOCK_BYTES)
    total += align_up(min(expert_count_stride, COUTSORT_HIST_BIN_NUM) * INDEX_BYTES, UB_BLOCK_BYTES)
    if quant_mode != QUANT_MODE_UNQUANT:
        total += align_up(cols_aligned, UB_BLOCK_BYTES)
        total += align_up(COUTSORT_ALIGN_BLOCK_ELEMENTS * FP32_ELEM_BYTES, UB_BLOCK_BYTES)
        if quant_mode == QUANT_MODE_DYNAMIC and is_input_scale:
            total += align_up(cols_aligned * FP32_ELEM_BYTES, UB_BLOCK_BYTES)
    row_aligned_bytes = max(1, cols_aligned * elem_bytes)
    aggr_out_rows = AGGR_BUF_BYTES_A5 // row_aligned_bytes
    if (
        aggr_out_rows >= 2
        and actual_expert_num <= COUTSORT_FULLLOAD_AGGR_MAX_EXPERTS
        and quant_mode == QUANT_MODE_UNQUANT
    ):
        total += align_up(core_entries * INDEX_BYTES, UB_BLOCK_BYTES)
        total += align_up(actual_expert_num * INDEX_BYTES, UB_BLOCK_BYTES) * 2
        total += align_up(AGGR_BUF_BYTES_A5, UB_BLOCK_BYTES)
    return total


def _arch35_cutorigin_ub_bytes(
    *,
    expert_count_stride: int,
    need_core_num: int,
    avail_ub_bytes: int,
) -> tuple[int, int, int]:
    """Mirror ``ComputeArch35CountingSortCutOriginBufSizes`` (`L2286-2309`)."""
    chunk_aligned = align_up(COUTSORT_FILTER_CHUNK_SIZE, COUTSORT_ALIGN_BLOCK_ELEMENTS)
    expert_count_align = align_up(expert_count_stride * INDEX_BYTES, UB_BLOCK_BYTES)
    persistent_size = expert_count_align * 2
    phase_a_size = align_up(chunk_aligned * INDEX_BYTES, UB_BLOCK_BYTES)
    phase_a_size += align_up(chunk_aligned * FP32_ELEM_BYTES, UB_BLOCK_BYTES)
    mask_bytes_a = math.ceil(chunk_aligned / COUTSORT_ALIGN_BLOCK_ELEMENTS)
    phase_a_size += mask_bytes_a * _PHASE_A_MASK_BUFFERS
    phase_a_size += align_up(chunk_aligned * INDEX_BYTES, UB_BLOCK_BYTES) * _PHASE_A_INT32_BUFFERS

    max_batch_buf = avail_ub_bytes - persistent_size - 2 * expert_count_align - COUTSORT_UB_MARGIN_BYTES
    all_cores_buf = align_up(need_core_num * expert_count_stride * INDEX_BYTES, UB_BLOCK_BYTES)
    batch_buf_size = min(all_cores_buf, max(max_batch_buf, expert_count_align))
    pairs_batch_slot = align_up(HALF_COUTSORT_FILTER_CHUNK_SIZE * INDEX_BYTES, UB_BLOCK_BYTES)
    scatter_temp_size = pairs_batch_slot * 2 + UB_BLOCK_BYTES
    phase_b_size = 2 * expert_count_align + batch_buf_size + scatter_temp_size
    return persistent_size, phase_a_size, phase_b_size


def _vbs_multicore_count(total_length: int, sort_loop_max: int, aiv_core_num: int) -> int:
    """Mirror ``Tiling4VBSMultiCoreCompute`` (`L1385-1403`): ``min(4^ceil(log4(ceil(N/max))), aiv)``."""
    raw_cores = math.ceil(max(1, total_length) / max(1, sort_loop_max))
    if raw_cores <= 1:
        return 1
    levels = math.ceil(math.log(raw_cores, MRG_SORT_FAN_IN))
    need_cores = min(int(MRG_SORT_FAN_IN ** levels), max(1, aiv_core_num))
    per_core = total_length // need_cores
    floor_aligned = per_core - (per_core % SORT_BLOCK_ROWS)
    last_core = total_length - (need_cores - 1) * floor_aligned
    ceil_aligned = per_core + SORT_BLOCK_ROWS - (per_core % SORT_BLOCK_ROWS)
    if last_core > ceil_aligned and ceil_aligned > 0:
        return min(need_cores, math.ceil(total_length / ceil_aligned))
    return need_cores


def select_moe_init_routing_tiling(
    *,
    tokens: int,
    top_k: int,
    cols: int,
    experts: int,
    elem_bytes: int,
    arch_family: str,
    aiv_core_num: int,
    total_ub_bytes: int,
    api_version: str = "v3",
    quant_mode: int = QUANT_MODE_UNQUANT,
    drop_pad_mode: int = DROP_PAD_MODE_DROPLESS,
    expert_start: int = 0,
    expert_end: int | None = None,
    expanded_dtype: str = "bf16",
    expert_tokens_num_type: int = EXPERT_TOKENS_TYPE_CUMSUM,
    is_input_scale: bool = False,
) -> MoeInitRoutingTilingDecision:
    """[Cohesive-Pipeline] Bind the exact final emitted CANN 9.3 tiling mode for ``MoeInitRoutingV3``/``V2``."""
    n_tok = max(0, int(tokens))
    k_val = max(0, int(top_k))
    total_length = n_tok * k_val
    c_val = max(0, int(cols))
    e_num = max(1, int(experts))
    e_start = max(0, int(expert_start))
    e_end = e_num if expert_end is None else int(expert_end)
    actual_experts = max(0, e_end - e_start)
    elem_b = max(1, int(elem_bytes))
    cores = max(1, int(aiv_core_num))
    ub_total = max(0, int(total_ub_bytes))
    ver = "v2" if str(api_version).strip().lower() == "v2" else "v3"
    arch = str(arch_family).strip().upper()
    gather_per_core = math.ceil(total_length / cores) if total_length > 0 else 0
    gather_cores = math.ceil(total_length / gather_per_core) if gather_per_core > 0 else 0

    if arch != "A5":
        avail_a3 = ub_total
        sort_max_a3 = min(
            (avail_a3 // SORT_LOOP_UB_BYTES_PER_ELEM) // SORT_BLOCK_ROWS * SORT_BLOCK_ROWS,
            SORT_API_MAX_ELEM,
        )
        sort_cores_a3 = 1 if total_length <= max(1, sort_max_a3) else _vbs_multicore_count(total_length, max(1, sort_max_a3), cores)
        mode_a3 = "arch22_v2_pipeline" if ver == "v2" else "arch22_v3_pipeline"
        return MoeInitRoutingTilingDecision(
            arch_family=arch or "A3",
            api_version=ver,
            emitted_mode=mode_a3,
            is_fullload=False,
            counting_sort_mode="none",
            counting_sort_rejected_reason="not_arch35_v3",
            sort_core_num=sort_cores_a3 if total_length > 0 else 0,
            gather_core_num=gather_cores,
            total_ub_bytes=ub_total,
            avail_ub_bytes=avail_a3,
            sort_loop_max_elements=max(SORT_BLOCK_ROWS, sort_max_a3),
            cutorigin_ub_required_bytes=0,
            ub_live_bytes=min(avail_a3, align_up(c_val * elem_b, UB_BLOCK_BYTES) + UB_BLOCK_BYTES),
        )

    avail_ub = max(0, ub_total - SIMT_DCACHE_BYTES)
    sort_loop_max = min(
        (avail_ub // SORT_LOOP_UB_BYTES_PER_ELEM) // SORT_BLOCK_ROWS * SORT_BLOCK_ROWS,
        SORT_API_MAX_ELEM,
    )
    sort_loop_max = max(SORT_BLOCK_ROWS, sort_loop_max)

    if ver == "v2":
        sort_cores_v2 = 1 if total_length <= sort_loop_max else _vbs_multicore_count(total_length, sort_loop_max, cores)
        return MoeInitRoutingTilingDecision(
            arch_family="A5",
            api_version="v2",
            emitted_mode="arch35_v2_pipeline",
            is_fullload=False,
            counting_sort_mode="none",
            counting_sort_rejected_reason="not_arch35_v3",
            sort_core_num=sort_cores_v2 if total_length > 0 else 0,
            gather_core_num=gather_cores,
            total_ub_bytes=ub_total,
            avail_ub_bytes=avail_ub,
            sort_loop_max_elements=sort_loop_max,
            cutorigin_ub_required_bytes=0,
            ub_live_bytes=min(avail_ub, align_up(c_val * elem_b, UB_BLOCK_BYTES) + UB_BLOCK_BYTES),
        )

    # 1. Ordinary full-load early exit (moe_init_routing_v3_tiling_arch35.cpp:2057-2086, 2117).
    is_fullload = False
    fullload_ub_used = 0
    if drop_pad_mode != DROP_PAD_MODE_DROPPAD and c_val > 0 and 0 < total_length <= sort_loop_max:
        if e_start == 0 and e_end == e_num and not _is_dynamic_quant_mode(quant_mode):
            q_tok, rem_tok = divmod(n_tok, cores)
            per_core_tok = q_tok + (1 if rem_tok <= 1 else 2)
        else:
            per_core_tok = 1
        remain_ub, fullload_ub_used = _calc_arch35_fullload_remain_ub(
            total_length=total_length,
            cols=c_val,
            experts=e_num,
            elem_bytes=elem_b,
            per_core_tokens=per_core_tok,
            avail_ub_bytes=avail_ub,
            quant_mode=quant_mode,
        )
        is_fullload = remain_ub > 0

    if is_fullload:
        return MoeInitRoutingTilingDecision(
            arch_family="A5",
            api_version="v3",
            emitted_mode="arch35_ordinary_fullload",
            is_fullload=True,
            counting_sort_mode="none",
            counting_sort_rejected_reason="ordinary_fullload_early_exit",
            sort_core_num=1,
            gather_core_num=gather_cores,
            total_ub_bytes=ub_total,
            avail_ub_bytes=avail_ub,
            sort_loop_max_elements=sort_loop_max,
            cutorigin_ub_required_bytes=0,
            ub_live_bytes=min(avail_ub, fullload_ub_used),
        )

    # 2. CountingSort applicability + FullLoad priority + CutOrigin with final UB rejection (L2088-2360).
    applicable = (
        c_val > 0
        and e_num <= COUTSORT_MAX_EXPERT_NUM
        and quant_mode in {QUANT_MODE_UNQUANT, QUANT_MODE_STATIC}
        and 0 < actual_experts <= COUTSORT_MAX_ACTUAL_EXPERT_NUM
        and (drop_pad_mode != DROP_PAD_MODE_DROPPAD or n_tok >= COUTSORT_DROPPAD_MIN_TOKENS)
    )
    rejected_reason = "not_applicable"
    cutorigin_ub_req = 0
    if applicable and total_length > 0:
        per_core_tokens_est = math.ceil(n_tok / cores)
        need_core_num = math.ceil(n_tok / max(1, per_core_tokens_est))
        est_ub = _estimate_arch35_counting_sort_fullload_ub(
            per_core_tokens=per_core_tokens_est,
            top_k=k_val,
            cols=c_val,
            experts=e_num,
            actual_expert_num=actual_experts,
            elem_bytes=elem_b,
            aiv_core_num=cores,
            quant_mode=quant_mode,
            expert_tokens_num_type=expert_tokens_num_type,
            is_input_scale=is_input_scale,
        )
        norm_exp_dt = str(expanded_dtype or "bf16").strip().lower()
        fullload_cond = (
            0 < est_ub <= avail_ub - FULLLOAD_UB_RESERVE_BYTES
            and quant_mode == QUANT_MODE_UNQUANT
            and drop_pad_mode == DROP_PAD_MODE_DROPLESS
            and actual_experts <= COUTSORT_FULLLOAD_MAX_EXPERTS
            and norm_exp_dt in _COUNTING_SORT_FULLLOAD_DTYPES
        )
        if fullload_cond:
            return MoeInitRoutingTilingDecision(
                arch_family="A5",
                api_version="v3",
                emitted_mode="arch35_counting_sort_fullload",
                is_fullload=False,
                counting_sort_mode="fullload",
                counting_sort_rejected_reason="",
                sort_core_num=need_core_num,
                gather_core_num=need_core_num,
                total_ub_bytes=ub_total,
                avail_ub_bytes=avail_ub,
                sort_loop_max_elements=sort_loop_max,
                cutorigin_ub_required_bytes=0,
                ub_live_bytes=est_ub,
            )
        x_data_size = n_tok * c_val * elem_b
        cutorigin_cond = (
            x_data_size * CUTORIGIN_XDATA_SCALE >= ub_total * CUTORIGIN_UB_SCALE
            and actual_experts <= COUTSORT_CUTORIGIN_MAX_EXPERTS
            and total_length >= DOUBLE_COUTSORT_FILTER_CHUNK_SIZE
        )
        if cutorigin_cond:
            expert_count_stride = align_up(actual_experts, COUTSORT_ALIGN_BLOCK_ELEMENTS)
            persistent_sz, phase_a_sz, phase_b_sz = _arch35_cutorigin_ub_bytes(
                expert_count_stride=expert_count_stride,
                need_core_num=need_core_num,
                avail_ub_bytes=avail_ub,
            )
            cutorigin_ub_req = persistent_sz + max(phase_a_sz, phase_b_sz)
            if cutorigin_ub_req <= avail_ub:
                return MoeInitRoutingTilingDecision(
                    arch_family="A5",
                    api_version="v3",
                    emitted_mode="arch35_counting_sort_cutorigin",
                    is_fullload=False,
                    counting_sort_mode="cutorigin",
                    counting_sort_rejected_reason="",
                    sort_core_num=need_core_num,
                    gather_core_num=gather_cores,
                    total_ub_bytes=ub_total,
                    avail_ub_bytes=avail_ub,
                    sort_loop_max_elements=sort_loop_max,
                    cutorigin_ub_required_bytes=cutorigin_ub_req,
                    ub_live_bytes=cutorigin_ub_req,
                )
            rejected_reason = "cutorigin_ub_exceeded"
        else:
            rejected_reason = "below_cutorigin_threshold"

    # 3. Normal VBS fallback (1-core when N <= sortLoopMaxElement_, else 4^k multi-core).
    if total_length <= sort_loop_max:
        return MoeInitRoutingTilingDecision(
            arch_family="A5",
            api_version="v3",
            emitted_mode="arch35_vbs_one_core",
            is_fullload=False,
            counting_sort_mode="none",
            counting_sort_rejected_reason=rejected_reason,
            sort_core_num=1 if total_length > 0 else 0,
            gather_core_num=gather_cores,
            total_ub_bytes=ub_total,
            avail_ub_bytes=avail_ub,
            sort_loop_max_elements=sort_loop_max,
            cutorigin_ub_required_bytes=cutorigin_ub_req,
            ub_live_bytes=min(avail_ub, align_up(total_length * INDEX_BYTES, UB_BLOCK_BYTES)),
        )
    mc_cores = _vbs_multicore_count(total_length, sort_loop_max, cores)
    return MoeInitRoutingTilingDecision(
        arch_family="A5",
        api_version="v3",
        emitted_mode="arch35_vbs_multi_core",
        is_fullload=False,
        counting_sort_mode="none",
        counting_sort_rejected_reason=rejected_reason,
        sort_core_num=mc_cores,
        gather_core_num=gather_cores,
        total_ub_bytes=ub_total,
        avail_ub_bytes=avail_ub,
        sort_loop_max_elements=sort_loop_max,
        cutorigin_ub_required_bytes=cutorigin_ub_req,
        ub_live_bytes=min(avail_ub, align_up(sort_loop_max * INDEX_BYTES, UB_BLOCK_BYTES)),
    )


def _geometry_arch_family(geometry) -> str:
    dp_arch = getattr(getattr(geometry, "datapath", None), "compute_arch", None)
    ca = dp_arch or getattr(geometry, "compute_arch", None)
    arch_id = str(getattr(ca, "arch_id", "") or getattr(ca, "preset", "") or "").strip().lower()
    if arch_id in _ARCH35_IDS:
        return "A5"
    if "2201" in arch_id:
        return "A3"
    if "910b" in arch_id:
        return "A2"
    return ""


def _resolve_routing_aiv_budget(geometry, arch_family: str) -> tuple[int, tuple[int, ...]]:
    default_aiv = _DEFAULT_ARCH35_AIV_UNITS if arch_family == "A5" else _DEFAULT_ARCH22_AIV_UNITS
    die_aiv = max(1, int(dict(getattr(geometry, "resource_units", ()) or ()).get("vector", default_aiv)))
    owners = getattr(geometry, "stream_owners", None)
    if owners is not None and int(getattr(owners, "aiv_limit", 0) or 0) > 0:
        aiv_units = min(die_aiv, int(owners.aiv_limit))
        pool = owners.aiv if owners.isolation == "disjoint" and owners.aiv else tuple(range(aiv_units))
        return max(1, min(aiv_units, len(pool))), pool
    return die_aiv, tuple(range(die_aiv))


def _resolve_routing_ub_bytes(geometry, arch_family: str) -> int:
    raw_ub = dict(getattr(geometry, "buffers", ()) or ()).get("ub")
    if raw_ub is not None and int(raw_ub) > 0:
        return int(raw_ub)
    return _DEFAULT_ARCH35_UB_BYTES if arch_family == "A5" else _DEFAULT_ARCH22_UB_BYTES


def _infer_routing_dims(op) -> tuple[int, int, int, int, int, str, int, int, int | None]:
    """Extract ``(tokens, top_k, cols, experts, elem_bytes, api_ver, quant_mode, e_start, e_end)``."""
    meta = dict(getattr(op, "metadata", ()) or ())
    shape = tuple(getattr(op, "local_shape", ()) or getattr(op, "semantic_shape", ()) or ())
    tokens = int(meta.get("tokens") or (shape[0] if len(shape) >= 1 else 0) or 0)
    top_k = int(meta.get("top_k") or (shape[1] if len(shape) >= 2 else 0) or 0)
    experts = int(meta.get("num_experts") or 0)
    elem_b = max(1, int(dtype_bytes(str(getattr(op, "dtype", "bf16") or "bf16"))))
    cols = int(
        meta.get("cols")
        or meta.get("width")
        or (shape[2] if len(shape) >= 3 else 0)
        or meta.get("hidden_size")
        or 0
    )
    if cols <= 0 and tokens > 0 and top_k > 0:
        read_b = float(getattr(op, "mte2_bytes", 0.0) or 0.0)
        payload_read = max(0.0, read_b - float(tokens * top_k * INDEX_BYTES))
        est_cols = int(round(payload_read / float(max(1, tokens * elem_b))))
        cols = max(0, est_cols)
    native_kind = str(meta.get("native_kind") or "").strip().lower()
    recipe_name = str(getattr(op, "recipe", "") or "").strip().lower()
    api_ver = "v2" if ("v2" in native_kind or recipe_name == "moe_init_routing_v2") else "v3"
    routing_blob = meta.get("moe_init_routing")
    if "quant_mode" in meta:
        quant_mode = int(meta["quant_mode"])
    elif isinstance(routing_blob, dict) and routing_blob.get("quant_mode") is not None:
        quant_mode = int(routing_blob["quant_mode"])
    else:
        quant_mode = QUANT_MODE_UNQUANT
    e_range = meta.get("expert_range")
    if isinstance(e_range, (tuple, list)) and len(e_range) == 2:
        e_start, e_end = int(e_range[0]), int(e_range[1])
    else:
        e_start, e_end = 0, None
    return tokens, top_k, cols, experts, elem_b, api_ver, quant_mode, e_start, e_end


def _clock_period_ms(context, geometry, arch_family: str) -> float:
    tbl = getattr(context, "primitive_table", None)
    dp = getattr(context, "datapath", None) or getattr(geometry, "datapath", None)
    if tbl is not None and dp is not None:
        env = resolve_dispatch_envelope(tbl, dp)
        if env is not None and env.clock_period_ms > 0.0:
            return float(env.clock_period_ms)
    raw_clock = getattr(dp, "clock_hz", None) if dp is not None else None
    if raw_clock is None and dp is not None and getattr(dp, "compute_arch", None) is not None:
        raw_clock = getattr(dp.compute_arch.declared, "clock_hz", None)
    if raw_clock is not None and float(raw_clock) > 0.0:
        return _MS_PER_SECOND / float(raw_clock)
    rates = dict(getattr(geometry, "rates", ()) or ())
    units = dict(getattr(geometry, "resource_units", ()) or ())
    vec_rate = float(rates.get("vector", 0.0) or 0.0)
    aiv_cnt = max(1, int(units.get("vector", _DEFAULT_ARCH35_AIV_UNITS if arch_family == "A5" else _DEFAULT_ARCH22_AIV_UNITS)))
    lanes = _ARCH35_VECTOR_FP32_LANES_PER_AIV if arch_family == "A5" else _ARCH22_VECTOR_FP32_LANES_PER_AIV
    if vec_rate > 0.0:
        inferred_hz = (vec_rate * _MS_PER_SECOND) / (float(aiv_cnt) * lanes)
        if inferred_hz > 0.0:
            return _MS_PER_SECOND / inferred_hz
    return 0.0


def _routing_sort_stage_cycles(decision: MoeInitRoutingTilingDecision, assignments: int) -> float:
    """Multi-stage sort/histogram/prefix-sum/barrier cycles prior to GatherOut."""
    if assignments <= 0:
        return 0.0
    n_f = float(assignments)
    mode = decision.emitted_mode
    if mode in {"arch35_ordinary_fullload", "arch35_vbs_one_core"}:
        setup_cyc = (
            _ARCH35_V3_SMALL_SETUP_CYCLES
            if (mode == "arch35_ordinary_fullload" and assignments <= _ARCH35_SMALL_ELEMS)
            else _ARCH35_V3_SETUP_CYCLES
        )
        return setup_cyc + _ARCH35_VBS_ONE_CORE_CYCLES_PER_ELEM * n_f
    if mode in {"arch35_counting_sort_cutorigin", "arch35_counting_sort_fullload"}:
        return _ARCH35_V3_SETUP_CYCLES + _ARCH35_COUNTING_SORT_CYCLES_PER_ELEM * n_f
    if mode == "arch35_vbs_multi_core":
        sort_cores = max(1, decision.sort_core_num)
        per_core = math.ceil(assignments / sort_cores)
        merge_levels = max(1, math.ceil(math.log(max(2, sort_cores), MRG_SORT_FAN_IN)))
        return (
            _ARCH35_V3_SETUP_CYCLES
            + _ARCH35_MULTICORE_SYNC_CYCLES * float(merge_levels)
            + _ARCH35_VBS_ONE_CORE_CYCLES_PER_ELEM * float(per_core)
            + _ARCH35_VBS_MERGE_CYCLES_PER_ELEM * n_f
        )
    if mode == "arch35_v2_pipeline":
        if assignments <= _ARCH35_SMALL_ELEMS:
            return _ARCH35_V2_SMALL_SETUP_CYCLES + _ARCH35_V2_CYCLES_PER_ELEM * n_f
        sync_cyc = _ARCH35_MULTICORE_SYNC_CYCLES if assignments >= DOUBLE_COUTSORT_FILTER_CHUNK_SIZE else 0.0
        return _ARCH35_V2_SETUP_CYCLES + sync_cyc + _ARCH35_V2_CYCLES_PER_ELEM * n_f
    if mode == "arch22_v2_pipeline":
        return _ARCH22_V2_SETUP_CYCLES + _ARCH22_V2_CYCLES_PER_ELEM * n_f
    if assignments <= _ARCH22_V3_SMALL_ELEMS:
        return _ARCH22_V3_SMALL_SETUP_CYCLES + _ARCH22_V3_CYCLES_PER_ELEM * n_f
    merge_sync = _ARCH22_V3_MERGE_SYNC_CYCLES if assignments >= DOUBLE_COUTSORT_FILTER_CHUNK_SIZE else 0.0
    return _ARCH22_V3_SETUP_CYCLES + merge_sync + _ARCH22_V3_CYCLES_PER_ELEM * n_f


def _should_use_moe_init_planner(op, geometry) -> bool:
    arch = _geometry_arch_family(geometry)
    if not arch:
        return False
    recipe_name = str(getattr(op, "recipe", "") or "")
    if recipe_name not in _ROUTING_GATHER_CAP_RECIPES:
        return False
    tokens, top_k, _, experts, _, _, _, _, _ = _infer_routing_dims(op)
    return tokens > 0 and top_k > 0 and experts > 0


def build_moe_init_routing(op, geometry) -> OperatorPlan:
    """Build CANN 9.3 multi-stage sort/CountingSort + HBM GatherOut plan."""
    from mindie_agent.sim.prediction.physical_recipe_base import build_plan
    from mindie_agent.sim.prediction.operators.vector.vector_pipeline import AIVTiledVectorAndGatherRecipe

    if not _should_use_moe_init_planner(op, geometry):
        return build_plan(AIVTiledVectorAndGatherRecipe(), op, geometry)
    arch = _geometry_arch_family(geometry)
    meta = dict(getattr(op, "metadata", ()) or ())
    tokens, top_k, cols, experts, elem_b, api_ver, quant_mode, e_start, e_end = _infer_routing_dims(op)
    aiv_units, aiv_pool = _resolve_routing_aiv_budget(geometry, arch)
    total_ub = _resolve_routing_ub_bytes(geometry, arch)
    drop_pad_mode = int(meta.get("drop_pad_mode", DROP_PAD_MODE_DROPLESS) or 0)
    expert_tokens_num_type = int(meta.get("expert_tokens_num_type", EXPERT_TOKENS_TYPE_CUMSUM) or 0)
    expanded_dtype = str(meta.get("output_format") or meta.get("activation_payload_format") or getattr(op, "dtype", "bf16") or "bf16")
    is_input_scale = bool(meta.get("has_input_scale") or meta.get("is_input_scale"))
    decision = select_moe_init_routing_tiling(
        tokens=tokens,
        top_k=top_k,
        cols=cols,
        experts=experts,
        elem_bytes=elem_b,
        arch_family=arch,
        aiv_core_num=aiv_units,
        total_ub_bytes=total_ub,
        api_version=api_ver,
        quant_mode=quant_mode,
        drop_pad_mode=drop_pad_mode,
        expert_start=e_start,
        expert_end=e_end,
        expanded_dtype=expanded_dtype,
        expert_tokens_num_type=expert_tokens_num_type,
        is_input_scale=is_input_scale,
    )
    assignments = tokens * top_k
    read_bytes = float(getattr(op, "mte2_bytes", 0.0) or 0.0)
    write_bytes = float(getattr(op, "mte3_bytes", 0.0) or 0.0)
    hbm_bytes = max(float(getattr(op, "hbm_bytes", 0.0) or 0.0), read_bytes + write_bytes)
    vector_ops = float(getattr(op, "vector_ops", 0.0) or 0.0)
    row_bytes = max(INDEX_BYTES, cols * elem_b)
    work = Work(resources={"hbm": hbm_bytes, "mte2": read_bytes, "mte3": write_bytes, "vector": vector_ops})
    active_gather = max(1, min(decision.gather_core_num, aiv_units))
    owner_schedule = OwnerScheduleSpec(
        owner_kind="aiv",
        tiling_strategy=decision.emitted_mode,
        parallel_axis="routed_assignments",
        work_tiles=assignments,
        launched_owners=active_gather,
        active_owners=active_gather,
        total_owners=aiv_units,
        max_tiles_per_owner=math.ceil(assignments / active_gather),
        residency=OwnerMemoryResidency(
            ub_live_bytes=decision.ub_live_bytes,
            ub_capacity_bytes=total_ub,
            owner_mte2_bytes=read_bytes / float(active_gather),
            owner_mte3_bytes=write_bytes / float(active_gather),
            shared_hbm_read_bytes=read_bytes,
            shared_hbm_write_bytes=write_bytes,
            l2_admission_mode="stream",
        ),
        serial_phases=(
            SerialPhaseSpec("sort_count_index", "vec_reduce", float(assignments), "op"),
            SerialPhaseSpec("gather_out_load", "mte2", read_bytes / float(active_gather), "bytes"),
            SerialPhaseSpec("gather_out_store", "mte3", write_bytes / float(active_gather), "bytes"),
        ),
        dispatch_envelope_source="CANN93_moe_init_routing_tiling",
    )
    native_id = "npu_moe_init_routing_v2" if api_ver == "v2" else "aclnnMoeInitRoutingV3"
    kernel_binding = KernelBinding(
        kernel_id=native_id,
        backend="CANN",
        arch_family=arch,
        submodule="moe_init_routing",
        macro_module="moe_routing",
        readiness="shipping",
        recipe_id=str(getattr(op, "recipe", "route_pack") or "route_pack"),
    )

    def program(context):
        clk_ms = _clock_period_ms(context, geometry, arch)
        sort_ms = _routing_sort_stage_cycles(decision, assignments) * clk_ms
        read_role = context.physical_role("mte2_aiv")
        read_role = read_role if read_role in context.resource_names else context.read_pipe(aiv=0)
        gather_units = tuple(aiv_pool[:active_gather])
        placement = {
            context.resource_names[role]: gather_units
            for role in (read_role, "vector", "mte3")
            if role in context.resource_names
        }
        caps: dict[str, float] = {}
        hbm_name = context.resource_names.get("hbm")
        if hbm_name and hbm_bytes > 0.0:
            hbm_peak_bpms = float(context.rates.get(hbm_name, 0.0) or 0.0)
            tbl = getattr(context, "primitive_table", None)
            cold_gather_bps = resolve_gather_cold_bw(tbl, row_bytes, scatter=True) if tbl is not None else None
            if cold_gather_bps is not None and cold_gather_bps > 0.0:
                gather_bpms = cold_gather_bps / _MS_PER_SECOND
                if hbm_peak_bpms > 0.0:
                    caps[hbm_name] = min(hbm_peak_bpms, gather_bpms)
            elif hbm_peak_bpms > 0.0:
                eta = _DEFAULT_GATHER_EFFICIENCY_ARCH35 if arch == "A5" else _DEFAULT_GATHER_EFFICIENCY_ARCH22
                caps[hbm_name] = hbm_peak_bpms * eta
        gather_work = context.bind(Work(resources={
            "hbm": hbm_bytes, "mte2": read_bytes, "mte3": write_bytes, "vector": vector_ops,
        }))
        return KernelProgram((
            Stage("sort_count_index", latency=sort_ms),
            Stage(
                "gather_out",
                gather_work,
                after=("sort_count_index",),
                caps=caps,
                placement=placement,
            ),
        ))

    return OperatorPlan(work, program, {
        "native_kind": native_id,
        "moe_init_tiling": decision.to_dict(),
        "owner_schedule": owner_schedule.to_dict(),
        "kernel_binding": kernel_binding.to_dict(),
    })


@dataclass(frozen=True)
class ScopedMoeInitRoutingRecipe(PlannedRecipe):
    """Register the CANN 9.3 unquant/static MoE init-routing planner."""

    def prepare(self, op, geometry):
        if not _should_use_moe_init_planner(op, geometry):
            from mindie_agent.sim.prediction.physical_recipe_registry import VECTOR
            return op, VECTOR
        bound, recipe = super().prepare(op, geometry)
        built = build_moe_init_routing(op, geometry)
        built_meta = dict(built.metadata)
        owner_dict = built_meta.get("owner_schedule")
        binding_dict = built_meta.get("kernel_binding")
        updated_meta = tuple(sorted({
            **dict(bound.metadata or ()),
            "moe_init_tiling": built_meta.get("moe_init_tiling"),
        }.items()))
        bound = replace(
            bound,
            owner_schedule=(
                OwnerScheduleSpec.from_dict(owner_dict)
                if isinstance(owner_dict, dict) and hasattr(OwnerScheduleSpec, "from_dict")
                else bound.owner_schedule
            ),
            kernel_binding=(
                KernelBinding.from_dict(binding_dict)
                if isinstance(binding_dict, dict) and hasattr(KernelBinding, "from_dict")
                else bound.kernel_binding
            ),
            metadata=updated_meta,
        )
        return bound, recipe
