# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed execution programs for intra-die MoE gating, packing, and combining.

[Role] Build routing leaf stages and compute per-rank expert-slot work.
[Invariants] Preserve assignment counts, physical slots, and declared routing probabilities.
[Timeouts & Locks] Bounded in-memory calculations with no locks.
[Side-Effect Policy] Return immutable scheduling and feasibility records.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field, replace
from itertools import pairwise
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    MoeRoutingKernelSpec,
    SpecializedVectorAbi,
    VectorNormKernelSpec,
    router_topk_work,
    sort32_topk_work,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.operators.triton import (
    MOE_ROUTING_TRITON_KERNELS,
    TRITON_BUFFER_FEATURE_FLAGS,
    evaluate_triton_program,
    triton_program_for_op,
)
from mindie_agent.sim.prediction.runtime.primitive_program import (
    UB_BLOCK_BYTES,
    plan_sort32_mrgsort4,
)
from mindie_agent.sim.schema.common import (
    ModelingError,
    align_up,
    dtype_bytes,
    inclusion_probability,
    normal_max_order_z,
)
from mindie_agent.sim.schema.json_wire import is_wire_null, wire_array, wire_integer
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.runtime_features import split_routing_features

SORT_BLOCK_ROWS = 32
INDEX_BYTES = int(dtype_bytes("int32"))
_MOE_ROUTING_TRITON_IDS = frozenset(kernel.value for kernel in MOE_ROUTING_TRITON_KERNELS)


# CANN 9.3 ops-transformer/moe/moe_init_routing_v3/op_host/moe_init_routing_v3_tiling_arch35.{h,cpp}
SIMT_DCACHE_BYTES = 64 * 1024
SORT_API_MAX_REPEATS = 255
SORT_API_MAX_ELEM = SORT_BLOCK_ROWS * SORT_API_MAX_REPEATS
SORT_LOOP_UB_BYTES_PER_ELEM = 32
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
QUANT_MODE_MXFP8_E5M2 = 2
QUANT_MODE_MXFP8_E4M3FN = 3
QUANT_MODE_FP8_GROUP_E5M2 = 4
QUANT_MODE_FP8_GROUP_E4M3FN = 5
QUANT_MODE_HIF8_CAST = 6
QUANT_MODE_HIF8_PERTENSOR = 7
QUANT_MODE_HIF8_PERTOKEN = 8
QUANT_MODE_MXFP4_E2M1 = 9
QUANT_MODE_HIF4 = 10
QUANT_MODE_INT4_DYNAMIC = 13
_ARCH35_FULLLOAD_QUANT_MODES = frozenset({
    QUANT_MODE_UNQUANT,
    QUANT_MODE_STATIC,
    QUANT_MODE_DYNAMIC,
    QUANT_MODE_INT4_DYNAMIC,
})
_ARCH22_FULLLOAD_QUANT_MODES = frozenset({
    QUANT_MODE_UNQUANT,
    QUANT_MODE_STATIC,
    QUANT_MODE_DYNAMIC,
})
_ANY_DYNAMIC_QUANT_MODES = frozenset({QUANT_MODE_DYNAMIC, QUANT_MODE_INT4_DYNAMIC})
_MXFPX_NO_QUANT_DTYPES = frozenset({
    "fp8_e5m2", "fp8_e4m3", "fp8_e4m3fn", "float8_e5m2", "float8_e4m3fn",
    "fp4_e2m1", "fp4_e2m1fn", "float4_e2m1", "mxfp8", "mxfp4",
})
_ARCH22_EXPERT_COUNT_UB_BUFFERS = 2
_ARCH22_COUTSORT_MIN_TOKENS = 256
_ARCH22_COUTSORT_MAX_TOKENS = 1024 * 1024
_ARCH22_COUTSORT_STATIC_DROPLESS_MIN_TOKENS = 2560
_ARCH22_COUTSORT_MAX_ACTUAL_EXPERTS = 128
_ARCH22_COUTSORT_FULLLOAD_TOP_K = 8
_INIT_ROUTING_SORT_WORKSPACE_PAIR_BUFFERS = 6
_INIT_ROUTING_SCATTER_WORKSPACE_BUFFERS = 1
_INIT_ROUTING_SYNC_WORKSPACE_PAIRS = 2
_INIT_ROUTING_WS_WRITE_PLANES = 2
_INIT_ROUTING_WS_READ_PLANES = 3
_INIT_ROUTING_BASE_ONE_CORE_SYNCS = 3
_INIT_ROUTING_EXTRA_TOTAL_COUNT_SYNCS = 1
_INIT_ROUTING_BASE_MULTI_CORE_SYNCS = 5
_INIT_ROUTING_COUTSORT_FULLLOAD_SYNCS = 2
_INIT_ROUTING_COUTSORT_CUTORIGIN_SYNCS = 3
_MXFP_QUANT_GROUP_WIDTH = 32
_MXFP_VF_CAST_PASSES = 2
_MXFP_VF_INTERLEAVE_PASSES = 2
_QUANT_DYNAMIC_BASE_ALU_PASSES = 3
_SIGMOID_ALU_OPS_PER_EXPERT = 2
_SIGMOID_SFU_OPS_PER_EXPERT = 2
_SOFTMAX_ALU_OPS_PER_EXPERT = 2
_SOFTMAX_TOPK_SFU_OPS_PER_EXPERT = 2
_FINALIZE_DEFAULT_DEQUANT_GROUP = 32
_COUNTING_SORT_FULLLOAD_DTYPES = frozenset({"int8", "fp16", "float16", "bf16", "bfloat16", "fp32", "float32"})
_PHASE_A_INT32_BUFFERS = 3
_PHASE_A_MASK_BUFFERS = 3
_FULLLOAD_MASK_BUFFERS = 3
_FULLLOAD_INDEX_BUFFERS = 3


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


def _align_elements(count: int, elem_size: int) -> int:
    """Mirror CANN ``Align(count, elem_size)`` to 32-byte UB blocks."""
    elems_per_block = max(1, UB_BLOCK_BYTES // max(1, elem_size))
    return align_up(max(0, int(count)), elems_per_block)


def _align_bytes(count: int, elem_size: int) -> int:
    """Mirror CANN ``AlignBytes(count, elem_size)`` to 32-byte UB blocks."""
    return align_up(max(0, int(count)) * max(1, int(elem_size)), UB_BLOCK_BYTES)


def _is_dynamic_quant_mode(quant_mode: int) -> bool:
    return quant_mode in _ANY_DYNAMIC_QUANT_MODES


def is_arch35_fullload_quant_mode(quant_mode: int, input_dtype: str = "") -> bool:
    """Mirror CANN ``MoeInitRoutingV3TilingArch35::IsSupportFullloadQuantMode``."""
    if quant_mode not in _ARCH35_FULLLOAD_QUANT_MODES:
        return False
    return not (quant_mode == QUANT_MODE_UNQUANT and input_dtype.strip().lower() in _MXFPX_NO_QUANT_DTYPES)


def _calc_arch22_fullload_remain_ub(
    *,
    total_length: int,
    cols: int,
    experts: int,
    elem_bytes: int,
    per_core_tokens: int,
    ub_total_bytes: int,
    quant_mode: int,
) -> tuple[int, int]:
    """Mirror ``MoeInitRountingV3TilingBase::IsFullLoad`` UB accounting on Arch22."""
    tile_length = _align_elements(total_length, INDEX_BYTES)
    sort_num = align_up(tile_length, SORT_BLOCK_ROWS)
    sort_space = sort_num * INDEX_BYTES * SINGLE_CORE_SORT_BUFFERS
    row_idx_space = sort_num * INDEX_BYTES * ROW_IDX_UB_BUFFERS
    expert_space = align_up(experts * INT64_ELEM_BYTES, UB_BLOCK_BYTES) * _ARCH22_EXPERT_COUNT_UB_BUFFERS
    gather_space = align_up(cols * elem_bytes, UB_BLOCK_BYTES) * per_core_tokens
    used = sort_space + row_idx_space + expert_space + FULLLOAD_UB_RESERVE_BYTES
    if quant_mode == QUANT_MODE_UNQUANT:
        used += gather_space + UB_BLOCK_BYTES
    elif quant_mode == QUANT_MODE_STATIC:
        x_aligned_count = _align_elements(cols, 1)
        quant_space = x_aligned_count * STATIC_QUANT_FULLLOAD_COLS_BUFFERS * per_core_tokens
        used += gather_space + quant_space
    elif quant_mode == QUANT_MODE_DYNAMIC:
        quant_space = align_up(cols, UB_BLOCK_BYTES) * DYNAMIC_QUANT_FULLLOAD_COLS_BUFFERS
        scale_space = UB_BLOCK_BYTES * INT4_DYNAMIC_SMOOTH_SCALE_BUFFERS
        used += quant_space + scale_space
    return ub_total_bytes - used, used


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
    need_cores = min(int(math.pow(MRG_SORT_FAN_IN, levels)), max(1, aiv_core_num))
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
    input_dtype: str = "",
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
    ver = str(api_version).strip().lower()
    if ver not in {"v2", "v3"}:
        raise ModelingError(f"moe_init_routing_unsupported_api_version:{api_version}")
    arch = str(arch_family).strip().upper()
    if not arch:
        raise ModelingError(f"moe_init_routing_unsupported_architecture:{arch_family}")
    gather_per_core = math.ceil(total_length / cores) if total_length > 0 else 0
    gather_cores = math.ceil(total_length / gather_per_core) if gather_per_core > 0 else 0

    if arch != "A5":
        avail_a3 = max(0, ub_total - cores * UB_BLOCK_BYTES)
        sort_max_a3 = max(
            SORT_BLOCK_ROWS,
            min(
                (avail_a3 // SORT_LOOP_UB_BYTES_PER_ELEM) // SORT_BLOCK_ROWS * SORT_BLOCK_ROWS,
                SORT_API_MAX_ELEM,
            ),
        )
        if ver == "v3":
            # 1. Arch22 ordinary FullLoad (moe_init_routing_v3_tiling.cpp::IsFullLoad).
            if (
                drop_pad_mode != DROP_PAD_MODE_DROPPAD
                and c_val > 0
                and 0 < total_length <= sort_max_a3
                and quant_mode in _ARCH22_FULLLOAD_QUANT_MODES
            ):
                if e_start == 0 and e_end == e_num and quant_mode != QUANT_MODE_DYNAMIC:
                    q_tok, rem_tok = divmod(n_tok, cores)
                    per_core_tok = q_tok + (1 if rem_tok <= 1 else 2)
                else:
                    per_core_tok = 1
                remain_a3, used_a3 = _calc_arch22_fullload_remain_ub(
                    total_length=total_length,
                    cols=c_val,
                    experts=e_num,
                    elem_bytes=elem_b,
                    per_core_tokens=per_core_tok,
                    ub_total_bytes=ub_total,
                    quant_mode=quant_mode,
                )
                if remain_a3 > 0:
                    return MoeInitRoutingTilingDecision(
                        arch_family=arch,
                        api_version=ver,
                        emitted_mode="arch22_ordinary_fullload",
                        is_fullload=True,
                        counting_sort_mode="none",
                        counting_sort_rejected_reason="ordinary_fullload_early_exit",
                        sort_core_num=1,
                        gather_core_num=gather_cores,
                        total_ub_bytes=ub_total,
                        avail_ub_bytes=avail_a3,
                        sort_loop_max_elements=sort_max_a3,
                        cutorigin_ub_required_bytes=0,
                        ub_live_bytes=min(ub_total, used_a3),
                    )
            # 2. Arch22 CountingSort (moe_init_routing_v3_tiling.cpp::ComputeCountingSortTiling).
            drop_pad_valid = (
                (drop_pad_mode == DROP_PAD_MODE_DROPPAD and n_tok >= COUTSORT_DROPPAD_MIN_TOKENS)
                or (drop_pad_mode == DROP_PAD_MODE_DROPLESS and actual_experts * 2 <= e_num)
            )
            a3_cs_applicable = (
                _ARCH22_COUTSORT_MIN_TOKENS <= n_tok <= _ARCH22_COUTSORT_MAX_TOKENS
                and c_val > 0
                and e_num <= COUTSORT_MAX_EXPERT_NUM
                and quant_mode in {QUANT_MODE_UNQUANT, QUANT_MODE_STATIC}
                and 0 < actual_experts <= _ARCH22_COUTSORT_MAX_ACTUAL_EXPERTS
                and drop_pad_valid
                and not (
                    n_tok <= _ARCH22_COUTSORT_STATIC_DROPLESS_MIN_TOKENS
                    and drop_pad_mode == DROP_PAD_MODE_DROPLESS
                    and quant_mode == QUANT_MODE_STATIC
                )
            )
            if a3_cs_applicable and total_length > 0:
                per_core_tok_cs = math.ceil(n_tok / cores)
                need_cores_cs = math.ceil(n_tok / max(1, per_core_tok_cs))
                est_ub_cs = _estimate_arch35_counting_sort_fullload_ub(
                    per_core_tokens=per_core_tok_cs,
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
                cs_fullload = (
                    0 < est_ub_cs <= ub_total - FULLLOAD_UB_RESERVE_BYTES
                    and quant_mode == QUANT_MODE_UNQUANT
                    and drop_pad_mode == DROP_PAD_MODE_DROPLESS
                    and k_val == _ARCH22_COUTSORT_FULLLOAD_TOP_K
                )
                return MoeInitRoutingTilingDecision(
                    arch_family=arch,
                    api_version=ver,
                    emitted_mode="arch22_counting_sort_fullload" if cs_fullload else "arch22_counting_sort_cutorigin",
                    is_fullload=False,
                    counting_sort_mode="fullload" if cs_fullload else "cutorigin",
                    counting_sort_rejected_reason="",
                    sort_core_num=need_cores_cs,
                    gather_core_num=need_cores_cs,
                    total_ub_bytes=ub_total,
                    avail_ub_bytes=avail_a3,
                    sort_loop_max_elements=sort_max_a3,
                    cutorigin_ub_required_bytes=0,
                    ub_live_bytes=min(ub_total, max(est_ub_cs, align_up(c_val * elem_b, UB_BLOCK_BYTES))),
                )
        sort_cores_a3 = 1 if total_length <= sort_max_a3 else _vbs_multicore_count(total_length, sort_max_a3, cores)
        mode_a3 = "arch22_v2_pipeline" if ver == "v2" else "arch22_v3_pipeline"
        return MoeInitRoutingTilingDecision(
            arch_family=arch,
            api_version=ver,
            emitted_mode=mode_a3,
            is_fullload=False,
            counting_sort_mode="none",
            counting_sort_rejected_reason="not_applicable" if ver == "v3" else "not_arch35_v3",
            sort_core_num=sort_cores_a3 if total_length > 0 else 0,
            gather_core_num=gather_cores,
            total_ub_bytes=ub_total,
            avail_ub_bytes=avail_a3,
            sort_loop_max_elements=sort_max_a3,
            cutorigin_ub_required_bytes=0,
            ub_live_bytes=min(ub_total, align_up(c_val * elem_b, UB_BLOCK_BYTES) + UB_BLOCK_BYTES),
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

    # 1. Ordinary full-load early exit gated strictly by IsSupportFullloadQuantMode ({-1, 0, 1, 13}).
    is_fullload = False
    fullload_ub_used = 0
    if (
        is_arch35_fullload_quant_mode(quant_mode, input_dtype)
        and drop_pad_mode != DROP_PAD_MODE_DROPPAD
        and c_val > 0
        and 0 < total_length <= sort_loop_max
    ):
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
        norm_exp_dt = expanded_dtype.strip().lower()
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


_INDEX_BYTES = 4
_EXPERT_COUNT_BYTES = 8
_FP32_BYTES = 4
_FLOPS_PER_TFLOP = 1e12
_ALU: Final[tuple[PrimitiveId, str]] = ("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
_SFU: Final[tuple[PrimitiveId, str]] = ("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
_REDUCE: Final[tuple[PrimitiveId, str]] = ("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv")
_SORT: Final[tuple[PrimitiveId, str]] = ("P10_sort_topk", "sort_elems_per_s_per_aiv")
_RADIX_BINS = 256
_B16_RADIX_PASSES = 2
_RADIX_SYNC_PER_PASS = 3
_A5_VECTOR_REGISTER_BYTES = 256
_B16_HISTOGRAM_VECTOR_INSTRUCTIONS = 11
_TOPK_MERGE_MAX_AXIS = 1024
_TOPK_SINGLE_BLOCK_ELEMENTS = 15360
_TOPK_MULTI_BLOCK_ELEMENTS = 7680
_TOPK_IMPLEMENTATION = cann_symbols.Topk
_INIT_ROUTING_V3 = cann_symbols.MoeInitRoutingV3
_GATING_MAX_BATCH_ROWS = 128
_GATING_FIXED_FP32_PLANES = 16
_FULL_LOAD_COUNT_SIMT_CALLS = 2  # First and last occurrence of each expert.
_FULL_LOAD_FILTER_ALU_PASSES = 6  # Iota, compare, negate, select, pad, negate.
_FINALIZE_OUTPUT_BUFFER_SLOTS = 2
_GATING_VARIANTS = frozenset({"moe_gating_topk", "moe_gating_topk_hash", SpecializedVectorAbi.ROUTER_SOFTMAX})
_ROW_WAVE_VARIANTS = _GATING_VARIANTS | {"moe_unpermute_finalize"}
DmaRampPoints = tuple[tuple[int, float], ...]
_RoutingStages = tuple[tuple[int, ...], tuple[int, ...], tuple[LeafStageSpec, ...]]


def _port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _port_at(ports: tuple[TensorPortContract, ...], index: int) -> Slot[PortName]:
    return Slot.of(PortName(name)) if index < len(ports) and (name := ports[index].port_name) else EMPTY_SLOT


def _dma_cap(points: DmaRampPoints, accesses: tuple[DirectionalHbmAccess, ...],
             direction: Literal["read", "write"]) -> tuple[PipeCapTerm, ...]:
    size = sum(access.dram_service_bytes for access in accesses)
    if not size or not points or size > points[-1][0]:
        return ()
    for (low, low_ms), (high, high_ms) in pairwise(((0, points[0][1]), *points)):
        if low <= size <= high:
            ms = low_ms + (high_ms - low_ms) * (size - low) / (high - low)
            return (PipeCapTerm("hbm_r" if direction == "read" else "hbm_w", size / ms),)
    return ()


def _service_ms(hw: ResolvedHardwareEnv, primitive: tuple[PrimitiveId, str],
                work_per_owner: float, *, mode: str | None = None) -> float:
    if not work_per_owner:
        return 0.0
    primitive_id, metric = primitive
    band = hw.primitive_band(primitive_id, metric, mode=mode or "")
    if not band.found:
        band = hw.primitive_band(primitive_id, metric, mode=mode or "", stat="certified_upper_capacity")
    if band.found:
        rate = band.value
    else:
        # Bound-only hardware still issues these elements on an AIV. This also
        # gives sort stages a service floor when the P10 band is absent.
        rate = dict(hw.vector_peaks_tflops)["fp32"] * _FLOPS_PER_TFLOP / hw.microarch.value.aiv_count
    return 1_000 * work_per_owner / rate


def _vector(stage_id: str, ops: int, latency_ms: float = 0.0) -> LeafStageSpec:
    return LeafStageSpec(stage_id, ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                         latency_ms=latency_ms)


def _sort_ms(hw: ResolvedHardwareEnv, width: int, rows_per_owner: int, *, element_passes: bool = False) -> float:
    sort = plan_sort32_mrgsort4(width)
    merges = sort.padded_n * sort.merge_passes if element_passes else sort.mrgsort4_beats
    return _service_ms(hw, _SORT, rows_per_owner * (sort.padded_n + merges),
                       mode="sort32_mrgsort4")


def _register_gating(spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv) -> bool:
    return (hw.soc_arch == "A5" and spec.group_count == 1 and spec.num_experts > 1
            and spec.dtype in {"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"}
            and spec.variant == "moe_gating_topk" and spec.selection_mode == "score")


def _gating_batch_rows(spec: MoeRoutingKernelSpec, arch: DieMicroarchSpec) -> int:
    elem_bytes = int(dtype_bytes(spec.dtype))
    ratio = _FP32_BYTES // elem_bytes
    experts = plan_sort32_mrgsort4(spec.num_experts).padded_n
    k_stride = align_up(spec.top_k, UB_BLOCK_BYTES // elem_bytes)
    # Normalized scores, bias, sort scratch and indices share UB with the
    # double-buffered input, weight and index queues.
    fixed = experts * _FP32_BYTES * (_GATING_FIXED_FP32_PLANES + ratio)
    per_row = 2 * (experts * _FP32_BYTES * ratio + k_stride * (_FP32_BYTES + _INDEX_BYTES))
    return max(1, min(_GATING_MAX_BATCH_ROWS, (arch.ub_bytes - fixed) // per_row))


def _gating(spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv, owners: int) -> _RoutingStages:
    rows, experts, top_k = spec.tokens, spec.num_experts, spec.top_k
    groups, group_topk = spec.group_count, spec.group_topk
    if not (1 <= groups <= experts and experts % groups == 0
            and 1 <= group_topk <= groups and 1 <= top_k <= group_topk * (experts // groups)):
        raise ValueError("moe_gating_invalid_expert_groups_or_top_k")
    if spec.selection_mode == "score" and groups > 1 and experts // groups < 2:
        raise ValueError("moe_gating_group_top_two_requires_two_experts")
    rows_per_owner = ceil(rows / owners)
    register_path = _register_gating(spec, hw)
    score_width = plan_sort32_mrgsort4(experts).padded_n if register_path else experts
    reads = [rows * ceil(experts * dtype_bytes(spec.dtype))]
    if spec.selection_mode == "hash":
        reads.extend((rows * _INDEX_BYTES, rows * top_k * _INDEX_BYTES))

    # CANN evaluates scores in FP32 before group selection. When norm_type=softmax
    # with renorm=1 and no group/bias reordering, TopK runs on raw logits first
    # and Softmax executes only on the selected top_k elements (16x-64x smaller).
    topk_before_softmax = (
        spec.norm_type == "softmax"
        and spec.renormalize
        and spec.selection_mode == "score"
        and groups == 1
        and not spec.has_correction_bias
    )
    if topk_before_softmax:
        stages: list[LeafStageSpec] = []
        casts = score_width if dtype_bytes(spec.dtype) < _FP32_BYTES else 0
        if casts:
            stages.append(_vector("cast_logits", rows * casts, _service_ms(hw, _REDUCE, rows_per_owner * casts)))
        stages.append(_vector("expert_topk", router_topk_work(rows, experts, top_k, "expert_topk"),
                              _sort_ms(hw, experts, rows_per_owner, element_passes=register_path)))
        sm_alu = _SOFTMAX_ALU_OPS_PER_EXPERT * top_k + (top_k if spec.routed_scaling_factor != 1.0 else 0)
        sm_sfu = _SOFTMAX_TOPK_SFU_OPS_PER_EXPERT * top_k
        sm_reduce = 2 * max(0, top_k - 1) + (top_k if dtype_bytes(spec.output_dtype) < _FP32_BYTES else 0)
        sm_ms = (
            _service_ms(hw, _ALU, rows_per_owner * sm_alu)
            + _service_ms(hw, _SFU, rows_per_owner * sm_sfu)
            + _service_ms(hw, _REDUCE, rows_per_owner * sm_reduce)
        )
        stages.append(_vector("softmax_topk", rows * (sm_alu + sm_sfu + sm_reduce), sm_ms))
        writes = (rows * ceil(top_k * dtype_bytes(spec.output_dtype)), rows * top_k * _INDEX_BYTES)
        return tuple(reads), writes, tuple(stages)

    match spec.norm_type:
        case "softmax":
            alu, sfu, reduce = _SOFTMAX_ALU_OPS_PER_EXPERT * score_width, score_width, 2 * (score_width - 1)
            if register_path:
                # The register kernel recomputes exp(x - max) in the output pass.
                alu += score_width
                sfu += _SOFTMAX_TOPK_SFU_OPS_PER_EXPERT * score_width  # Second Exp and the final Div.
        case "sigmoid" | "noaux_tc":
            alu = _SIGMOID_ALU_OPS_PER_EXPERT * experts
            sfu = _SIGMOID_SFU_OPS_PER_EXPERT * experts
            reduce = 0
        case "sqrtsoftplus":
            alu, sfu, reduce = 0, _QUANT_DYNAMIC_BASE_ALU_PASSES * experts, 0
    alu += experts * spec.has_correction_bias
    casts = score_width if register_path and dtype_bytes(spec.dtype) < _FP32_BYTES else 0
    score_ms = sum((
        _service_ms(hw, _ALU, rows_per_owner * alu),
        _service_ms(hw, _SFU, rows_per_owner * sfu),
        _service_ms(hw, _REDUCE, rows_per_owner * (reduce + casts)),
    ))
    stages = [_vector("score", rows * (alu + sfu + reduce + casts), score_ms)]
    if spec.selection_mode == "score":
        if groups > 1:
            group_width = experts // groups
            # Grouped TopK (MoeGatingTopKGenerlized): sort each group once
            # (1x Sort32 when group_width <= 32), sum top-2 per group, sort
            # group scores, then 4-way MrgSort only the group_topk winning groups.
            if group_width <= SORT_BLOCK_ROWS:
                in_group_elems = groups * SORT_BLOCK_ROWS
            else:
                g_sort = plan_sort32_mrgsort4(group_width)
                in_group_elems = groups * (g_sort.padded_n + ceil(g_sort.mrgsort4_beats))
            in_group_ms = _service_ms(hw, _SORT, rows_per_owner * in_group_elems, mode="sort32_mrgsort4")
            stages.append(_vector(
                "group_select",
                rows * (in_group_elems + groups) + router_topk_work(rows, groups, group_topk, "expert_topk"),
                in_group_ms
                + _service_ms(hw, _ALU, rows_per_owner * groups)
                + _sort_ms(hw, groups, rows_per_owner),
            ))
            selected_pool = group_topk * group_width
            merge_levels = ceil(math.log(group_topk, MRG_SORT_FAN_IN)) if group_topk > 1 else 0
            merge_ms = (
                _service_ms(hw, _SORT, rows_per_owner * selected_pool * merge_levels, mode="sort32_mrgsort4")
                if merge_levels else 0.0
            )
            stages.append(_vector(
                "expert_topk",
                router_topk_work(rows, selected_pool, top_k, "expert_topk"),
                merge_ms,
            ))
        else:
            stages.append(_vector("expert_topk", router_topk_work(rows, experts, top_k, "expert_topk"),
                                  _sort_ms(hw, experts, rows_per_owner, element_passes=register_path)))

    renorm = spec.renormalize or spec.norm_type == "sqrtsoftplus"
    reduce = (top_k - 1) if renorm else 0
    alu = (top_k + 1 if renorm else 0) + (top_k if spec.routed_scaling_factor != 1.0 else 0)
    reduce += top_k if register_path and dtype_bytes(spec.output_dtype) < _FP32_BYTES else 0
    if alu or reduce:
        stages.append(_vector(
            "selected_weights", rows * (alu + reduce),
            _service_ms(hw, _ALU, rows_per_owner * alu) + _service_ms(hw, _REDUCE, rows_per_owner * reduce),
        ))
    writes = (rows * ceil(top_k * dtype_bytes(spec.output_dtype)), rows * top_k * _INDEX_BYTES)
    return tuple(reads), writes, tuple(stages)


def _pack_spec(spec: MoeRoutingKernelSpec, op: PhysicalKernelOp) -> MoeRoutingKernelSpec:
    # aclnn binds x[N,H] and expertIdx[N,K] independently. For graph-bound
    # routing, the generic logical shape may describe expertIdx.
    indices = next((port for port in op.input_ports if port.port_name == "expert_idx"
                    and len(port.logical_shape) == 2), None)
    spec = replace(spec, variant="moe_init_routing_v3")
    if indices is None:
        return spec
    rows, top_k = indices.logical_shape
    payload = next((port for port in op.input_ports if port is not indices and len(port.logical_shape) == 2
                    and port.logical_shape[0] == rows), None)
    if payload is None:
        return replace(spec, tokens=rows, top_k=top_k)
    return replace(spec, tokens=rows, top_k=top_k, hidden_size=payload.logical_shape[1], dtype=payload.dtype)


def _resolve_init_routing_quant_mode(spec: MoeRoutingKernelSpec, op: PhysicalKernelOp) -> int:
    """Resolve CANN integer quant_mode for MoeInitRoutingV3 tiling."""
    if spec.quant_mode == "dynamic_int8":
        return QUANT_MODE_DYNAMIC
    if spec.quant_mode == "dynamic_mxfp8":
        return QUANT_MODE_MXFP8_E5M2 if spec.output_dtype == DTypeCode.FP8_E5M2 else QUANT_MODE_MXFP8_E4M3FN
    if spec.quant_mode == "dynamic_mxfp4":
        return QUANT_MODE_MXFP4_E2M1
    if op.abi_binding.implementation_id == "ascend_moe_init_routing_v3_mxfp8":
        return QUANT_MODE_MXFP8_E4M3FN
    if (
        spec.output_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}
        and spec.dtype not in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}
    ):
        return QUANT_MODE_MXFP8_E5M2 if spec.output_dtype == DTypeCode.FP8_E5M2 else QUANT_MODE_MXFP8_E4M3FN
    if spec.output_dtype == DTypeCode.FP4_E2M1 and spec.dtype != DTypeCode.FP4_E2M1:
        return QUANT_MODE_MXFP4_E2M1
    return QUANT_MODE_UNQUANT


def _pack_sort_stages(
    *,
    spec: MoeRoutingKernelSpec,
    hw: ResolvedHardwareEnv,
    arch: DieMicroarchSpec,
    aivs: tuple[int, ...],
    die: int,
    tiling: MoeInitRoutingTilingDecision,
    assignments: int,
    packed: int,
    local_experts: int,
    experts: int,
    drop_pad: bool,
    quant_mode_code: int,
    read_replicas: int,
    sort_cores: int,
    a5: bool,
) -> tuple[list[LeafStageSpec], int]:
    """Build FullLoad, CountingSort, or VBS multi-core/one-core routing sort stages."""
    owners = len(aivs)
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
    prefix_work = assignments + (local_experts - 1 if spec.expert_tokens_num_type == "cumsum" else 0)
    prefix_ms = _service_ms(hw, _REDUCE, ceil(prefix_work / owners))
    stages: list[LeafStageSpec] = []
    if tiling.is_fullload:
        simt_ms = (hw.primitive_band("P11_simt", "simt_launch_ns").value_or(0.0)) / 1e6
        filter_ops = assignments * _FULL_LOAD_FILTER_ALU_PASSES
        cast_ops = 2 * assignments
        stages.append(_vector("filter_expert_ids", read_replicas * (filter_ops + cast_ops),
                              _service_ms(hw, _ALU, filter_ops) + _service_ms(hw, _REDUCE, cast_ops)))
        stages.append(LeafStageSpec("sort_expert_ids", latency_ms=_sort_ms(hw, assignments, 1, element_passes=a5)))
        stages.append(LeafStageSpec("valid_expert_extent", latency_ms=simt_ms))
        prefix_ms = (prefix_ms + _FULL_LOAD_COUNT_SIMT_CALLS * simt_ms
                     + local_experts / (arch.clock_hz / 1_000))
        if local_experts == experts and packed:
            stages.append(LeafStageSpec("invert_row_order", latency_ms=_sort_ms(hw, assignments, 1,
                                                                               element_passes=a5)))
        stages.append(_vector("expert_counts", prefix_work, prefix_ms))
        return stages, 0

    if tiling.counting_sort_mode in {"fullload", "cutorigin"}:
        per_core_entries = ceil(assignments / max(1, sort_cores))
        stages.append(_vector("counting_sort_expert_ids", 2 * assignments,
                              _service_ms(hw, _ALU, 2 * per_core_entries)))
        stages.append(_vector("expert_counts", prefix_work, prefix_ms))
        pairs_ws = assignments * 2 * _INDEX_BYTES
        count_ws = sort_cores * align_up(local_experts, COUTSORT_ALIGN_BLOCK_ELEMENTS) * _INDEX_BYTES
        sync_all_count = (
            _INIT_ROUTING_COUTSORT_FULLLOAD_SYNCS
            if tiling.counting_sort_mode == "fullload"
            else _INIT_ROUTING_COUTSORT_CUTORIGIN_SYNCS
        )
        stages.append(LeafStageSpec(
            "routing_workspace_sync",
            latency_ms=sync_all_count * barrier_ns / 1e6,
            hbm_accesses=(*_accesses(die, "write", (pairs_ws, count_ws), arch),
                          *_accesses(die, "read", (pairs_ws, count_ws), arch)),
        ))
        return stages, pairs_ws + count_ws

    if sort_cores > 1:
        per_core_sort = ceil(assignments / sort_cores)
        vbs_ms = _sort_ms(hw, per_core_sort, 1, element_passes=a5)
        merge_levels = max(0, ceil(math.log(sort_cores, MRG_SORT_FAN_IN)) - 1)
        vms_ms = 0.0
        merge_divisor = 1
        for _ in range(merge_levels):
            merge_divisor *= MRG_SORT_FAN_IN
            active_mergers = ceil(sort_cores / merge_divisor)
            vms_ms += _service_ms(hw, _SORT, ceil(assignments / max(1, active_mergers)), mode="sort32_mrgsort4")
        stages.append(LeafStageSpec(
            "sort_expert_ids",
            latency_ms=vbs_ms + vms_ms,
            placement=(PipePlacement("aiv", aivs[:sort_cores]),),
        ))
        stages.append(LeafStageSpec(
            "sort_out_block0",
            latency_ms=_service_ms(hw, _SORT, assignments, mode="sort32_mrgsort4"),
            placement=(PipePlacement("aiv", aivs[:1]),),
        ))
        sync_all_count = _INIT_ROUTING_BASE_MULTI_CORE_SYNCS + merge_levels
    else:
        stages.append(LeafStageSpec(
            "sort_expert_ids",
            latency_ms=_sort_ms(hw, assignments, 1, element_passes=a5),
            placement=(PipePlacement("aiv", aivs[:1]),),
        ))
        need_total_count = local_experts < experts or drop_pad or quant_mode_code != QUANT_MODE_UNQUANT
        sync_all_count = (
            _INIT_ROUTING_BASE_ONE_CORE_SYNCS
            + (_INIT_ROUTING_EXTRA_TOTAL_COUNT_SYNCS if need_total_count else 0)
        )
    stages.append(_vector("expert_counts", prefix_work, prefix_ms))
    sort_ws = assignments * _INDEX_BYTES * _INIT_ROUTING_SORT_WORKSPACE_PAIR_BUFFERS
    scatter_ws = assignments * _INDEX_BYTES * _INIT_ROUTING_SCATTER_WORKSPACE_BUFFERS
    expert_ws = align_up(local_experts, COUTSORT_ALIGN_BLOCK_ELEMENTS) * _INDEX_BYTES * (1 if drop_pad else 2)
    sync_ws = owners * SORT_BLOCK_ROWS * _INIT_ROUTING_SYNC_WORKSPACE_PAIRS
    ws_write_bytes = assignments * _INDEX_BYTES * _INIT_ROUTING_WS_WRITE_PLANES
    ws_read_bytes = assignments * _INDEX_BYTES * _INIT_ROUTING_WS_READ_PLANES
    stages.append(LeafStageSpec(
        "routing_workspace_sync",
        latency_ms=sync_all_count * barrier_ns / 1e6,
        hbm_accesses=(*_accesses(die, "write", (ws_write_bytes, expert_ws), arch),
                      *_accesses(die, "read", (ws_read_bytes, expert_ws), arch)),
    ))
    return stages, sort_ws + scatter_ws + expert_ws + sync_ws


def _pack(
    spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv, aivs: tuple[int, ...], op: PhysicalKernelOp,
    read_points: DmaRampPoints,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[LeafStageSpec, ...], int, int, tuple[Slot[PortName], ...], int, int]:
    owners = len(aivs)
    die = op.occurrence_key[2]
    arch = hw.microarch.value
    routing = spec.routing.value if spec.routing.present else None
    rows, width, experts = spec.tokens, spec.hidden_size, spec.num_experts
    assignments = rows * spec.top_k
    local_experts = spec.expert_range_end - spec.expert_range_start or (
        len(routing.per_expert_token_counts) if routing else experts
    )
    if not 0 < local_experts <= experts or not 0 <= spec.expert_range_start < experts:
        raise ValueError("moe_init_routing_expert_range_invalid")
    expanded = next((port for port in op.output_ports if port.port_name in {"expanded_x", "output"}
                     and len(port.logical_shape) == 2 and port.logical_shape[1] == width), None)
    packed = routing.local_received_tokens if routing else expanded.logical_shape[0] if expanded else assignments
    drop_pad = bool(routing and routing.drop_pad_mode == "drop_pad")
    if drop_pad and routing is not None:
        packed = min(packed, routing.dispatch_capacity_rows)
    a5 = hw.soc_arch == "A5"
    quant_mode_code = _resolve_init_routing_quant_mode(spec, op)
    expert_count_type = (
        EXPERT_TOKENS_TYPE_KEY_VALUE if spec.expert_tokens_num_type == "key_value" else EXPERT_TOKENS_TYPE_CUMSUM
    )
    tiling = select_moe_init_routing_tiling(
        tokens=rows, top_k=spec.top_k, cols=width, experts=experts,
        elem_bytes=ceil(dtype_bytes(spec.dtype)),
        arch_family="A5" if a5 else hw.soc_arch,
        aiv_core_num=owners,
        total_ub_bytes=arch.ub_bytes,
        api_version="v2" if spec.variant == "moe_init_routing_v2" else "v3",
        quant_mode=quant_mode_code,
        drop_pad_mode=DROP_PAD_MODE_DROPPAD if drop_pad else DROP_PAD_MODE_DROPLESS,
        expert_start=spec.expert_range_start,
        expert_end=spec.expert_range_start + local_experts,
        expanded_dtype=str(spec.output_dtype),
        expert_tokens_num_type=expert_count_type,
        is_input_scale=spec.has_input_scale,
        input_dtype=str(spec.dtype),
    )
    ordinary = tiling.is_fullload
    gather_owners = ceil(packed / ceil(packed / owners)) if packed else 0
    sort_cores = max(1, tiling.sort_core_num) if assignments else 0
    read_replicas = tiling.gather_core_num if ordinary else 1
    active_load_owners = tiling.gather_core_num if ordinary else max(1, sort_cores)
    stages, workspace_bytes = _pack_sort_stages(
        spec=spec, hw=hw, arch=arch, aivs=aivs, die=die, tiling=tiling, assignments=assignments,
        packed=packed, local_experts=local_experts, experts=experts, drop_pad=drop_pad,
        quant_mode_code=quant_mode_code, read_replicas=read_replicas, sort_cores=sort_cores, a5=a5,
    )

    reads = [assignments * _INDEX_BYTES]
    read_ports = [_port(op.input_ports, "expert_idx", "expert_ids", "ids", "topk_ids")]
    payload_port = _port(op.input_ports, "x", "input", "hidden_states", "activation", "norm", "output")
    payload_reads = [packed * ceil(width * dtype_bytes(spec.dtype))]
    counts = (2 * routing.active_experts_per_rank if routing else 2 * min(packed, local_experts)) \
        if spec.expert_tokens_num_type == "key_value" else local_experts
    count_bytes = next((int(dtype_bytes(p.dtype)) for p in op.output_ports
                        if p.port_name in {"expert_tokens_count", "expert_counts", "expert_tokens"}),
                       _EXPERT_COUNT_BYTES if spec.variant == "moe_init_routing_v3" else _INDEX_BYTES)
    writes = [assignments * _INDEX_BYTES, counts * count_bytes]
    if a5 and packed:
        row_bytes = ceil(width * dtype_bytes(spec.dtype))
        if ordinary and local_experts == experts and packed == assignments:
            # Each AIV loads the source span intersecting its flattened
            # assignment slice. Adjacent slices can share an input row.
            per_owner = ceil(assignments / owners)
            copies = sum((min(start + per_owner, assignments) - 1) // spec.top_k - start // spec.top_k + 1
                         for start in range(0, assignments, per_owner))
            gather = _accesses(die, "read", (rows * row_bytes,), arch, row_copies=rows, operand_ports=(payload_port,))
            if copies > rows:
                gather += _repeated_read(die, row_bytes, copies - rows, gather[0].miss_bytes, arch, operand_port=payload_port)
        else:
            gather = _accesses(die, "read", tuple(payload_reads), arch, row_copies=packed, operand_ports=(payload_port,))
        gather_caps = _dma_cap(read_points, gather, "read")
        stages.append(LeafStageSpec("gather_load", caps=gather_caps, hbm_accesses=gather,
                                    placement=(PipePlacement("mte2_aiv", aivs[:gather_owners]),)))
        payload_reads.clear()
    if payload_reads:
        read_ports.append(payload_port)
    if spec.quant_mode == "none":
        writes.append(packed * ceil(width * dtype_bytes(spec.output_dtype)))
        if spec.has_input_scale:
            # MoeInitRoutingV3 routes the quantized rows and their scales
            # with one permutation. Inactive capacity is not copied.
            scale = next((p for p in op.input_ports if p.port_name == "scale"), None)
            routed = next((p for p in op.output_ports if p.port_name in {"activation_scales", "expanded_scale"}), None)
            if (scale is None or routed is None or scale.dtype != routed.dtype
                    or scale.logical_shape != (rows, *routed.logical_shape[1:]) or routed.logical_shape[0] != packed):
                raise ValueError("moe_init_routing_scale_geometry_mismatch")
            scale_bytes = packed * ceil(prod(scale.logical_shape[1:]) * dtype_bytes(scale.dtype))
            read_ports.append(Slot.of(PortName(scale.port_name)))
            payload_reads.append(scale_bytes)
            writes.append(scale_bytes)
    else:
        is_mxfp = spec.quant_mode in {"dynamic_mxfp8", "dynamic_mxfp4"}
        if spec.quant_mode == "dynamic_int8":
            groups, scale_bytes, payload_bytes = 1, _FP32_BYTES, width
        else:
            groups = ceil(width / _MXFP_QUANT_GROUP_WIDTH)
            scale_bytes = align_up(groups, 2)
            payload_bytes = ceil(width / 2) if spec.quant_mode == "dynamic_mxfp4" else width
        if spec.has_input_scale:
            payload_reads.append(width * _FP32_BYTES)
            read_ports.append(_port(op.input_ports, "scale", "input_scale", "smooth_scale", "scales"))
        vf_cast = _MXFP_VF_CAST_PASSES * width if is_mxfp else 0
        vf_interleave = _MXFP_VF_INTERLEAVE_PASSES * width if is_mxfp else 0
        reduce = (width - groups) + vf_cast
        # Absolute value, maximum reduction, scale formation, multiply, cast and MXFP 3-VF interleave.
        alu = _QUANT_DYNAMIC_BASE_ALU_PASSES * width + groups + vf_interleave + (width if spec.has_input_scale else 0)
        latency = (_service_ms(hw, _ALU, ceil(packed / owners) * alu)
                   + _service_ms(hw, _REDUCE, ceil(packed / owners) * reduce))
        stages.append(_vector("quantize_rows", packed * (alu + reduce), latency))
        writes.extend((packed * payload_bytes, packed * scale_bytes))
    return (
        (*reads, *payload_reads), tuple(writes), tuple(stages),
        read_replicas, gather_owners, tuple(read_ports), workspace_bytes, active_load_owners,
    )


def _group_list(spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv) -> _RoutingStages:
    experts = len(spec.routing.value.per_expert_token_counts) if spec.routing.present else spec.num_experts
    return ((experts * 8,), (experts * 8,),
            (_vector("inclusive_prefix", experts - 1, _service_ms(hw, _REDUCE, experts - 1)),))


def _unpermute(
    spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv, owners: int, op: PhysicalKernelOp,
) -> tuple[int, int, tuple[int, ...], tuple[int, ...], tuple[LeafStageSpec, ...], int, tuple[Slot[PortName], ...]]:
    weights = next((port for port in op.input_ports if port.port_name in {"probs", "weights", "scales"}), None)
    rows, width, top_k = spec.unpermute_shape(op.output_ports, weights)
    choices = rows * top_k
    index_dtype = next((port.dtype for port in op.input_ports
                        if port.port_name in {"idx", "inverse_indices", "sorted_indices", "expanded_row_idx"}), "int32")
    weight_dtype = weights.dtype if weights is not None else "fp32"
    read_list = [
        choices * ceil(width * dtype_bytes(spec.dtype)),
        choices * int(dtype_bytes(index_dtype)),
        choices * int(dtype_bytes(weight_dtype)),
    ]
    read_port_list = [
        _port(op.input_ports, "permuted_tokens", "expanded_x", "x", "input", "payload", "output"),
        _port(op.input_ports, "idx", "inverse_indices", "sorted_indices", "expanded_row_idx"),
        _port(op.input_ports, "probs", "weights", "scales"),
    ]
    writes = (rows * ceil(width * dtype_bytes(spec.output_dtype)),)
    a5 = hw.soc_arch == "A5"
    ops = width * (2 * top_k - 1 + a5)  # FinalizeRoutingV2 accumulates into a zeroed buffer.
    casts = (width * top_k if dtype_bytes(spec.dtype) < _FP32_BYTES else 0)
    casts += width if dtype_bytes(spec.output_dtype) < _FP32_BYTES else 0
    casts += top_k if dtype_bytes(weight_dtype) < _FP32_BYTES else 0

    # Optional FinalizeRoutingV2 operands: skip1/x1, skip2/x2, bias (+expert_idx), dequant_scales.
    skip1 = next((p for p in op.input_ports if p.port_name in {"skip1", "x1"}), None)
    skip2 = next((p for p in op.input_ports if p.port_name in {"skip2", "x2"}), None)
    bias_port = next((p for p in op.input_ports if p.port_name in {"bias", "expert_bias"}), None)
    expert_idx_port = next((p for p in op.input_ports if p.port_name in {"expert_idx", "expert_for_source_row"}), None)
    dequant_port = next(
        (p for p in op.input_ports if p.port_name in {"dequant_scales", "expanded_x_scale", "antiquant_scale"}),
        None,
    )
    for skip in (skip1, skip2):
        if skip is not None:
            read_list.append(rows * ceil(width * dtype_bytes(skip.dtype)))
            read_port_list.append(Slot.of(PortName(skip.port_name)))
            ops += width
            if dtype_bytes(skip.dtype) < _FP32_BYTES:
                casts += width
    if bias_port is not None:
        read_list.append(choices * ceil(width * dtype_bytes(bias_port.dtype)))
        read_port_list.append(Slot.of(PortName(bias_port.port_name)))
        ops += top_k * width
        if dtype_bytes(bias_port.dtype) < _FP32_BYTES:
            casts += top_k * width
        if expert_idx_port is not None:
            read_list.append(choices * int(dtype_bytes(expert_idx_port.dtype)))
            read_port_list.append(Slot.of(PortName(expert_idx_port.port_name)))
    if dequant_port is not None:
        dequant_bytes = dequant_port.physical_bytes or (
            choices * ceil(width / _FINALIZE_DEFAULT_DEQUANT_GROUP) * ceil(dtype_bytes(dequant_port.dtype))
        )
        read_list.append(dequant_bytes)
        read_port_list.append(Slot.of(PortName(dequant_port.port_name)))
        ops += top_k * width

    reads = tuple(read_list)
    owned_rows = ceil(rows / owners)
    combine_ms = (_service_ms(hw, _ALU, owned_rows * (ops + top_k))
                  + _service_ms(hw, _REDUCE, owned_rows * casts))
    copies = 1
    if a5 and rows and width:
        # FinalizeRoutingV2 first tries Row-K-H full load. When admitted,
        # every active AIV copies the entire routed tensor into private UB.
        arch = hw.microarch.value
        output_ub = align_up(width * _FP32_BYTES, UB_BLOCK_BYTES)
        scale_ub = align_up(top_k * int(dtype_bytes(weight_dtype)), UB_BLOCK_BYTES)
        full_load_ub = align_up(reads[0], UB_BLOCK_BYTES) + _FINALIZE_OUTPUT_BUFFER_SLOTS * (output_ub + scale_ub)
        if full_load_ub <= arch.ub_bytes:
            copies = ceil(rows / owned_rows)
        # Both full-load loops read the FP32 accumulator and the routed
        # value from UB, then store one FP32 accumulator per SIMD register.
        registers = owned_rows * top_k * ceil(width * _FP32_BYTES / _A5_VECTOR_REGISTER_BYTES)
        rates = dict(arch.pipe_rates_per_s)
        loads = rates.get("reg_ub_accesses")
        stores = rates.get("reg_ub_stores")
        if loads and stores:
            combine_ms = max(combine_ms, 1_000 * max(2 * registers / loads, registers / stores))
    return (
        rows, choices, reads, writes,
        (_vector("weighted_reduce", rows * (ops + casts + top_k), combine_ms),),
        copies, tuple(read_port_list),
    )


_GROUP_SCORE_INPUT_RANK: Final = 3
_TOPK_DUAL_OUTPUT_PORTS: Final = 2
_EXPERT_ID_OUTPUT_PORT: Final = "ids"


def _topk_sort_elements(
    spec: VectorNormKernelSpec | MoeRoutingKernelSpec, op: PhysicalKernelOp,
    rows: int, width: int, scanned_sort: int,
) -> int:
    """Derive exact sort element-ops from typed TopK spec, logical attributes, and bound tensor ports."""
    if scanned_sort:
        return scanned_sort
    if spec.kind != "vector_norm":
        return rows * width
    in_shape = op.input_ports[0].logical_shape if op.input_ports and op.input_ports[0].logical_shape else ()
    input_width = in_shape[-1] if in_shape else width
    if len(in_shape) >= _GROUP_SCORE_INPUT_RANK and len(op.output_ports) <= 1 and spec.output_dtype not in {DTypeCode.INT32, DTypeCode.INT64}:
        return router_topk_work(rows, math.prod(in_shape[1:]), width, "group_score")
    if (spec.output_dtype in {DTypeCode.INT32, DTypeCode.INT64} or op.logical_attrs.top_k.present
            or any(port.port_name == _EXPERT_ID_OUTPUT_PORT for port in op.output_ports)):
        return router_topk_work(rows, input_width, op.logical_attrs.top_k.value_or(width), "expert_topk")
    if len(op.output_ports) == _TOPK_DUAL_OUTPUT_PORTS:
        return rows * input_width * max(1, (width - 1).bit_length())
    return router_topk_work(rows, input_width, width, "group_topk")


def _topk(spec: VectorNormKernelSpec | MoeRoutingKernelSpec, hw: ResolvedHardwareEnv,
          owners: int, op: PhysicalKernelOp, write_points: DmaRampPoints) -> _RoutingStages:
    scanned_sort = 0
    if spec.kind == "vector_norm":
        rows, width, dtype = spec.rows, spec.width, spec.input_dtype
        index_bytes = spec.gather_index_dtype_bytes
        if spec.reduction_extent:
            shape = next((port.logical_shape for port in op.output_ports if port.logical_shape), ())
            rows, width = math.prod(shape[:-1]) if shape else rows, spec.reduction_extent
            scanned_sort = sort32_topk_work(rows, width)
    else:
        rows, width, dtype = spec.tokens, spec.num_experts, spec.dtype
        index_bytes = 2 * _INDEX_BYTES  # aclnnTopk returns Long indices.
    top_k = spec.top_k
    if min(rows, width) < 0 or (rows and width and not 0 < top_k <= width):
        raise ValueError("moe_routing_invalid_topk_shape")
    if not rows or not width:
        return (), (), ()
    value_bytes = int(dtype_bytes(dtype))
    if len(op.output_ports) > 1:
        index_bytes = int(dtype_bytes(op.output_ports[1].dtype))
    input_bytes = sum(port.physical_bytes + port.scale_bytes for port in op.input_ports)
    read = (input_bytes if input_bytes > 0 else rows * width * value_bytes,)
    write = (
        tuple(port.physical_bytes + port.scale_bytes for port in op.output_ports)
        if op.output_ports else (rows * top_k * value_bytes, rows * top_k * index_bytes)
    )
    if (scanned_sort or hw.soc_arch != "A5" or dtype not in {"bf16", "bfloat16", "fp16", "float16"}
            or width <= _TOPK_MERGE_MAX_AXIS):
        elements = _topk_sort_elements(spec, op, rows, width, scanned_sort)
        latency = _service_ms(hw, _SORT, ceil(elements / min(rows, owners)), mode="sort32_mrgsort4")
        return read, write, (_vector("sort", elements, latency),)

    # TopKV2 uses a local radix selection for axes that fit one UB block. Larger
    # axes publish per-tile value/index candidates before the final selection.
    rows_per_owner = ceil(rows / owners)
    arch = hw.microarch.value
    input_ub = align_up(width, UB_BLOCK_BYTES) * value_bytes
    output_ub = sum(align_up(top_k * stride, UB_BLOCK_BYTES)
                    for stride in (value_bytes, index_bytes, _INDEX_BYTES))
    if width <= _TOPK_SINGLE_BLOCK_ELEMENTS and input_ub + output_ub <= arch.ub_bytes:
        return read, write, (_radix_topk(hw, "radix_topk", rows, width, top_k, rows_per_owner),)
    tiles = ceil(width / _TOPK_MULTI_BLOCK_ELEMENTS)
    tile_width = _TOPK_MULTI_BLOCK_ELEMENTS
    active_tiles = min(owners, tiles)
    batches = ceil(rows / max(1, owners // active_tiles))
    tile_waves = batches * ceil(tiles / active_tiles)
    candidate_count = (tiles - 1) * top_k + min(top_k, width - (tiles - 1) * tile_width)
    die = op.occurrence_key[2]
    if tiles * top_k > tile_width:
        # The candidate array cannot fit the second TopK tile. The general
        # multi-core template instead combines the per-tile histograms in GM.
        hist = _radix_topk(hw, "radix_histograms", rows * tiles, tile_width, 0, tile_waves)
        bins = _B16_RADIX_PASSES * _RADIX_BINS * _INDEX_BYTES
        barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
        atomic_bytes = rows * tiles * bins
        atomic_rate = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value_or(
            next((rate for mode, rate in arch.service_mode_rates_per_s if mode == "hbm_atomic_rmw"), 0.0),
        )
        # Atomic RMW bills 1x logical payload at P04 atomic_rmw_bytes_per_s; never
        # bill both read and write (2x) for the same atomic payload.
        init_hist = LeafStageSpec("init_histograms", hbm_accesses=_accesses(die, "write", (rows * bins,), arch))
        combine = LeafStageSpec(
            "combine_histograms",
            latency_ms=batches * (_RADIX_SYNC_PER_PASS * _B16_RADIX_PASSES + 1) * barrier_ns / 1e6,
            caps=(PipeCapTerm("hbm_w", atomic_rate / 1000),) if atomic_rate else (),
            hbm_accesses=_accesses(die, "write", (atomic_bytes,), arch),
        )
        read_hist = LeafStageSpec("read_histograms", hbm_accesses=_accesses(die, "read", (rows * bins,), arch))
        gather = _vector("gather_selected", rows * width, _service_ms(hw, _ALU, tile_waves * tile_width))
        publish, reload = _topk_workspace(hw, die, (rows * top_k * value_bytes, rows * top_k * index_bytes),
                                          batches, "selected", write_points)
        order = _radix_topk(hw, "order_selected", rows, top_k, top_k, batches)
        return read, write, (init_hist, hist, combine, read_hist, gather, publish, reload, order)

    tile_select = _radix_topk(hw, "radix_tiles", rows * tiles, tile_width, top_k, tile_waves)
    final_select = _radix_topk(hw, "radix_merge", rows, candidate_count, top_k, batches)
    candidates = (rows * candidate_count * value_bytes, rows * candidate_count * _INDEX_BYTES)
    publish, reload = _topk_workspace(hw, die, candidates, batches, "candidates", write_points)
    return read, write, (tile_select, publish, reload, final_select)


def _topk_workspace(hw: ResolvedHardwareEnv, die: int, planes: tuple[int, ...], batches: int,
                    stage_suffix: str, write_points: DmaRampPoints) -> tuple[LeafStageSpec, LeafStageSpec]:
    arch = hw.microarch.value
    publish_accesses = _accesses(die, "write", planes, arch)
    publish = LeafStageSpec(f"publish_{stage_suffix}", hbm_accesses=publish_accesses,
                            caps=_dma_cap(write_points, publish_accesses, "write"))
    reload_accesses = _accesses(die, "read", planes, arch)
    if (hw.l2_service_bytes_per_s and
            sum(access.miss_bytes for access in reload_accesses) <= arch.l2_bytes * arch.l2_effective_fraction):
        reload_accesses = tuple(replace(access, hit_bytes=access.miss_bytes, miss_bytes=0, dram_service_bytes=0)
                                for access in reload_accesses)
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
    reload = LeafStageSpec(f"reload_{stage_suffix}", latency_ms=batches * barrier_ns / 1e6,
                           hbm_accesses=reload_accesses)
    return publish, reload


def _radix_topk(
    hw: ResolvedHardwareEnv, stage_id: str, selections: int, width: int, top_k: int, waves: int,
) -> LeafStageSpec:
    # One byte-wide histogram per key byte, followed by the candidate gather
    # and the sorted output. Per-bin prefix work runs for each pass.
    selected = min(width, top_k)
    scan = _B16_RADIX_PASSES * width
    reduce = _B16_RADIX_PASSES * _RADIX_BINS
    gather = width + selected if selected else 0
    ordered = _B16_RADIX_PASSES * selected
    register_elems = _A5_VECTOR_REGISTER_BYTES // 2
    histogram_issue = (_B16_RADIX_PASSES * ceil(width / register_elems)
                       * _B16_HISTOGRAM_VECTOR_INSTRUCTIONS)
    arch = hw.microarch.value
    issue_rate = next((rate for pipe, rate in arch.pipe_rates_per_s if pipe == "pipe_v_issue"), arch.clock_hz)
    latency = (max(_service_ms(hw, _SORT, waves * scan, mode="masked_hist256"),
                   waves * histogram_issue * 1000 / issue_rate)
               + _service_ms(hw, _REDUCE, waves * reduce)
               + _service_ms(hw, _ALU, waves * (gather + ordered)))
    return _vector(stage_id, selections * (scan + reduce + gather + ordered), latency)


def _accesses(die: int, direction: Literal["read", "write"], planes: tuple[int, ...],
              arch: DieMicroarchSpec, *, row_copies: int = 1,
              payload_copies: int = 0, operand_ports: tuple[Slot[PortName], ...] = ()) -> tuple[DirectionalHbmAccess, ...]:
    pipe: PipeName = "mte2_aiv" if direction == "read" else "mte3"
    sector = arch.l2_sector_bytes
    burst = arch.hbm_burst_granule_bytes
    # ND tensors share HBM bursts across neighboring rows. Each AIV issues its
    # own UB copy, whose extent rounds up to the DMA block size.
    accesses = []
    for index, size in enumerate(planes):
        if size:
            copies = payload_copies if index == 0 and payload_copies else row_copies
            accesses.append(DirectionalHbmAccess(
                die, direction, size, copies * align_up(size // copies, UB_BLOCK_BYTES),
                0, align_up(size, sector), sector, align_up(size, burst), pipe,
                operand_port=operand_ports[index] if index < len(operand_ports) else EMPTY_SLOT,
            ))
    return tuple(accesses)


def _bias_access(die: int, spec: MoeRoutingKernelSpec, arch: DieMicroarchSpec,
                 owners: int, operand_port: Slot[PortName]) -> tuple[DirectionalHbmAccess, ...]:
    """Each active AIV loads the bias once and reuses its UB copy across owned rows."""
    size = ceil(spec.num_experts * dtype_bytes(spec.dtype))
    return _replicated_read(die, size, min(spec.tokens, owners), arch, operand_port=operand_port)


def _replicated_read(
    die: int, size: int, copies: int, arch: DieMicroarchSpec, *, operand_port: Slot[PortName],
) -> tuple[DirectionalHbmAccess, ...]:
    cold, = _accesses(die, "read", (size,), arch, operand_ports=(operand_port,))
    return (cold, *_repeated_read(die, size, copies - 1, cold.miss_bytes, arch, operand_port=operand_port))


def _repeated_read(
    die: int, size: int, copies: int, working_set: int, arch: DieMicroarchSpec, *, operand_port: Slot[PortName],
) -> tuple[DirectionalHbmAccess, ...]:
    if not copies:
        return ()
    cold, = _accesses(die, "read", (size,), arch)
    # Admit shared-cache hits only when the bound hardware exposes an L2 service pipe.
    has_l2_pipe = "l2" in dict(arch.pipe_rates_per_s)
    resident = (has_l2_pipe and arch.chip_pipe_rate("l2") > 0
                and working_set <= arch.l2_bytes * arch.l2_effective_fraction)
    other = DirectionalHbmAccess(
        die, "read", copies * size, copies * cold.aligned_bytes,
        copies * cold.miss_bytes if resident else 0,
        0 if resident else copies * cold.miss_bytes, cold.sector_bytes,
        0 if resident else copies * cold.dram_service_bytes, "mte2_aiv", operand_port=operand_port,
    )
    return (other,)


@dataclass(frozen=True, slots=True)
class MoeRoutingLeaf:
    dma_ramp: Callable[[ResolvedHardwareEnv], tuple[DmaRampPoints, DmaRampPoints]] | None = None

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """[Cohesive-Pipeline] Lower typed MoE routing, gating, and Triton dispatch ops."""
        abi = op.validate_executable_abi()
        if abi.implementation_id not in MOE_ROUTING_DESCRIPTOR.owned_implementation_ids:
            raise ValueError(f"moe_routing_unregistered_implementation:{abi.implementation_id}")
        spec = op.spec
        match spec:
            case MoeRoutingKernelSpec() | VectorNormKernelSpec() if spec.triton_program.present:
                return evaluate_triton_program(spec.triton_program.value, hw, op=op)
        if abi.implementation_id in _MOE_ROUTING_TRITON_IDS:
            return evaluate_triton_program(triton_program_for_op(op), hw, op=op)
        if not hw.microarch.present:
            raise ValueError("moe_routing_requires_die_microarchitecture")
        arch = hw.microarch.value
        die = op.occurrence_key[2]
        inputs, outputs = op.input_ports, op.output_ports
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        owners = len(aivs)
        active_load = active_store = aivs
        stages: tuple[LeafStageSpec, ...] = ()
        read_sizes: tuple[int, ...] = ()
        write_sizes: tuple[int, ...] = ()
        read_ports: tuple[Slot[PortName], ...] = ()
        write_ports: tuple[Slot[PortName], ...] = ()
        bias: tuple[DirectionalHbmAccess, ...] = ()
        row_copies = 1
        payload_copies = 0
        copy_in_ms = copy_out_ms = 0.0
        read_replicas = 1
        extra_workspace_bytes = 0
        a5 = hw.soc_arch == "A5"
        read_points, write_points = self.dma_ramp(hw) if a5 and self.dma_ramp is not None else ((), ())
        profiled_dma = a5 and abi.implementation_id == _TOPK_IMPLEMENTATION
        if abi.implementation_id == _TOPK_IMPLEMENTATION and isinstance(spec, VectorNormKernelSpec | MoeRoutingKernelSpec):
            read_sizes, write_sizes, stages = _topk(spec, hw, owners, op, write_points)
            read_ports = (_port_at(inputs, 0),)
            write_ports = tuple(Slot.of(PortName(port.port_name)) if port.port_name else EMPTY_SLOT for port in outputs)
            if len(stages) == 1:
                active_load = active_store = aivs[:spec.rows if isinstance(spec, VectorNormKernelSpec) else spec.tokens]
        elif isinstance(spec, MoeRoutingKernelSpec):
            if abi.aclnn_symbol == _INIT_ROUTING_V3:
                spec = _pack_spec(spec, op)
            wave_rows = spec.tokens
            assignments = 0
            if spec.tokens < 0 or spec.num_experts < 0 or spec.top_k < 1 or spec.hidden_size < 0:
                raise ValueError("moe_routing_invalid_shape")
            if spec.tokens or spec.variant in {"moe_group_list", "moe_unpermute_finalize"}:
                match spec.variant:
                    case "moe_gating_topk" | "moe_gating_topk_hash" | SpecializedVectorAbi.ROUTER_SOFTMAX:
                        read_sizes, write_sizes, stages = _gating(spec, hw, owners)
                        logits_port = _port(inputs, "x", "logits", "scores", "input", "activation")
                        read_ports = (
                            logits_port if logits_port.present else _port_at(inputs, 0),
                            _port(inputs, "input_ids", "token_ids", "tid"),
                            _port(inputs, "tid2eid", "hash_indices", "expert_ids"),
                        )
                        write_ports = (
                            _port(outputs, "weights", "values", "y", "output"),
                            _port(outputs, "ids", "expert_idx", "expert_ids", "indices"),
                        )
                        if spec.has_correction_bias:
                            bias = _bias_access(die, spec, arch, owners, _port(inputs, "bias", "correction_bias"))
                        profiled_dma = _register_gating(spec, hw)
                    case "moe_init_routing_v2" | "moe_init_routing_v3":
                        if spec.num_experts < spec.top_k or spec.hidden_size < 1:
                            raise ValueError("moe_init_routing_invalid_shape")
                        (
                            read_sizes, write_sizes, stages, read_replicas, gather_owners,
                            read_ports, extra_workspace_bytes, active_load_owners,
                        ) = _pack(spec, hw, aivs, op, read_points)
                        write_ports = (
                            _port(outputs, "expanded_row_idx", "inverse_indices", "row_idx"),
                            _port(outputs, "expert_tokens_count", "expert_counts", "expert_tokens"),
                            _port(outputs, "expanded_x", "output", "y"),
                            _port(outputs, "expanded_scale", "activation_scales", "dynamic_scales", "scales"),
                        )
                        active_load = aivs[:max(1, active_load_owners)]
                        active_store = aivs[:max(1, gather_owners)]
                        if a5:
                            profiled_dma = True
                    case "moe_group_list":
                        if not spec.num_experts and not spec.routing.present:
                            raise ValueError("moe_group_list_requires_experts")
                        read_sizes, write_sizes, stages = _group_list(spec, hw)
                        read_ports = (_port_at(inputs, 0),)
                        write_ports = (_port_at(outputs, 0),)
                    case "moe_unpermute_finalize":
                        wave_rows, assignments, read_sizes, write_sizes, stages, read_replicas, read_ports = _unpermute(
                            spec, hw, owners, op,
                        )
                        write_ports = (_port_at(outputs, 0),)
                        profiled_dma = a5
                    case _:
                        raise ValueError(f"moe_routing_unsupported_variant:{spec.variant}")
            if a5 and wave_rows and spec.variant in _ROW_WAVE_VARIANTS:
                row_copies = wave_rows
                payload_copies = assignments
                waves = ceil(wave_rows / owners)
                active_load = active_store = aivs[:ceil(wave_rows / waves)]
                copy_batches = ceil(waves / _gating_batch_rows(spec, arch)) if _register_gating(spec, hw) else waves
                flag_ns = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
                copy_in_ms = copy_batches * (hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(flag_ns)) / 1e6
                copy_out_ms = copy_batches * (hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(flag_ns)) / 1e6
        else:
            raise ValueError("moe_routing_requires_routing_spec")
        if read_replicas > 1:
            load = (*_replicated_read(die, read_sizes[0], read_replicas, arch, operand_port=read_ports[0]),
                    *_accesses(die, "read", read_sizes[1:], arch, row_copies=row_copies, operand_ports=read_ports[1:]))
        else:
            load = _accesses(die, "read", read_sizes, arch, row_copies=row_copies, payload_copies=payload_copies,
                             operand_ports=read_ports)
        load += bias
        store = _accesses(die, "write", write_sizes, arch, row_copies=row_copies, operand_ports=write_ports)
        if stages:
            load_caps: tuple[PipeCapTerm, ...] = ((PipeCapTerm("mte2_aiv", arch.chip_pipe_rate("mte2_aiv") / 1_000,
                                      rate_scope="chip_total"),) if load else ())
            store_caps: tuple[PipeCapTerm, ...] = ((PipeCapTerm("mte3", arch.chip_pipe_rate("mte3") / 1_000,
                                       rate_scope="chip_total"),) if store else ())
            if profiled_dma:
                # The first UB queue waits for the GM copy to finish before SIMD
                # can read its rows. The output queues drain the selected values and indices.
                load_caps += _dma_cap(read_points, load, "read")
                store_caps += _dma_cap(write_points, store, "write")
            stages = (LeafStageSpec("load", latency_ms=copy_in_ms, latency_from_first_service=True,
                                    caps=load_caps, hbm_accesses=load,
                                    placement=(PipePlacement("mte2_aiv", active_load),)), *stages,
                      LeafStageSpec("store", latency_ms=copy_out_ms, latency_from_first_service=True,
                                    caps=store_caps, hbm_accesses=store,
                                    placement=(PipePlacement("mte3", active_store),)))
        edges = tuple(SyncEdge(before.stage_id, after.stage_id) for before, after in pairwise(stages))
        accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
        hbm_read = int(sum(access.dram_service_bytes for access in accesses if access.direction == "read"))
        hbm_write = int(sum(access.dram_service_bytes for access in accesses if access.direction == "write"))
        miss_bytes = sum(access.miss_bytes for access in accesses)
        l2_hits = sum(access.hit_bytes for access in accesses)
        work = ResourceWorkTerms(
            aiv_ops_by_dtype=tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype),
            mte2_aiv_bytes=sum(access.aligned_bytes for access in accesses if access.direction == "read"),
            mte3_bytes=sum(access.aligned_bytes for access in accesses if access.direction == "write"),
            hbm_read_bytes=hbm_read, hbm_write_bytes=hbm_write, l2_bytes=l2_hits,
        )
        compute_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
        read_rate = max(arch.hbm_read_gbps, hw.hbm_peak_gbps) * 1_000
        write_rate = max(arch.hbm_write_gbps, hw.hbm_peak_gbps) * 1_000
        alpha = arch.hbm_rw_alpha
        if hw.rate_overlay.present:
            overlay = hw.rate_overlay.value
            read_metric, write_metric, interleave = overlay.hbm_read_rate, overlay.hbm_write_rate, overlay.hbm_interleave_alpha
            if read_metric.status == "present":
                read_rate = max(read_rate, read_metric.value / 1e6)
            if write_metric.status == "present":
                write_rate = max(write_rate, write_metric.value / 1e6)
            if interleave.status == "present":
                alpha = min(alpha, interleave.value)
        read_us, write_us = hbm_read / read_rate, hbm_write / write_rate
        hbm_us = max(read_us, write_us) + alpha * min(read_us, write_us)
        l2_us = l2_hits * 1e6 / hw.l2_service_bytes_per_s if l2_hits else 0.0
        memory_us = max(hbm_us, l2_us)
        minimum_ms = max((ms for key, ms in arch.invocation_floors_ms if key == "vector"), default=0.0)
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            True, op.capture_mode, "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
        ))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "AIV",
            capture, TheoreticalLowerBound(compute_us, memory_us, 0.0, l_star_us=max(compute_us, memory_us)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, stream,
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
            floor=LowerBoundFloor(minimum_ms, provenance="hardware_invocation"),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=max(op.workspace_bytes, extra_workspace_bytes),
                                              l2_working_set_bytes=miss_bytes, l2_miss_bytes=miss_bytes,
                                              l2_hit_bytes=l2_hits,
                                              hbm_read_bytes=hbm_read, hbm_write_bytes=hbm_write),
        )


def kernel_moe_token_unpermute_work(
    *,
    tokens: int,
    top_k: int,
    latent: int,
    local_rows: float,
    weight_bytes: int,
    act_bytes: float,
    allocated_rows: int | None = None,
    slot0_active_tokens: int | None = None,
    include_inverse_index: bool = True,
) -> tuple[float, float, float]:
    """CANN KernelMoeTokenUnpermute (moe_token_unpermute.h:249-358) HBM & vector work.

    Bills masked slot-0 zero fill (Duplicate), active slot-0 scale without Add
    (CalFirstToken), later active slot scale+accumulate (CalToken), non-FP32
    load/store casts, and per-assignment routing index + weight reads once.
    """
    allocation = int(tokens * top_k if allocated_rows is None else allocated_rows)
    index_bytes = _INDEX_BYTES if include_inverse_index else 0
    read = float(local_rows) * latent * act_bytes + allocation * (index_bytes + weight_bytes)
    write = float(tokens) * latent * act_bytes
    if slot0_active_tokens is not None:
        first_active = min(float(tokens), float(local_rows), float(slot0_active_tokens))
    else:
        first_active = (
            min(float(tokens), float(local_rows) / float(top_k))
            if top_k > 0 else 0.0
        )
    zero_fill_ops = max(0.0, float(tokens) - first_active) * latent
    mul_ops = float(local_rows) * latent
    add_ops = max(0.0, float(local_rows) - first_active) * latent
    cast_ops = (float(local_rows) + float(tokens)) * latent if act_bytes < _FP32_BYTES else 0.0
    return read, write, zero_fill_ops + mul_ops + add_ops + cast_ops + allocation


class _ExpertSlotLayout(Protocol):
    @property
    def logical_experts(self) -> int: ...

    @property
    def expert_ids_by_rank(self) -> tuple[tuple[int, ...], ...]: ...

    def copies_per_expert(self) -> dict[int, int]: ...


class _ExpertSlotPlanner(Protocol):
    @property
    def __name__(self) -> str: ...

    def __call__(
        self, layer: LayerPlan, parallel: ParallelSpec, /, *, routing: Mapping[str, JsonValue] = ...,
    ) -> _ExpertSlotLayout: ...


SlotPlannerKind = Literal["expert_slots"]
_EMPTY_SLOT_ROUTING: Mapping[str, JsonValue] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class _RoutingSlots:
    logical_experts: int
    expert_ids_by_rank: tuple[tuple[int, ...], ...]

    def copies_per_expert(self) -> dict[int, int]:
        return {expert: len(copies) for expert, copies in _copy_index(self).items()}


def _expert_slots(
    layer: LayerPlan, parallel: ParallelSpec, routing: Mapping[str, JsonValue],
) -> _RoutingSlots:
    """Resolve the physical expert IDs needed by the routing ledger."""
    experts = layer.num_experts
    ep = max(1, int(parallel.ep))
    policy = routing.get("expert_slot_policy", "balanced_expectation")
    if policy not in ("balanced_expectation", "explicit"):
        raise ModelingError(f"expert_slot_policy_unsupported:{policy}")
    extra = parallel.redundant_experts_per_rank
    if extra < 0:
        raise ModelingError("redundant_experts_per_rank_invalid")
    if experts <= 0:
        raise ModelingError("expert_slot_plan_requires_routed_experts")

    quotient, remainder = divmod(experts, ep)
    padded = quotient + bool(remainder)
    if policy == "balanced_expectation":
        if extra:
            width = padded + extra
            rows = tuple(tuple(slot % experts for slot in range(rank * width, (rank + 1) * width))
                         for rank in range(ep))
        else:
            boundaries = tuple(rank * quotient + min(rank, remainder) for rank in range(ep + 1))
            rows = tuple(tuple(range(start, stop)) for start, stop in pairwise(boundaries))
        return _RoutingSlots(experts, rows)

    raw = routing.get("expert_slot_map", JsonNull.NULL)
    if not isinstance(raw, dict):
        raise ModelingError("explicit_expert_slot_policy_requires_map")
    groups = raw.get(str(layer.index), JsonNull.NULL)
    if is_wire_null(groups):
        raise ModelingError(f"explicit_expert_slot_map_missing_layer:{layer.index}")
    declared = wire_array(groups, "explicit_expert_slot_map_rank_count_mismatch")
    if len(declared) != ep:
        raise ModelingError("explicit_expert_slot_map_rank_count_mismatch")
    rows = tuple(tuple(sorted({
        wire_integer(expert, "explicit_expert_slot_map_expert_invalid")
        for expert in wire_array(group, "explicit_expert_slot_map_group_invalid")
    })) for group in declared)
    base_counts = (padded,) * ep if extra else tuple(quotient + (rank < remainder) for rank in range(ep))
    if any(len(ids) != base_counts[rank] + extra for rank, ids in enumerate(rows)):
        raise ModelingError("explicit_expert_slot_map_redundant_count_mismatch")
    for rank, ids in enumerate(rows):
        if any(not 0 <= expert < experts for expert in ids):
            raise ModelingError("explicit_expert_slot_map_expert_unknown")
        start = rank * padded if extra else rank * quotient + min(rank, remainder)
        if not all(slot % experts in ids for slot in range(start, start + base_counts[rank])):
            raise ModelingError("explicit_expert_slot_map_base_slot_missing")
    return _RoutingSlots(experts, rows)


_ExpertAmounts = float | str | bytes | Sequence[float] | Mapping[int, float]
_ExpertRealization = Mapping[int, int | Mapping[int, int]]
_STRAGGLER_ORDER_EPS: Final = 1e-12


def eplb_slots_active(parallel: ParallelSpec, runtime: Software | None = None) -> bool:
    slots = runtime.routing.get("expert_slot_map", JsonNull.NULL) if runtime is not None else JsonNull.NULL
    return (slots is not JsonNull.NULL and bool(slots)) or bool(parallel.redundant_experts_per_rank)


POLICY_BALANCED = "balanced_expectation"
POLICY_EXPLICIT = "explicit"
_NORMAL_ORDER_EPS = 1e-12


def _straggler_slot_weight_bytes(
    *,
    probabilities: Sequence[float],
    weights: Sequence[float],
    mean_bytes: float,
    ep: int,
    total_rows: float,
    total_active: float,
    global_tokens: int | None = None,
    total_mean_bytes: float | None = None,
) -> float:
    """Busiest-rank reachable-slot cold weight read (zero-probability banks excluded).

    Obeys two exact probability theorems:
      1. Only when a single token carries at most one assignment globally
         (``global_tokens == 1`` and ``total_rows <= 1.0``) are per-rank reads
         strictly mutually exclusive (``E[max_r W_r] = sum_r E[W_r]``).
      2. For any ``total_rows > 0``, ``E[max_r W_r] <= sum_r E[W_r]`` (Boole's bound).
    """
    if total_rows <= 0.0 or total_active <= 0.0:
        return 0.0
    reachable = [
        (float(p), float(w))
        for p, w in zip(probabilities, weights, strict=True)
        if float(p) > 0.0 and float(w) > 0.0
    ]
    if not reachable:
        return 0.0
    max_bytes = float(math.fsum(w for _, w in reachable))
    mu_act = float(math.fsum(p for p, _ in reachable))
    reachable_mean_bytes = float(math.fsum(p * w for p, w in reachable))
    boole_cap = (
        min(max_bytes, float(total_mean_bytes))
        if total_mean_bytes is not None else max_bytes
    )
    if global_tokens == 1 and total_rows <= 1.0 + _NORMAL_ORDER_EPS:
        if total_mean_bytes is not None:
            return min(max_bytes, float(total_mean_bytes))
        return min(max_bytes, reachable_mean_bytes * float(ep))
    active_ranks = min(ep, max(1, math.ceil(total_rows - _NORMAL_ORDER_EPS)))
    z_order = normal_max_order_z(active_ranks)
    # Each physical copy's occupancy already reflects its share of logical
    # routes, including the effect of splitting traffic across redundant slots.
    var_act = (
        math.fsum(p * (1.0 - p) for p, _ in reachable)
        * (1.0 - 1.0 / float(max(2, ep)))
    )
    sigma_act = math.sqrt(max(0.0, var_act))
    avg_rank_active = float(total_active) / float(max(1, ep))
    if total_active < 1.0:
        rank_fire = min(1.0, max(0.0, mu_act))
        union_prob = 1.0 - (1.0 - rank_fire) ** max(1, ep)
        act_lower = min(float(len(reachable)), max(mu_act, union_prob))
    else:
        act_lower = max(1.0, float(math.ceil(avg_rank_active - _NORMAL_ORDER_EPS)))
    row_upper = (
        float(total_rows)
        if total_rows < 1.0
        else max(1.0, float(math.ceil(total_rows - _NORMAL_ORDER_EPS)))
    )
    a_max = min(
        float(len(reachable)),
        row_upper,
        max(act_lower, mu_act + z_order * sigma_act),
    )
    unit_bytes = reachable_mean_bytes / mu_act
    return min(boole_cap, a_max * unit_bytes)


@dataclass(frozen=True, slots=True)
class PhysicalSlotWork:
    """Resolved active physical-slot work for one routed layer."""

    per_rank_slot_rows: tuple[tuple[float, ...], ...]
    active_probabilities: tuple[tuple[float, ...], ...]
    logical_to_copies: tuple[tuple[int, tuple[tuple[int, int], ...]], ...]
    packed_weight_bytes: tuple[float, ...]
    routing_mode: str
    global_tokens: int
    expected_rows_by_rank: tuple[float, ...]
    active_slots_by_rank: tuple[int, ...]
    #: ``[rank][slot_pos]`` logical-expert weight bytes; empty keeps the
    #: historical uniform ``packed_weight_bytes`` fallback.
    slot_weight_bytes: tuple[tuple[float, ...], ...] = ()

    def rank_mean_weight_read_bytes(self, rank: int) -> float:
        """Additive per-rank expected (or exact realized) cold weight bytes (M2b)."""
        rows = self.per_rank_slot_rows[rank]
        probabilities = self.active_probabilities[rank]
        if self.routing_mode == POLICY_EXPLICIT:
            if self.slot_weight_bytes:
                weights = self.slot_weight_bytes[rank]
                return float(math.fsum(
                    float(weights[index]) * probability
                    for index, probability in enumerate(probabilities)))
            return float(math.fsum(
                float(self.packed_weight_bytes[index])
                for index, value in enumerate(rows) if value > 0))
        weights = (
            self.slot_weight_bytes[rank]
            if self.slot_weight_bytes
            else self.packed_weight_bytes[:len(probabilities)]
        )
        return float(math.fsum(
            float(weights[index]) * probability
            for index, probability in enumerate(probabilities)))

    def rank_barrier_weight_read_bytes(self, rank: int) -> float:
        """Order-statistic straggler barrier cold weight read for one EP rank.

        Matches the straggler-priced EP grouped-GEMM convention used when no
        redundant slot plan is active, while collapsing identically to
        ``rank_mean_weight_read_bytes(rank)`` under explicit realizations,
        single-rank EP, or full saturation.
        """
        mean_bytes = self.rank_mean_weight_read_bytes(rank)
        if self.routing_mode == POLICY_EXPLICIT:
            return mean_bytes
        probabilities = self.active_probabilities[rank]
        weights = (
            self.slot_weight_bytes[rank]
            if self.slot_weight_bytes
            else self.packed_weight_bytes[:len(probabilities)]
        )
        ep = len(self.per_rank_slot_rows)
        total_rows = math.fsum(self.expected_rows_by_rank)
        if ep <= 1 or self.global_tokens <= 0 or total_rows <= 0.0 or not probabilities:
            return mean_bytes
        total_mean = math.fsum(self.rank_mean_weight_read_bytes(r) for r in range(ep))
        return _straggler_slot_weight_bytes(
            probabilities=probabilities,
            weights=weights,
            mean_bytes=mean_bytes,
            ep=ep,
            global_tokens=int(self.global_tokens),
            total_rows=total_rows,
            total_active=math.fsum(
                math.fsum(rank_probs) for rank_probs in self.active_probabilities
            ),
            total_mean_bytes=total_mean,
        )

    def critical_rank_weight_read_bytes(self) -> float:
        """Busiest-rank order-statistic cold weight bytes across EP ranks (M2b barrier)."""
        ep = len(self.per_rank_slot_rows)
        if ep <= 0:
            return 0.0
        rank_means = [self.rank_mean_weight_read_bytes(rank) for rank in range(ep)]
        if self.routing_mode == POLICY_EXPLICIT:
            return max(rank_means)
        total_rows = math.fsum(self.expected_rows_by_rank)
        if total_rows <= 0.0 or self.global_tokens <= 0:
            return 0.0
        total_mean = float(math.fsum(rank_means))
        if self.global_tokens == 1 and total_rows <= 1.0 + _NORMAL_ORDER_EPS:
            # Single token with at most one global assignment -> ranks are strictly
            # mutually exclusive, so E[max_r W_r] == sum_r E[W_r] identically.
            return total_mean
        return max(
            max(rank_means),
            min(
                total_mean,
                max(self.rank_barrier_weight_read_bytes(rank) for rank in range(ep)),
            ),
        )

    def weight_read_bytes(self, rank: int) -> float:
        """True physical per-rank expected (or exact realized) cold weight read bytes.

        Preserves symmetry and exact global conservation
        (``sum_r weight_read_bytes(r) == sum_r rank_mean_weight_read_bytes(r)``)
        without shifting synchronization-barrier skew onto rank 0; callers
        pricing the EP synchronization barrier query ``critical_rank_weight_read_bytes()``.
        """
        return self.rank_mean_weight_read_bytes(rank)

    def to_dict(self) -> dict[str, JsonValue]:
        rank_count = len(self.per_rank_slot_rows)
        return {
            "routing_mode": self.routing_mode,
            "global_tokens": int(self.global_tokens),
            "expected_rows_by_rank": [float(value) for value in self.expected_rows_by_rank],
            "active_slots_by_rank": [int(value) for value in self.active_slots_by_rank],
            "weight_read_bytes_by_rank": [
                self.weight_read_bytes(rank) for rank in range(rank_count)
            ],
            "mean_weight_read_bytes_by_rank": [
                self.rank_mean_weight_read_bytes(rank) for rank in range(rank_count)
            ],
            "critical_rank_weight_read_bytes": self.critical_rank_weight_read_bytes(),
        }


def _inclusion_map(logical_inclusions: _ExpertAmounts, experts: int) -> tuple[float, ...]:
    values = _expert_values(logical_inclusions, experts, "logical_inclusion_count_mismatch")
    for value in values:
        if not math.isfinite(value) or value < 0 or value > 1:
            raise ModelingError(f"logical_inclusion_invalid:{value}")
    return values


def _expert_values(value: _ExpertAmounts, experts: int, shape_error: str) -> tuple[float, ...]:
    match value:
        case Mapping():
            return tuple(float(value.get(expert, 0)) for expert in range(experts))
        case str() | bytes():
            return tuple(float(value) for _ in range(experts))
        case Sequence():
            values = tuple(float(item) for item in value)
            if len(values) != experts:
                raise ModelingError(shape_error)
            return values
        case _:
            return tuple(float(value) for _ in range(experts))


def _copy_index(slots: _ExpertSlotLayout) -> dict[int, tuple[tuple[int, int], ...]]:
    result: dict[int, list[tuple[int, int]]] = {}
    for rank, ids in enumerate(slots.expert_ids_by_rank):
        for position, expert in enumerate(ids):
            result.setdefault(int(expert), []).append((rank, position))
    return {expert: tuple(sorted(copies)) for expert, copies in result.items()}


def _balanced(
    slots: _ExpertSlotLayout, inclusions: Sequence[float], tokens: int,
    weights: Sequence[float],
) -> PhysicalSlotWork:
    copies = slots.copies_per_expert()
    copy_index = _copy_index(slots)
    slot_bytes = tuple(tuple(float(weights[expert]) for expert in ids)
                       for ids in slots.expert_ids_by_rank)
    rows = [[0.0] * len(ids) for ids in slots.expert_ids_by_rank]
    probabilities = [[0.0] * len(ids) for ids in slots.expert_ids_by_rank]
    for expert, count in copies.items():
        inclusion = inclusions[expert] if expert < len(inclusions) else 0.0
        per_copy = inclusion / float(max(1, count))
        active = inclusion_probability(float(tokens), per_copy)
        expected = float(tokens) * per_copy
        for rank, position in copy_index.get(expert, ()):
            rows[rank][position] += expected
            probabilities[rank][position] = max(probabilities[rank][position], active)
    ep = len(probabilities)
    total_rows = math.fsum(math.fsum(row) for row in rows)
    active_slots = tuple(
        max(1, int(round(math.fsum(row))))
        if (tokens > 0 and total_rows > 0.0 and ep > 1 and row and math.fsum(row) > 0.0)
        else int(round(math.fsum(row)))
        for row in probabilities
    )
    return PhysicalSlotWork(
        tuple(tuple(float(value) for value in row) for row in rows),
        tuple(tuple(float(value) for value in row) for row in probabilities),
        tuple((expert, copy_index.get(expert, ())) for expert in sorted(copies)),
        tuple(float(value) for value in weights),
        POLICY_BALANCED, int(tokens),
        tuple(float(sum(row)) for row in rows),
        active_slots,
        slot_bytes,
    )


def _realization_counts(
    realization: _ExpertRealization, experts: int,
) -> tuple[dict[int, int], dict[int, dict[int, int]]]:
    by_expert: dict[int, int] = {}
    by_rank: dict[int, dict[int, int]] = {}
    for key, value in realization.items():
        if isinstance(key, int) and isinstance(value, Mapping):
            by_rank[int(key)] = {int(expert): int(count)
                                 for expert, count in value.items()}
        else:
            by_expert[int(key)] = int(value)
    for counts in by_rank.values():
        for expert, count in counts.items():
            by_expert[expert] = by_expert.get(expert, 0) + count
    for expert, count in by_expert.items():
        if expert < 0 or expert >= experts or count < 0:
            raise ModelingError(f"physical_slot_realization_invalid:{expert}:{count}")
    return by_expert, by_rank


def physical_slot_work(
    *, slot_plan: _ExpertSlotLayout, logical_inclusions: _ExpertAmounts,
    global_tokens: int, routing_realization: _ExpertRealization | None = None,
    packed_weight_bytes: _ExpertAmounts = 1,
) -> PhysicalSlotWork:
    """Resolve expected or exact active physical-slot rows."""
    if isinstance(global_tokens, bool) or not isinstance(global_tokens, int) or global_tokens < 0:
        raise ModelingError(f"physical_slot_global_tokens_invalid:{global_tokens}")
    experts = slot_plan.logical_experts
    inclusions = _inclusion_map(logical_inclusions, experts)
    weights = _expert_values(packed_weight_bytes, experts, "physical_slot_weight_byte_count_mismatch")
    if routing_realization is None:
        return _balanced(slot_plan, inclusions, global_tokens, weights)
    by_expert, by_rank = _realization_counts(routing_realization, experts)
    copy_index = _copy_index(slot_plan)
    rows = [[0.0] * len(ids) for ids in slot_plan.expert_ids_by_rank]
    if by_rank:
        for rank, counts in by_rank.items():
            if rank >= len(rows):
                raise ModelingError(f"physical_slot_realization_rank_invalid:{rank}")
            for expert, count in counts.items():
                copies = copy_index.get(expert, ())
                if not copies:
                    raise ModelingError(f"physical_slot_realization_unknown_expert:{expert}")
                position = next((pos for r, pos in copies if r == rank), None)
                if position is None:
                    raise ModelingError(f"physical_slot_realization_wrong_owner:{rank}:{expert}")
                rows[rank][position] += float(count)
    else:
        for expert, count in by_expert.items():
            copies = copy_index.get(expert, ())
            if not copies:
                raise ModelingError(f"physical_slot_realization_unknown_expert:{expert}")
            for offset in range(count):
                rank, position = copies[offset % len(copies)]
                rows[rank][position] += 1
    probabilities = tuple(
        tuple(1 if value > 0 else 0 for value in row) for row in rows)
    slot_bytes = tuple(tuple(float(weights[expert]) for expert in ids)
                       for ids in slot_plan.expert_ids_by_rank)
    return PhysicalSlotWork(
        tuple(tuple(float(value) for value in row) for row in rows),
        probabilities,
        tuple((expert, copy_index[expert]) for expert in sorted(copy_index)),
        tuple(float(value) for value in weights),
        POLICY_EXPLICIT, int(global_tokens),
        tuple(float(sum(row)) for row in rows),
        tuple(sum(1 for value in row if value > 0) for row in rows),
        slot_bytes,
    )


@dataclass(frozen=True, slots=True)
class EplbSlotLedger:
    expert_slot_map: tuple[tuple[int, ...], ...]
    slot_rows: tuple[tuple[int, ...], ...]
    physical_topk_ids: tuple[tuple[int, ...], ...] | None

    @property
    def rank_rows(self) -> tuple[int, ...]:
        return tuple(sum(rows) for rows in self.slot_rows)


def eplb_slot_ledger(
    plan: _ExpertSlotLayout, counts: tuple[int, ...], *,
    topk_ids: tuple[tuple[int, ...], ...] | None = None, source_owners: tuple[int, ...] = (),
) -> EplbSlotLedger:
    """Map integer logical assignments onto the actual resident expert copies."""
    if len(counts) != plan.logical_experts or any(type(count) is not int or count < 0 for count in counts):
        raise ModelingError("eplb_invalid_expert_histogram")
    slots = plan.expert_ids_by_rank
    offsets = [0]
    copies: list[list[tuple[int, int]]] = [[] for _ in counts]
    for rank, ids in enumerate(slots):
        offsets.append(offsets[-1] + len(ids))
        for slot, expert in enumerate(ids):
            copies[expert].append((rank, slot))
    if any(not owners for owners in copies):
        raise ModelingError("eplb_expert_without_physical_slot")
    physical = [[0] * len(ids) for ids in slots]
    routed_ids = None
    if topk_ids is None:
        rank_loads = [0] * len(slots)
        remainders: list[tuple[int, list[tuple[int, int]]]] = []
        for count, owners in zip(counts, copies, strict=True):
            base, remainder = divmod(count, len(owners))
            if base:
                for rank, slot in owners:
                    physical[rank][slot] += base
                    rank_loads[rank] += base
            if remainder:
                remainders.append((remainder, owners))
        def slot_load(pair: tuple[int, int]) -> tuple[int, int, int, int]:
            rank, slot = pair
            return rank_loads[rank], physical[rank][slot], rank, slot

        for remainder, owners in remainders:
            chosen = sorted(owners, key=slot_load)[:remainder]
            for rank, slot in chosen:
                physical[rank][slot] += 1
                rank_loads[rank] += 1
    else:
        origins = source_owners or (0,) * len(topk_ids)
        if len(origins) != len(topk_ids) or any(not 0 <= rank < len(slots) for rank in origins):
            raise ModelingError("eplb_invalid_source_owners")
        observed = [0] * len(counts)
        routed = []
        for token, (ids, origin) in enumerate(zip(topk_ids, origins, strict=True)):
            physical_ids = []
            for expert in ids:
                if type(expert) is not int or not 0 <= expert < len(counts):
                    raise ModelingError("eplb_invalid_topk_expert")
                owners = copies[expert]
                rank, slot = owners[(token + origin + expert) % len(owners)]
                physical[rank][slot] += 1
                physical_ids.append(offsets[rank] + slot)
                observed[expert] += 1
            routed.append(tuple(physical_ids))
        if tuple(observed) != counts:
            raise ModelingError("eplb_topk_ids_do_not_match_histogram")
        routed_ids = tuple(routed)
    return EplbSlotLedger(slots, tuple(tuple(row) for row in physical), routed_ids)


def _integer_expert_counts(rows: Sequence[float], assignments: int) -> tuple[int, ...]:
    counts = [math.floor(row) for row in rows]
    remainder = assignments - sum(counts)
    def rounding_error(index: int) -> tuple[float, int]:
        return counts[index] - rows[index], index

    order = sorted(range(len(rows)), key=rounding_error)
    for expert in order[:remainder]:
        counts[expert] += 1
    return tuple(counts)


def _apply_zero_expert_share(
    rows: Sequence[float], active: Sequence[float], tokens: int, zero_experts: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Project real-expert rows and active probabilities under zero-expert slots."""
    num_experts = len(rows)
    if zero_experts <= 0 or num_experts <= 0:
        return tuple(rows), tuple(active)
    real_share = float(num_experts) / float(num_experts + int(zero_experts))
    scaled_rows = tuple(value * real_share for value in rows)
    scaled_active = []
    for value in scaled_rows:
        inclusion = (value / float(tokens)) if tokens > 0 else 0.0
        scaled_active.append(
            -math.expm1(float(tokens) * math.log1p(-inclusion))
            if 0.0 < inclusion < 1.0
            else float(tokens > 0 and inclusion > 0.0)
        )
    return scaled_rows, tuple(scaled_active)


def _hypergeometric_any_real_prob(
    pool: int, real_experts: int, top_k: int, tokens: int,
) -> float:
    """Exact P(>=1 real expert drawn across tokens independent top-k draws)."""
    if tokens <= 0 or top_k <= 0 or real_experts <= 0 or pool <= 0:
        return 0.0
    zero_pool = max(0, int(pool) - int(real_experts))
    if top_k > zero_pool:
        return 1.0
    p_miss_token = math.comb(zero_pool, top_k) / math.comb(int(pool), top_k)
    if p_miss_token <= 0.0:
        return 1.0
    if p_miss_token >= 1.0:
        return 0.0
    return -math.expm1(float(tokens) * math.log(p_miss_token))


def _straggler_rank_moments(
    *,
    tokens: int,
    top_k: int,
    num_experts: int,
    ep: int,
    total_rows: float,
    total_active: float,
    mean_rows: float,
    local_active: Sequence[float],
    local_expert_count: int,
    pool_experts: int | None = None,
    local_slot_probs: Sequence[float] | None = None,
    slot_copies: Sequence[int] | None = None,
    total_slots: int | None = None,
    uncertain_global_mass: float | None = None,
    active_rank_count: int | None = None,
) -> tuple[float, float]:
    """Closed-form O(E) order-statistic slowest EP rank rows and active banks."""
    if tokens <= 0 or top_k <= 0 or total_rows <= 0.0 or local_expert_count <= 0:
        return 0.0, 0.0
    if ep <= 1:
        return mean_rows, math.fsum(local_active)
    pool = max(1, int(pool_experts if pool_experts is not None else num_experts))
    fpc_pool = max(pool, int(total_slots or 0))
    rank_share = min(1.0, max(0.0, mean_rows / max(1.0, total_rows)))
    fpc = max(0.0, 1.0 - float(top_k - 1) / float(max(1, fpc_pool - 1)))
    hypergeom_var = total_rows * rank_share * (1.0 - rank_share) * fpc
    if local_slot_probs is not None:
        copies_seq = (
            slot_copies if slot_copies is not None else (1,) * len(local_slot_probs)
        )
        reachable_local = sum(1 for p in local_slot_probs if p > _STRAGGLER_ORDER_EPS)
        replicated_var = 0.0
        uncertain_local = 0.0
        uncertain_bernoulli = 0.0
        for p, copy_count in zip(local_slot_probs, copies_seq, strict=True):
            if p <= _STRAGGLER_ORDER_EPS:
                continue
            if int(copy_count) > 1:
                replicated_var += p * (1.0 - p)
            elif p < 1.0 - _STRAGGLER_ORDER_EPS:
                uncertain_local += p
                uncertain_bernoulli += p * (1.0 - p)
        if uncertain_global_mass is not None and uncertain_global_mass > _STRAGGLER_ORDER_EPS:
            share_uncertain = min(1.0, max(0.0, uncertain_local / uncertain_global_mass))
            uncertain_var = min(
                uncertain_bernoulli,
                uncertain_local * (1.0 - share_uncertain),
            )
        else:
            uncertain_var = uncertain_bernoulli
        slot_var = float(tokens) * (replicated_var + uncertain_var)
        row_var = min(hypergeom_var, slot_var)
    else:
        reachable_local = local_expert_count
        row_var = hypergeom_var
    if reachable_local <= 0:
        return 0.0, 0.0
    sigma_rows = math.sqrt(max(0.0, row_var))
    is_random_total = (pool > num_experts) and (top_k < pool)
    rank_cap = max(1, min(ep, int(active_rank_count))) if active_rank_count is not None else ep
    max_real_rows = float(tokens * min(top_k, num_experts)) if is_random_total else total_rows
    active_ranks = min(rank_cap, max(1, math.ceil(max_real_rows - _STRAGGLER_ORDER_EPS)))
    z_order = normal_max_order_z(active_ranks)
    row_cap = float(tokens * min(top_k, reachable_local))
    is_integer_total = math.isclose(
        total_rows, round(total_rows), rel_tol=0.0, abs_tol=_STRAGGLER_ORDER_EPS,
    )
    if is_random_total or total_rows < 1.0:
        # When zero_experts shrinks or randomizes N_real (even if E[N_real] is an
        # integer), P(max_r R_r >= 1) = P(N_real >= 1) = p_any and
        # E[max_r R_r] <= p_any * row_cap.
        p_any = _hypergeometric_any_real_prob(pool, num_experts, top_k, tokens)
        row_upper = min(total_rows, p_any * row_cap)
        no_replicas = (
            slot_copies is None or all(int(c) <= 1 for c in slot_copies)
        )
        uniform_local = (
            local_slot_probs is None
            or all(
                math.isclose(float(p), float(top_k) / float(pool), rel_tol=1e-9, abs_tol=1e-12)
                for p in local_slot_probs
            )
        )
        if (
            no_replicas
            and uniform_local
            and tokens == 1
            and top_k == 2
            and pool >= 2
            and num_experts >= 2
        ):
            # Exact combinatorial identity for one uniform top-2 draw:
            # E[max_r R_r] = P(max_r R_r >= 1) + P(max_r R_r == 2).
            base_l, rem_l = divmod(num_experts, ep)
            p_two = float(sum(
                math.comb(base_l + (1 if r < rem_l else 0), 2) for r in range(ep)
            )) / float(math.comb(pool, 2))
            r_max = min(row_upper, p_any + p_two)
        else:
            row_lower = min(row_upper, max(mean_rows, total_rows / float(ep), p_any))
            r_max = min(row_upper, max(row_lower, mean_rows + z_order * sigma_rows))
    elif not is_integer_total:
        row_upper = min(total_rows, row_cap)
        row_lower = max(mean_rows, total_rows / float(ep))
        r_max = min(row_upper, max(row_lower, mean_rows + z_order * sigma_rows))
    else:
        row_upper = min(total_rows, row_cap)
        row_lower = float(math.ceil(total_rows / float(ep) - _STRAGGLER_ORDER_EPS))
        r_max = float(min(
            int(round(row_upper)),
            max(int(row_lower), int(round(mean_rows + z_order * sigma_rows))),
        ))
    mu_act = math.fsum(local_active)
    var_act = (
        math.fsum(a * (1.0 - a) for a in local_active)
        * (1.0 - 1.0 / float(max(2, ep)))
    )
    sigma_act = math.sqrt(max(0.0, var_act))
    if is_random_total or total_active < 1.0:
        p_any = _hypergeometric_any_real_prob(pool, num_experts, top_k, tokens)
        act_upper = min(float(reachable_local), r_max, p_any * float(reachable_local))
        act_lower = min(act_upper, max(mu_act, p_any))
        a_max = min(act_upper, max(act_lower, mu_act + z_order * sigma_act))
    else:
        act_lower = max(1.0, float(math.ceil(total_active / float(ep) - _STRAGGLER_ORDER_EPS)))
        a_max = min(
            float(reachable_local),
            r_max,
            max(act_lower, mu_act + z_order * sigma_act),
        )
    return r_max, a_max


@dataclass(frozen=True, slots=True)
class RoutingPolicy:
    tile_rows: int = 1
    slot_planner: SlotPlannerKind = field(default="expert_slots", kw_only=True)
    plan_slots: InitVar[_ExpertSlotPlanner | None] = field(default=None, kw_only=True)

    def __post_init__(self, plan_slots: _ExpertSlotPlanner | None) -> None:
        # Older callers pass the catalog entry point when selecting this planner.
        if plan_slots is not None and plan_slots.__name__ != "expert_slot_plan":
            raise ModelingError("expert_slot_planner_unsupported")

    def _plan_slots(
        self, layer: LayerPlan, parallel: ParallelSpec, *, routing: Mapping[str, JsonValue] = _EMPTY_SLOT_ROUTING,
    ) -> _ExpertSlotLayout:
        match self.slot_planner:
            case "expert_slots":
                return _expert_slots(layer, parallel, routing)
        raise ModelingError(f"expert_slot_planner_unsupported:{self.slot_planner}")

    def expert_moments(self, model: ModelSpec, layer: LayerPlan, tokens: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Expected per-expert rows and active probabilities for one layer."""
        probabilities = model.expert_routing or (1 / layer.num_experts,) * layer.num_experts
        if len(probabilities) != layer.num_experts:
            raise ValueError("routing_probabilities_do_not_match_layer_experts")
        if (any(value < 0 or not math.isfinite(value) for value in probabilities)
                or sum(value > 0 for value in probabilities) < layer.top_k):
            raise ValueError("routing_support_must_cover_top_k")
        # Weighted sampling without replacement: exact two-phase water-filling.
        # Phase 1 peels off strictly saturated experts using exact integer
        # remaining slots ((remaining_int - 1) * p_i >= tail_after) to avoid
        # floating-point absorption; Phase 2 distributes remaining slots
        # proportionally over the tail without iterative subtraction.
        ordered = sorted(range(layer.num_experts), key=probabilities.__getitem__, reverse=True)
        positive = [index for index in ordered if probabilities[index] > 0.0]
        inclusions = [0.0] * layer.num_experts
        if len(positive) <= layer.top_k:
            for index in positive:
                inclusions[index] = 1.0
        else:
            n_pos = len(positive)
            suffix = [0.0] * (n_pos + 1)
            total = 0.0
            comp = 0.0
            for pos in range(n_pos - 1, -1, -1):
                val = probabilities[positive[pos]]
                nxt = total + val
                if not math.isfinite(nxt):
                    total = nxt
                    comp = 0.0
                    suffix[pos] = nxt
                    continue
                if total >= val:
                    comp += (total - nxt) + val
                else:
                    comp += (val - nxt) + total
                total = nxt
                suffix[pos] = total + comp
            remaining_int = int(layer.top_k)
            split = n_pos
            for pos, index in enumerate(positive):
                if remaining_int <= 0:
                    break
                p_cur = probabilities[index]
                tail_after = suffix[pos + 1]
                lhs = float(remaining_int - 1) * p_cur
                if math.isfinite(lhs) and math.isfinite(tail_after):
                    saturated = lhs >= tail_after
                else:
                    scaled_tail = math.fsum(
                        probabilities[positive[j]] / p_cur
                        for j in range(pos + 1, n_pos)
                    )
                    saturated = float(remaining_int - 1) >= scaled_tail
                if saturated:
                    inclusions[index] = 1.0
                    remaining_int -= 1
                else:
                    split = pos
                    break
            if remaining_int > 0 and split < n_pos:
                denom = suffix[split]
                if math.isfinite(denom) and denom > 0.0:
                    for pos in range(split, n_pos):
                        index = positive[pos]
                        inclusions[index] = min(
                            1.0, float(remaining_int) * (probabilities[index] / denom),
                        )
                elif not math.isfinite(denom):
                    scale = probabilities[positive[split]]
                    scaled_denom = math.fsum(
                        probabilities[positive[j]] / scale
                        for j in range(split, n_pos)
                    )
                    if scaled_denom > 0.0:
                        for pos in range(split, n_pos):
                            index = positive[pos]
                            inclusions[index] = min(
                                1.0,
                                float(remaining_int) * ((probabilities[index] / scale) / scaled_denom),
                            )
        rows, active = [], []
        for inclusion in inclusions:
            rows.append(tokens * inclusion)
            active.append(-math.expm1(tokens * math.log1p(-inclusion))
                          if 0 < inclusion < 1 else float(tokens > 0 and inclusion > 0))
        return tuple(rows), tuple(active)

    def local(
        self, model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec, tokens: int, *,
        owner: int | None = None, runtime: Software | None = None, eplb_damped: bool | None = None,
        zero_experts: int = 0, expert_histogram: tuple[int, ...] | None = None,
    ) -> tuple[float, float]:
        del eplb_damped  # Accepted for existing oracle callers.
        rows, active = self.expert_moments(model, layer, tokens)
        num_experts = len(rows)
        pool_experts = num_experts + max(0, int(zero_experts))
        rows, active = _apply_zero_expert_share(rows, active, tokens, zero_experts)
        ep = int(parallel.ep)
        total_rows = (
            math.fsum(rows)
            if zero_experts > 0
            else float(max(0, int(tokens)) * int(layer.top_k))
        )
        if tokens <= 0 or num_experts <= 0:
            return 0.0, 0.0
        if expert_histogram is not None or eplb_slots_active(parallel, runtime):
            counts = expert_histogram if expert_histogram is not None else _integer_expert_counts(rows, round(total_rows))
            if any(count > tokens for count in counts) or sum(counts) != round(total_rows):
                raise ModelingError("eplb_histogram_must_conserve_topk_assignments")
            _, routing = split_routing_features(runtime.routing if runtime is not None else {})
            if "expert_slot_map" in routing and routing["expert_slot_map"] and "expert_slot_policy" not in routing:
                routing = {**routing, "expert_slot_policy": "explicit"}
            ledger = eplb_slot_ledger(self._plan_slots(layer, parallel, routing=routing), counts)
            realized_rows = ledger.rank_rows
            rank = max(range(ep), key=realized_rows.__getitem__) if owner is None else int(owner)
            return realized_rows[rank], sum(count > 0 for count in ledger.slot_rows[rank])
        logical_inclusions = tuple(
            min(1.0, max(0.0, value / float(tokens))) for value in rows
        )
        slot_plan = self._plan_slots(layer, parallel)
        slot_work = physical_slot_work(
            slot_plan=slot_plan,
            logical_inclusions=logical_inclusions,
            global_tokens=int(tokens),
        )
        rank_rows = slot_work.expected_rows_by_rank
        slowest = max(range(ep), key=rank_rows.__getitem__) if owner is None else int(owner)
        local_active = slot_work.active_probabilities[slowest]
        if owner is not None or ep <= 1:
            return float(rank_rows[slowest]), float(math.fsum(local_active))
        copies = slot_plan.copies_per_expert()
        local_ids = slot_plan.expert_ids_by_rank[slowest]
        local_slot_probs = tuple(
            logical_inclusions[expert] / float(max(1, copies[expert]))
            for expert in local_ids
        )
        local_slot_copies = tuple(max(1, int(copies[expert])) for expert in local_ids)
        total_slots = sum(len(ids) for ids in slot_plan.expert_ids_by_rank)
        uncertain_global_mass = math.fsum(
            logical_inclusions[e]
            for e in range(num_experts)
            if copies.get(e, 1) == 1 and _STRAGGLER_ORDER_EPS < logical_inclusions[e] < 1.0 - _STRAGGLER_ORDER_EPS
        )
        active_rank_count = sum(1 for r in rank_rows if r > _STRAGGLER_ORDER_EPS)
        total_active = math.fsum(
            math.fsum(probs) for probs in slot_work.active_probabilities
        )
        return _straggler_rank_moments(
            tokens=tokens,
            top_k=int(layer.top_k),
            num_experts=num_experts,
            ep=ep,
            total_rows=total_rows,
            total_active=total_active,
            mean_rows=float(rank_rows[slowest]),
            local_active=local_active,
            local_expert_count=len(local_active),
            pool_experts=pool_experts,
            local_slot_probs=local_slot_probs,
            slot_copies=local_slot_copies,
            total_slots=total_slots,
            uncertain_global_mass=uncertain_global_mass,
            active_rank_count=active_rank_count,
        )


MOE_ROUTING_DESCRIPTOR = LeafKernelDescriptor(
    "moe_routing", frozenset({"moe_routing", "vector_norm"}), frozenset({
        "moe_gating_topk", "moe_gating_topk_hash", "moe_init_routing_v2", "moe_init_routing_v3",
        "ascend_moe_init_routing_v3_mxfp8", "expert_group_list_cumsum", "moe_unpermute_finalize",
        cann_symbols.MoeTokenUnpermute, _INIT_ROUTING_V3, _TOPK_IMPLEMENTATION,
    }) | _MOE_ROUTING_TRITON_IDS, MoeRoutingLeaf(),
    declared_feature_flags=TRITON_BUFFER_FEATURE_FLAGS,
    supports_periodic_waves=True,
    upstream_sources=(
        "ops-transformer/moe/moe_gating_top_k", "ops-transformer/moe/moe_init_routing_v2",
        "ops-transformer/moe/moe_token_unpermute",
    ),
)
