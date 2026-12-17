# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host tiling for V2 and V3 MoE routing.

[Role] Select full-load, counting or vector merge sort from the active experts and the usable UB.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.op_enums import DeviceArch, DTypeAlias
from mindie_agent.sim.prediction.runtime.primitive_program import (
    UB_BLOCK_BYTES,
)
from mindie_agent.sim.schema.common import (
    ModelingError,
    align_up,
    dtype_bytes,
)

SORT_BLOCK_ROWS = 32
INDEX_BYTES = int(dtype_bytes("int32"))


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
    DTypeCode.FP8_E5M2, DTypeCode.FP8_E4M3, DTypeAlias.FP8_E4M3FN, DTypeAlias.FLOAT8_E5M2,
    DTypeAlias.FLOAT8_E4M3FN, DTypeCode.FP4_E2M1, DTypeAlias.FP4_E2M1FN, DTypeAlias.FLOAT4_E2M1,
    DTypeCode.MXFP8, DTypeCode.MXFP4,
})
_ARCH22_EXPERT_COUNT_UB_BUFFERS = 2
_ARCH22_COUTSORT_MIN_TOKENS = 256
_ARCH22_COUTSORT_MAX_TOKENS = 1024 * 1024
_ARCH22_COUTSORT_STATIC_DROPLESS_MIN_TOKENS = 2560
_ARCH22_COUTSORT_MAX_ACTUAL_EXPERTS = 128
_ARCH22_COUTSORT_FULLLOAD_TOP_K = 8


_COUNTING_SORT_FULLLOAD_DTYPES = frozenset({
    DTypeCode.INT8, DTypeCode.FP16, DTypeAlias.FLOAT16, DTypeCode.BF16, DTypeAlias.BFLOAT16,
    DTypeCode.FP32, DTypeAlias.FLOAT32,
})
_PHASE_A_INT32_BUFFERS = 3
_PHASE_A_MASK_BUFFERS = 3
_FULLLOAD_MASK_BUFFERS = 3
_FULLLOAD_INDEX_BUFFERS = 3


@dataclass(frozen=True, slots=True)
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
    dtype = input_dtype.strip().lower()
    return not (quant_mode == QUANT_MODE_UNQUANT and dtype in _MXFPX_NO_QUANT_DTYPES)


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


class _RoutingApi(StrEnum):
    V2 = "v2"
    V3 = "v3"


@dataclass(frozen=True, slots=True)
class _RoutingShape:
    """Normalized routing sizes, ownership and UB budget before architecture selection."""

    n_tok: int
    k_val: int
    total_length: int
    c_val: int
    e_num: int
    e_start: int
    e_end: int
    actual_experts: int
    elem_b: int
    cores: int
    ub_total: int
    gather_cores: int
    quant_mode: int
    drop_pad_mode: int
    expert_tokens_num_type: int
    is_input_scale: bool


def _arch22_tiling(shape: _RoutingShape, arch: str, ver: _RoutingApi) -> MoeInitRoutingTilingDecision:
    avail_a3 = max(0, shape.ub_total - shape.cores * UB_BLOCK_BYTES)
    sort_max_a3 = max(
        SORT_BLOCK_ROWS,
        min(
            (avail_a3 // SORT_LOOP_UB_BYTES_PER_ELEM) // SORT_BLOCK_ROWS * SORT_BLOCK_ROWS,
            SORT_API_MAX_ELEM,
        ),
    )
    if ver is _RoutingApi.V3:
        # 1. Arch22 ordinary FullLoad (moe_init_routing_v3_tiling.cpp::IsFullLoad).
        if (
            shape.drop_pad_mode != DROP_PAD_MODE_DROPPAD
            and shape.c_val > 0
            and 0 < shape.total_length <= sort_max_a3
            and shape.quant_mode in _ARCH22_FULLLOAD_QUANT_MODES
        ):
            if shape.e_start == 0 and shape.e_end == shape.e_num and shape.quant_mode != QUANT_MODE_DYNAMIC:
                q_tok, rem_tok = divmod(shape.n_tok, shape.cores)
                per_core_tok = q_tok + (1 if rem_tok <= 1 else 2)
            else:
                per_core_tok = 1
            remain_a3, used_a3 = _calc_arch22_fullload_remain_ub(
                total_length=shape.total_length,
                cols=shape.c_val,
                experts=shape.e_num,
                elem_bytes=shape.elem_b,
                per_core_tokens=per_core_tok,
                ub_total_bytes=shape.ub_total,
                quant_mode=shape.quant_mode,
            )
            if remain_a3 > 0:
                return MoeInitRoutingTilingDecision(
                    arch_family=arch,
                    api_version=ver.value,
                    emitted_mode="arch22_ordinary_fullload",
                    is_fullload=True,
                    counting_sort_mode="none",
                    counting_sort_rejected_reason="ordinary_fullload_early_exit",
                    sort_core_num=1,
                    gather_core_num=shape.gather_cores,
                    total_ub_bytes=shape.ub_total,
                    avail_ub_bytes=avail_a3,
                    sort_loop_max_elements=sort_max_a3,
                    cutorigin_ub_required_bytes=0,
                    ub_live_bytes=min(shape.ub_total, used_a3),
                )
        # 2. Arch22 CountingSort (moe_init_routing_v3_tiling.cpp::ComputeCountingSortTiling).
        drop_pad_valid = (
            (shape.drop_pad_mode == DROP_PAD_MODE_DROPPAD and shape.n_tok >= COUTSORT_DROPPAD_MIN_TOKENS)
            or (shape.drop_pad_mode == DROP_PAD_MODE_DROPLESS and shape.actual_experts * 2 <= shape.e_num)
        )
        a3_cs_applicable = (
            _ARCH22_COUTSORT_MIN_TOKENS <= shape.n_tok <= _ARCH22_COUTSORT_MAX_TOKENS
            and shape.c_val > 0
            and shape.e_num <= COUTSORT_MAX_EXPERT_NUM
            and shape.quant_mode in {QUANT_MODE_UNQUANT, QUANT_MODE_STATIC}
            and 0 < shape.actual_experts <= _ARCH22_COUTSORT_MAX_ACTUAL_EXPERTS
            and drop_pad_valid
            and not (
                shape.n_tok <= _ARCH22_COUTSORT_STATIC_DROPLESS_MIN_TOKENS
                and shape.drop_pad_mode == DROP_PAD_MODE_DROPLESS
                and shape.quant_mode == QUANT_MODE_STATIC
            )
        )
        if a3_cs_applicable and shape.total_length > 0:
            per_core_tok_cs = math.ceil(shape.n_tok / shape.cores)
            need_cores_cs = math.ceil(shape.n_tok / max(1, per_core_tok_cs))
            est_ub_cs = _estimate_arch35_counting_sort_fullload_ub(
                per_core_tokens=per_core_tok_cs,
                top_k=shape.k_val,
                cols=shape.c_val,
                experts=shape.e_num,
                actual_expert_num=shape.actual_experts,
                elem_bytes=shape.elem_b,
                aiv_core_num=shape.cores,
                quant_mode=shape.quant_mode,
                expert_tokens_num_type=shape.expert_tokens_num_type,
                is_input_scale=shape.is_input_scale,
            )
            cs_fullload = (
                0 < est_ub_cs <= shape.ub_total - FULLLOAD_UB_RESERVE_BYTES
                and shape.quant_mode == QUANT_MODE_UNQUANT
                and shape.drop_pad_mode == DROP_PAD_MODE_DROPLESS
                and shape.k_val == _ARCH22_COUTSORT_FULLLOAD_TOP_K
            )
            return MoeInitRoutingTilingDecision(
                arch_family=arch,
                api_version=ver.value,
                emitted_mode="arch22_counting_sort_fullload" if cs_fullload else "arch22_counting_sort_cutorigin",
                is_fullload=False,
                counting_sort_mode="fullload" if cs_fullload else "cutorigin",
                counting_sort_rejected_reason="",
                sort_core_num=need_cores_cs,
                gather_core_num=need_cores_cs,
                total_ub_bytes=shape.ub_total,
                avail_ub_bytes=avail_a3,
                sort_loop_max_elements=sort_max_a3,
                cutorigin_ub_required_bytes=0,
                ub_live_bytes=min(shape.ub_total, max(est_ub_cs, align_up(shape.c_val * shape.elem_b, UB_BLOCK_BYTES))),
            )
    sort_cores_a3 = 1 if shape.total_length <= sort_max_a3 else _vbs_multicore_count(shape.total_length, sort_max_a3, shape.cores)
    mode_a3 = "arch22_v2_pipeline" if ver is _RoutingApi.V2 else "arch22_v3_pipeline"
    return MoeInitRoutingTilingDecision(
        arch_family=arch,
        api_version=ver.value,
        emitted_mode=mode_a3,
        is_fullload=False,
        counting_sort_mode="none",
        counting_sort_rejected_reason="not_applicable" if ver is _RoutingApi.V3 else "not_arch35_v3",
        sort_core_num=sort_cores_a3 if shape.total_length > 0 else 0,
        gather_core_num=shape.gather_cores,
        total_ub_bytes=shape.ub_total,
        avail_ub_bytes=avail_a3,
        sort_loop_max_elements=sort_max_a3,
        cutorigin_ub_required_bytes=0,
        ub_live_bytes=min(shape.ub_total, align_up(shape.c_val * shape.elem_b, UB_BLOCK_BYTES) + UB_BLOCK_BYTES),
    )


def _arch35_tiling(
    shape: _RoutingShape, ver: _RoutingApi, input_dtype: str, expanded_dtype: str,
) -> MoeInitRoutingTilingDecision:
    avail_ub = max(0, shape.ub_total - SIMT_DCACHE_BYTES)
    sort_loop_max = min(
        (avail_ub // SORT_LOOP_UB_BYTES_PER_ELEM) // SORT_BLOCK_ROWS * SORT_BLOCK_ROWS,
        SORT_API_MAX_ELEM,
    )
    sort_loop_max = max(SORT_BLOCK_ROWS, sort_loop_max)

    if ver is _RoutingApi.V2:
        sort_cores_v2 = 1 if shape.total_length <= sort_loop_max else _vbs_multicore_count(shape.total_length, sort_loop_max, shape.cores)
        return MoeInitRoutingTilingDecision(
            arch_family="A5",
            api_version="v2",
            emitted_mode="arch35_v2_pipeline",
            is_fullload=False,
            counting_sort_mode="none",
            counting_sort_rejected_reason="not_arch35_v3",
            sort_core_num=sort_cores_v2 if shape.total_length > 0 else 0,
            gather_core_num=shape.gather_cores,
            total_ub_bytes=shape.ub_total,
            avail_ub_bytes=avail_ub,
            sort_loop_max_elements=sort_loop_max,
            cutorigin_ub_required_bytes=0,
            ub_live_bytes=min(avail_ub, align_up(shape.c_val * shape.elem_b, UB_BLOCK_BYTES) + UB_BLOCK_BYTES),
        )

    # 1. Ordinary full-load early exit gated strictly by IsSupportFullloadQuantMode ({-1, 0, 1, 13}).
    is_fullload = False
    fullload_ub_used = 0
    if (
        is_arch35_fullload_quant_mode(shape.quant_mode, input_dtype)
        and shape.drop_pad_mode != DROP_PAD_MODE_DROPPAD
        and shape.c_val > 0
        and 0 < shape.total_length <= sort_loop_max
    ):
        if shape.e_start == 0 and shape.e_end == shape.e_num and not _is_dynamic_quant_mode(shape.quant_mode):
            q_tok, rem_tok = divmod(shape.n_tok, shape.cores)
            per_core_tok = q_tok + (1 if rem_tok <= 1 else 2)
        else:
            per_core_tok = 1
        remain_ub, fullload_ub_used = _calc_arch35_fullload_remain_ub(
            total_length=shape.total_length,
            cols=shape.c_val,
            experts=shape.e_num,
            elem_bytes=shape.elem_b,
            per_core_tokens=per_core_tok,
            avail_ub_bytes=avail_ub,
            quant_mode=shape.quant_mode,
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
            gather_core_num=shape.gather_cores,
            total_ub_bytes=shape.ub_total,
            avail_ub_bytes=avail_ub,
            sort_loop_max_elements=sort_loop_max,
            cutorigin_ub_required_bytes=0,
            ub_live_bytes=min(avail_ub, fullload_ub_used),
        )

    return _arch35_sort_tiling(shape, avail_ub, sort_loop_max, expanded_dtype)


def _arch35_sort_tiling(
    shape: _RoutingShape, avail_ub: int, sort_loop_max: int, expanded_dtype: str,
) -> MoeInitRoutingTilingDecision:
    # 2. CountingSort applicability + FullLoad priority + CutOrigin with final UB rejection (L2088-2360).
    applicable = (
        shape.c_val > 0
        and shape.e_num <= COUTSORT_MAX_EXPERT_NUM
        and shape.quant_mode in {QUANT_MODE_UNQUANT, QUANT_MODE_STATIC}
        and 0 < shape.actual_experts <= COUTSORT_MAX_ACTUAL_EXPERT_NUM
        and (shape.drop_pad_mode != DROP_PAD_MODE_DROPPAD or shape.n_tok >= COUTSORT_DROPPAD_MIN_TOKENS)
    )
    rejected_reason = "not_applicable"
    cutorigin_ub_req = 0
    if applicable and shape.total_length > 0:
        per_core_tokens_est = math.ceil(shape.n_tok / shape.cores)
        need_core_num = math.ceil(shape.n_tok / max(1, per_core_tokens_est))
        est_ub = _estimate_arch35_counting_sort_fullload_ub(
            per_core_tokens=per_core_tokens_est,
            top_k=shape.k_val,
            cols=shape.c_val,
            experts=shape.e_num,
            actual_expert_num=shape.actual_experts,
            elem_bytes=shape.elem_b,
            aiv_core_num=shape.cores,
            quant_mode=shape.quant_mode,
            expert_tokens_num_type=shape.expert_tokens_num_type,
            is_input_scale=shape.is_input_scale,
        )
        norm_exp_dt = expanded_dtype.strip().lower()
        fullload_cond = (
            0 < est_ub <= avail_ub - FULLLOAD_UB_RESERVE_BYTES
            and shape.quant_mode == QUANT_MODE_UNQUANT
            and shape.drop_pad_mode == DROP_PAD_MODE_DROPLESS
            and shape.actual_experts <= COUTSORT_FULLLOAD_MAX_EXPERTS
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
                total_ub_bytes=shape.ub_total,
                avail_ub_bytes=avail_ub,
                sort_loop_max_elements=sort_loop_max,
                cutorigin_ub_required_bytes=0,
                ub_live_bytes=est_ub,
            )
        x_data_size = shape.n_tok * shape.c_val * shape.elem_b
        cutorigin_cond = (
            x_data_size * CUTORIGIN_XDATA_SCALE >= shape.ub_total * CUTORIGIN_UB_SCALE
            and shape.actual_experts <= COUTSORT_CUTORIGIN_MAX_EXPERTS
            and shape.total_length >= DOUBLE_COUTSORT_FILTER_CHUNK_SIZE
        )
        if cutorigin_cond:
            expert_count_stride = align_up(shape.actual_experts, COUTSORT_ALIGN_BLOCK_ELEMENTS)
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
                    gather_core_num=shape.gather_cores,
                    total_ub_bytes=shape.ub_total,
                    avail_ub_bytes=avail_ub,
                    sort_loop_max_elements=sort_loop_max,
                    cutorigin_ub_required_bytes=cutorigin_ub_req,
                    ub_live_bytes=cutorigin_ub_req,
                )
            rejected_reason = "cutorigin_ub_exceeded"
        else:
            rejected_reason = "below_cutorigin_threshold"

    # 3. Normal VBS fallback (1-core when N <= sortLoopMaxElement_, else 4^k multi-core).
    if shape.total_length <= sort_loop_max:
        return MoeInitRoutingTilingDecision(
            arch_family="A5",
            api_version="v3",
            emitted_mode="arch35_vbs_one_core",
            is_fullload=False,
            counting_sort_mode="none",
            counting_sort_rejected_reason=rejected_reason,
            sort_core_num=1 if shape.total_length > 0 else 0,
            gather_core_num=shape.gather_cores,
            total_ub_bytes=shape.ub_total,
            avail_ub_bytes=avail_ub,
            sort_loop_max_elements=sort_loop_max,
            cutorigin_ub_required_bytes=cutorigin_ub_req,
            ub_live_bytes=min(avail_ub, align_up(shape.total_length * INDEX_BYTES, UB_BLOCK_BYTES)),
        )
    mc_cores = _vbs_multicore_count(shape.total_length, sort_loop_max, shape.cores)
    return MoeInitRoutingTilingDecision(
        arch_family="A5",
        api_version="v3",
        emitted_mode="arch35_vbs_multi_core",
        is_fullload=False,
        counting_sort_mode="none",
        counting_sort_rejected_reason=rejected_reason,
        sort_core_num=mc_cores,
        gather_core_num=shape.gather_cores,
        total_ub_bytes=shape.ub_total,
        avail_ub_bytes=avail_ub,
        sort_loop_max_elements=sort_loop_max,
        cutorigin_ub_required_bytes=cutorigin_ub_req,
        ub_live_bytes=min(avail_ub, align_up(sort_loop_max * INDEX_BYTES, UB_BLOCK_BYTES)),
    )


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
    """Bind the exact final emitted CANN 9.3 tiling mode for ``MoeInitRoutingV3``/``V2``."""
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
    try:
        ver = _RoutingApi(str(api_version).strip().lower())
    except ValueError as exc:
        raise ModelingError(f"moe_init_routing_unsupported_api_version:{api_version}") from exc
    arch = str(arch_family).strip().upper()
    if not arch:
        raise ModelingError(f"moe_init_routing_unsupported_architecture:{arch_family}")
    gather_per_core = math.ceil(total_length / cores) if total_length > 0 else 0
    gather_cores = math.ceil(total_length / gather_per_core) if gather_per_core > 0 else 0

    shape = _RoutingShape(
        n_tok=n_tok, k_val=k_val, total_length=total_length, c_val=c_val, e_num=e_num, e_start=e_start,
        e_end=e_end, actual_experts=actual_experts, elem_b=elem_b, cores=cores, ub_total=ub_total,
        gather_cores=gather_cores, quant_mode=quant_mode, drop_pad_mode=drop_pad_mode,
        expert_tokens_num_type=expert_tokens_num_type, is_input_scale=is_input_scale,
    )
    if arch != DeviceArch.A5.value:
        return _arch22_tiling(shape, arch, ver)
    return _arch35_tiling(shape, ver, input_dtype, expanded_dtype)
