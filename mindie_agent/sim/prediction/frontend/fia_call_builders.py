# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit FIA and sparse attention ABI call declarations."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Protocol, runtime_checkable

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import DTypeFlops, NodeId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.op_domain_contracts import FragmentRequestSpans, IntSpan
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    NativeAttentionPanelPlan,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import (
    C8_ABI,
    C8_CANN_OPERATOR_ABI,
    C8_V1_ABI,
    FIA_ABI,
    FIA_V3_ABI,
    GBSA_ABI,
    MINDIE_ABIS,
    MINDIE_V3_ABI,
    NOPE_ABI,
    QUANT_MODE_FP8_C8,
    QUANT_MODE_INT8_C8,
    QUANT_MODE_MINDIE_FP8,
    QUANT_MODE_MXFP4_CX,
    QUANT_MODE_MXFP4_OCP,
    QUANT_MODE_MXFP8,
    QUANT_MODE_TQ4,
    SFA_V1_ABI,
    AttentionContract,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec

FIA_RECIPE = "fused_infer_attention_score"


GBSA_RECIPE = "generic_block_sparse_attention_arch35"


KV_QUANT_SFA_C8_RECIPE = "kv_quant_sfa_c8_arch35"


SPARSE_FLASH_MLA_NOPE_RECIPE = "sparse_flash_mla_nope_arch35"


RECIPE_BY_ABI = MappingProxyType({
    FIA_ABI: FIA_RECIPE, FIA_V3_ABI: FIA_RECIPE, GBSA_ABI: GBSA_RECIPE, C8_ABI: KV_QUANT_SFA_C8_RECIPE,
    C8_V1_ABI: C8_V1_ABI, C8_CANN_OPERATOR_ABI: C8_CANN_OPERATOR_ABI, SFA_V1_ABI: SFA_V1_ABI,
    NOPE_ABI: SPARSE_FLASH_MLA_NOPE_RECIPE, **{abi: abi for abi in MINDIE_ABIS},
})


FP8_ELEMENT_BYTES = 1.0


INT8_ELEMENT_BYTES = 1.0


MXFP4_ELEMENT_BYTES = 0.5


C8_SCALE_BYTES_PER_ROW = 16


SOFTMAX_OPS = 5
TQ4_ROW_BYTES = 386


def _is_gbsa_fp8_quant(contract: AttentionContract) -> bool:
    return contract.abi == GBSA_ABI and contract.quant_mode in {QUANT_MODE_FP8_C8, QUANT_MODE_MXFP8}


def _merged_interval_len(intervals: list[tuple[int, int]]) -> int:
    """Count distinct integer positions across possibly overlapping [lo, hi) spans."""
    ordered = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not ordered:
        return 0
    total = 0
    cur_lo, cur_hi = ordered[0]
    for lo, hi in ordered[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    return total + (cur_hi - cur_lo)


def _contract_io_seq_vis(contract: AttentionContract) -> list[int]:
    seq_vis: list[int] = []
    for idx, (q, kv) in enumerate(contract.sequences):
        if q <= 0 or kv <= 0:
            continue
        selected = kv if contract.selected_tokens is None else contract.selected_tokens
        spans = (
            contract.sequence_query_spans[idx]
            if idx < len(contract.sequence_query_spans) else ()
        )
        eff_kv = (
            min(kv, max((hi for _, hi in spans), default=0))
            if (contract.causal and spans) else kv
        )
        if contract.window_size:
            if spans:
                if contract.causal:
                    clipped = [
                        (max(0, lo + 1 - contract.window_size), min(eff_kv, hi))
                        for lo, hi in spans
                    ]
                else:
                    radius = contract.window_size - 1
                    clipped = [
                        (max(0, lo - radius), min(kv, hi + radius))
                        for lo, hi in spans
                    ]
                win_vis = min(eff_kv, _merged_interval_len(clipped))
            else:
                win_vis = contract.window_size + max(0, q - 1)
            seq_vis.append(min(eff_kv, selected, win_vis))
        else:
            seq_vis.append(min(eff_kv, selected))
    return seq_vis


def _minimum_contract_io(contract: AttentionContract, dtype: str) -> tuple[float, float, float, float]:
    """Conservative physical lower bound on (hbm, mte2, mte3, vector_ops) for L* soundness."""
    out_elem = float(dtype_bytes(dtype))
    if contract.abi == MINDIE_V3_ABI and contract.quant_mode in {QUANT_MODE_MXFP4_OCP, QUANT_MODE_MXFP4_CX}:
        q_elem = kv_elem = MXFP4_ELEMENT_BYTES
    elif contract.quant_mode == QUANT_MODE_MXFP8 or _is_gbsa_fp8_quant(contract) or (
        contract.abi in MINDIE_ABIS and contract.quant_mode == QUANT_MODE_MINDIE_FP8
    ):
        q_elem = kv_elem = FP8_ELEMENT_BYTES
    elif contract.abi == GBSA_ABI and contract.quant_mode == QUANT_MODE_INT8_C8:
        q_elem = out_elem
        kv_elem = INT8_ELEMENT_BYTES
    else:
        q_elem = kv_elem = out_elem
    q_bytes = float(contract.query_tokens * contract.num_heads * contract.head_dim) * q_elem
    o_bytes = float(contract.query_tokens * contract.num_heads * contract.v_head_dim) * out_elem
    vector_ops = float(SOFTMAX_OPS * contract.num_heads * contract.total_row_counts())
    if contract.selection_lists:
        unique_rows = len({addr for rows in contract.selection_lists for addr in rows})
    elif contract.sequences:
        seq_vis = _contract_io_seq_vis(contract)
        unique_rows = (max(seq_vis, default=0)
                       if (contract.shared_prefix or contract.block_table)
                       else sum(seq_vis))
    else:
        unique_rows = contract.max_row_count()
    if contract.abi in {C8_ABI, C8_V1_ABI} and contract.quant_mode == QUANT_MODE_TQ4:
        kv_row_b = float(TQ4_ROW_BYTES)
    elif contract.abi in {C8_ABI, C8_V1_ABI, C8_CANN_OPERATOR_ABI}:
        rope_dim = max(0, contract.head_dim - contract.v_head_dim)
        kv_row_b = float(contract.v_head_dim + C8_SCALE_BYTES_PER_ROW + rope_dim * BF16_BYTES)
    elif contract.abi in {NOPE_ABI, SFA_V1_ABI} and contract.num_kv_heads == 1:
        kv_row_b = float(contract.head_dim) * kv_elem
    else:
        kv_row_b = float(contract.num_kv_heads * (contract.head_dim + contract.v_head_dim)) * kv_elem
    kv_read = float(unique_rows) * kv_row_b
    # Warm external L2 backing (kv_tensor_id) may absorb KV HBM reads; Q/O remain live.
    kv_hbm = 0.0 if contract.kv_tensor_id else kv_read
    return q_bytes + kv_hbm + o_bytes, q_bytes + kv_read, o_bytes, vector_ops


def _native_attention(
    contract: AttentionContract, *, family: str, dtype: str, matrix_dtype: str,
) -> NativeAttentionContract:
    binding = _history_binding(contract)
    cp: Slot[ContextParallelParams] = EMPTY_SLOT
    if binding is not None:
        pcp, dcp = binding.pcp_size, binding.dcp_size
        cp = Slot.of(ContextParallelParams(
            pcp, dcp,
            cp_mode="hybrid_pcp_dcp" if pcp > 1 and dcp > 1 else "pcp_ring" if pcp > 1 else "dcp_gather",
        ))
    panel = contract.fia_template
    return NativeAttentionContract(
        abi=SymbolName(contract.abi),
        geometry=AttentionKernelSpec(
            variant=(
                ("mla_prefill" if contract.phase == "prefill" else "mla_decode") if family == "mla"
                else ("gqa_prefill" if contract.phase == "prefill" else "gqa_decode")
            ),
            phase="prefill" if contract.phase == "prefill" else "decode",
            batch_size=contract.batch_size, query_tokens=contract.query_tokens,
            num_q_heads=contract.num_heads, num_kv_heads=contract.num_kv_heads,
            head_dim=contract.head_dim, v_head_dim=contract.v_head_dim,
            sequences=contract.sequences, causal=contract.causal, window_size=contract.window_size,
            return_lse=contract.return_lse,
            kv_layout=(
                "TND" if contract.kv_layout == "TND" else "BNSD" if contract.kv_layout == "BNSD"
                else "PA_BSND" if contract.kv_layout.startswith("PA_BLK") else "BSND"
            ),
            kv_dtype=parse_dtype_code(matrix_dtype), query_dtype=parse_dtype_code(matrix_dtype),
            output_dtype=parse_dtype_code(dtype), cp=cp,
            paged=Slot.of(PagedAttentionParams(
                page_size=contract.block_size,
                block_table_cols=max((len(row) for row in contract.block_table), default=0),
                selected_tokens=Slot.of(contract.selected_tokens) if contract.selected_tokens is not None else EMPTY_SLOT,
                kv_splits=contract.splits, precompute_scale_addr=contract.precompute_scale_addr,
                selection_lists=contract.selection_lists, block_table=contract.block_table,
            )),
        ),
        quant_mode=Slot.of(contract.quant_mode),
        kv_tensor_id=Slot.of(NodeId(contract.kv_tensor_id)) if contract.kv_tensor_id else EMPTY_SLOT,
        kv_version=Slot.of(contract.kv_version),
        query_block_size=Slot.of(contract.query_block_size) if contract.query_block_size is not None else EMPTY_SLOT,
        dst_type_max=Slot.of(contract.dst_type_max),
        shared_prefix=contract.shared_prefix, ssmax=contract.ssmax, metadata_reuse=contract.metadata_reuse,
        panel_mode="tile_solver_candidate" if contract.panel_mode == "tile_solver_candidate" else "shipping",
        panel_plan=Slot.of(NativeAttentionPanelPlan(
            panel.k_panels, panel.v_panels, panel.q_l1_slots, panel.k_l1_slots, panel.v_l1_slots,
            panel.p_l1_slots, panel.l0a_slots, panel.l0b_slots, panel.l0c_slots,
            panel.tiling_key, panel.c2_via_gm, panel.ub_souter_rows,
        )) if panel is not None else EMPTY_SLOT,
        sequence_query_spans=tuple(
            FragmentRequestSpans(spans=tuple(IntSpan(start, end) for start, end in row))
            for row in contract.sequence_query_spans
        ),
    )


def make_attention_op(
    contract: AttentionContract, *, op_id: str, deps: tuple[str, ...] = (), stage: int = 0,
    layer: int = 0, requests: tuple[str, ...] = (), dtype: str = "bf16",
) -> OpSpec:
    """Create a source kernel declaration from the typed contract."""
    return_lse = contract.return_lse
    contract = history_decode_contract(contract)
    shape = history_output_shape(contract)
    family = "mla" if contract.abi in {C8_ABI, C8_V1_ABI, C8_CANN_OPERATOR_ABI, NOPE_ABI} else "attention"
    matrix_dtype = dtype
    if contract.quant_mode == QUANT_MODE_MXFP8 or _is_gbsa_fp8_quant(contract) or (
        contract.abi in MINDIE_ABIS and contract.quant_mode == QUANT_MODE_MINDIE_FP8
    ):
        matrix_dtype = "fp8_e4m3"
    if contract.abi == MINDIE_V3_ABI and contract.quant_mode in {QUANT_MODE_MXFP4_OCP, QUANT_MODE_MXFP4_CX}:
        matrix_dtype = "mxfp4"
    hbm_bytes, mte2_bytes, mte3_bytes, vector_ops = _minimum_contract_io(contract, dtype)
    return OpSpec(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests,
        family=family, phase=contract.phase, recipe=RECIPE_BY_ABI[contract.abi],
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        dtype=dtype, layout=contract.kv_layout, precision_abi=EMPTY_SLOT,
        source_boundary="call" if contract.cp_plan else "kernel",
        flops=contract.useful_flops, matrix_flops_typed=(DTypeFlops(DTypeCode(matrix_dtype), contract.useful_flops),),
        vector_ops=vector_ops, hbm_bytes=hbm_bytes, mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes,
        returns=("lse",) if return_lse else (),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                attention_contract=Slot.of(_native_attention(
                    contract, family=family, dtype=dtype, matrix_dtype=matrix_dtype,
                )),
                kv_layout=Slot.of(op_enums.parse_tensor_layout(contract.kv_layout)),
            ),
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(contract.abi))),
        ),
    )


HISTORY_PREFILL_SITE = "attention_cp._prefill_query_all_gather"


HISTORY_DECODE_SITE = "attention_cp._forward_decode_dcp"


@runtime_checkable
class _HistoryCaller(Protocol):
    @property
    def caller_site(self) -> str: ...


@runtime_checkable
class _HistoryBinding(Protocol):
    @property
    def caller_site(self) -> str: ...

    @property
    def pcp_size(self) -> int: ...

    @property
    def dcp_size(self) -> int: ...

@runtime_checkable
class _HistoryTensors(Protocol):
    @property
    def tensors(self) -> tuple[tuple[str, tuple[int, ...], str], ...]: ...


@runtime_checkable
class _DistinctHeadRanks(Protocol):
    @property
    def distinct_head_ranks(self) -> int | None: ...


def _history_head_group(plan: _HistoryBinding) -> tuple[str, int]:
    if plan.pcp_size == 1 or plan.dcp_size == 1:
        return "dcp", plan.dcp_size
    if plan.dcp_size == plan.pcp_size:
        return "dcp", 1
    if not isinstance(plan, _DistinctHeadRanks):
        raise AttributeError(f"'{type(plan).__name__}' object has no attribute 'distinct_head_ranks'")
    if plan.distinct_head_ranks is None or plan.pcp_size * plan.distinct_head_ranks != plan.dcp_size:
        from mindie_agent.sim.prediction.operators.attention.leaf import unmodeled
        raise unmodeled("attention_cp_distinct_heads", "Bind the distinct TP head subgroup")
    return "tp", plan.distinct_head_ranks


HISTORY_SITES = frozenset({HISTORY_DECODE_SITE, HISTORY_PREFILL_SITE})


def _history_binding(contract: AttentionContract) -> _HistoryBinding | None:
    plans = contract.cp_plan
    if plans is None:
        return None
    # AttentionContract normalizes both accepted input forms to a tuple.
    if not isinstance(plans, tuple):
        raise TypeError(f"'{type(plans).__name__}' object is not iterable")
    for plan in plans:
        if not isinstance(plan, _HistoryCaller):
            raise AttributeError(f"'{type(plan).__name__}' object has no attribute 'caller_site'")
        if plan.caller_site in HISTORY_SITES:
            if not isinstance(plan, _HistoryBinding):
                raise ModelingError("attention_cp_history_binding_incomplete")
            return plan
    return None


def _history_tensors(plan: _HistoryBinding) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    if not isinstance(plan, _HistoryTensors):
        raise AttributeError(f"'{type(plan).__name__}' object has no attribute 'tensors'")
    return plan.tensors


def history_output_shape(contract: AttentionContract) -> tuple[int, int, int]:
    """Return the rank-local output shape for a CP history call (or contract shape)."""
    binding = _history_binding(contract)
    if binding is None:
        return (contract.query_tokens, contract.num_heads, contract.v_head_dim)
    _, head_ranks = _history_head_group(binding)
    local_heads = contract.num_heads // head_ranks
    if binding.caller_site == HISTORY_PREFILL_SITE and binding.pcp_size > 1:
        local_q = min(
            _history_tensors(binding)[0][1][0],
            (contract.query_tokens + binding.pcp_size - 1) // binding.pcp_size,
        )
    else:
        local_q = contract.query_tokens
    return (local_q, local_heads, contract.v_head_dim)


def history_decode_contract(contract: AttentionContract) -> AttentionContract:
    binding = _history_binding(contract)
    if binding is None:
        return contract
    _, ranks = _history_head_group(binding)
    tensors = _history_tensors(binding)
    name, shape, _ = tensors[0]
    is_prefill_pcp = binding.caller_site == HISTORY_PREFILL_SITE and binding.pcp_size > 1
    q_capacity = shape[0] * (binding.pcp_size if is_prefill_pcp else 1)
    q_valid = (
        0 < contract.query_tokens <= q_capacity
        if is_prefill_pcp else contract.query_tokens == q_capacity
    )
    if (len(tensors) != 1 or name != "query" or len(shape) != 3 or not q_valid
            or shape[-1] != contract.head_dim or not shape[1]):
        raise ModelingError("attention_cp_history_decode_query_shape_invalid")
    heads = shape[1] * ranks
    if contract.num_heads not in {shape[1], heads}:
        raise ModelingError("attention_cp_history_decode_head_count_invalid")
    return replace(contract, num_heads=heads, return_lse=True)


BF16_BYTES = 2
