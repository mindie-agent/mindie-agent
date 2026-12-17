# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Matrix, attention, sparse-indexer, cache-transfer, and linkage LeafKernelSpec builders."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from itertools import accumulate
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.abi.types import (
    MXFP4_DTYPES,
    MXFP4_INDEX_DATA_BYTES,
    MXFP4_INDEX_FORMAT,
    MXFP4_INDEX_SCALE_BYTES,
    MXFP4_INDEX_WIDTH,
    MXFP4_SLOT_COORDS,
)
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import conservation as _cs
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_extended_contracts as _oe
from mindie_agent.sim.ir import op_semantics as _os
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import LookupResult, Slot
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.values.typed import batched_matrix_weight_shape
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.operators import operator_choice

from . import types as _t
from .types import Node, SpecSlot, dt_code, kernels, slot_text, unslot

_CUBE_TILE_ALIGN = 16
_MLA_DEFAULT_NOPE_DIM = 128
_MLA_DEFAULT_ROPE_DIM = 64
_DEFAULT_SPARSE_INDEXER_TOPK = 2048
_MX_SCALE_DTYPES = frozenset({"e8m0", "ue8m0", "fp8_e8m0"})
_MatVar: TypeAlias = Literal["dense_gemm", "grouped_gemm", "dual_batch_moe", "grouped_swiglu_quant", "dequant_swiglu_quant", "mxfp8_gemm", "mxfp4_gemm",]
_AttnVar: TypeAlias = Literal[
    "gqa_prefill", "gqa_decode", "gqa_mixed_dual_fia", "gqa_c8_nz_gather", "gqa_mxfp8_qfa",
    "mla_prefill", "mla_decode", "paged_mla", "flash_mla", "mqsmla_v41",
    "dsa_sparse_mla", "sharedkv", "mla_prolog",
]
_AttnPhase: TypeAlias = Literal["prefill", "decode", "mixed", "draft", "verify"]
_MAT_VARIANTS: Final[tuple[_MatVar, ...]] = get_args(_MatVar)
_ATTN_VARIANTS: Final[tuple[_AttnVar, ...]] = get_args(_AttnVar)
_ATTN_PHASES: Final[tuple[_AttnPhase, ...]] = get_args(_AttnPhase)
_ATTN_SELF_FAMS = frozenset({"mla_prolog", "paged_mla", "flash_mla", "dsa_sparse_mla", "sharedkv"})
_ATTN_VARIANT_BY_IMPL = MappingProxyType({
    "mla_prefill": "mla_prefill", "mla_decode": "mla_decode",
    "cann_mixed_quant_sparse_flash_mla": "paged_mla",
    cann_symbols.KvQuantSparseFlashAttention: "paged_mla",
})
_GQA_BY_PHASE = MappingProxyType({
    "prefill": "gqa_prefill", "mixed": "gqa_mixed_dual_fia",
    "decode": "gqa_decode", "draft": "gqa_decode", "verify": "gqa_decode",
})
_DENSE_BY_WEIGHT = MappingProxyType({"mxfp4": "mxfp4_gemm", "mxfp8": "mxfp8_gemm"})
_IndexWrite = Literal["scatter", "quantize", "mxfp4_quantize", "region_summary"]
_IDX_WRITE_KIND: Final[Mapping[str, _IndexWrite]] = (
    MappingProxyType({
        cann_symbols.IndexerQuantCache: "quantize", _t.INDEXER_COMPRESS_EPILOG: "quantize",
        "_indexer_quant_cache_int8_kernel": "quantize",
        "_update_decode": "region_summary",
        "_update_prefill": "region_summary", "_update_verify": "region_summary",
        "_write_mxfp4_indexer_cache_kernel": "mxfp4_quantize",
        cann_symbols.ScatterNdUpdate: "scatter", cann_symbols.ScatterPaKvCache: "scatter",
        "ScatterNdUpdateSk": "scatter", "ScatterPaCache": "scatter",
        "_C_ascend.npu_scatter_nd_update_sk": "scatter", "_C_ascend.npu_scatter_pa_kv_cache": "scatter",
    })
)
_SpecRole = Literal["draft_step", "target_verify", "rejection_sample", "cache_commit"]
_SPEC_ROLE_BY_FAM: Final[Mapping[str, _SpecRole]] = MappingProxyType({
    "token_commit": "cache_commit", "recover_ssm": "cache_commit", "conv_state_copy": "cache_commit",
    "sampling": "rejection_sample", "acceptance": "rejection_sample",
})
_SPEC_ROLE_BY_NODE: Final[Mapping[str, _SpecRole]] = MappingProxyType({"draft": "draft_step", "decode": "target_verify", "verify": "target_verify",})
_SCALE_PLANE_BY_DT: Final[Mapping[str, Literal["e8m0_block1x32", "per_group_fp16", "per_token_fp32"]]] = (
    MappingProxyType({"e8m0": "e8m0_block1x32", "fp8_e8m0": "e8m0_block1x32", "fp16": "per_group_fp16"})
)
_PAGED_VARIANTS = frozenset({"paged_mla", "flash_mla", "mqsmla_v41", "dsa_sparse_mla"})
_Q_PORT_ROLES = frozenset({"q", "query"})
_IDX_PAYLOAD_ROLES = frozenset({"key", "updates", "x", "index_key", "input"})
_IDX_SLOT_ROLES = frozenset({"slot_mapping", "slot_indices", "indices", "slots"})


def _ledger_basis_metadata(basis: str,) -> tuple[_ll.RoutingAllocationBasis, _ll.RoutingApplicabilityScope]:
    if basis == "source_force_eplb_masked_integer_counts":
        return "source_force_eplb_cursor", "force_eplb_source_ledger"
    if basis in {"continuous_balanced_integer_counts", "forced_balanced_integer_counts"}:
        return "continuous_balanced_cursor", "balanced_expert_ledger"
    if basis == "grouped_balanced_integer_counts":
        return "grouped_balanced_cursor", "balanced_expert_ledger"
    if basis == "explicit_token_routing_integer":
        return "explicit_token_routes", "exact_token_expert_ledger"
    return "", "exact_token_expert_ledger"


def make_routing_contract(
    cid: str, policy: Literal["balanced", "source_force_eplb", "skewed"], ep: int,
    exps: int, top_k: int, g_routed: int, loc_in: int, loc_recv: int,
    loc_cnts: tuple[int, ...], active: int, mean_r: float, max_r: int,
    strag_cnts: tuple[int, ...], is_draft: bool, spec: SpecSlot, valid: int,
    routes: tuple[_ll.TokenRouteWitness, ...], uniform_source_assignments: tuple[int, ...],
    *,
    peer_assignment_rows: tuple[tuple[int, ...], ...] = (),
    source_valid_tokens: tuple[int, ...] = (),
    source_allocated_tokens: tuple[int, ...] = (),
    allocation_basis: _ll.RoutingAllocationBasis = "",
    valid_slots: int = 0,
    source_valid_slots: tuple[int, ...] = (),
    capacity_slots: int = 0,
    source_allocated_slots: tuple[int, ...] = (),
    padded_transport_slots: int = 0,
    duplicate_send_slots: int = 0,
    dropped_routed_tokens: int = 0,
    realization_mode: _ll.RoutingRealizationMode = "exact_routing",
    applicability_scope: _ll.RoutingApplicabilityScope = "",
) -> _ll.RoutingRealizationContract:
    sp = unslot(spec)
    eff_valid_slots = valid_slots if valid_slots else (sum(uniform_source_assignments) if uniform_source_assignments else g_routed)
    eff_src_valid_slots = source_valid_slots or uniform_source_assignments
    return _ll.RoutingRealizationContract(
        cid, policy, ep, exps, exps, 0, top_k, g_routed, loc_in, loc_recv,
        loc_cnts, active, mean_r, max_r, max_r / mean_r if mean_r else 1.0, strag_cnts,
        is_draft_layer=is_draft, verify_width=sp.verify_width if sp is not None else 1,
        speculative=spec, ordered_routes=routes, valid_tokens=valid,
        uniform_source_assignments=uniform_source_assignments,
        peer_assignment_rows=peer_assignment_rows,
        source_valid_tokens=source_valid_tokens,
        source_allocated_tokens=source_allocated_tokens,
        allocation_basis=allocation_basis,
        valid_slots=eff_valid_slots,
        source_valid_slots=eff_src_valid_slots,
        capacity_slots=capacity_slots,
        source_allocated_slots=source_allocated_slots,
        padded_transport_slots=padded_transport_slots,
        duplicate_send_slots=duplicate_send_slots,
        dropped_routed_tokens=dropped_routed_tokens,
        realization_mode=realization_mode,
        applicability_scope=applicability_scope,
    )


def _encode_group_list(encoding: str, group_rows: tuple[int, ...]) -> tuple[int, ...]:
    if encoding == "count":
        return group_rows
    if encoding == "key_value":
        return tuple(v for exp, cnt in enumerate(group_rows) if cnt for v in (exp, cnt))
    return tuple(accumulate(group_rows)) if encoding == "cumsum" else ()


def _decode_group_list(encoding: str, group_list: tuple[int, ...], default_banks: Slot[int]) -> tuple[int, ...]:
    if encoding == "count":
        return group_list
    if encoding == "key_value":
        counts = dict(zip(group_list[::2], group_list[1::2], strict=True))
        return tuple(LookupResult.find(counts, bank).value_or(0) for bank in range(default_banks.value_or(max(counts) + 1)))
    return tuple(end - start for start, end in zip((0, *group_list[:-1]), group_list, strict=True))


def matrix_spec(node: Node, dtype: str, routing: _t.RouteSlot, family: str) -> _ls.MatrixKernelSpec:
    m, n, k = _t.typed_matrix_mnk(node, family)
    if _pp.is_dequant_swiglu(node.execution.matrix):
        m = _t.shared_dequant_launch_rows(node) or m
        n *= 2
    mat, q, ex = _t.matrix_execution(node), node.quant, node.execution
    batch_groups = 1
    if b_shape := batched_matrix_weight_shape(node):
        batch_groups = b_shape[0]
        if batch_groups <= 0 or ex.lowering.matrix_groups.value_or(batch_groups) != batch_groups:
            raise _ME(f"transpose_bmm_group_count_mismatch:{node.op_id}")
        dims = mat.matrix_shape.value_or(())
        if len(dims) == _t.RANK_4:
            _, m, n, k = dims
        else:
            m, rem = divmod(m, batch_groups)
            if rem:
                raise _ME(f"transpose_bmm_row_count_mismatch:{node.op_id}")
    act = canonical_format(q.input_format.text_or(slot_text(q.input_dtype)) or dtype)
    weight = canonical_format(slot_text(q.weight_dtype) or q.weight_format.text_or(dtype))
    compute = slot_text(q.compute_dtype) or q.compute_format.text_or(dtype)
    act_sc = q.activation_scale_format.text_or(q.scale_format.text_or(""))
    w_sc_raw = q.weight_scale_format.text_or("")
    epilogue = mat.mx_quant
    if not epilogue.present:
        act_mx = act.startswith("mxfp") or act_sc in _MX_SCALE_DTYPES
        w_mx = weight.startswith("mxfp") or w_sc_raw in _MX_SCALE_DTYPES
        if act_mx or w_mx:
            w_sc = _t.optional_scale_dtype(w_sc_raw) or (_b.DTypeCode.FP8_E8M0 if w_mx else "")
            w_blk = q.weight_block.value_or(())
            epilogue = Slot.of(_ls.MxQuantEpilogueParams(
                act_mx_scaled=act_mx, weight_mx_scaled=w_mx, weight_scale_dtype=w_sc,
                weight_scale_group_size=(w_blk[-1] if w_blk else _t.MX_SCALE_DEFAULT_GROUP) if w_mx else 0,
                activation_scale_group_size=q.activation_group_size.value_or(_t.MX_SCALE_DEFAULT_GROUP if act_mx else 0,),
            ))
    stor = _t.typed_output_storage_shape(node)
    stor_m = stor[0] if stor and stor != _t.typed_output_port_shape(node) else align_up(m, _CUBE_TILE_ALIGN)
    cap_m = unslot(mat.matrix_capacity_rows)
    padded_m = cap_m if cap_m is not None and cap_m > m else stor_m
    rt_val = unslot(routing)
    rt_rows = rt_val.per_expert_token_counts if rt_val is not None else ()
    grp = unslot(mat.grouped)
    grp_rows = (
        (grp.group_rows if grp is not None else ())
        or ex.lowering.matrix_group_rows
        or node.sharding.group_rows
        or mat.expert_rows.value_or(())
        or mat.rows_by_expert.value_or(())
        or rt_rows
    )
    if rt_val is not None and grp_rows != rt_rows:
        raise ValueError(f"routing_realization_group_rows_mismatch:{node.op_id}:sum(grp_rows)={sum(grp_rows)}!=sum(rt_rows)={sum(rt_rows)}")
    if grp is not None:
        g_list = _encode_group_list(grp.group_list_type, grp_rows) if (ex.moe.assignment_ledger.present and rt_rows and grp.group_list) else grp.group_list
        valid_toks = ex.moe.routing_valid_tokens.value_or(grp.routing_valid_tokens or (rt_val.valid_tokens if rt_val else 0))
        alloc_rows = max(grp.allocated_rows, cap_m or 0)
        grp = replace(grp, routing=routing, group_rows=grp_rows, group_list=g_list, allocated_rows=alloc_rows, routing_valid_tokens=valid_toks,)
    elif grp_rows or family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"} or mat.group_list_values.present:
        sem = unslot(node.semantics)
        enc: Literal["none", "cumsum", "count", "key_value"] = (sem.group_list_encoding if isinstance(sem, _os.LinearSemantics) else "cumsum")
        g_list = mat.group_list_values.value_or(_encode_group_list(enc, grp_rows))
        if not grp_rows and g_list:
            grp_rows = _decode_group_list(enc, g_list, ex.lowering.matrix_weight_bank_groups)
        grp = _ls.GroupedMatrixParams(
            routing=routing, group_rows=grp_rows,
            allocated_rows=mat.matrix_capacity_rows.value_or(padded_m),
            routing_valid_tokens=ex.moe.routing_valid_tokens.value_or(rt_val.valid_tokens if rt_val else 0),
            group_list_type=enc if g_list else "none", group_list=g_list,
        )
    if grp_rows:
        m = sum(grp_rows)
    elif grp is not None and (active := ex.moe.expected_active_experts).present:
        grp = replace(grp, declared_active_banks=ceil(active.value))
    epi_val = unslot(epilogue)
    swi_epi = epi_val is not None and epi_val.epilogue_activation == "swiglu"
    dflt_var = (
        "dequant_swiglu_quant" if family == "dequant_swiglu_quant"
        else ("dual_batch_moe" if grp.dual_batch_overlap else "grouped_swiglu_quant" if swi_epi else "grouped_gemm")
        if grp is not None else LookupResult.find(_DENSE_BY_WEIGHT, weight).value_or("dense_gemm")
    )
    tiling = mat.tiling.value_or(_oe.MatrixTilingDeclaration())
    tm, tn, tk = tiling.tile_shape.value_or((0, 0, 0))
    ta, tb = _t.matrix_transposes(node)
    out_dt = q.output_format.text_or(slot_text(q.output_dtype)) or dtype
    sc_pack = mat.activation_scale_pack.text_or(q.scale_granularity.text_or("scalar" if act_sc and family != "dequant_swiglu_quant" else ""),)
    return _ls.MatrixKernelSpec(
        variant=operator_choice(mat.variant.text_or(dflt_var), _MAT_VARIANTS),
        m=m, n=n, k=k, padded_m=padded_m, batch_groups=batch_groups, dtype_a=dt_code(act), dtype_b=dt_code(weight),
        compute_dtype=dt_code(compute), output_dtype=dt_code(out_dt),
        layout_a=_t.storage_format(_t.operands(node).semantic_layout.value_or("ND")),
        layout_b=_t.storage_format(node.ports.layout_b.text_or(q.weight_layout.value_or("ND" if q.precision_abi_signature.present else "NZ")),),
        transpose_a=ta, transpose_b=tb, has_bias=ex.pointwise.bias.value_or(False),
        is_hf32=compute == "hf32", l2_weight_cache_disable=tiling.l2_weight_cache_disable.value_or(False),
        split_k=tiling.split_k.value_or(1), tile_m=tiling.tile_m.value_or(tm),
        tile_n=tiling.tile_n.value_or(tn), tile_k=tiling.tile_k.value_or(tk),
        grouped=_t.slot_opt(grp), mx_quant=epilogue,
        activation_scale_format=_t.optional_scale_dtype(act_sc), activation_scale_pack=sc_pack,
        weight_scale_format=_t.optional_scale_dtype(w_sc_raw),
        weight_scale_pack=mat.weight_scale_pack.text_or(""),
    )


def attention_sequences(node: Node, parallel: _lg.ParallelTopology) -> tuple[tuple[int, int], ...]:
    _cs.reconcile_attention_node_geometries(node, require_kv_ports=False)
    attn, q_lens = node.execution.attention, kernels(node).q_lens.value_or(())
    if attn.indexed_attention_geometry.present:
        if q_lens and attn.kv_lens:
            return tuple(zip(q_lens, attn.kv_lens, strict=True))
        if parallel.pcp > 1:
            return ()
        idx = attn.indexed_attention_geometry.value
        if attn.context_rows.present and len(attn.sequences) == 1:
            return ((attn.sequences[0].query, attn.context_rows.value),)
        shapes = _t.request_shapes(node)
        if not shapes and attn.sequences:
            if attn.latent_attention_schedule.present or attn.sequences_include_query.value_or(False):
                shapes = tuple((i.query, i.context - i.query) for i in attn.sequences)
            elif attn.sequences_include_query == Slot.of(False):
                shapes = tuple((i.query, i.context) for i in attn.sequences)
        if not shapes and idx.context_rows.present:
            shapes = ((idx.query_rows.value_or(0), idx.context_rows.value),)
        dcp = idx.context_partitions.value_or(parallel.dcp)
        return tuple((q, q + (h if dcp == 1 else (h + dcp - 1) // dcp) if q > 0 or dcp == 1 else 0) for q, h in shapes)
    tp, ls = unslot(attn.attention_traffic_plan), unslot(attn.latent_attention_schedule)
    seqs = attn.sequences or (tp.sequences if tp is not None else ()) or (ls.sequences if ls is not None else ())
    if seqs:
        return tuple((item.query, item.context) for item in seqs)
    if q_lens and attn.kv_lens:
        return tuple(zip(q_lens, attn.kv_lens, strict=True))
    if parallel.pcp > 1 and node.role == "prefill":
        return ()
    return tuple((q, q + (h + parallel.dcp - 1) // parallel.dcp if q else 0) for q, h in _t.request_shapes(node))


def attention_spec(
    node: Node, cache: _b.CacheDtypeBinding, parallel: _lg.ParallelTopology,
    speculative: SpecSlot, family: str, layer: _t.LayerSlot, implementation: str
) -> _ls.AttentionKernelSpec:
    kv_port_paged = _cs.project_kv_paged_params(node)
    contract = _t.attention_geometry(node)
    if contract.present:
        seqs_c = attention_sequences(node, parallel)
        return _cs.reconcile_and_project_attention_contract(node, seqs_c, kv_port_paged, speculative)
    attn, dtype, q, ly = node.execution.attention, _t.node_dtype(node), node.quant, unslot(layer)
    rows, kv, heads, width, typed_v = _t.typed_attention_geometry_tuple(node)
    phase = node.role if node.role in _ATTN_PHASES else "decode"
    idx = attn.indexed_attention_geometry.value_or(_t.EMPTY_INDEX)
    sem_raw = unslot(node.semantics)
    sem = sem_raw if isinstance(sem_raw, _os.AttentionSemantics) else None
    cur_chunk = attn.current_chunk_non_mla.value_or(False)
    ly_lora, ly_win = (ly.kv_lora_rank, ly.window) if ly is not None else (0, 0)
    latent = attn.kv_lora_rank.value_or(ly_lora)
    is_mla = not cur_chunk and (family in _t.MLA_FAMILIES | {"mla_prolog"} or bool(latent))
    variant = _ATTN_VARIANT_BY_IMPL.get(implementation) or ("mqsmla_v41" if family == "mqsmla" else family if family in _ATTN_SELF_FAMS else None)
    if variant is None:
        variant = (
            "paged_mla" if attn.indexed_attention_geometry.present
            else f"mla_{'prefill' if phase == 'prefill' else 'decode'}" if is_mla
            else _GQA_BY_PHASE[phase]
        )
    seqs = attention_sequences(node, parallel)
    heads = attn.heads.value_or(idx.logical_heads.value_or(heads))
    width = attn.head_dim.value_or(idx.head_dim.value_or(width))
    kv_heads = attn.kv_heads.value_or(node.ports.kv_ports[0].heads if node.ports.kv_ports else (1 if is_mla else heads))
    v_width = attn.v_head_dim.value_or(attn.value_head_dim.value_or(typed_v or width))
    window = sem.sliding_window.value_or(0) if sem is not None else ly_win
    if (is_mla and phase == "decode" and window and attn.compress_ratio.value_or(1) > 1 and seqs and all(query == 1 for query, _ in seqs) and attn.context_rows.present):
        lengths = (attn.context_rows.value,) if len(seqs) == 1 else attn.kv_lens
        if len(lengths) == len(seqs) and sum(lengths) == attn.context_rows.value:
            seqs, window = tuple((1, n) for n in lengths), 0
    ret_lse = cur_chunk or bool(kernels(node).lse_write_bytes.value_or(0.0))
    cp: Slot[_ls.ContextParallelParams] = _ES
    if not cur_chunk and (parallel.pcp > 1 or parallel.dcp > 1):
        cp_mode: Literal["hybrid_pcp_dcp", "pcp_ring", "dcp_gather"] = (
            "hybrid_pcp_dcp" if parallel.pcp > 1 and parallel.dcp > 1
            else ("pcp_ring" if parallel.pcp > 1 else "dcp_gather")
        )
        cp = Slot.of(_ls.ContextParallelParams(
            parallel.pcp, parallel.dcp, cp_mode=cp_mode,
            pcp_rank_q_lens=tuple(qn for qn, _ in seqs) if parallel.pcp > 1 else (),
            pcp_rank_kv_lens=tuple(cn for _, cn in seqs) if parallel.pcp > 1 else (),
            dcp_local_kv_heads=kv_heads if parallel.dcp > 1 else 0,
        ))
    view = attn.attention_tensor_view.value_or(_t.EMPTY_VIEW)
    c_lay: str = "TND" if cur_chunk else attn.kv_layout.value_or(view.kv_layout.value_or(cache.kv_layout))
    if c_lay in {"HND", "LBHNC"}:
        c_lay = "PA_BNBD"
    vk = view.kind.text_or("")
    fia_paged = vk == "paged_gqa" and cache.fa_quant_mode != "mxfp8_qfa"
    paged: Slot[_ls.PagedAttentionParams] = _ES
    if (variant in _PAGED_VARIANTS or view.block_table.present or fia_paged or (vk == "indexed_latent" and cache.fa_quant_mode != "mxfp8_qfa")):
        pg_sz = attn.page_size.value_or(attn.kv_block_size.value_or(cache.kv_block_size_tokens))
        pg_cnts = tuple(ceil(cn / pg_sz) for _, cn in seqs) if fia_paged else ()
        cmp_bank = (max((cn for _, cn in seqs), default=kv) if implementation == "cann_mixed_quant_sparse_flash_mla" and window > 0 else 0)
        kp = kv_port_paged.value if kv_port_paged.present else None
        sel_lists = kp.selection_lists if kp is not None else ()
        sel_idents = kp.selection_identities if (kp is not None and sel_lists) else ()
        sel_est = (kp.selection_is_estimated if kp is not None else True) and not bool(sel_lists)
        paged = Slot.of(_ls.PagedAttentionParams(
            page_size=pg_sz, page_counts=pg_cnts, has_sinks=sem is not None and sem.has_attention_sinks,
            block_table_cols=attn.block_table_columns.value_or(max(pg_cnts, default=0)),
            selected_tokens=idx.top_k if idx.top_k.present else _t.slot_if(not seqs, kv),
            is_mqsmla_packed=variant == "mqsmla_v41", ori_bank_tokens=window,
            cmp_bank_tokens=cmp_bank, cmp_ratio=attn.compress_ratio.value_or(1),
            selection_lists=sel_lists, selection_identities=sel_idents, selection_is_estimated=sel_est,
        ))
    mla: Slot[_ls.MlaParams] = _ES
    if is_mla:
        q_lora, nope, rope = ((ly.q_lora_rank, ly.qk_nope_head_dim, ly.qk_rope_head_dim) if ly is not None else (0, _MLA_DEFAULT_NOPE_DIM, _MLA_DEFAULT_ROPE_DIM))
        unabs = attn.unabsorbed_mla_prefill.value_or(False)
        if ly is not None and ly.mla_variant == "latent_mqa" and not unabs and width == latent == v_width:
            nope, rope = width, 0
        mla = Slot.of(_ls.MlaParams(
            latent or v_width, q_lora_rank=q_lora, qk_nope_head_dim=nope,
            qk_rope_head_dim=attn.rotary_dim.value_or(rope), v_head_dim=v_width,
            absorbed=not unabs, chunked_history_load=unabs, lse_merge_enabled=ret_lse,
        ))
    return _ls.AttentionKernelSpec(
        variant=operator_choice(variant, _ATTN_VARIANTS), phase=operator_choice(phase, _ATTN_PHASES),
        batch_size=len(seqs) or attn.attention_batch.value_or(len(node.requests) or 1),
        query_tokens=sum(qn for qn, _ in seqs) if seqs else attn.query_rows.value_or(rows),
        num_q_heads=heads, num_kv_heads=kv_heads, head_dim=width, v_head_dim=v_width, sequences=seqs,
        causal=sem.mask_kind != "none" if sem is not None else not attn.noncausal.value_or(False),
        window_size=window, return_lse=ret_lse, kv_layout=_t.storage_format(c_lay),
        kv_dtype=dt_code(dtype if cur_chunk else slot_text(q.kv_cache_dtype, cache.main_kv_dtype.value)),
        query_dtype=dt_code(slot_text(q.query_dtype, dtype)),
        output_dtype=dt_code(q.output_format.text_or(slot_text(q.output_dtype, dtype))),
        fa_quant_mode="none" if cur_chunk else cache.fa_quant_mode,
        speculative=speculative, cp=cp, mla=mla, paged=paged,
    )


def speculative_link(node: Node, graph: _t.Graph, family: str, feature_plan: _t.FeatSlot) -> SpecSlot:
    spec = graph.speculative
    if not spec.num_speculative_tokens:
        return _ES
    sr, rec = node.speculative_role.value_or("none"), unslot(kernels(node).recurrent)
    role: _SpecRole | None = (
        sr if sr != "none"
        else "target_verify" if rec is not None and rec.variant == "recover_ssm_verify"
        else "cache_commit" if rec is not None and rec.variant == "recover_ssm_commit"
        else _SPEC_ROLE_BY_FAM.get(family) or _SPEC_ROLE_BY_NODE.get(node.role)
    )
    if role is None:
        return _ES
    fp = unslot(feature_plan)
    fp_rec = fp is not None and (fp.speculative.recover_ssm_enabled or "fused_recover_ssm" in fp.enabled_feature_ids)
    return Slot.of(_ll.SpeculativeStepContract(
        spec.method, role, spec.num_speculative_tokens, spec.verify_width,
        spec.accepted_tokens_expected, spec.verify_width, spec.verify_width - spec.accepted_tokens_expected,
        mrv2_aligned_ssm_copy=spec.mrv2_aligned_ssm_copy,
        recover_ssm_enabled=family == "recover_ssm" or node.execution.recurrent.recover_ssm.value_or(False) or fp_rec,
    ))


def routing_link(node: Node, parallel: _lg.ParallelTopology, speculative: SpecSlot, *, grouped_matrix: bool = False) -> _t.RouteSlot:
    moe = node.execution.moe
    ledger = unslot(moe.assignment_ledger) if grouped_matrix else None
    ep = parallel.ep
    if ledger is not None and ledger.global_expert_rows and len(ledger.global_expert_rows) % ep == 0:
        g_rows = ledger.global_expert_rows
    elif moe.routing_realization.present:
        if speculative.present:
            return Slot.of(replace(moe.routing_realization.value, speculative=speculative, verify_width=speculative.value.verify_width,))
        return moe.routing_realization
    else:
        return _ES
    per_r = len(g_rows) // ep
    banks = ledger.rank_expert_rows or (
        tuple(g_rows[r * per_r : (r + 1) * per_r] for r in range(ep))
        if ledger.expert_placement == "contiguous_ep" else tuple(g_rows[r::ep] for r in range(ep))
    )
    owner = moe.peer_rank.value_or(0)
    loc_rows, rank_rows = ledger.local_expert_rows or tuple(banks[owner]), tuple(sum(b) for b in banks)
    if moe.routing_realization.present:
        rt = moe.routing_realization.value
        if (
            rt.per_expert_token_counts != loc_rows
            or rt.ep_world_size != ep
            or (len(ledger.valid_token_rank_counts) == ep and rt.source_valid_tokens and rt.source_valid_tokens != ledger.valid_token_rank_counts)
        ):
            raise ValueError(f"routing_realization_assignment_ledger_mismatch:{node.op_id}:" f"sum(rt)={sum(rt.per_expert_token_counts)}!=sum(ledger)={sum(loc_rows)}")
        if speculative.present:
            return Slot.of(replace(rt, speculative=speculative, verify_width=speculative.value.verify_width,))
        return moe.routing_realization
    max_t, g_toks, toks = max(rank_rows), sum(rank_rows), ledger.global_tokens
    policy: Literal["balanced", "source_force_eplb", "skewed"] = (
        "source_force_eplb" if ledger.basis == "source_force_eplb_masked_integer_counts"
        else "balanced" if ledger.basis in {"forced_balanced_integer_counts", "continuous_balanced_integer_counts", "grouped_balanced_integer_counts",}
        else "skewed" if max_t - min(rank_rows) > 1
        else "balanced"
    )
    k_val = moe.top_k.value_or(g_toks // toks if toks else 1)
    src_valid = ledger.valid_token_rank_counts if len(ledger.valid_token_rank_counts) == ep else ()
    src_assigns = (tuple(sum(row) for row in ledger.peer_assignment_rows) if ledger.peer_assignment_rows else (tuple(v * k_val for v in src_valid) if src_valid else ()))
    src_alloc = src_valid if src_valid else ()
    alloc_basis, app_scope = _ledger_basis_metadata(ledger.basis)
    contract = make_routing_contract(
        f"{node.stage}:{node.layer_idx}:{node.role}:{ledger.basis}:{owner}", policy, ep,
        len(g_rows), k_val, g_toks, toks,
        sum(loc_rows), loc_rows, sum(c > 0 for c in loc_rows), g_toks / ep, max_t,
        tuple(banks[rank_rows.index(max_t)]), node.role == "draft", speculative, toks, (), src_assigns,
        peer_assignment_rows=ledger.peer_assignment_rows,
        source_valid_tokens=src_valid,
        source_allocated_tokens=src_alloc,
        allocation_basis=alloc_basis,
        valid_slots=g_toks,
        source_valid_slots=src_assigns,
        capacity_slots=sum(a * k_val for a in src_alloc),
        source_allocated_slots=tuple(a * k_val for a in src_alloc),
        padded_transport_slots=sum(a * k_val for a in src_alloc) or g_toks,
        dropped_routed_tokens=0,
        realization_mode="exact_routing",
        applicability_scope=app_scope,
    )
    return Slot.of(contract)


def cache_transfer(node: Node, spec: _ls.CacheCommitKernelSpec, topology: Topology, replica: int, comm_group: _t.CommSlot) -> _ls.CacheCommitKernelSpec:
    src_st, dst_st = node.sharding.source_stage, node.sharding.destination_stage
    if not (src_st.present and dst_st.present and comm_group.present):
        return spec
    size, c_dt = round(_t.node_link_bytes(node)), dt_code(spec.cache_dtype)
    return replace(spec, transfer=Slot.of(_ll.CacheTransferContract(
        node.op_id, spec.state_plane, "peer_rdma", c_dt, c_dt, spec.cache_layout, spec.cache_layout,
        tuple(topology.ranks(replica, src_st.value)), tuple(topology.ranks(replica, dst_st.value)),
        ((0, size),), size, 0, size, comm_group.value.transport, is_blocking_ttft=False,
    )))


def host_cache_transfer(node: Node, spec: _ls.CacheCommitKernelSpec, group: _pp.HcclCommGroup, direction: Literal["d2h", "h2d"]) -> _ls.CacheCommitKernelSpec:
    mf = unslot(node.execution.memory.memfabric_call)
    if mf is not None and mf.direction.value_or(direction) != direction:
        raise _ME(f"cache_offload_direction_mismatch:{node.op_id}")
    size, c_dt, is_d2h = _t.offload_payload_bytes(node), dt_code(spec.cache_dtype), direction == "d2h"
    return replace(spec, transfer=Slot.of(_ll.CacheTransferContract(
        node.op_id, spec.state_plane, "hbm_to_host" if is_d2h else "host_to_hbm",
        c_dt, c_dt, spec.cache_layout, spec.cache_layout,
        group.ranks if is_d2h else (), () if is_d2h else group.ranks,
        ((0, size),), size, 0, size, group.transport,
    )))


def sparse_indexer_spec(node: Node, dtype: str, width: int, rows: int, cache: _b.CacheDtypeBinding) -> _ls.SparseIndexerKernelSpec:
    k_decl = kernels(node)
    if k_decl.sparse_indexer.present:
        return k_decl.sparse_indexer.value
    ex, q, sh = node.execution, node.quant, _t.node_shape(node)
    attn, idx = ex.attention, ex.attention.scorer_geometry.value_or(_t.EMPTY_INDEX)
    spans = (tuple((qn, qn + h) for qn, h in _t.request_shapes(node)) or tuple((s.query, s.query + s.context) for s in attn.sequences))
    is_pool = slot_text(ex.lowering.native_kind) == _t.POOL_KEY_INDEXER_SYMBOL
    if is_pool and (pad := attn.physical_query_rows.value - sum(qn for qn, _ in spans)):
        spans = (*spans, (pad, 0))
    query = idx.query_rows.value_or(sum(qn for qn, _ in spans) if spans else rows)
    sem_raw = unslot(node.semantics)
    sem_s = sem_raw if isinstance(sem_raw, _os.SparseIndexerSemantics) else None
    qp = _t.typed_input_port_shape(node, _Q_PORT_ROLES)
    h_fb = qp[-2] if len(qp) >= _t.RANK_3 else (sh[-2] if len(sh) == _t.RANK_3 else 1)
    s_h, s_d = (sem_s.index_heads, sem_s.index_dim) if sem_s is not None else (h_fb, qp[-1] if qp else width)
    heads = idx.logical_heads.value_or(attn.heads.value_or(s_h))
    dim = idx.index_width.value_or(idx.head_dim.value_or(s_d))
    comp = attn.compress_ratio.value_or(1)
    scanned = max((c // comp for _, c in spans), default=idx.context_rows.value_or(0))
    parts = attn.index_context_partitions.value_or(idx.context_partitions.value_or(1))
    page = attn.page_size.value_or(idx.key_block_size.value_or(cache.kv_block_size_tokens))
    if parts > 1:
        rw = unslot(ex.lowering.resource_work)
        t_flops = sum(amt for _, amt in rw.aic_flops) if rw is not None else 0.0
        if query == 1 and t_flops and heads and dim:
            scanned = round(t_flops / (_t.FLOPS_PER_MAC * heads * dim))
        elif query == 1 and (attn.local_pairs.present or attn.attention_score_pairs.present):
            scanned = attn.local_pairs.value_or(attn.attention_score_pairs.value_or(scanned))
        elif node.role == "decode" and comp == 1:
            chunks, tail = divmod(scanned, parts * page)
            scanned = chunks * page + min(page, tail)
    fused = (is_pool or attn.lightning_indexer_work.present or attn.quant_indexer_work.present or "index_topk" in ex.fusion.fused_members)
    q_dt = slot_text(q.query_dtype, dtype)
    return _ls.SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk" if fused else "lightning_indexer_score",
        batch_size=len(spans) or len(node.requests) or 1, query_tokens=query, scanned_rows=scanned,
        index_heads=heads, index_dim=dim, page_size=page,
        manager_block_size=attn.manager_block_size.value_or(page),
        topk_items=attn.sel_topk.value_or(idx.top_k.value_or(_DEFAULT_SPARSE_INDEXER_TOPK)),
        fused_topk=fused, causal=not attn.noncausal.value_or(False), compress_ratio=comp, request_spans=spans,
        query_dtype=dt_code(q_dt), cache_dtype=dt_code(slot_text(q.kv_cache_dtype, "int8")),
        head_weight_dtype=dt_code(slot_text(q.weight_dtype, dtype)),
        output_dtype=dt_code(slot_text(q.selection_output_dtype, "int32")),
        layout_query=_t.storage_format(node.ports.layout_query.value_or("TND")),
        layout_key=_t.storage_format(node.ports.layout_key.value_or("PA_BSND")),
        sparse_mode=attn.sparse_mode, invalid_sentinel=attn.invalid_sentinel.value_or(-1),
        sort_dtype=_t.slot_if(q.query_dtype.present and dtype != q_dt, dt_code(dtype)),
    )


def index_quant_cache_spec(node: Node, binding: _t.AbiCap, inputs: _t.Values, outputs: _t.Values, speculative: SpecSlot) -> _ls.CacheCommitKernelSpec:
    pl = next((v for v in inputs if v.input_name in _IDX_PAYLOAD_ROLES), inputs[0] if inputs else None)
    slots = next((v for v in inputs if v.input_name in _IDX_SLOT_ROLES), None)
    attn, q, dtype = node.execution.attention, node.quant, _t.node_dtype(node)
    sh, src_dt = (pl.logical_shape, pl.dtype) if pl is not None else (_t.node_shape(node), q.input_format.text_or(dtype))
    rows = attn.valid_store_rows.value_or(kernels(node).write_rows.value_or(sh[0] if sh else 0))
    c_dt = q.payload_dtype.text_or(q.output_format.text_or(dtype))
    sc = next((v for v in outputs if v.output in _t.SCALE_OUTPUTS), None)
    width = prod(sh[1:])
    grp = q.group_size.value_or(q.activation_group_size.value_or(0))
    sc_dt = q.scale_dtype.text_or(q.scale_format.text_or(""))
    sc_plane, sc_b = (
        (_t.scale_kind(c_dt, "", Slot.of(sc)), ceil(prod(sc.logical_shape) * dtype_bytes(sc.dtype) / rows) if rows else 0)
        if sc is not None else ("none", 0)
    )
    if sc is None and sc_dt not in {"", "none"}:
        cnt = q.scale_count.value_or(ceil(width / grp) if grp > 0 else 1)
        sc_b, sc_plane = ceil(cnt * dtype_bytes(sc_dt)), LookupResult.find(_SCALE_PLANE_BY_DT, sc_dt).value_or("per_token_fp32")
    in_rows = node.execution.token_work.token_aligned_rows.value_or(sh[0] if sh else 0)
    # Custom operator bindings retain the torch symbol separately from
    # the device ABI identifier used to describe the fused writer.
    writes = {_IDX_WRITE_KIND[key] for key in (binding.abi_id, binding.aclnn_symbol) if key in _IDX_WRITE_KIND}
    if len(writes) != 1:
        raise _ME(f"index_cache_writer_binding_invalid:{binding.abi_id}:{binding.aclnn_symbol}")
    write_kind, = writes
    row_bytes = ceil(width * dtype_bytes(c_dt)) if rows else 0
    match write_kind:
        case "mxfp4_quantize" if (
            sh != (in_rows, MXFP4_INDEX_WIDTH) or not 0 <= rows <= in_rows or dt_code(src_dt) != _b.DTypeCode.BF16
            or c_dt not in MXFP4_DTYPES or q.packed_elements != Slot.of(MXFP4_INDEX_FORMAT.packed_elements)
            or q.scale_count != Slot.of(MXFP4_INDEX_SCALE_BYTES) or grp != MXFP4_INDEX_FORMAT.group_size
            or q.scale_format.text_or(sc_dt) not in _MX_SCALE_DTYPES or q.slot_dtype != Slot.of(_b.DTypeCode.INT32)
            or slots is None or dt_code(slots.dtype) != _b.DTypeCode.INT32 or slots.logical_shape != (in_rows, MXFP4_SLOT_COORDS)
            or len(outputs) != _t.RANK_2 or str(outputs[0].dtype) not in MXFP4_DTYPES
            or outputs[0].logical_shape != (rows, MXFP4_INDEX_WIDTH)
            or outputs[0].storage_bytes != rows * MXFP4_INDEX_DATA_BYTES
            or outputs[1].output not in {"scale_cache", "index_scales"} or str(outputs[1].dtype) not in _MX_SCALE_DTYPES
            or outputs[1].logical_shape != (rows, MXFP4_INDEX_SCALE_BYTES)
            or outputs[1].storage_bytes != rows * MXFP4_INDEX_SCALE_BYTES
        ):
            raise _ME(f"mxfp4_index_cache_invalid_geometry:{node.op_id}")
        case "mxfp4_quantize":
            row_bytes, sc_b, sc_plane = MXFP4_INDEX_DATA_BYTES, MXFP4_INDEX_SCALE_BYTES, "e8m0_block1x32"
    return _ls.CacheCommitKernelSpec(
        variant="index_cache_writer", state_plane="index_k", tokens=rows,
        slot_count=slots.logical_shape[0] if slots is not None and slots.logical_shape else rows,
        row_bytes=row_bytes,
        page_size=attn.kv_block_size.value_or(_t.INDEX_CACHE_DEFAULT_PAGE_SIZE),
        source_dtype=dt_code(src_dt), cache_dtype=dt_code(c_dt), scale_plane=sc_plane, scale_bytes_per_token=sc_b,
        speculative=speculative, index_write_kind=write_kind,
        index_tail_rows=attn.tail_rows.value_or(0),
        index_input_rows=in_rows,
        index_payload_width=width,
    )
