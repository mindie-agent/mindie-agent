# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile frontend graph occurrences and their resolved ABI into hub IR."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from math import ceil, prod
from typing import get_args

from mindie_agent.sim.hub.abi_resolver import _release
from mindie_agent.sim.hub.graph_rewrite import contraction_features, contraction_sources
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.ir.hub_contracts import canonical_sha256
from mindie_agent.sim.ir.leaf_linkage import (
    CacheTransferContract,
    RoutingRealizationContract,
    ScalePlaneKind,
    SpeculativeStepContract,
    StorageFormat,
    StreamEventHandle,
    StreamOverlapContract,
    StreamWaitHandle,
    TensorPortContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    AttnResParams,
    CacheCommitKernelSpec,
    CausalConvParams,
    CollectiveKernelSpec,
    ContextParallelParams,
    DboCohortSlice,
    DiffusionBlockParams,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    DiffusionSparseAttnParams,
    EngramGateParams,
    GdnParams,
    GroupedMatrixParams,
    HyperConnKernelSpec,
    KdaParams,
    MatrixKernelSpec,
    MhcParams,
    MlaParams,
    MlaPrologParams,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    MxQuantEpilogueParams,
    PagedAttentionParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
    RotaryParams,
    SharedKvParams,
    SparseIndexerKernelSpec,
    TextGatedResidualParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PersistentBufferSpec,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    SemanticRegion,
)
from mindie_agent.sim.prediction.collectives.peer_traffic import PeerTraffic
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.operators.attention.common import AttentionContract
from mindie_agent.sim.prediction.spine import _extract_prepared_semantic_regions
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.prediction.values.uses import producer_input_values
from mindie_agent.sim.schema.abi import OPERAND_LAYOUTS, AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.operators import control_dependency_names, declared_control_order


def _ordered_edges(op, by_id):
    controls = control_dependency_names(op, by_id)
    order = (*op.deps, *declared_control_order(op.metadata))
    return (
        tuple(dict.fromkeys(dep for dep in op.deps if dep not in controls)),
        tuple(dict.fromkeys(dep for dep in order if dep in controls)),
    )


def _produced(op):
    if not op.dtype and not op.mte3_bytes:
        return ()
    return produced_values(op)


def _tensors(values):
    return tuple(TensorSpec(
        value["value_id"], tuple(value["logical_shape"]), value["dtype"], ceil(value["bytes"]),
    ) for value in values)


def _inputs(op, data_deps, values):
    return producer_input_values(replace(op, deps=data_deps), values, op.dtype)


def _attributes(op, cache):
    metadata = dict(op.metadata)
    attrs = {key: value for key, value in metadata.items()
             if isinstance(value, (str, int, float, bool))}
    attrs.setdefault("kv_dtype", cache.main_kv_dtype)
    attrs.setdefault("fa_quant_mode", cache.fa_quant_mode)
    if op.family == "cache_store" and cache.prefill_kv_handoff_dtype is not None:
        attrs["prefill_kv_handoff_dtype"] = cache.prefill_kv_handoff_dtype
    if op.family == "attention" and len(op.local_shape) == 4:
        rows, _kv, heads, width = op.local_shape
        attrs.update(num_tokens=rows, local_q_heads=heads, head_dim=width)
    return tuple(sorted(attrs.items()))


def _semantic_kind(op, metadata):
    family = str(metadata.get("fusion_role") or op.family)
    if metadata.get("megamoe_geometry"):
        return "megamoe"
    if metadata.get("prolog_v4_geometry") or metadata.get("prolog_contract") or family == "mla_prolog_composite":
        return "mla_prolog"
    if family == "topk" and (
        op.recipe.startswith(("moe_gating", "router_"))
        or "moegating" in str(metadata.get("native_kind", "")).lower()
    ):
        return "moe_gating_topk"
    return family


def logical_nodes(ops, phase, cache):
    by_id = {op.op_id: op for op in ops}
    values = {op.op_id: _produced(op) for op in ops}
    for op in ops:
        metadata = dict(op.metadata)
        role = (
            "draft" if op.phase in {"draft", "draft_prefill"}
            else op.phase if op.phase in {"prefill", "decode", "mixed", "verify"}
            else phase
        )
        data, controls = _ordered_edges(op, by_id)
        yield LogicalOpNode(
            op.op_id, _semantic_kind(op, metadata), op.layer, role,
            _tensors(_inputs(op, data, values)), _tensors(values[op.op_id]),
            data, controls, str(metadata.get("structure_role") or op.family),
            _attributes(op, cache),
        )


def _layouts(values):
    return tuple(PhysicalTensorLayout(
        value["value_id"], tuple(value["logical_shape"]), tuple(value["storage_shape"]),
        value.get("layout_name") or value["layout_kind"], value["dtype"],
        ceil(value["bytes"]), ceil(value["storage_bytes"]),
        ceil(value["storage_bytes"]) if value["role"] == "scale" else 0,
    ) for value in values)


_STORAGE_FORMATS = frozenset(get_args(StorageFormat))
_COLLECTIVES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv",
})
_VECTOR_VARIANTS = {
    "rmsnorm": "rmsnorm", "rmsnorm_quant": "add_rmsnorm_quant",
    "add_rmsnorm": "add_rmsnorm", "add_rmsnorm_quant": "add_rmsnorm_quant",
    "layernorm": "layernorm", "swiglu": "swiglu", "swiglu_quant": "swiglu_quant",
    "silu": "silu_mul", "quantize": "quantize", "dequantize": "dequantize", "cast": "cast",
    "gather_d": "gather_d", "index_select": "indexed_gather", "pad": "constant_pad_nd",
    "topk": "topk_sort", "sampling": "rejection_sampler", "gdn_gating": "gdn_gating",
    "sparse_index_remap": "indexed_gather",
    "attention_merge": "ring_attention_update", "dcp_logsumexp_attention_update": "ring_attention_update",
}
_CONVOLUTIONS = frozenset({"causal_conv", "causal_conv1d", "causal_conv1d_fn", "causal_conv1d_update", "short_convolution"})
_RECURRENT_FAMILIES = _CONVOLUTIONS | {
    "gdn", "linear_attention", "gdn_state", "gdn_output", "gdn_prepare", "kda", "recover_ssm",
    "recurrent", "recurrent_scan", "recurrent_local", "recurrent_output", "recurrent_vector",
}
_CACHE_VARIANTS = {
    "cache_store": ("kv_reshape_and_cache", "gqa_kv"),
    "kv_cache_write": ("kv_reshape_and_cache", "gqa_kv"),
    "token_commit": ("kv_reshape_and_cache", "gqa_kv"),
    "conv_state_copy": ("conv_state_commit", "conv_state"),
    "indexer_slot_manage": ("index_cache_writer", "index_k"),
    "kv_offload_d2h": ("sparse_kv_offload", "gqa_kv"),
    "kv_offload_h2d": ("sparse_kv_offload", "gqa_kv"),
    "kv_offload_exchange": ("sparse_kv_offload", "gqa_kv"),
    "cache_transfer": ("pd_kv_handoff_cast", "gqa_kv"),
}


def _storage_format(name: str) -> StorageFormat:
    normalized = name.upper()
    if normalized.startswith("FRACTAL_NZ"):
        return "NZ"
    return normalized if normalized in _STORAGE_FORMATS else "ND"


def _scale_kind(dtype, quant, scale) -> ScalePlaneKind:
    if scale is None:
        return "none"
    if scale["dtype"] == "e8m0" or "mxfp" in quant:
        return "e8m0_block1x32"
    if "group" in quant:
        return "per_group_fp16"
    if "channel" in quant:
        return "per_channel_fp32"
    if "turboquant" in dtype or "turboquant" in quant:
        return "per_head_fp32"
    return "per_token_fp32"


def _ports(values, *, inputs=False):
    scales = {
        value["producer"]: value for value in values
        if value["output"] in {"activation_scales", "scale"}
    }
    for value, layout in zip(values, _layouts(values), strict=True):
        producer = value["producer"]
        name = value["output"]
        quant = value.get("quant", "")
        scale = scales.get(producer) if value is not scales.get(producer) and quant else None
        plane = _scale_kind(layout.dtype, quant, scale)
        yield TensorPortContract(
            value.get("consumer_field", name) if inputs else name,
            _storage_format(layout.storage_format), layout.dtype, layout.logical_shape,
            layout.physical_shape, layout.payload_bytes, layout.physical_bytes,
            scale_plane=plane, scale_dtype=scale["dtype"] if scale else "",
            scale_shape=tuple(scale["storage_shape"]) if scale else (),
            scale_bytes=ceil(scale["storage_bytes"]) if scale else layout.scale_bytes,
            scale_group_size=32 if plane == "e8m0_block1x32" else 0,
            producer_op_id=producer if inputs else "",
            producer_port_name=name if inputs else "",
            quant_already_materialized=bool(quant and value["materialized"]),
        )


def _matrix_epilogue(metadata, act, weight):
    epilogue = {**metadata, **(metadata.get("mx_quant") or {})}
    activation = epilogue.get("epilogue_activation", epilogue.get("activation_kind", "none"))
    quant_dtype = epilogue.get("epilogue_quant_dtype", "")
    act_mx = act.startswith("mxfp") or epilogue.get("activation_scale_format") in {"e8m0", "ue8m0"}
    weight_mx = weight.startswith("mxfp") or epilogue.get("weight_scale_dtype") in {"e8m0", "ue8m0"}
    act_mx = epilogue.get("act_mx_scaled", act_mx)
    weight_mx = epilogue.get("weight_mx_scaled", weight_mx)
    if not (act_mx or weight_mx or quant_dtype or activation in {"swiglu", "silu", "situ", "geglu", "gelu"}):
        return None
    return MxQuantEpilogueParams(
        epilogue_activation=activation, epilogue_quant_dtype=quant_dtype,
        epilogue_scale_plane=epilogue.get(
            "epilogue_scale_plane", "e8m0_block1x32" if quant_dtype.startswith("mxfp") else "none"),
        act_mx_scaled=act_mx, weight_mx_scaled=weight_mx,
        act_mx_padded=epilogue.get("act_mx_padded", False), weight_mx_padded=epilogue.get("weight_mx_padded", False),
        dequant_before_compute=epilogue.get("dequant_before_compute", False),
        weight_scale_dtype=epilogue.get("weight_scale_dtype", "e8m0" if weight_mx else ""),
        weight_scale_group_size=epilogue.get("weight_scale_group_size", 32 if weight_mx else 0),
        activation_scale_group_size=epilogue.get("activation_scale_group_size",
                                                epilogue.get("activation_group_size", 32 if act_mx else 0)),
        has_smooth_scale=epilogue.get("has_smooth_scale", False),
        activation_linear_beta=epilogue.get("activation_linear_beta", 1.0),
        l1_k_tile=epilogue.get("l1_k_tile", 0), compact_scale_pack=epilogue.get("compact_scale_pack", False),
    )


def _grouped_matrix(metadata, routing, rows, allocated):
    geometry = {**metadata, **(metadata.get("source_mapping") or {}), **(metadata.get("grouped") or {})}
    list_type = geometry.get("group_list_type", "cumsum")
    list_type = {0: "cumsum", 1: "count", 2: "key_value"}.get(list_type, list_type)
    group_list = tuple(geometry.get("group_list") or geometry.get("group_list_values") or ())
    if list_type == "key_value":
        group_list = ()
    if group_list and not rows:
        rows = (tuple(end - start for start, end in zip((0, *group_list[:-1]), group_list, strict=True))
                if list_type == "cumsum" else group_list)
    return GroupedMatrixParams(
        routing=routing, group_rows=rows, allocated_rows=geometry.get("allocated_rows", allocated),
        group_list_type=list_type, group_list=group_list, base_m=geometry.get("base_m", 0),
        base_n=geometry.get("base_n", 0), tail_split=geometry.get("tail_split", False),
        m_tail_cnt=geometry.get("m_tail_cnt", 0), n_tail_cnt=geometry.get("n_tail_cnt", 0),
        wave_rows=geometry.get("wave_rows", 0), row_scale=geometry.get("row_scale", 1.0),
        shared_intermediate=geometry.get("shared_intermediate", 0),
        shared_compute_dtype=geometry.get("shared_compute_dtype", ""),
        shared_weight_dtype=geometry.get("shared_weight_dtype", ""),
        enable_dbo=geometry.get("enable_dbo", False), dbo_cohort_rows=tuple(geometry.get("dbo_cohort_rows", ())),
    )


def _matrix_spec(op, metadata, dtype, routing, family):
    m, n, k, *_ = (*op.local_shape, 0, 0, 0)
    group_rows = tuple(metadata.get("matrix_group_rows") or metadata.get("expert_rows")
                       or (routing.per_expert_token_counts if routing is not None else ()))
    grouped = family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"} or bool(
        group_rows or metadata.get("group_list") or metadata.get("grouped"))
    precision = op.precision_abi
    if precision is not None:
        metadata = {
            "input_format": precision.input_dtype, "weight_dtype": precision.weight_dtype,
            "weight_layout": precision.weight_layout, "output_format": precision.output_dtype,
            "weight_scale_dtype": precision.weight_scale_dtype, "activation_scale_format": precision.act_scale_dtype,
            "act_scale_pack": precision.act_scale_pack, "activation_quant_mode": precision.activation_quant_mode,
            **dict(precision.weight_metadata), **metadata,
        }
        if precision.act_group_size:
            metadata.setdefault("activation_group_size", precision.act_group_size)
    act = canonical_format(metadata.get("input_format") or dtype)
    weight = canonical_format(metadata.get("weight_dtype") or metadata.get("weight_format") or dtype)
    compute = (precision.compute_dtype if precision else metadata.get("compute_dtype")) or dtype
    epilogue = _matrix_epilogue(metadata, act, weight)
    geometry = {**metadata, **(metadata.get("source_mapping") or {}), **(metadata.get("matrix_mapping") or {}),
                **(metadata.get("matrix_geometry") or {}), **(metadata.get("matrix_tiling") or {})}
    tile_m, tile_n, tile_k = geometry.get("tile", (0, 0, 0))
    padded_m = op.padded_shape[0] if op.padded_shape else m
    group = _grouped_matrix(metadata, routing, group_rows, padded_m) if grouped else None
    variant = {
        "mxfp4": "mxfp4_gemm", "mxfp8": "mxfp8_gemm",
    }.get(weight, "dense_gemm")
    if family == "dequant_swiglu_quant":
        variant = "dequant_swiglu_quant"
    elif group is not None:
        variant = "dual_batch_moe" if group.enable_dbo else (
            "grouped_swiglu_quant" if epilogue and epilogue.epilogue_activation == "swiglu" else "grouped_gemm")
    return MatrixKernelSpec(
        variant=metadata.get("matrix_variant", variant), m=m, n=n, k=k, padded_m=padded_m,
        dtype_a=act, dtype_b=weight,
        compute_dtype=compute, output_dtype=metadata.get("output_format") or dtype,
        layout_a=_storage_format(metadata.get("input_layout") or "ND"),
        layout_b=_storage_format(metadata.get("layout_b") or metadata.get("weight_layout") or "NZ"),
        transpose_a=bool(metadata.get("is_a_trans")),
        transpose_b=bool(metadata.get("is_b_trans", metadata.get("b_transposed", True))),
        has_bias=bool(metadata.get("has_bias")), is_hf32=compute == "hf32",
        l2_weight_cache_disable=bool(metadata.get("l2_weight_cache_disable")),
        split_k=geometry.get("split_k", geometry.get("k_splits", 1)),
        tile_m=geometry.get("tile_m", geometry.get("base_m") or tile_m),
        tile_n=geometry.get("tile_n", geometry.get("base_n") or tile_n),
        tile_k=geometry.get("tile_k", geometry.get("base_k") or tile_k),
        grouped=group, mx_quant=epilogue,
        activation_scale_format=geometry.get("activation_scale_format") or "",
        activation_scale_pack=str(geometry.get("activation_scale_pack") or geometry.get("act_scale_pack")
                                  or geometry.get("scale_packing") or
                                  ("per_token" if geometry.get("activation_quant_mode") == "dynamic_per_token" else "")),
        weight_scale_format=geometry.get("packed_scale_format") or geometry.get("weight_scale_format")
        or geometry.get("weight_scale") or geometry.get("weight_scale_dtype") or "",
        weight_scale_pack=str(geometry.get("weight_scale_pack") or ""),
    )


def _attention_geometry(metadata):
    contract = metadata.get("attention_contract")
    match contract:
        case AttentionContract():
            return {**metadata, "sequences": contract.sequences, "num_heads": contract.num_heads,
                    "num_kv_heads": contract.num_kv_heads, "v_head_dim": contract.v_head_dim,
                    "head_dim": contract.head_dim, "kv_layout": contract.kv_layout,
                    "query_tokens": contract.query_tokens, "causal": contract.causal,
                    "window_size": contract.window_size, "return_lse": contract.return_lse,
                    "selection_lists": contract.selection_lists, "block_table": contract.block_table,
                    "selected_tokens": contract.selected_tokens, "block_size": contract.block_size,
                    "splits": contract.splits, "precompute_scale_addr": contract.precompute_scale_addr}
        case Mapping():
            return {**metadata, **contract}
        case _:
            return metadata


def _paged_attention(geometry, cache, kv, window, variant):
    raw = {**geometry, **(geometry.get("paged") or {})}
    page = raw.get("page_size") or raw.get("block_size") or cache.kv_block_size_tokens
    selection = tuple(tuple(row) for row in raw.get("selection_lists", ()))
    table = tuple(tuple(row) for row in raw.get("block_table", ()))
    touches = tuple(raw.get("page_touches") or raw.get("query_page_counts") or raw.get("unique_pages_per_query") or ())
    row_bytes = raw.get("kv_row_bytes")
    if selection and row_bytes and not touches:
        touches = tuple(len({address // (row_bytes * page) for address in row}) for row in selection)
    return PagedAttentionParams(
        page_size=page, block_table_cols=raw.get("block_table_cols", max(map(len, table), default=0)),
        selected_tokens=raw.get("selected_tokens", kv), kv_splits=raw.get("kv_splits", raw.get("splits", 1)),
        s2_base_size=raw.get("s2_base_size", 0), atomic_split_decode=raw.get("atomic_split_decode", False),
        is_mqsmla_packed=raw.get("is_mqsmla_packed", variant == "mqsmla_v41"),
        ori_bank_tokens=raw.get("ori_bank_tokens", window), cmp_bank_tokens=raw.get("cmp_bank_tokens", 0),
        cmp_ratio=raw.get("cmp_ratio", raw.get("compression_ratio", 1)), ori_mask_mode=raw.get("ori_mask_mode", 0),
        cmp_mask_mode=raw.get("cmp_mask_mode", 0), topk_value_mode=raw.get("topk_value_mode", 0),
        has_sinks=raw.get("has_sinks", False), precompute_scale_addr=raw.get("precompute_scale_addr", False),
        selection_lists=selection, block_table=table, page_touches=touches,
        page_counts=tuple(raw.get("page_counts", ())),
        bank_page_map=tuple(tuple(bank) for bank in raw.get("bank_page_map", ())),
    )


def _mla_params(geometry, latent, value_width, return_lse):
    raw = {**geometry, **(geometry.get("mla") or {})}
    return MlaParams(
        latent, q_lora_rank=raw.get("q_lora_rank", 0), qk_nope_head_dim=raw.get("qk_nope_head_dim", 128),
        qk_rope_head_dim=raw.get("qk_rope_head_dim", raw.get("rope", 64)), v_head_dim=value_width,
        absorbed=raw.get("absorbed", raw.get("mla_attention_mode") != "unabsorbed_prefill"),
        chunked_history_load=raw.get("chunked_history_load", raw.get("mla_attention_mode") == "unabsorbed_prefill"),
        lse_merge_enabled=raw.get("lse_merge_enabled", return_lse), head_padding_to=raw.get("head_padding_to", 0),
    )


def _mla_prolog(metadata, width, latent):
    mode = metadata.get("cache_mode", "paged")
    return MlaPrologParams(
        metadata.get("hidden_size") or width, metadata.get("q_lora_rank") or 0, latent,
        metadata.get("qk_nope_head_dim") or 0, metadata.get("qk_rope_head_dim") or 0,
        weight_quant_mode=metadata.get("weight_quant_mode", 0),
        kv_cache_quant_mode=metadata.get("kv_cache_quant_mode", 0),
        query_quant_mode=metadata.get("query_quant_mode") or 0,
        cache_mode={"ND": "contiguous", "PA_BSND": "paged", "PA_BBND": "paged", "PACKED_LATENT": "packed_latent"}.get(
            mode, mode),
        do_rope=metadata.get("do_rope", True), batch_seq_fused=metadata.get("batch_seq_fused", False),
        emit_query_norm_out=metadata.get("emit_query_norm_out", False),
        dsl_d_width=metadata.get("dsl_d_width") or 0, draft_cache_contiguous=metadata.get("draft_cache_contiguous", False),
    )


def _attention_spec(op, metadata, cache, parallel, speculative, family):
    rows, kv, heads, width, *_ = (*op.local_shape, 0, 0, 0, 0)
    phase = "draft" if op.phase.startswith("draft") else op.phase
    if phase not in {"prefill", "decode", "mixed", "draft", "verify"}:
        phase = "decode"
    indexed = metadata.get("indexed_attention_geometry") or {}
    schedule = metadata.get("latent_attention_schedule") or {}
    shared = metadata.get("sharedkv_attention_geometry") or metadata.get("sharedkv") or {}
    tensor_view = metadata.get("attention_tensor_view") or {}
    paged = metadata.get("paged_mla_geometry") or {}
    geometry = {**tensor_view, **indexed, **schedule, **paged, **shared, **_attention_geometry(metadata)}
    is_mla = family in {"mla", "mla_prolog", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla"} or (
        metadata.get("program_kind") in {"indexed_attention", "latent_attention", "dense_latent_attention_generic"}
        or "mla_attention_mode" in metadata or tensor_view.get("kind") == "dense_paged_latent"
        or bool(geometry.get("kv_lora_rank")))
    variant = {"mla_prolog": "mla_prolog", "paged_mla": "paged_mla", "flash_mla": "flash_mla",
               "mqsmla": "mqsmla_v41", "dsa_sparse_mla": "dsa_sparse_mla"}.get(family)
    if shared or family == "sharedkv":
        variant = "sharedkv"
    if variant is None:
        variant = (f"mla_{'prefill' if phase == 'prefill' else 'decode'}" if is_mla else
                   {"prefill": "gqa_prefill", "mixed": "gqa_mixed_dual_fia"}.get(phase, "gqa_decode"))
        if indexed or paged:
            variant = "paged_mla"
    sequences = tuple(tuple(pair) for pair in geometry.get("sequences", ())) if "sequences" not in indexed else ()
    if not sequences:
        q_lens = tuple(metadata.get("q_lens", ()))
        kv_lens = tuple(metadata.get("kv_lens", ()))
        sequences = tuple(zip(q_lens, kv_lens, strict=True)) if q_lens and kv_lens else ()
    if not sequences and parallel.pcp == parallel.dcp == 1:
        shapes = metadata.get("request_shapes") or indexed.get("sequences") or ()
        sequences = tuple((query, query + history) for query, history in shapes)
    decode = metadata.get("gqa_decode") or {}
    heads = geometry.get("num_heads") or geometry.get("heads") or heads
    width = geometry.get("head_dim") or geometry.get("width") or geometry.get("qk_dim") or width
    kv_heads = geometry.get("local_kv_heads") or geometry.get("num_kv_heads") or decode.get("kv_heads") or (
        1 if is_mla or shared else heads)
    value_width = geometry.get("v_head_dim") or geometry.get("dv") or decode.get("v_head_dim") or (
        op.local_shape[4] if is_mla and len(op.local_shape) > 4 else width)
    window = geometry.get("window_size", geometry.get("window", 0))
    return_lse = geometry.get("return_lse", geometry.get("return_softmax_lse", bool(metadata.get("lse_write_bytes"))))
    q_lens, kv_lens = zip(*sequences, strict=True) if sequences else ((), ())
    cp = None
    if parallel.pcp > 1 or parallel.dcp > 1:
        mode = "hybrid_pcp_dcp" if parallel.pcp > 1 and parallel.dcp > 1 else (
            "pcp_ring" if parallel.pcp > 1 else "dcp_gather"
        )
        cp = ContextParallelParams(
            parallel.pcp, parallel.dcp, cp_mode=mode,
            pcp_rank_q_lens=q_lens if parallel.pcp > 1 else (),
            pcp_rank_kv_lens=kv_lens if parallel.pcp > 1 else (),
            dcp_local_kv_heads=kv_heads if parallel.dcp > 1 else 0,
        )
    latent = (geometry.get("kv_lora_rank") or geometry.get("latent_dim") or geometry.get("latent")
              or (value_width if is_mla else 0))
    scratch = metadata.get("sharedkv_source_options") or {}
    sharedkv = SharedKvParams(
        shared.get("prefix_tokens", min(window, shared.get("context", 0))),
        shared.get("suffix_tokens", shared.get("topk", kv)),
        shared.get("shared_batch_size", shared.get("sequences", len(sequences) or 1)),
        shared.get("prefix_reuse_applied", True),
        scratch.get("scratch_policy", shared.get("scratch_policy", metadata.get("scratch_policy", "offchip"))),
        cmp_ratio=float(geometry.get("cmp_ratio", geometry.get("compression_ratio", 1))),
    ) if variant == "sharedkv" else None
    return AttentionKernelSpec(
        variant=geometry.get("attention_variant", variant), phase=phase,
        batch_size=len(sequences) or geometry.get("batch_size") or len(op.requests) or 1,
        query_tokens=sum(q_lens) if sequences else geometry.get("query_tokens", geometry.get("query", rows)),
        num_q_heads=heads,
        num_kv_heads=kv_heads, head_dim=width, v_head_dim=value_width, sequences=sequences,
        causal=geometry.get("causal", not geometry.get("noncausal", False)), window_size=window, return_lse=return_lse,
        kv_layout=_storage_format(geometry.get("kv_layout") or geometry.get("cache_layout") or cache.kv_layout),
        kv_dtype=geometry.get("kv_cache_dtype") or geometry.get("cache_dtype") or cache.main_kv_dtype,
        query_dtype=geometry.get("query_dtype") or op.dtype or "bf16",
        output_dtype=metadata.get("output_format") or op.dtype or "bf16",
        fa_quant_mode=cache.fa_quant_mode, speculative=speculative, cp=cp,
        mla=_mla_params(geometry, latent, value_width, return_lse) if is_mla else None,
        paged=_paged_attention(geometry, cache, kv, window, variant)
        if variant in {"paged_mla", "flash_mla", "mqsmla_v41", "dsa_sparse_mla"} or geometry.get("block_table") else None,
        sharedkv=sharedkv,
        prolog=_mla_prolog(geometry, width, latent) if variant == "mla_prolog" else None,
    )


def _speculative_link(op, graph, family, feature_plan):
    spec = graph.speculative
    if not spec.num_speculative_tokens:
        return None
    if family in {"token_commit", "recover_ssm", "conv_state_copy"}:
        role = "cache_commit"
    elif family in {"sampling", "acceptance"}:
        role = "rejection_sample"
    elif op.phase.startswith("draft"):
        role = "draft_step"
    elif op.phase in {"decode", "verify"}:
        role = "target_verify"
    else:
        return None
    return SpeculativeStepContract(
        spec.method, role, spec.num_speculative_tokens, spec.verify_width,
        spec.accepted_tokens_expected, spec.verify_width,
        spec.verify_width - spec.accepted_tokens_expected,
        mrv2_aligned_ssm_copy=spec.mrv2_aligned_ssm_copy,
        recover_ssm_enabled=feature_plan is not None and (
            feature_plan.speculative.recover_ssm_enabled or "fused_recover_ssm" in feature_plan.enabled_feature_ids),
    )


def _ordered_routes(realization, ep):
    if "ordered_routes" in realization:
        return tuple(TokenRouteWitness(**route) for route in realization["ordered_routes"])
    choices = realization.get("topk_ids")
    if choices is None:
        return ()
    placements = realization.get("expert_placement")
    owners = realization.get("source_owners")
    if owners is None and ep == 1:
        owners = (0,) * len(choices)
    if owners is None:
        return ()
    if placements in ("contiguous_ep", "strided_ep", None):
        bank_width = len(realization["expert_rows"]) // ep
        destinations = tuple(expert % ep if placements == "strided_ep" else expert // bank_width
                             for expert in range(len(realization["expert_rows"])))
    else:
        destinations = tuple(rank for rank, _ in placements)
    source_slots = [0] * ep
    receive_slots = [0] * ep
    routes = []
    for owner, experts in zip(owners, choices, strict=True):
        for choice, expert in enumerate(experts):
            dest = destinations[expert]
            routes.append(TokenRouteWitness(owner, source_slots[owner], choice, dest, receive_slots[dest], len(routes)))
            receive_slots[dest] += 1
        source_slots[owner] += 1
    return tuple(routes)


def _routing_link(op, metadata, parallel, speculative):
    realization = metadata.get("routing_realization") or metadata.get("source_token_mask") or metadata.get("source_force_eplb")
    if not realization or "expert_rows" not in realization:
        return None
    basis = realization["basis"]
    global_rows = tuple(realization.get("global_expert_rows") or realization["expert_rows"])
    local_rows = tuple(realization.get("local_expert_rows", global_rows))
    ep = parallel.ep
    banks = realization.get("rank_expert_rows")
    if banks is None:
        banks = tuple(global_rows[rank::ep] for rank in range(ep))
    rank_rows = tuple(map(sum, banks))
    max_tokens = max(rank_rows)
    global_tokens = sum(rank_rows)
    mean = global_tokens / ep
    tokens = int(realization.get("valid_global_tokens", realization.get("global_tokens", realization.get("tokens", 0))))
    top_k = int(realization.get("top_k") or metadata.get("top_k") or (global_tokens // tokens if tokens else 1))
    is_draft = op.phase.startswith("draft")
    shards = int(realization.get("source_partitions", 1))
    policy = "balanced"
    if basis == "source_force_eplb_masked_integer_counts":
        policy = "source_force_eplb"
    elif basis != "forced_balanced_integer_counts" and max_tokens - min(rank_rows) > 1:
        policy = "skewed"
    redundant = realization.get("redundant_slots", 0)
    return RoutingRealizationContract(
        contract_id=f"{op.stage}:{op.layer}:{op.phase}:{basis}:{realization.get('representative_rank', 0)}",
        routing_policy=policy,
        ep_world_size=ep, num_logical_experts=len(global_rows) - redundant, num_physical_experts=len(global_rows),
        redundant_slots=redundant, top_k=top_k, global_routed_tokens=global_tokens,
        local_input_tokens=int(realization.get("valid_local_tokens", tokens)),
        local_received_tokens=sum(local_rows), per_expert_token_counts=local_rows,
        active_experts_per_rank=sum(count > 0 for count in local_rows),
        mean_rank_received_tokens=mean, max_rank_received_tokens=max_tokens,
        straggler_skew_ratio=max_tokens / mean if mean else 1.0,
        straggler_rank_token_counts=tuple(banks[rank_rows.index(max_tokens)]),
        dispatch_capacity_rows=realization.get("dispatch_capacity_rows", 0),
        drop_pad_mode=realization.get("drop_pad_mode", "dropless"),
        routing_sp_enabled=parallel.sp and not is_draft and shards > 1,
        token_shards=shards, is_draft_layer=is_draft,
        verify_width=speculative.verify_width if speculative else 1, speculative=speculative,
        ordered_routes=_ordered_routes(realization, ep),
    )


def _cache_transfer(op, spec, topology, replica, metadata, comm_group):
    src_stage = metadata.get("source_stage")
    dst_stage = metadata.get("destination_stage")
    if src_stage is None or dst_stage is None or comm_group is None:
        return spec
    size = round(op.link_bytes)
    return replace(spec, transfer=CacheTransferContract(
        op.op_id, spec.state_plane, "peer_rdma", spec.cache_dtype, spec.cache_dtype,
        spec.cache_layout, spec.cache_layout,
        tuple(topology.ranks(replica, src_stage)), tuple(topology.ranks(replica, dst_stage)),
        ((0, size),), size, 0, size, comm_group.transport, is_blocking_ttft=False,
    ))


def _sequence_slots(value, lengths):
    match value:
        case tuple() | list():
            return tuple(value)
        case None:
            return ()
        case _:
            return (value,) * len(lengths)


def _gdn_params(raw, cache, heads, key_heads, dk, dv, chunk):
    return GdnParams(
        raw.get("hq", key_heads), key_heads, heads, dk, dv, chunk_size=chunk,
        bt=raw.get("bt", chunk), bv=raw.get("bv", 64), bk=raw.get("bk", 64),
        stored_chunk_state_dtype=raw.get("stored_chunk_state_dtype", "fp32"),
        gate_dtype=raw.get("gate_dtype", "fp32"), beta_dtype=raw.get("beta_dtype", "bf16"),
        use_initial_state=raw.get("use_initial_state", True), output_final_state=raw.get("output_final_state", True),
        save_intermediate_state=raw.get("save_intermediate_state", False), save_matrices=raw.get("save_matrices", False),
        fp32_mmad_mode=raw.get("fp32_mmad_mode", False), qkvz_ba_reshape=raw.get("qkvz_ba_reshape", False),
        checkpoint_workspace_enabled=raw.get("checkpoint_workspace_enabled", cache.gdn_prefill_checkpoint_enabled),
    )


def _kda_params(raw, heads, key_heads, dk, dv, chunk):
    return KdaParams(
        heads, key_heads, dk, dv, chunk, caller_variant=raw.get("caller_variant", "generic"),
        compact_prepare=raw.get("compact_prepare", False), safe_gate=raw.get("safe_gate", True),
        use_qk_l2norm_in_kernel=raw.get("use_qk_l2norm_in_kernel", False),
        use_gate_in_kernel=raw.get("use_gate_in_kernel", True), use_beta_sigmoid=raw.get("use_beta_sigmoid", True),
        allow_neg_eigval=raw.get("allow_neg_eigval", False), has_a_log=raw.get("has_a_log", False),
        has_dt_bias=raw.get("has_dt_bias", False), has_initial_state=bool(raw.get("has_initial_state", True)),
        inplace_final_state=raw.get("inplace_final_state", True), state_v_first=raw.get("state_v_first", False),
        is_beta_headwise=raw.get("is_beta_headwise", False), wy_cube_verify=raw.get("wy_cube_verify", False),
        gate_dtype=raw.get("gate_dtype", "fp32"), beta_dtype=raw.get("beta_dtype", "fp32"),
    )


def _recurrent_spec(op, metadata, graph, runtime, requests, family, rows, width, dtype, speculative):
    cache = graph.checkpoint_quant.cache_state_abi
    view = metadata.get("fusion_tensor_view") or {}
    raw = {**view, **metadata, **(metadata.get("kda_recurrent_params") or {}),
           **(metadata.get("recover_ssm_geometry") or {})}
    convolution = family in _CONVOLUTIONS
    operation = raw.get("operation") or raw.get("native_kind") or op.recipe or family
    mode = raw.get("mode", "varlen" if op.phase in {"prefill", "draft_prefill"} else "incremental")
    stage = raw.get("recover_ssm_stage", "")
    recover = (family == "recover_ssm" or stage in {"verify", "verify_compact_record"}
               or ("recover_ssm" in operation.lower() and stage != "intent"))
    kda = family == "kda" or "kda" in operation.lower() or raw.get("recurrent_attention_kind") == "kda"
    prefill = op.phase in {"prefill", "draft_prefill"} or "prefill" in operation.lower()
    views = tuple(view for view in requests if not op.requests or view.request_id in op.requests)
    lengths = tuple(raw.get("seq_lengths") or raw.get("lengths") or raw.get("sequence_lengths") or raw.get("sequence_tokens")
                    or raw.get("q_lens") or (view.q_len for view in views)) or (rows,)
    index_values = raw.get("cache_indices", raw.get("cache_index", raw.get("state_indices")))
    if index_values is None:
        index_values = raw.get("gdn_prefill_state_indices" if prefill else "gdn_decode_state_indices")
    if index_values is None and len(views) == len(lengths) and any(view.state_slot is not None for view in views):
        index_values = tuple(view.state_slot for view in views)
    initial = raw.get("has_initial_state", raw.get("use_initial_state"))
    if initial is None and len(views) == len(lengths):
        initial = tuple(bool(view.context or view.state_version) for view in views)
    dtype_state = cache.mamba_conv_state_dtype if convolution else cache.mamba_ssm_state_dtype
    fields = dict(lengths=lengths, dtype=dtype, state_dtype=raw.get("state_dtype") or dtype_state,
                  speculative=speculative, cache_indices=_sequence_slots(index_values, lengths),
                  has_initial_state=_sequence_slots(initial, lengths))
    if convolution:
        kernel_width = raw.get("kernel_width") or raw.get("taps") or raw.get("width") or 1
        history = raw.get("history_shape") or ()
        return RecurrentKernelSpec(
            variant="causal_conv_prefill" if mode == "varlen" else "causal_conv_update", **fields,
            causal_conv=CausalConvParams(
                raw.get("channels", raw.get("dim", width)), kernel_width, mode,
                has_bias=raw.get("has_bias", False), activation=raw.get("activation", "none"),
                write_state=raw.get("write_state", True),
                state_history_slots=raw.get("state_history_slots", raw.get("state_len",
                                            history[-2] if history else max(0, kernel_width - 1))),
                state_rows=raw.get("state_rows", history[0] if len(history) == 3 else 0),
                null_block_id=raw.get("null_block_id"), pad_slot_id=raw.get("pad_slot_id", -1),
                seq_lengths=lengths,
            ))
    heads = raw.get("hv", raw.get("heads", 1))
    key_heads = raw.get("hk", raw.get("key_heads", heads))
    dk = raw.get("dk", raw.get("key_width", width))
    dv = raw.get("dv", raw.get("value_width", width))
    chunk = raw.get("chunk_size", raw.get("chunk", raw.get("bt", 32 if "chunk32" in operation else 64)))
    if recover:
        runtime_meta = dict(runtime.metadata) if runtime is not None else {}
        verify = op.phase == "verify" or "verify" in operation.lower() or stage in {"verify", "verify_compact_record"}
        return RecurrentKernelSpec(
            variant="recover_ssm_verify" if verify else "recover_ssm_commit", **fields,
            gdn=_gdn_params(raw, cache, heads, key_heads, dk, dv, chunk) if verify and not kda else None,
            recover_ssm=RecoverSsmParams(
                raw.get("max_num_seqs", runtime.max_num_seqs if runtime is not None else len(lengths)),
                raw.get("mamba_block_size", runtime_meta.get("mamba_block_size", 0)),
                raw.get("record_bytes_per_token", 0), raw.get("record_dtype", dtype), raw.get("kg_dtype", "fp32"),
                raw.get("single_checkpoint", False), raw.get("async_commit", False),
                raw.get("align_mode", "mrv2_aligned" if graph.speculative.mrv2_aligned_ssm_copy else "none"),
            ))
    if kda:
        variant = ("kda_prepare" if "prepare" in operation else "kda_state_gather_scatter"
                   if "gather" in operation or "scatter" in operation else
                   "kda_chunk_prefill" if prefill else "kda_recurrent_decode")
        return RecurrentKernelSpec(variant=variant, kda=_kda_params(raw, heads, key_heads, dk, dv, chunk), **fields)
    variant = ("gdn_prefill_chunk32" if chunk == 32 else "gdn_prefill_chunk64") if prefill else "gdn_decode"
    return RecurrentKernelSpec(variant=variant, gdn=_gdn_params(raw, cache, heads, key_heads, dk, dv, chunk), **fields)


def _sparse_indexer_spec(op, metadata, dtype, width, rows, cache):
    structure = next((item for item in metadata.get("structure_subgraphs", ())
                      if item["role"] in {"lightning_indexer", "quant_lightning_indexer"}), {})
    view = structure.get("tensor_view", {})
    raw = {**view, **metadata, **(metadata.get("indexer_contract") or metadata.get("scorer_geometry") or {})}
    spans = tuple(tuple(span) for span in raw.get("request_spans", ()))
    if not spans:
        spans = (tuple((seq["query"], seq["kv_length"]) for seq in view.get("sequence_partition", ()))
                 or tuple((q, q + context) for q, context in raw.get("request_shapes", ())))
    query = raw.get("query_tokens", raw.get("tokens", sum(q for q, _ in spans) if spans else rows))
    heads = raw.get("index_heads", raw.get("heads", op.local_shape[-2] if len(op.local_shape) == 3 else 1))
    dim = raw.get("index_dim", raw.get("width", width))
    compression = raw.get("compress_ratio", raw.get("compression_ratio", 1))
    causal = raw.get("causal", True)
    scanned_rows = max((kv // compression for _, kv in spans), default=0)
    partitions = raw.get("index_context_partitions", 1)
    page_size = raw.get("page_size", cache.kv_block_size_tokens)
    if partitions > 1:
        if query == 1 and op.flops and heads and dim:
            # Single-query issued score FLOPs identify the selected DCP shard exactly.
            scanned_rows = round(op.flops / (2 * heads * dim))
        elif op.phase == "decode" and compression == 1:
            chunks, tail = divmod(scanned_rows, partitions * page_size)
            scanned_rows = chunks * page_size + min(page_size, tail)
    fused = raw.get("fused_topk", raw.get("return_choice", 0) != 0 or "index_topk" in raw.get("fused_members", ())
                    or structure.get("fusion_status") == "fused_existing")
    return SparseIndexerKernelSpec(
        variant=raw.get("indexer_variant", "lightning_indexer_fused_topk" if fused else "lightning_indexer_score"),
        batch_size=raw.get("batch_size", len(spans) or len(op.requests) or 1),
        query_tokens=query,
        scanned_rows=raw.get("scanned_rows", scanned_rows), index_heads=heads, index_dim=dim,
        block_size=raw.get("block_size", 64), page_size=page_size,
        manager_block_size=raw.get("manager_block_size") or page_size,
        topk_items=raw.get("topk_items", raw.get("top_k", raw.get("topk", 2048))), fused_topk=fused,
        has_head_weights=raw.get("has_head_weights", True), has_mask3_sort=raw.get("has_mask3_sort", False),
        is_sparse_count_over_2k=raw.get("is_sparse_count_over_2k", False), shared_prefix=raw.get("shared_prefix", False),
        causal=causal, compress_ratio=compression,
        residual_tokens=raw.get("residual_tokens", 0), s2_splits=raw.get("s2_splits", 1),
        s2_tile_size=raw.get("s2_tile_size", 0), native_split_core=raw.get("native_split_core", False),
        request_spans=spans, query_dtype=raw.get("query_dtype") or dtype, cache_dtype=raw.get("cache_dtype", "int8"),
        head_weight_dtype=raw.get("head_weight_dtype") or raw.get("weight_dtype") or dtype,
        output_dtype=raw.get("output_dtype", raw.get("selection_output_dtype", "int32")),
        layout_query=_storage_format(raw.get("layout_query") or "TND"), layout_key=_storage_format(raw.get("layout_key") or "PA_BSND"),
        return_values=raw.get("return_values", False), sparse_mode=raw.get("sparse_mode"),
        invalid_sentinel=raw.get("invalid_sentinel", -1),
    )


def _moe_routing_spec(op, metadata, family, routing, dtype, output_dtype, rows, width):
    raw = {**(metadata.get("fusion_tensor_view") or {}), **metadata, **(metadata.get("moe_init_routing") or {})}
    symbol = str(raw.get("native_kind", op.recipe)).lower()
    variant = {
        "moe_group_list": "moe_group_list", "moe_unpermute_finalize": "moe_unpermute_finalize",
        "moe_gating_topk_hash": "moe_gating_topk_hash",
    }.get(family, "moe_gating_topk")
    if "initrouting" in symbol or family == "moe_init_routing":
        variant = "moe_init_routing_v3" if "v3" in symbol else "moe_init_routing_v2"
    elif "softmax" in symbol:
        variant = "moe_gating_softmax_qwen"
    norm = raw.get("norm_type", raw.get("score_function", "softmax"))
    norm = {0: "softmax", 1: "sigmoid", 2: "sqrtsoftplus", "hash": "sqrtsoftplus"}.get(norm, norm)
    if raw.get("noaux_tc"):
        norm = "noaux_tc"
    quant = raw.get("quant_mode", "none")
    quant = {-1: "none", 0: "none", 1: "dynamic_int8", 2: "dynamic_mxfp8", 3: "dynamic_mxfp8"}.get(quant, quant)
    return MoeRoutingKernelSpec(
        variant=raw.get("routing_variant", variant), routing=routing, tokens=raw.get("tokens", rows),
        hidden_size=raw.get("hidden_size", raw.get("num_experts", width) if family.startswith("moe_gating") else width),
        num_experts=raw.get("num_experts", routing.num_logical_experts if routing else 0),
        top_k=raw.get("top_k", routing.top_k if routing else 1),
        group_count=raw.get("group_count", raw.get("groups", 1)), group_topk=raw.get("group_topk", 1),
        norm_type=norm, has_correction_bias=bool(raw.get("has_correction_bias", raw.get("correction_bias_elements"))),
        expert_range_start=raw.get("expert_range_start", 0), expert_range_end=raw.get("expert_range_end", 0),
        quant_mode=quant, has_input_scale=raw.get("has_input_scale", False),
        expert_tokens_num_type={0: "cumsum", 1: "count", 2: "key_value"}.get(
            raw.get("expert_tokens_num_type"), raw.get("expert_tokens_num_type", "cumsum")),
        is_fullload=raw.get("is_fullload", False), dtype=dtype, output_dtype=output_dtype,
        renormalize=raw.get("renormalize", raw.get("renorm", False)),
        routed_scaling_factor=raw.get("routed_scaling_factor", 1.0),
        selection_mode="hash" if raw.get("selection_mode") in {"hash", "hash_table", "tid2eid"} else "score",
    )


def _moe_dispatch_spec(op, metadata, binding, family, routing, dtype, output_dtype, rows, width, layer):
    raw = {**(metadata.get("megamoe_geometry") or {}), **metadata, **(metadata.get("mc2_phase") or {})}
    native = str(raw.get("native_kind", op.recipe)).lower()
    kind = raw.get("moe_transport_kind", "")
    stage = raw.get("transport_stage") or raw.get("stage") or raw.get("kind") or raw.get("direction")
    if stage not in {"dispatch", "combine", "fused_dispatch_ffn_combine", "mc2_gemm"}:
        stage = "combine" if "combine" in native or ".combine" in op.op_id else "dispatch"
    variant = {"alltoall": "moe_alltoall", "alltoallv": "moe_alltoallv",
               "allgather": "moe_allgather_dispatch", "reduce_scatter": "moe_reducescatter_combine"}.get(family)
    if "deepep" in kind or "deepep" in native:
        variant = "moe_deepep_normal" if "normal" in kind or raw.get("high_throughput") else "moe_deepep_low_latency"
    if family == "megamoe":
        variant, stage = "megamoe_fused", "fused_dispatch_ffn_combine"
    if variant is None:
        variant = "mc2_combine" if stage == "combine" else "mc2_dispatch"
    transport = raw.get("transport_options") or {}
    cohorts = tuple(DboCohortSlice(**cohort) for cohort in raw.get("dbo_cohorts", ()))
    return MoeDispatchKernelSpec(
        variant=raw.get("transport_variant", variant), stage=stage, routing=routing,
        tokens=raw.get("source_tokens", raw.get("tokens", rows)),
        hidden_size=raw.get("hidden_size", raw.get("hidden", raw.get("width", width))),
        intermediate_size=raw.get("intermediate_size", raw.get("moe_intermediate", layer.moe_intermediate_size if layer else 0)),
        dtype=dtype, dispatch_dtype=raw.get("dispatch_dtype") or raw.get("payload_dtype") or (dtype if stage == "combine" else output_dtype),
        combine_dtype=raw.get("combine_dtype") or raw.get("comm_dtype") or (output_dtype if stage == "combine" else dtype),
        comm_quant_mode=raw.get("comm_quant_mode", binding.comm_quant_mode or 0),
        fused_mc2_mode=raw.get("fused_mc2_mode", raw.get("enable_fused_mc2", binding.fused_mc2_mode)),
        mc2_comm_alg=raw.get("mc2_comm_alg", binding.mc2_comm_alg),
        internal_chunks=raw.get("internal_chunks", raw.get("mc2_chunks", 1)), independent_buffers=raw.get("independent_buffers", False),
        enable_group_send=raw.get("enable_group_send", False), symmetric_recv_buffer_bytes=raw.get(
            "symmetric_recv_buffer_bytes", transport.get("receive_capacity_bytes_per_peer", 0) or 0),
        activation_scale_bytes=round(raw.get("activation_scale_bytes", 0)), weight_scale_bytes=round(raw.get("weight_scale_bytes", 0)),
        status_bytes=raw.get("status_bytes", 0), has_shared_expert_overlap=raw.get("has_shared_expert_overlap", False),
        is_sp_enabled=bool(raw.get("routing_sp_enabled")), is_draft_model=op.phase.startswith("draft"),
        has_lora=raw.get("has_lora", False), dbo_cohorts=cohorts,
    )


def _collective_spec(op, metadata, family, axis, dtype, group=None, runtime_env=None):
    raw = {**(metadata.get("transport_options") or {}), **(metadata.get("collective_protocol") or {}), **metadata}
    collective = raw.get("collective", family if family in _COLLECTIVES else "direct_peer")
    algorithm = raw.get("collective_algorithm", raw.get("algorithm", "auto"))
    if runtime_env is not None:
        algorithm = dict(runtime_env.hccl_algo_overrides).get(collective, algorithm)
    algorithm = {"direct_mesh": "direct", "full_mesh": "fullmesh", "recursive_halving_doubling": "hd"}.get(algorithm, algorithm)
    matrix = tuple(tuple(row) for row in raw.get("payload_matrix_bytes", ()))
    traffic = raw.get("peer_traffic")
    if not matrix and collective == "alltoallv" and traffic and traffic["kind"] == "matrix":
        size = len(group.ranks) if group else len(traffic["payload_bytes"])
        peer = PeerTraffic.from_mapping(traffic, size)
        matrix = tuple(tuple(peer.payload(src, dst) for dst in range(size)) for src in range(size))
    return CollectiveKernelSpec(
        collective=collective, comm_axis=axis or raw.get("comm_axis") or ("pp" if family == "pp_p2p" else "tp"),
        algorithm=algorithm, payload_bytes=round(raw.get("payload_bytes", op.link_bytes)),
        dtype=raw.get("comm_dtype") or dtype, chunk_bytes=raw.get("transport_chunk_bytes", raw.get("chunk_bytes")) or 0,
        max_physical_chunks=raw.get("transport_max_physical_chunks", raw.get("max_physical_chunks")) or 0,
        hop_startup_us=raw.get("transport_hop_startup_us", raw.get("hop_startup_us")) or 0.0,
        remote_signal_enabled=raw.get("remote_signal_enabled", family == "hccl_signal"),
        payload_matrix_bytes=matrix,
        send_counts=tuple(raw.get("send_counts", ())), recv_counts=tuple(raw.get("recv_counts", ())),
    )


_HYPER_VARIANTS = {
    "hc_pre": "mhc_fused_native", "hc_pre_mix": "mhc_pre_mix", "hc_post": "mhc_post_mix",
    "mhc_post_collapse": "mhc_post_mix", "hc_pre_sinkhorn": "mhc_sinkhorn", "hc_sinkhorn": "mhc_sinkhorn",
    "attn_res_fwd": "attn_res_prefix", "attn_res_prefix": "attn_res_prefix",
    "engram_gate": "engram_gate", "text_gated_residual": "text_gated_residual",
    "mhc_pre_mix": "mhc_pre_mix", "mhc_post_mix": "mhc_post_mix", "mhc_sinkhorn": "mhc_sinkhorn",
}


def _hyper_conn_spec(op, metadata, family, dtype, rows, width):
    raw = {**metadata, **(metadata.get("fusion_tensor_view") or {}), **(metadata.get("hc_geometry") or {}),
           **(metadata.get("attn_res_view") or {}), **(metadata.get("contract") or {})}
    variant = raw.get("hyper_conn_variant", _HYPER_VARIANTS.get(op.recipe, _HYPER_VARIANTS.get(family, "mhc_fused_native")))
    tokens = raw.get("tokens", raw.get("rows", op.local_shape[0] if op.local_shape else rows))
    width = raw.get("hidden_size", width)
    branches = raw.get("hc_mult", raw.get("channels", op.local_shape[-2] if len(op.local_shape) == 3 else 1))
    fields = dict(variant=variant, tokens=tokens, hidden_size=width, dtype=dtype,
                  fused_ub_resident=raw.get("fused_ub_resident", False))
    if variant == "attn_res_prefix":
        return HyperConnKernelSpec(**fields, attn_res=AttnResParams(
            raw.get("capacity", raw.get("bank_capacity", 0)),
            raw.get("valid_history", raw.get("valid_blocks", 0) if raw.get("mix", True) else 0),
            raw.get("token_stride", raw.get("block_token_stride", 0)),
            raw.get("fuse_add", False), raw.get("output_norm", False), raw.get("cached_rows", 0),
            raw.get("ub_overhead_bytes", 0), raw.get("fused_chain", False), raw.get("need_backward", False),
        ))
    if variant == "engram_gate":
        mask = raw.get("active_mask")
        return HyperConnKernelSpec(**fields, engram_gate=EngramGateParams(
            raw.get("active_tokens", tokens if mask is None else sum(mask)),
            raw.get("chunk_dim", width), raw.get("branches", branches),
        ))
    if variant == "text_gated_residual":
        return HyperConnKernelSpec(**fields, text_gated=TextGatedResidualParams(
            branches, raw.get("d_dim", width * branches), raw.get("rank", raw.get("hc_lowrank", 0)),
            raw.get("has_gate", True), raw.get("has_gamma", True), raw.get("stack_binding", "cann_current"),
        ))
    return HyperConnKernelSpec(**fields, mhc=MhcParams(
        branches, raw.get("n_mix", 0), raw.get("sinkhorn_iters", raw.get("sinkhorn_iterations", 0)),
        raw.get("split_k", 1), raw.get("aux_cores", 0), raw.get("has_collapse", op.recipe == "mhc_post_collapse"),
        raw.get("unbounded_rows", False), raw.get("lowrank_fused_pre", False),
    ))


_DIFFUSION_SPARSE = frozenset({"block_sparse", "eagle_bsa", "rainfusion_attention", "ada_bsa", "eagle_qbsa"})
_DIFFUSION_FAMILIES = _DIFFUSION_SPARSE | {
    "diffusion", "norm_rope_concat", "adalayernorm", "laurel", "eagle_ffn", "quant_four_over_six_a5",
}
_DIFFUSION_NORMS = {0: "none", 1: "layernorm", 2: "rmsnorm", 3: "layernorm", 4: "rmsnorm"}


def _diffusion_spec(op, metadata, family, dtype, output_dtype, rows, width, features: DiffusionFeatureConfig | None):
    raw = {**metadata, **(metadata.get("mindie_sd_contract") or {}).get("attributes", {})}
    variant = raw.get("diffusion_variant", op.recipe if family == "diffusion" else family)
    if op.phase == "denoise_step" and (block := raw.get("sparse_block_size")):
        q, kv, heads, dim = op.local_shape
        keep = raw["sparse_keep_blocks"]
        method = features.sparse_attention_op if features else "block_sparse"
        variant = "rainfusion_attention" if method == "rainfusion" else method
        raw.update(q_shape=(raw.get("attention_batch", 1), heads, q, dim), q_seq_len=q, kv_seq_len=kv,
                   block_size=block, active_block_count=(q // block) * keep,
                   total_block_count=(q // block) * (kv // block), sparsity_ratio=1 - keep * block / kv)
    if variant not in _DIFFUSION_FAMILIES or variant == "diffusion":
        variant = "eagle_bsa"
    fields = dict(variant=variant, dtype=dtype, output_dtype=output_dtype, features=features,
                  cfg_branches=raw.get("cfg_branches", features.cfg_branches if features else 1),
                  ulysses_degree=raw.get("ulysses_degree", features.ulysses_degree if features else 1),
                  ring_degree=raw.get("ring_degree", features.ring_degree if features else 1))
    if variant in _DIFFUSION_SPARSE:
        return DiffusionKernelSpec(**fields, sparse_attn=_diffusion_sparse(op, raw, dtype, width))
    if variant == "norm_rope_concat":
        batch, seq, heads, head_dim = raw.get("q_shape", op.local_shape) if len(raw.get("q_shape", op.local_shape)) == 4 else (
            1, rows, 1, width)
        norm, added = raw.get("norm_type", "rmsnorm"), raw.get("norm_added_type", "rmsnorm")
        concat = raw.get("concat_order", "image_first")
        encoder = raw.get("encoder_q_shape") or raw.get("encoder_query_shape") or ()
        return DiffusionKernelSpec(**fields, norm_rope=DiffusionNormRopeParams(
            raw.get("batch_size", batch), raw.get("num_heads", heads), raw.get("head_dim", head_dim),
            raw.get("image_seq_len", seq), raw.get("encoder_seq_len", encoder[1] if encoder else 0),
            _DIFFUSION_NORMS.get(norm, norm), _DIFFUSION_NORMS.get(added, added),
            {0: "image_first", 1: "encoder_first"}.get(concat, concat), tuple(raw.get("rope_axes", ())),
        ))
    return DiffusionKernelSpec(**fields, block=DiffusionBlockParams(
        raw.get("tokens", rows), raw.get("hidden_size", width), raw.get("intermediate_size", 0),
        raw.get("laurel_rank", raw.get("low_rank", 0)), raw.get("has_bias1", False), raw.get("has_bias2", False),
        raw.get("activation", "gelu"), raw.get("quant_block_size", raw.get("block_size", 0)),
        raw.get("packed_weight_bytes", 0),
    ))


def _diffusion_sparse(op, raw, dtype, width):
    layout = raw.get("layout", "BNSD")
    shape = raw.get("q_shape", op.local_shape)
    if len(shape) == 4:
        batch, heads, seq, width = shape if layout == "BNSD" else (shape[0], shape[2], shape[1], shape[3])
    else:
        seq, heads, _ = (*shape, 1, 1, width)[:3]
        batch = 1
    block = raw.get("block_size", 0)
    block_q, block_k = raw.get("block_shape", (block, block))
    kv_shape = raw.get("k_shape") or raw.get("kv_shape") or ()
    kv_seq = kv_shape[2 if layout == "BNSD" and len(kv_shape) == 4 else 1 if len(kv_shape) == 4 else 0] if kv_shape else seq
    return DiffusionSparseAttnParams(
        raw.get("batch_size", raw.get("batch", batch)), raw.get("num_heads", heads), raw.get("head_dim", width),
        raw.get("q_seq_len", max(raw.get("q_lengths", (seq,)))),
        raw.get("kv_seq_len", max(raw.get("k_lengths", (kv_seq,)))),
        raw.get("block_q", block_q), raw.get("block_k", block_k), raw.get("sparsity_ratio", 0.0),
        raw.get("active_block_count", raw.get("active_block_pairs", 0)),
        raw.get("total_block_count", raw.get("block_pairs", 0)), _storage_format(layout),
        raw.get("q_dtype", dtype), raw.get("kv_dtype", dtype),
        raw.get("has_lse", any("lse" in name for name in op.returns)), raw.get("is_training", False),
    )


def _rotary_params(op, metadata, family, heads, width):
    raw = {**(metadata.get("native_tensor_view") or {}), **metadata}
    partial = raw.get("partial_inplace", family == "inplace_partial_rotary_mul" or "inplace_partial" in op.recipe)
    rotary_dim = raw.get("rotary_dim") or raw.get("rotary_width") or raw.get("qk_rope_head_dim") or width
    return RotaryParams(
        rotary_dim, raw.get("rotary_width", rotary_dim), raw.get("num_heads", heads), raw.get("head_dim", width),
        raw.get("coefficient_dtype", raw.get("cos_dtype", "fp32")), partial, raw.get("interleaved", False),
    )


def _kernel_spec(op, metadata, graph, binding, outputs, case=None, requests=(), *,
                 feature_plan=None, comm_group=None, runtime_env=None):
    family = "sparse_index_remap" if op.recipe == "sparse_index_remap" else _semantic_kind(op, metadata)
    cache = graph.checkpoint_quant.cache_state_abi
    spec = _speculative_link(op, graph, family, feature_plan)
    routing = _routing_link(op, metadata, graph.parallel, spec)
    dtype = op.dtype or "bf16"
    width = op.local_shape[-1] if op.local_shape else 0
    rows = prod(op.local_shape[:-1]) if op.local_shape else 0
    output_dtype = outputs[0]["dtype"] if outputs else dtype
    diffusion = feature_plan.diffusion if feature_plan is not None else None
    layer = case.model.layer_plans[op.layer] if case is not None and 0 <= op.layer < len(case.model.layer_plans) else None
    if family == "megamoe":
        return _moe_dispatch_spec(op, metadata, binding, family, routing, dtype, output_dtype, rows, width, layer)
    if metadata.get("program_kind") == "matmul" or family in {"matrix", "grouped_gemm", "grouped_moe",
                                                            "mx_quant_matrix", "dequant_swiglu_quant"}:
        return _matrix_spec(op, metadata, dtype, routing, family)
    prolog = metadata.get("prolog_v4_geometry") or metadata.get("prolog_contract")
    if prolog or (family == "native_fusion" and (
        "mla_prolog" in binding.implementation_id or "mlaprolog" in binding.aclnn_symbol.lower()
    )):
        family = "mla_prolog"
        if prolog:
            metadata = {**metadata, **prolog, "query_tokens": prolog["tokens"]}
    if family in _DIFFUSION_FAMILIES or (op.phase == "denoise_step" and metadata.get("sparse_block_size")):
        return _diffusion_spec(op, metadata, family, dtype, output_dtype, rows, width, diffusion)
    if family in {"attention", "mla", "mla_prolog", "paged_mla", "sharedkv", "flash_mla", "mqsmla", "dsa_sparse_mla"}:
        if layer and layer.window:
            metadata = {"window_size": layer.window, **metadata}
        if layer and layer.attention == "mla":
            metadata = {"kv_lora_rank": layer.kv_lora_rank, "q_lora_rank": layer.q_lora_rank,
                        "qk_nope_head_dim": layer.qk_nope_head_dim, "qk_rope_head_dim": layer.qk_rope_head_dim,
                        **metadata}
        return _attention_spec(op, metadata, cache, graph.parallel, spec, family)
    if family in _CACHE_VARIANTS:
        variant, plane = _CACHE_VARIANTS[family]
        cache_dtype = cache.prefill_kv_handoff_dtype if graph.role == "pd_prefill" else None
        return CacheCommitKernelSpec(
            variant=variant, state_plane=plane, tokens=rows,
            row_bytes=round(op.mte3_bytes / rows) if rows else 0, source_dtype=dtype,
            cache_dtype=cache_dtype or output_dtype, cache_layout=cache.kv_layout, speculative=spec,
        )
    if family in _RECURRENT_FAMILIES:
        return _recurrent_spec(op, metadata, graph, case.runtime if case is not None else None,
                               requests, family, rows, width, dtype, spec)
    if family in {"sparse_indexer", "indexer", "lightning_indexer", "pooled_indexer"}:
        return _sparse_indexer_spec(op, metadata, dtype, width, rows, cache)
    if family in {
        "routing", "moe_routing", "moe_gating_topk", "moe_gating_topk_hash",
        "moe_init_routing", "moe_group_list", "moe_unpermute_finalize",
    }:
        return _moe_routing_spec(op, metadata, family, routing, dtype, output_dtype, rows, width)
    axis = metadata.get("group_axis") or metadata.get("comm_axis")
    if family in {"mc2", "mc2_protocol", "moe_transport"} or (
        axis == "ep" and family in {"alltoall", "alltoallv", "allgather", "reduce_scatter"}
        and (routing is not None or metadata.get("moe_transport_kind"))
    ):
        return _moe_dispatch_spec(op, metadata, binding, family, routing, dtype, output_dtype, rows, width, layer)
    if family in _COLLECTIVES or family in {"collective", "collectives", "pp_p2p", "hccl_boundary", "hccl_local", "hccl_signal"}:
        return _collective_spec(op, metadata, family, axis, dtype, comm_group, runtime_env)
    if family in {"mhc", "hyper_connections"} or family in _HYPER_VARIANTS:
        return _hyper_conn_spec(op, metadata, family, dtype, rows, width)
    is_rotary = family in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"}
    heads = op.local_shape[-2] if is_rotary and len(op.local_shape) >= 3 else 1
    rotary = _rotary_params(op, metadata, family, heads, width) if is_rotary else None
    variant = ("inplace_partial_rotary_mul" if rotary.partial_inplace else "rotary_embedding") if rotary else (
        _VECTOR_VARIANTS.get(family, "elementwise_generic"))
    return VectorNormKernelSpec(
        variant=variant, rows=rows, width=width, input_dtype=metadata.get("input_format") or dtype,
        output_dtype=output_dtype, num_heads=rotary.num_heads if rotary else 1, head_dim=rotary.head_dim if rotary else 0,
        has_residual_add=family.startswith("add_rmsnorm"), speculative=spec, rotary=rotary,
    )


def _stream_domain(op):
    if op.stream in {"shared_expert", "compute_shared_expert", "aux"}:
        return "compute_shared_expert"
    if op.link_bytes:
        axis = dict(op.metadata).get("group_axis")
        return {
            "ep": "comm_hccl_ep_mc2", "pcp": "comm_hccl_cp_ring", "dcp": "comm_hccl_dcp",
            "pp": "comm_hccl_pp", "ulysses": "comm_hccl_ulysses",
        }.get(axis, "comm_hccl_tp_sp")
    if op.family.startswith("kv_offload"):
        return "dma_cache_offload"
    if op.family == "attention_metadata":
        return "aicpu_metadata"
    return "compute_main"


def _stream_links(ops, graph_edges, stream_ids, replica):
    domains = {op.op_id: _stream_domain(op) for op in ops}
    streams = {op.op_id: stream_ids[op.stream or "main"] for op in ops}
    signals, waits = {}, defaultdict(list)
    for consumer, (data, controls) in graph_edges.items():
        for producer in dict.fromkeys((*data, *controls)):
            if producer not in streams or streams[producer] == streams[consumer]:
                continue
            signal = signals.setdefault(producer, StreamEventHandle(
                f"r{replica}:{producer}", producer, streams[producer], domains[producer],
            ))
            waits[consumer].append(StreamWaitHandle(signal.event_id, streams[consumer], domains[consumer]))
    return {
        op.op_id: StreamOverlapContract(
            streams[op.op_id], domains[op.op_id], wait_events=tuple(waits[op.op_id]),
            signal_events=(signals[op.op_id],) if op.op_id in signals else (),
        )
        for op in ops
    }


def _communication_group(topology, replica, op, hw):
    if not op.link_bytes:
        return None
    metadata = dict(op.metadata)
    axis = metadata.get("group_axis") or ("pp" if op.family == "cache_transfer" else "tp")
    stage = int(metadata.get("source_stage", op.stage))
    owner = topology.ranks(replica, stage)[0]
    ranks = tuple(metadata.get("group_ranks") or next(
        (group for group in topology.groups(axis, replica, stage, metadata=metadata) if owner in group),
        topology.ranks(replica, stage),
    ))
    fabric = hw.fabric
    transport = "RoCE" if op.link_scope in {"inter_node", "roce"} else "HCCS"
    group_id = f"{axis}:{','.join(map(str, ranks))}"
    if fabric is None:
        return HcclCommGroup(group_id, ranks, transport)
    if op.family in {"kv_offload_h2d", "kv_offload_d2h", "engram_rh2d"}:
        d2h = op.family == "kv_offload_d2h"
        tier = fabric.tier("host_d2h" if d2h else "host_h2d")
        transport = "PCIe_D2H" if d2h else "PCIe_H2D"
    else:
        pod_width = fabric.superpod_size or fabric.ranks_per_node
        tier = fabric.resolve_tier_for_group(
            len(ranks), spans_packages=len({rank // fabric.dies_per_package for rank in ranks}) > 1,
            spans_nodes=transport == "RoCE" or len({rank // fabric.ranks_per_node for rank in ranks}) > 1,
            spans_pods=len({rank // pod_width for rank in ranks}) > 1,
        )
        if "URMA" in tier.protocol:
            transport = "URMA"
        elif "ROCE" in tier.protocol.upper():
            transport = "RoCE"
    if tier is None:
        return HcclCommGroup(group_id, ranks, transport)
    return HcclCommGroup(group_id, ranks, transport, fabric_tier=tier.tier,
                         link_semantics=tier.semantics,
                         effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)))


def _abi_ports(values, ports):
    for value, port in zip(values, ports, strict=True):
        layout = str(value.get("layout_name") or value["layout_kind"]).upper()
        layout = "FRACTAL_NZ" if layout == "NZ" else "PA_BBND" if layout == "PA_BSND" else layout
        if layout not in OPERAND_LAYOUTS:
            layout = port.storage_format if port.storage_format in OPERAND_LAYOUTS else "ND"
        group_shape = (1, port.scale_group_size) if port.scale_group_size else ()
        yield OperandPortSig(
            port.port_name, canonical_format(port.dtype.lower()), layout,
            bool(value.get("transposed")), port.logical_shape,
            str(value.get("quant") or "none"), group_shape, port.scale_dtype or "none", port.scale_shape,
        )


def _abi_query(node, hw, snapshot, graph, group, inputs, outputs):
    if not inputs or not outputs:
        return None
    attrs = dict(node.attrs)
    width = len(group.ranks) if group else 1
    placement = "local"
    if width > 1:
        placement = {"RoCE": "roce_flat_cross_node", "URMA": "urma_cross_supernode"}.get(
            group.transport, "ub_ccu_intramachine" if hw.soc_arch == "A5" else "hccs_single_node")
    return AbiQueryKey(
        soc_arch=hw.soc_arch, sku_id=hw.canonical_sku, abi_id=node.semantic_kind,
        graph_motif=node.semantic_kind, model_scope="draft" if node.role == "draft" else "target",
        draft_quant_mode=str(attrs.get("draft_quant_mode") or "none"), pr_track="shipping",
        operands=inputs, outputs=outputs, rank_placement=placement,
        world_size=width, comm_group_id=group.group_id if group else "none",
        comm_domain_width=width, comm_dtype=str(attrs.get("comm_dtype") or "none"),
        reduction_kind=str(attrs.get("reduction_kind") or "none"),
        activation_kind=str(attrs.get("activation_kind") or "none"), activation_params=(),
        has_bias=bool(attrs.get("has_bias")), has_active_mask=bool(attrs.get("has_active_mask")),
        dispatch_quant_mode=int(attrs.get("dispatch_quant_mode", -1)),
        shared_experts_per_rank=int(attrs.get("shared_experts_per_rank", 0)),
        top_k=int(attrs.get("top_k", 0)), moe_expert_num=int(attrs.get("num_experts", 0)),
        qk_rope_head_dim=int(attrs.get("qk_rope_head_dim", 0)),
        mla_variant="latent_mla" if attrs.get("program_kind") in {"indexed_attention", "latent_attention"} else "none",
        sfa_dcp_active=bool(attrs.get("sfa_dcp_active")), pcp_size=graph.parallel.pcp,
        kv_cache_dtype=graph.checkpoint_quant.cache_state_abi.main_kv_dtype,
        has_kpool_indexer=bool(attrs.get("has_kpool_indexer")), dcp_size=graph.parallel.dcp,
        is_act_and_mul=bool(attrs.get("is_act_and_mul")), enabled_stack_passes=frozenset(),
        stack_or_cann_version=_release(snapshot).raw_version,
    )


def _declared_work(op, metadata):
    precision = op.precision_abi
    compute_dtype = precision.compute_dtype if precision else metadata.get("compute_dtype") or op.dtype or "bf16"
    matrix_work = op.matrix_flops or ((compute_dtype, op.flops),)
    fixpipe = float(metadata.get("fixpipe_bytes") or 0)
    return ResourceWorkTerms(
        aic_flops=tuple((canonical_format(dtype.lower()), work) for dtype, work in matrix_work if work),
        aiv_ops=op.vector_ops, hbm_read_bytes=op.mte2_bytes,
        mte3_bytes=op.mte3_bytes, fixpipe_bytes=fixpipe,
        hbm_write_bytes=op.mte3_bytes + fixpipe, hccl_bytes=op.link_bytes,
    )


def _compile_rank(entry, logical, hw, policy, snapshot, resolver, graph, topology, feature_plan, case, requests):
    quant = graph.checkpoint_quant
    nodes = {node.op_id: node for node in logical}
    ops = entry.ops
    by_id = {op.op_id: op for op in ops}
    values = {op.op_id: _produced(op) for op in ops}
    layer_bindings = {binding.layer_idx: binding for binding in quant.layer_bindings}
    first_quant = quant.layer_bindings[0]
    streams = dict.fromkeys(("main", *(op.stream or "main" for op in ops)))
    stream_ids = {stream: index for index, stream in enumerate(streams)}
    edges = {op.op_id: _ordered_edges(op, by_id) for op in ops}
    overlaps = _stream_links(ops, edges, stream_ids, entry.replica)
    replay_scope = next((scope for op in ops if (scope := dict(op.metadata).get("graph_replay_scope"))), "none")
    for op in ops:
        metadata = dict(op.metadata)
        data, controls = edges[op.op_id]
        sources = contraction_sources(op.op_id, metadata)
        node = next((nodes[source] for source in sources if source in nodes), None)
        if node is None:
            node = next(logical_nodes((op,), policy.phase, quant.cache_state_abi))
        node = replace(node, op_id=op.op_id, data_deps=data, control_deps=controls,
                       semantic_kind=_semantic_kind(op, metadata),
                       attrs=_attributes(op, quant.cache_state_abi))
        inputs, outputs = _inputs(op, data, values), values[op.op_id]
        input_ports, output_ports = tuple(_ports(inputs, inputs=True)), tuple(_ports(outputs))
        comm_group = _communication_group(topology, entry.replica, op, hw)
        query = _abi_query(node, hw, snapshot, graph, comm_group, tuple(_abi_ports(inputs, input_ports)),
                           tuple(_abi_ports(outputs, output_ports)))
        layout = quant.cache_state_abi.kv_layout if op.family == "attention" else op.layout
        abi = resolver.resolve_abi(
            logical_op=node, hw=hw, cann_abi_snapshot=snapshot,
            stack_policy=policy, quant_binding=layer_bindings.get(op.layer, first_quant),
            requested_layout=layout, abi_query=query, feature_plan=feature_plan,
        )
        if comm_group is not None:
            abi = replace(abi, hccl_expansion_mode=hw.runtime_env.hccl_op_expansion_mode
                          if hw.runtime_env else abi.hccl_expansion_mode)
            comm_group = replace(comm_group, comm_quant_mode=abi.comm_quant_mode)
        rank = topology.ranks(entry.replica, op.stage)[0]
        capture = "eager"
        if op.family != "barrier" and not is_zero_kernel_view(op) and metadata.get("graph_captured", replay_scope == "full"):
            capture = "aclgraph_full" if replay_scope == "full" else "aclgraph_piecewise"
        spec = _kernel_spec(op, metadata, graph, abi, outputs, case, requests,
                            feature_plan=feature_plan, comm_group=comm_group, runtime_env=hw.runtime_env)
        if spec.kind == "cache_commit" and op.family == "cache_transfer":
            spec = _cache_transfer(op, spec, topology, entry.replica, metadata, comm_group)
        lineage = contraction_features(op.family, sources)
        if overlaps[op.op_id].stream_domain == "compute_shared_expert":
            lineage = (*lineage, "shared_expert_multistream_overlap")
        yield PhysicalKernelOp(
            (entry.replica, op.stage, rank, op.op_id), sources, op.family, abi,
            _layouts(inputs), _layouts(outputs), spec, ceil(metadata.get("workspace_bytes") or 0),
            comm_group, stream_ids[op.stream or "main"],
            capture, data, controls, input_ports, output_ports,
            overlaps[op.op_id], _declared_work(op, metadata), feature_lineage_ids=lineage,
        )


def _symmetric_receive_buffers(kernels):
    capacities = defaultdict(int)
    for ops in kernels.values():
        for kernel in ops:
            spec = kernel.spec
            if (spec.kind != "moe_dispatch" or not spec.symmetric_recv_buffer_bytes
                    or not spec.variant.startswith(("mc2_", "megamoe_", "dispatch_ffn_combine"))):
                continue
            group = kernel.hccl_group
            ranks = group.ranks if group else (kernel.occurrence_key[2],)
            group_id = group.group_id if group else "local"
            for rank in ranks:
                key = rank, group_id
                capacities[key] = max(capacities[key], ceil(spec.symmetric_recv_buffer_bytes))
    return tuple(
        PersistentBufferSpec(
            f"megamoe_symbuf:{group_id}:r{rank}", "megamoe_symbuf", rank,
            PhysicalTensorLayout("megamoe_symbuf", (size,), (size,), "ND", "uint8", size, size),
        )
        for (rank, group_id), size in sorted(capacities.items())
    )


def compile_plan(graph, rewritten, case, hw, policy, snapshot, resolver, *, resource_fusion, rewrite_names, feature_plan=None):
    """Bind one ABI and one layout per executable occurrence."""
    topology = Topology(case.machine, case.runtime.parallel)
    logical = dict(graph.nodes_by_rank)
    kernels = defaultdict(list)
    for entry in rewritten.executable:
        for kernel in _compile_rank(entry, logical[entry.replica], hw, policy,
                                    snapshot, resolver, graph, topology, feature_plan, case,
                                    rewritten.request_views.get(entry.replica, ())):
            kernels[kernel.occurrence_key[2]].append(kernel)
    regions = _extract_prepared_semantic_regions(
        rewritten, effective_case=case, runtime_quant_plan=rewritten.base.runtime_quant_plan,
        stack_id=policy.stack_id,
    )
    return PhysicalKernelPlan(
        graph.logical_graph_sha256, hw, policy.stack_id,
        canonical_sha256((rewritten.base.stack_lowering_plan.plan_digest, resource_fusion, rewrite_names)),
        tuple((rank, tuple(ops)) for rank, ops in sorted(kernels.items())),
        tuple(SemanticRegion(region.region_id, region.kind, region.scope, region.stage,
                             region.layer, region.op_ids, region.entry_op_ids, region.exit_op_ids)
              for region in regions),
        _symmetric_receive_buffers(kernels), feature_plan=feature_plan,
    )
