# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed tensor, state, and event ports plus single-source semantic region projection.

[Role] Attach boundary ports, service triggers, and single-source ``SemanticRegion``
  pointers to executable operator work without recomputing FLOPs or bytes.
[Invariants] Ports and semantic regions reference existing ``OpSpec.op_id``s,
  ``CacheStateABI`` producer keys, and ``schema/parallel.py:derive_reshard`` without
  mutating any ``OpSpec`` or adding device work.
[Timeouts & Locks] Finite scans of the current graph. No locks or I/O.
[Side-Effect Policy] Creates immutable program, port, and region records.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

from mindie_agent.sim.prediction.frontend.features import _TRIGGERS, SERVICE_FAMILIES
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import IterationWork, OpSpec, TensorPrecisionABI
from mindie_agent.sim.schema.parallel import (
    MESH_AXES,
    AxisPartition,
    MeshAxis,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.schema.stack import CacheStateABI, RuntimeQuantPlan
from mindie_agent.sim.schema.subgraphs import (
    EventPortSpec,
    PortSet,
    SemanticRegion,
    SemanticRegionGraph,
    SemanticRegionKind,
    StatePortSpec,
    StateSlotKind,
    StateSlotRef,
    TensorPortSpec,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

_DRAFT_SCOPES = frozenset({"draft", "mtp", "dspark", "standalone_draft"})
_VISION_FAMILIES = frozenset({
    "aligner_w1", "aligner_w1_bias", "aligner_w2", "aligner_w2_bias",
    "patchmergerv2_proj0", "patchmergerv2_proj2",
    "spatial_merge_concat", "temporal_pool_spatial_merge",
    "deepstack_feature_concat",
})
_COLLECTIVE_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul",
    "engram_ids", "engram_broadcast", "kv_offload_exchange",
})
_GEMM_SHAPE_RANK = 3
_MATRIX_2D_RANK = 2
_PAIR_LEN = 2
_BITS_PER_BYTE = 8
_DEFAULT_OPERAND_BITS = 16
_MX_BLOCK_GROUP = 32
_FRACTAL_NZ_M0 = 16
_MAX_EXPLICIT_STRIDE_ROWS = 256
_CEIL_EPS = 1e-12
_COMPOSITE_MX_PAYLOAD_BYTES: Mapping[str, float] = {
    "mxfp8": 1.0,
    "mx_fp8": 1.0,
    "mxfp8_e4m3": 1.0,
    "mxfp4": 0.5,
    "mx_fp4": 0.5,
    "mxfp4_e2m1": 0.5,
}
_COMPOSITE_MX_PAYLOAD_BITS: Mapping[str, int] = {
    "mxfp8": 8,
    "mx_fp8": 8,
    "mxfp8_e4m3": 8,
    "mxfp4": 4,
    "mx_fp4": 4,
    "mxfp4_e2m1": 4,
}
_FRACTAL_NZ_C0_BY_BITS: Mapping[int, int] = {32: 8, 16: 16, 8: 32, 4: 64}
_KNOWN_STRIDED_LAYOUTS = frozenset({
    "", "strided", "nd", "bf16", "fp16", "fp32", "int8", "uint8",
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "float16", "bfloat16", "float32",
})
_KNOWN_PACKED_SUBBYTE_LAYOUTS = frozenset({
    "int4", "fp4", "fp4_e2m1", "w4a8", "mxfp4", "mx_fp4", "mxfp4_e2m1",
    "mxfp8", "mx_fp8", "mxfp8_e4m3", "packed_subbyte",
})
_KNOWN_NZ_LAYOUT_PREFIXES = ("nz", "fractal_nz", "fractal")
_WEIGHT_ID_KEYS = ("weight_allocation_id", "allocation_id")
_SPEC_CONTROL_FAMILIES = frozenset({"acceptance", "token_commit", "recover_ssm"})
_SPEC_COMMIT_STAGES = frozenset({"commit_intent", "commit", "state_publish", "plan", "conv_compact"})
_MOE_SIGNAL_FAMILIES = frozenset({
    "router", "topk", "routing", "grouped_gemm", "moe", "moe_init_routing", "mc2_protocol",
})
_LINEAR_ATTN_FAMILIES = frozenset({
    "gdn", "gdn_gating", "gdn_output", "gdn_prepare", "gdn_state", "kda",
    "causal_conv1d", "causal_conv1d_fn", "short_convolution", "conv_state_copy",
    "recurrent_local", "recurrent_output", "recurrent_scan", "recurrent_vector",
    "triangular_solve", "norm_gate", "state_gather", "state_scatter", "state_transfer",
})
_LATENT_ATTN_FAMILIES = frozenset({
    "mla", "dsa", "indexer", "lightning_indexer", "pooled_indexer",
    "index_pool", "index_projection", "indexer_slot_manage", "key_pool",
})
_SOFTMAX_ATTN_FAMILIES = frozenset({
    "attention", "compressed_attention", "attention_qk", "attention_pv",
    "attention_softmax", "attention_merge", "attention_metadata", "rotary",
    "cache_store", "cache_load", "cache_transfer", "kv_cache_write",
    "kv_offload_d2h", "kv_offload_h2d", "dcp_logsumexp_attention_update",
    "qkv_preprocess",
})
_LINEAR_PROJ_FAMILIES = frozenset({
    "qkv_projection", "gate_up_projection", "gate_projection",
    "o_projection", "output_projection", "down_projection",
    "projection", "gemm", "mxfp4_weight_supply",
})
_NORM_RESIDUAL_FAMILIES = frozenset({
    "rmsnorm", "layernorm", "rmsnorm_quant", "add_rmsnorm_quant",
    "mhc", "attn_res_prefix",
})
_ENGRAM_STATE_ROLES = frozenset({"engram_table", "ple_conv_state"})
_INDEX_STATE_ROLES = frozenset({"index_k", "index_scale", "index_tail"})
_MLA_STATE_ROLES = frozenset({"mla_latent", "mla_rotary"})
_SWA_STATE_ROLES = frozenset({"window_kv", "compressed_kv"})
_KV_STATE_ROLES = frozenset({"kv_k", "kv_v", "kv_combined"})
_RECOVER_STATE_ROLES = frozenset({"recurrent_checkpoint", "replay_record"})
_SLOT_PREFERRED_REGIONS: dict[StateSlotKind, tuple[SemanticRegionKind, ...]] = {
    "engram_ple_table": ("embedding_table", "norm_residual", "softmax_attention", "latent_attention", "linear_attention"),
    "standard_kv": ("softmax_attention", "latent_attention", "linear_projection"),
    "swa_window": ("softmax_attention", "latent_attention", "linear_projection"),
    "mla_latent_rope": ("latent_attention", "softmax_attention", "linear_projection"),
    "dsa_sparse_index": ("latent_attention", "softmax_attention", "linear_projection"),
    "linear_conv_recurrent": ("linear_attention", "softmax_attention", "linear_projection"),
    "recover_ssm_ring": ("speculative_control", "linear_attention", "softmax_attention"),
    "stateless_dit": ("dit_denoise", "softmax_attention", "linear_projection"),
}
_LOCAL_TP_AXES = frozenset({
    "etp", "tp_x_pcp", "q_proj_tp", "o_proj_tp", "shared_expert_tp", "dcp_linear_tp",
})
_DCP_SUB_AXES = frozenset({"dcp_tp", "dcp_pcp", "dcp_dp", "dcp_a2a"})
_CP_AXES = frozenset({"cp", *_DCP_SUB_AXES})


def _op_scope(op: OpSpec, meta: dict, *, default_scope: Literal["target", "draft", "vision", "diffusion"]) -> Literal["target", "draft", "vision", "diffusion"]:
    if default_scope == "diffusion":
        return "diffusion"
    if (
        op.phase in {"draft", "draft_prefill"}
        or op.op_id.startswith("draft")
        or str(meta.get("layer_scope") or "") in _DRAFT_SCOPES
    ):
        return "draft"
    if (
        op.op_id.startswith("media")
        or op.family.startswith("vision_")
        or "merger" in op.family
        or op.family in _VISION_FAMILIES
    ):
        return "vision"
    return default_scope


def _resolve_mesh_axis_and_width(raw_axis: str, meta: dict, parallel: ParallelSpec) -> tuple[MeshAxis, int]:
    axis = raw_axis.strip().lower()
    explicit_w = int(meta.get("comm_group_size") or 0)
    if axis in {"", "local", "replicated"}:
        return "replicated", 1
    if axis in _LOCAL_TP_AXES:
        width = explicit_w or (int(parallel.etp) if axis == "etp" else int(parallel.tp))
        return "local_tp", max(1, width)
    if axis in _CP_AXES:
        if axis == "dcp_tp":
            width = explicit_w or int(meta.get("dcp_tp_gather") or parallel.dcp_tp_gather)
            return "dcp", max(1, width)
        if axis == "dcp_pcp":
            width = explicit_w or int(meta.get("dcp_pcp_factor") or parallel.dcp_pcp_factor)
            return "dcp", max(1, width)
        if axis == "dcp_dp":
            width = explicit_w or int(meta.get("dcp_dp_width") or parallel.dcp_dp_width)
            return "dcp", max(1, width)
        if axis == "dcp_a2a":
            default_a2a = int(parallel.dcp_tp_gather) * int(parallel.dcp_dp_width)
            width = explicit_w or int(meta.get("dcp_a2a_degree") or default_a2a)
            return "dcp", max(1, width)
        use_pcp = int(parallel.pcp) > 1 and int(parallel.dcp) <= 1
        width = explicit_w or (int(parallel.pcp) if use_pcp else int(parallel.dcp))
        return ("pcp" if use_pcp else "dcp"), max(1, width)
    mesh: MeshAxis = axis if axis in MESH_AXES else "tp"  # type: ignore[assignment]
    default_widths = {
        "dp": int(parallel.dp),
        "pp": int(parallel.pp),
        "tp": int(parallel.tp),
        "pcp": int(parallel.pcp),
        "dcp": int(parallel.dcp),
        "ep": int(parallel.ep),
        "local_tp": int(parallel.tp),
        "replicated": 1,
    }
    return mesh, max(1, explicit_w or default_widths[mesh])


def _resolve_collective_dtype_token(op: OpSpec, meta: dict) -> str:
    """Resolve raw collective wire dtype token."""
    return (
        str(op.dtype or "")
        or str(meta.get("payload_dtype") or "")
        or str(meta.get("output_format") or "")
        or str(meta.get("activation_format") or "")
        or "bf16"
    ).strip().lower()


def _resolve_collective_elem_bytes(op: OpSpec, meta: dict) -> float:
    """Resolve exact wire element width (preserving FP4 ``0.5`` and byte-shaped CP ops)."""
    if meta.get("attention_cp_keys") is not None:
        return 1.0
    raw_dtype = _resolve_collective_dtype_token(op, meta)
    if raw_dtype in _COMPOSITE_MX_PAYLOAD_BYTES:
        return _COMPOSITE_MX_PAYLOAD_BYTES[raw_dtype]
    return float(dtype_bytes(raw_dtype))


def _resolve_collective_shape(op: OpSpec, meta: dict, width: int) -> tuple[int, ...]:
    """Resolve global activation shape for a collective occurrence without K-fold or 1/TP distortion."""
    raw = tuple(max(0, int(d)) for d in (op.local_shape or op.semantic_shape or ()))
    if op.family == "matmul_reduce_scatter":
        in_shape = meta.get("input_shape")
        if isinstance(in_shape, (tuple, list)) and len(in_shape) == _MATRIX_2D_RANK:
            return tuple(max(0, int(d)) for d in in_shape)
        mc2 = meta.get("mc2_contract")
        if isinstance(mc2, Mapping) and mc2.get("m") is not None and mc2.get("n") is not None:
            return (max(0, int(mc2["m"])), max(0, int(mc2["n"])))
        if len(raw) >= _GEMM_SHAPE_RANK:
            return (raw[0], raw[1])
        return raw
    if op.family == "allgather_matmul":
        mc2 = meta.get("mc2_contract")
        if isinstance(mc2, Mapping) and mc2.get("m") is not None and mc2.get("k") is not None:
            return (max(0, int(mc2["m"])), max(0, int(mc2["k"])))
        if len(raw) >= _GEMM_SHAPE_RANK:
            return (raw[0], raw[2])
        return raw
    if op.family == "reduce_scatter":
        in_shape = meta.get("input_shape")
        if isinstance(in_shape, (tuple, list)) and in_shape:
            return tuple(max(0, int(d)) for d in in_shape)
        if raw and width > 1 and (meta.get("local_tp_applied") or meta.get("sequence_parallel")):
            return (raw[0] * width, *raw[1:])
    if op.family == "alltoall" and width > 1 and raw:
        if (
            meta.get("source") in {"dcp_a2a_fused", "sfa_dcp_exchange"}
            or op.recipe in {"dcp_output_lse_exchange", "dcp_output_alltoall"}
        ):
            lse_wire = int(meta.get("lse_wire_bytes") or 0)
            if lse_wire > 0 and op.recipe == "dcp_output_alltoall":
                eb = _resolve_collective_elem_bytes(op, meta)
                if eb > 0.0 and lse_wire % eb == 0:
                    return (width, width, *raw[:-1], raw[-1] + int(lse_wire // eb))
            return (width, width, *raw)
        if meta.get("local_tp_applied") and len(raw) == _MATRIX_2D_RANK:
            part = str(meta.get("local_tp_partition") or "")
            if part in {"group_a", "row"} or op.op_id.endswith(":local_tp:exchange"):
                return (raw[0], width * raw[1])
            return (width * raw[0], raw[1])
    return raw


def _resolve_allgather_shard_dim(
    op: OpSpec,
    meta: Mapping[str, Any],
    shape: tuple[int, ...],
) -> int | None:
    """Resolve the tensor coordinate gathered by an AllGather occurrence."""
    ndim = len(shape)
    if ndim == 0:
        return None
    for key in ("shard_dim", "gather_dim"):
        raw_d = meta.get(key)
        if isinstance(raw_d, int) and not isinstance(raw_d, bool):
            resolved = raw_d + ndim if raw_d < 0 else raw_d
            if 0 <= resolved < ndim:
                return resolved
    in_s = meta.get("input_shape")
    out_s = meta.get("output_shape")
    if isinstance(in_s, (tuple, list)) and isinstance(out_s, (tuple, list)) and len(in_s) == len(out_s) == ndim:
        grown = [idx for idx in range(ndim) if int(out_s[idx]) > int(in_s[idx])]
        if len(grown) == 1:
            return grown[0]
    if ndim >= _MATRIX_2D_RANK and (
        meta.get("gathered_heads") is not None
        or op.recipe == "draft_features_gather"
        or op.op_id.endswith("logits_gather")
    ):
        return 1
    return 0


def _normalize_cp_subaxis_plan_meta(
    meta: Mapping[str, Any],
    parallel: ParallelSpec,
) -> dict[str, Any]:
    """Narrow orthogonal DCP factorization keys when lowering a single DCP sub-axis."""
    raw_axis = str(meta.get("group_axis") or "").strip().lower()
    if raw_axis not in _DCP_SUB_AXES:
        return dict(meta)
    out = dict(meta)
    if raw_axis == "dcp_tp":
        out["dcp_tp_gather"] = int(meta.get("dcp_tp_gather") or meta.get("comm_group_size") or parallel.dcp_tp_gather)
        out["dcp_pcp_factor"] = 1
        out["dcp_dp_width"] = 1
    elif raw_axis == "dcp_pcp":
        out["dcp_pcp_factor"] = int(meta.get("dcp_pcp_factor") or meta.get("comm_group_size") or parallel.dcp_pcp_factor)
        out["dcp_tp_gather"] = 1
        out["dcp_dp_width"] = 1
    elif raw_axis == "dcp_dp":
        out["dcp_dp_width"] = int(meta.get("dcp_dp_width") or meta.get("comm_group_size") or parallel.dcp_dp_width)
        out["dcp_tp_gather"] = 1
        out["dcp_pcp_factor"] = 1
    elif raw_axis == "dcp_a2a":
        out["dcp_tp_gather"] = int(meta.get("dcp_tp_gather") or parallel.dcp_tp_gather)
        out["dcp_dp_width"] = int(meta.get("dcp_dp_width") or parallel.dcp_dp_width)
        out["dcp_pcp_factor"] = 1
    return out


def _resolve_ep_source_rank(meta: Mapping[str, Any], source_rank: int | None) -> int:
    if source_rank is not None:
        return max(0, int(source_rank))
    mc2_phase = meta.get("mc2_phase")
    rr = meta.get("routing_realization")
    for cand in (
        meta.get("ep_rank"),
        meta.get("peer_source_rank"),
        meta.get("moe_peer_rank"),
        mc2_phase.get("route_rank") if isinstance(mc2_phase, Mapping) else None,
        rr.get("representative_rank") if isinstance(rr, Mapping) else None,
    ):
        if type(cand) is int and cand >= 0:
            return cand
    return 0


def resolve_op_comm_group_spec(op: OpSpec, parallel: ParallelSpec) -> tuple[MeshAxis, int]:
    """Resolve canonical ``(group_axis, group_size)`` for one collective/transport op."""
    meta = dict(op.metadata)
    raw_axis = str(meta.get("group_axis") or meta.get("comm_axis") or "")
    if op.family == "pp_p2p" or raw_axis.strip().lower() == "pp":
        return "pp", _PAIR_LEN
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, meta, parallel)
    declared_ranks = meta.get("group_ranks")
    if isinstance(declared_ranks, (tuple, list)) and len(declared_ranks) > 1:
        width = len(declared_ranks)
    return mesh_axis, width


def _parse_declared_group_ranks(meta: Mapping[str, Any]) -> tuple[int, ...]:
    raw = meta.get("group_ranks")
    if not isinstance(raw, (tuple, list)) or not raw:
        return ()
    if any(isinstance(r, bool) or not isinstance(r, int) or r < 0 for r in raw):
        return ()
    ranks = tuple(int(r) for r in raw)
    return ranks if len(set(ranks)) == len(ranks) else ()


def _matrix_to_directed_edges(
    matrix: Sequence[Sequence[int | float]],
    *,
    group_ranks: tuple[int, ...] = (),
    scale: float = 1.0,
    transpose: bool = False,
) -> tuple[tuple[int, int, int], ...]:
    """Convert a square matrix to off-diagonal integer ``(src, dst, bytes)`` tuples."""
    size = len(matrix)
    if size < _PAIR_LEN or any(not isinstance(row, (tuple, list)) or len(row) != size for row in matrix):
        return ()
    ranks = group_ranks if len(group_ranks) == size else tuple(range(size))
    edges: list[tuple[int, int, int]] = []
    for s_idx in range(size):
        for d_idx in range(size):
            if s_idx == d_idx:
                continue
            raw_val = matrix[d_idx][s_idx] if transpose else matrix[s_idx][d_idx]
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue
            val = float(raw_val) * float(scale)
            if val <= 0.0:
                continue
            nbytes = int(math.ceil(val - _CEIL_EPS))
            if nbytes > 0 and ranks[s_idx] != ranks[d_idx]:
                edges.append((ranks[s_idx], ranks[d_idx], nbytes))
    return tuple(edges)


def _uniform_peers_to_directed_edges(
    traffic: Mapping[str, Any],
    *,
    group_ranks: tuple[int, ...] = (),
) -> tuple[tuple[int, int, int], ...]:
    """Emit explicit directed edges for asymmetric ``uniform_peers`` source_bytes."""
    raw_src = traffic.get("source_bytes")
    if not isinstance(raw_src, (tuple, list)) or len(raw_src) < _PAIR_LEN:
        return ()
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_src):
        return ()
    vals = tuple(float(v) for v in raw_src)
    if all(math.isclose(v, vals[0], rel_tol=1e-9, abs_tol=_CEIL_EPS) for v in vals):
        return ()
    size = len(vals)
    ranks = group_ranks if len(group_ranks) == size else tuple(range(size))
    is_transpose = str(traffic.get("direction") or "forward").strip().lower() == "transpose"
    denom = float(size - 1)
    edges: list[tuple[int, int, int]] = []
    for s_idx in range(size):
        for d_idx in range(size):
            if s_idx == d_idx or ranks[s_idx] == ranks[d_idx]:
                continue
            raw_val = (vals[d_idx] / denom) if is_transpose else (vals[s_idx] / denom)
            if raw_val <= 0.0:
                continue
            nbytes = int(math.ceil(raw_val - _CEIL_EPS))
            if nbytes > 0:
                edges.append((ranks[s_idx], ranks[d_idx], nbytes))
    return tuple(edges)


def _extract_directed_peer_edges(
    op: OpSpec,
    meta: Mapping[str, Any],
    *,
    group_ranks: tuple[int, ...] = (),
) -> tuple[tuple[int, int, int], ...]:
    """Extract explicit off-diagonal directed peer byte edges (zero self-send)."""
    traffic = meta.get("peer_traffic")
    if isinstance(traffic, Mapping) and traffic.get("kind") == "matrix":
        raw_m = traffic.get("payload_bytes")
        if isinstance(raw_m, (tuple, list)) and raw_m:
            is_transpose = str(traffic.get("direction") or "forward").strip().lower() == "transpose"
            return _matrix_to_directed_edges(raw_m, group_ranks=group_ranks, transpose=is_transpose)
    if isinstance(traffic, Mapping) and traffic.get("kind") == "uniform_peers":
        return _uniform_peers_to_directed_edges(traffic, group_ranks=group_ranks)
    mc2_phase = meta.get("mc2_phase")
    if isinstance(mc2_phase, Mapping):
        effects = set(meta.get("semantic_effects") or ())
        is_rev = (
            bool(mc2_phase.get("route_reverse"))
            or "moe_reverse_transport" in effects
            or "combine" in str(op.recipe or "").lower()
            or bool(meta.get("transpose_of_source_assignments"))
        )
        raw_bm = mc2_phase.get("route_matrix_bytes")
        if isinstance(raw_bm, (tuple, list)) and raw_bm:
            return _matrix_to_directed_edges(raw_bm, group_ranks=group_ranks, transpose=is_rev)
        raw_rm = mc2_phase.get("route_matrix")
        if isinstance(raw_rm, (tuple, list)) and raw_rm:
            row_b = float(
                meta.get("row_bytes")
                or meta.get("payload_row_bytes")
                or mc2_phase.get("row_bytes")
                or 0.0
            )
            if row_b <= 0.0:
                width = int(mc2_phase.get("width") or (op.local_shape[-1] if op.local_shape else 0))
                if width > 0:
                    row_b = float(width) * _resolve_collective_elem_bytes(op, dict(meta))
            if row_b > 0.0:
                return _matrix_to_directed_edges(raw_rm, group_ranks=group_ranks, scale=row_b, transpose=is_rev)
    return ()


def _enrich_reshard_action(
    action: ReshardAction,
    op: OpSpec,
    meta: Mapping[str, Any],
    *,
    source_stage: int | None = None,
    destination_stage: int | None = None,
) -> ReshardAction:
    """Attach typed group ranks, directed peer edges, stage endpoints, and rail ID."""
    group_ranks = action.group_ranks or _parse_declared_group_ranks(meta)
    edges = action.directed_peer_bytes or _extract_directed_peer_edges(op, meta, group_ranks=group_ranks)
    raw_rail = action.transport_rail_id if action.transport_rail_id is not None else meta.get("transport_rail_id")
    src_stg = action.source_stage if action.source_stage is not None else source_stage
    dst_stg = action.destination_stage if action.destination_stage is not None else destination_stage
    eff_kind = action.kind
    raw_coll = str(meta.get("collective") or "").strip().lower()
    if edges and eff_kind == "alltoall" and (op.family == "alltoallv" or raw_coll == "alltoallv"):
        eff_kind = "alltoallv"
    if (
        eff_kind == action.kind
        and group_ranks == action.group_ranks
        and edges == action.directed_peer_bytes
        and raw_rail == action.transport_rail_id
        and src_stg == action.source_stage
        and dst_stg == action.destination_stage
    ):
        return action
    return replace(
        action,
        kind=eff_kind,
        group_ranks=group_ranks,
        directed_peer_bytes=edges,
        source_stage=src_stg,
        destination_stage=dst_stg,
        transport_rail_id=raw_rail,
    )


def _combine_mx_reshard_actions(action: ReshardAction, s_act: ReshardAction, op_id: str) -> ReshardAction:
    """Combine payload and MX scale ``ReshardAction``s without losing shards, local copies, or peer edges."""
    total_b = action.directional_bytes_per_rank + s_act.directional_bytes_per_rank
    combined_shards = (
        tuple(p + s for p, s in zip(action.partition_shards, s_act.partition_shards, strict=False))
        if (action.partition_shards and len(action.partition_shards) == len(s_act.partition_shards))
        else ()
    )
    combined_local = (
        tuple(p + s for p, s in zip(action.local_copy_bytes, s_act.local_copy_bytes, strict=False))
        if (action.local_copy_bytes and len(action.local_copy_bytes) == len(s_act.local_copy_bytes))
        else ()
    )
    combined_packed = (
        (action.packed_bytes + s_act.packed_bytes)
        if (action.packed_bytes is not None and s_act.packed_bytes is not None)
        else None
    )
    combined_matrix: tuple[tuple[int, ...], ...] = ()
    if action.peer_matrix_bytes and len(action.peer_matrix_bytes) == len(s_act.peer_matrix_bytes):
        combined_matrix = tuple(
            tuple(p + s for p, s in zip(p_row, s_row, strict=False))
            for p_row, s_row in zip(action.peer_matrix_bytes, s_act.peer_matrix_bytes, strict=False)
        )
    edge_map: dict[tuple[int, int], int] = {}
    for src_r, dst_r, nbytes in (*action.directed_peer_bytes, *s_act.directed_peer_bytes):
        edge_map[(src_r, dst_r)] = edge_map.get((src_r, dst_r), 0) + nbytes
    combined_edges = tuple((src_r, dst_r, nbytes) for (src_r, dst_r), nbytes in edge_map.items() if nbytes > 0)
    return ReshardAction(
        action.kind, action.axis, action.group_width, total_b,
        action.irreducible and s_act.irreducible and total_b > 0,
        action.reason, op_id=op_id,
        group_ranks=action.group_ranks or s_act.group_ranks,
        directed_peer_bytes=combined_edges,
        packed_bytes=combined_packed,
        partition_shards=combined_shards,
        local_copy_bytes=combined_local,
        peer_matrix_bytes=combined_matrix,
    )


def _reshard_for_collective_op(
    op: OpSpec,
    meta: dict,
    parallel: ParallelSpec,
    *,
    source_rank: int | None = None,
) -> ReshardAction | None:
    """Derive one per-occurrence ``ReshardAction`` from single-source L0/L3 owners."""
    from mindie_agent.sim.prediction.operators.moe_transport.moe_transport_exchange import (
        project_ep_exchange_action,
    )

    elem_bytes = _resolve_collective_elem_bytes(op, meta)
    emitted_raw = float(op.link_bytes or 0.0)
    if op.family == "pp_p2p":
        shape = _resolve_collective_shape(op, meta, 2)
        src_stage = int(meta.get("source_stage", op.stage))
        dest = int(meta.get("destination_stage", src_stage + 1))
        delta = (dest - src_stage) or 1
        spec = TensorShardingSpec(
            tensor_role=op.family,
            logical_shape=shape,
            partitions=(AxisPartition("stage", "pp", 1),),
        )
        if emitted_raw <= 0.0:
            action = derive_reshard(
                spec, spec, elem_bytes=elem_bytes, pp_stage_delta=delta,
                remote_slice_shape=(0,), op_id=op.op_id,
                source_stage=src_stage, destination_stage=dest,
            )
        elif shape and math.prod(shape) > 0:
            action = derive_reshard(
                spec, spec, elem_bytes=elem_bytes, pp_stage_delta=delta, op_id=op.op_id,
                source_stage=src_stage, destination_stage=dest,
            )
        else:
            action = derive_reshard(
                spec, spec, elem_bytes=1, pp_stage_delta=delta,
                remote_slice_shape=(int(math.ceil(emitted_raw - _CEIL_EPS)),),
                op_id=op.op_id, source_stage=src_stage, destination_stage=dest,
            )
        return _enrich_reshard_action(action, op, meta, source_stage=src_stage, destination_stage=dest)
    raw_axis = str(meta.get("group_axis") or meta.get("comm_axis") or "")
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, meta, parallel)
    if width <= 1 or mesh_axis == "replicated":
        return None
    raw_coll = str(meta.get("collective") or "").strip().lower()
    is_ep_exchange = mesh_axis == "ep" and (
        op.family in {"alltoall", "alltoallv", "mc2_transport", "mc2_protocol"}
        or raw_coll in {"alltoall", "alltoallv"}
    )
    if is_ep_exchange:
        eff_rank = _resolve_ep_source_rank(meta, source_rank)
        ep_action = project_ep_exchange_action(op, parallel, source_rank=eff_rank)
        return _enrich_reshard_action(ep_action, op, meta)
    shape = _resolve_collective_shape(op, meta, width)
    declared_ranks = _parse_declared_group_ranks(meta)
    if op.family in {"allreduce", "tp_allreduce"}:
        src = TensorShardingSpec(op.family, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("hidden", "replicated", 1),), declared_ranks)
    elif op.family in {"reduce_scatter", "matmul_reduce_scatter"}:
        rs_dim = 0 if shape else None
        src = TensorShardingSpec(op.family, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("seq", mesh_axis, width, dim=rs_dim),), declared_ranks)
    elif op.family in {"allgather", "allgather_matmul", "engram_broadcast"}:
        ag_dim = _resolve_allgather_shard_dim(op, meta, shape)
        src = TensorShardingSpec(op.family, shape, (AxisPartition("shard", mesh_axis, width, dim=ag_dim),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("shard", "replicated", 1, dim=ag_dim),), declared_ranks)
    elif len(shape) >= _MATRIX_2D_RANK:
        src = TensorShardingSpec(op.family, shape, (AxisPartition("dim0", mesh_axis, width, dim=0),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("dim1", mesh_axis, width, dim=1),), declared_ranks)
    else:
        src = TensorShardingSpec(op.family, shape, (AxisPartition("src_shard", mesh_axis, width),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("dst_shard", mesh_axis, width),), declared_ranks)
    if emitted_raw <= 0.0:
        action = derive_reshard(src, dst, elem_bytes=elem_bytes, remote_slice_shape=(0,), op_id=op.op_id)
        return _enrich_reshard_action(action, op, meta)
    if shape and math.prod(shape) > 0:
        action = derive_reshard(src, dst, elem_bytes=elem_bytes, op_id=op.op_id)
        raw_dt = _resolve_collective_dtype_token(op, meta)
        if meta.get("attention_cp_keys") is None and raw_dt in _COMPOSITE_MX_PAYLOAD_BYTES:
            scale_shape = (*shape[:-1], math.ceil(shape[-1] / _MX_BLOCK_GROUP))
            s_src = TensorShardingSpec(op.family, scale_shape, src.partitions, declared_ranks)
            s_dst = TensorShardingSpec(op.family, scale_shape, dst.partitions, declared_ranks)
            s_act = derive_reshard(s_src, s_dst, elem_bytes=1, op_id=op.op_id)
            action = _combine_mx_reshard_actions(action, s_act, op.op_id)
        return _enrich_reshard_action(action, op, meta)
    action = derive_reshard(
        src, dst, elem_bytes=1,
        remote_slice_shape=(int(math.ceil(emitted_raw - _CEIL_EPS)),),
        op_id=op.op_id,
    )
    return _enrich_reshard_action(action, op, meta)


def project_rank_reshard_actions(
    ops: Sequence[OpSpec],
    *,
    parallel: ParallelSpec,
    source_rank: int = 0,
) -> dict[str, ReshardAction]:
    """Project final rank-local per-occurrence ``ReshardAction``s keyed by ``op_id``."""
    actions: dict[str, ReshardAction] = {}
    for op in ops:
        if op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier"):
            action = _reshard_for_collective_op(op, dict(op.metadata), parallel, source_rank=source_rank)
            if action is not None:
                actions[op.op_id] = action
    return actions


def _megamoe_phase_plans(
    op: OpSpec,
    meta: Mapping[str, Any],
    topology: Any,
    *,
    replica: int,
    stack: str,
) -> tuple[ReshardAction | None, Any]:
    """Project fused MegaMoE dispatch+combine phases onto one ``BandCollectivePlan``."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectiveGroup,
        BandCollectivePlan,
        build_band_collective_plan_from_reshard,
    )

    mega = dict(meta.get("megamoe_geometry") or {})
    disp_vol = float(mega.get("dispatch_link_bytes", 0.0) or 0.0)
    comb_vol = float(mega.get("combine_link_bytes", 0.0) or 0.0)
    if disp_vol <= 0.0 and comb_vol <= 0.0:
        disp_vol = float(op.link_bytes or 0.0)
    raw_axis = str(mega.get("group_axis") or meta.get("group_axis") or "ep")
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, dict(meta), topology.parallel)
    if width <= 1:
        return None, None
    src_stage = int(meta.get("source_stage", op.stage))
    groups_all: list[BandCollectiveGroup] = []
    total_dir_bytes = 0
    for phase_label, p_vol, p_peer in (
        ("dispatch", disp_vol, mega.get("dispatch_peer_traffic", meta.get("dispatch_peer_traffic"))),
        ("combine", comb_vol, mega.get("combine_peer_traffic", meta.get("combine_peer_traffic"))),
    ):
        if p_vol <= 0.0 and p_peer is None:
            continue
        phase_meta = dict(meta)
        phase_meta["group_axis"] = raw_axis
        phase_meta["collective"] = "alltoallv" if p_peer is not None else "alltoall"
        phase_meta.pop("peer_traffic", None)
        if p_peer is not None:
            phase_meta["peer_traffic"] = p_peer
        dir_int = int(math.ceil(p_vol - _CEIL_EPS)) if p_vol > 0.0 else 0
        total_dir_bytes += dir_int
        p_edges = _extract_directed_peer_edges(op, phase_meta, group_ranks=_parse_declared_group_ranks(phase_meta))
        p_kind = "alltoallv" if p_edges else "alltoall"
        p_action = ReshardAction(
            p_kind, mesh_axis, width, dir_int, dir_int > 0 or bool(p_edges),
            f"megamoe_{phase_label}", op_id=f"{op.op_id}:{phase_label}",
            group_ranks=_parse_declared_group_ranks(phase_meta),
            directed_peer_bytes=p_edges,
            transport_rail_id=meta.get("transport_rail_id"),
        )
        p_plan = build_band_collective_plan_from_reshard(
            topology, p_action, replica=replica, stage=src_stage,
            stack=stack, expansion_mode=meta.get("expansion_mode"),
            dtype=op.dtype or None, metadata=phase_meta,
        )
        if p_plan is not None:
            groups_all.extend(p_plan.groups)
    combined_action = ReshardAction(
        "alltoall", mesh_axis, width, total_dir_bytes, total_dir_bytes > 0,
        "megamoe_dispatch_combine", op_id=op.op_id,
        group_ranks=_parse_declared_group_ranks(meta),
        transport_rail_id=meta.get("transport_rail_id"),
    )
    if not groups_all:
        return combined_action, None
    return combined_action, BandCollectivePlan(
        family="alltoall",
        groups=tuple(groups_all),
        topology=topology,
        group_axis=mesh_axis,
        group_size=max(len(g.ranks) for g in groups_all),
    )


def project_directed_transport_obligations(
    ops: Sequence[OpSpec],
    *,
    topology: Any,
    replica: int = 0,
    source_rank: int | None = None,
    stack: str = "default",
    scope_to_replica: bool = False,
) -> dict[str, dict[str, Any]]:
    """Project forward directed pair/port/die/switch transport obligations for collective ops."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        build_band_collective_plan_from_reshard,
        publish_evaluated_transport_receipt,
    )

    out: dict[str, dict[str, Any]] = {}
    parallel = topology.parallel
    for op in ops:
        if op.family == "barrier":
            continue
        meta = dict(op.metadata)
        is_mega = isinstance(meta.get("megamoe_geometry"), Mapping)
        is_comm = is_mega or op.family in _COLLECTIVE_FAMILIES or float(op.link_bytes or 0.0) > 0.0
        if not is_comm:
            continue
        src_stage = int(meta.get("source_stage", op.stage))
        stage_ranks = tuple(int(r) for r in topology.ranks(replica, src_stage)) if hasattr(topology, "ranks") else ()
        eff_src_rank = source_rank if source_rank is not None else (stage_ranks[0] if stage_ranks else 0)
        if is_mega:
            action, plan = _megamoe_phase_plans(op, meta, topology, replica=replica, stack=stack)
            if action is None:
                continue
        else:
            action = _reshard_for_collective_op(op, meta, parallel, source_rank=eff_src_rank)
            if action is None:
                continue
            plan_meta = _normalize_cp_subaxis_plan_meta(meta, parallel)
            plan = build_band_collective_plan_from_reshard(
                topology, action, replica=replica, stage=src_stage,
                stack=stack, expansion_mode=meta.get("expansion_mode"),
                dtype=op.dtype or None, metadata=plan_meta,
            )
        src_filter = frozenset(stage_ranks) if (scope_to_replica and stage_ranks) else None
        obligations = plan.directed_obligations(source_ranks=src_filter) if plan is not None else None
        resolved_size = plan.resolved_group_size if plan is not None else action.group_size
        receipt = (
            publish_evaluated_transport_receipt(
                obligations,
                op_id=op.op_id,
                replica=int(replica),
                stage=src_stage,
                family=op.family,
                group_axis=action.group_axis,
                group_size=resolved_size,
            )
            if obligations is not None else None
        )
        out[op.op_id] = {
            "op_id": op.op_id,
            "family": op.family,
            "replica": int(replica),
            "stage": src_stage,
            "group_axis": action.group_axis,
            "group_size": resolved_size,
            "reshard": action,
            "plan": plan,
            "lowered": tuple(g.lowered for g in plan.groups) if plan is not None else (),
            "obligations": obligations,
            "receipt": receipt,
        }
    return out


def _slots_from_cache_abi(abi: CacheStateABI) -> tuple[StateSlotRef, ...]:
    """Project one ``CacheStateABI`` 1:1 into typed ``StateSlotRef`` pointer(s)."""
    role = abi.component_role
    if role in _ENGRAM_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "engram_ple_table", abi.scope, abi.native_layer, abi.producer_key, "read"),)
    if role in _INDEX_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "dsa_sparse_index", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _MLA_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "mla_latent_rope", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _SWA_STATE_ROLES or (role in _KV_STATE_ROLES and (abi.window is not None or abi.compression_ratio > 1)):
        return (StateSlotRef(abi.producer_key, "swa_window", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _KV_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "standard_kv", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _RECOVER_STATE_ROLES:
        depth = max(1, int(abi.rollback_slots or abi.checkpoint_slots or 1))
        return (StateSlotRef(abi.producer_key, "recover_ssm_ring", abi.scope, abi.native_layer, abi.producer_key, "commit", depth),)
    slots = [StateSlotRef(abi.producer_key, "linear_conv_recurrent", abi.scope, abi.native_layer, abi.producer_key, "read_write")]
    has_replay_plane = any(plane.plane_id == "replay_records" for plane in abi.planes)
    if abi.rollback_slots > 0 or abi.checkpoint_slots > 0 or has_replay_plane:
        depth = max(1, int(abi.rollback_slots or abi.checkpoint_slots or 1))
        slots.append(StateSlotRef(
            f"{abi.producer_key}.recover_ssm", "recover_ssm_ring", abi.scope,
            abi.native_layer, abi.producer_key, "commit", depth,
        ))
    return tuple(slots)


def _layer_context_maps(
    ops: Sequence[OpSpec],
    metas: dict[str, dict],
    scopes: dict[str, Literal["target", "draft", "vision", "diffusion"]],
    quant_plan: RuntimeQuantPlan,
) -> tuple[set[tuple[str, int]], dict[tuple[str, int], str], set[tuple[str, int]], set[tuple[str, int]]]:
    """Collect structural per-layer MoE, attention-kind, Engram/PLE, and RecoverSSM flags."""
    moe_layers: set[tuple[str, int]] = set()
    attn_style: dict[tuple[str, int], str] = {}
    engram_layers: set[tuple[str, int]] = set()
    recover_layers: set[tuple[str, int]] = set()
    for abi in quant_plan.all_cache_abis():
        lkey = (abi.scope, int(abi.native_layer))
        if abi.component_role in _ENGRAM_STATE_ROLES:
            engram_layers.add(lkey)
        elif abi.component_role in _MLA_STATE_ROLES:
            attn_style.setdefault(lkey, "mla")
        elif abi.component_role in _INDEX_STATE_ROLES:
            attn_style[lkey] = "dsa" if attn_style.get(lkey) in {"mla", "dsa"} else attn_style.get(lkey, "gqa")
        elif abi.component_role in _SWA_STATE_ROLES or (abi.window is not None or abi.compression_ratio > 1):
            attn_style.setdefault(lkey, "swa")
        elif abi.component_role == "recurrent_state":
            attn_style.setdefault(lkey, "kda" if "kda" in abi.recipe_abi_id else "gdn")
    for op in ops:
        if op.layer < 0:
            continue
        meta = metas[op.op_id]
        lkey = (scopes[op.op_id], int(op.layer))
        block = str(meta.get("structure_block") or "")
        if block == "ffn" and (
            op.family in _MOE_SIGNAL_FAMILIES
            or bool(meta.get("expert_slot_weight_kind"))
            or bool(meta.get("routing_basis"))
        ):
            moe_layers.add(lkey)
        if op.family.startswith("engram_") or meta.get("table_id") is not None:
            engram_layers.add(lkey)
        if op.family == "recover_ssm" or bool(meta.get("recover_ssm")):
            recover_layers.add(lkey)
        if op.family in _LINEAR_ATTN_FAMILIES:
            is_kda = op.family == "kda" or str(meta.get("recurrent_attention_kind") or "") == "kda"
            attn_style[lkey] = "kda" if is_kda else attn_style.get(lkey, "gdn")
        elif op.family in _LATENT_ATTN_FAMILIES:
            attn_style[lkey] = "dsa" if op.family in {"dsa", "indexer", "lightning_indexer", "pooled_indexer"} else attn_style.get(lkey, "mla")
        elif op.family == "compressed_attention" or int(meta.get("window") or 0) > 0:
            attn_style.setdefault(lkey, "swa")
    return moe_layers, attn_style, engram_layers, recover_layers


def _classify_op_region(
    op: OpSpec,
    meta: dict,
    *,
    op_scope: Literal["target", "draft", "vision", "diffusion"],
    sibling_key: str,
    moe_layers: set[tuple[str, int]],
    attn_style: dict[tuple[str, int], str],
    engram_layers: set[tuple[str, int]],
) -> tuple[SemanticRegionKind, str, str]:
    """Return ``(region_kind, subgraph_kind, group_tag)`` for one single-source ``OpSpec``."""
    block = str(meta.get("structure_block") or "")
    role = str(meta.get("structure_role") or "")
    lkey = (op_scope, int(op.layer))
    style = attn_style.get(lkey, "gqa")
    is_collective = op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier")

    if op_scope == "vision":
        return ("reshard_collective" if is_collective else "vision_projector", "mm_encoder_projector", "vision")
    if (
        op.family in _SPEC_CONTROL_FAMILIES
        or str(meta.get("recover_ssm_stage") or "") in _SPEC_COMMIT_STAGES
        or bool(meta.get("ngram_speculator"))
    ):
        return "speculative_control", "spec_decode", "spec"
    if op_scope == "diffusion" and op.layer >= 0:
        if is_collective:
            return "reshard_collective", "dit_denoise_block", f"coll:{op.family}"
        if sibling_key and op.family in _LINEAR_PROJ_FAMILIES and role != "residual":
            return "linear_projection", "dit_denoise_block", sibling_key
        return "dit_denoise", "dit_denoise_block", block or "dit"
    if op.layer < 0:
        if is_collective:
            sub = "lm_head_sampler" if block == "logits" or "logits" in op.op_id else "vocab_parallel_embedding"
            return "reshard_collective", sub, f"coll:{op.family}"
        if op.family == "embedding":
            return "embedding_table", "vocab_parallel_embedding", "embed"
        if op.family in {"logits", "sampling", "tensor_select"}:
            return "embedding_table", "lm_head_sampler", "lm_head"
        return "norm_residual", "layernorm", "boundary"
    if op.family.startswith("engram_") or meta.get("table_id") is not None or (not block and lkey in engram_layers):
        return "embedding_table", "per_layer_embedding", "engram_ple"
    if block == "ffn" and lkey in moe_layers:
        if role == "residual" or op.family in _NORM_RESIDUAL_FAMILIES:
            sub = "hyper_connection" if op.family == "mhc" else ("attn_residual" if op.family == "attn_res_prefix" else "layernorm")
            return "norm_residual", sub, "ffn_norm"
        return "moe_block", "routed_experts", "moe"
    if is_collective:
        sub = "mlp" if block == "ffn" else ("kda_linear_attn" if style == "kda" else ("gdn_linear_attn" if style == "gdn" else "gqa_attention"))
        return "reshard_collective", sub, f"coll:{op.family}"
    if role == "residual" or op.family in _NORM_RESIDUAL_FAMILIES:
        sub = "hyper_connection" if op.family == "mhc" else ("attn_residual" if op.family == "attn_res_prefix" else "layernorm")
        return "norm_residual", sub, block or "norm"
    if op.family in _LINEAR_ATTN_FAMILIES or (block == "attention" and style in {"gdn", "kda"} and op.family not in _LINEAR_PROJ_FAMILIES and op.family != "quantize"):
        return "linear_attention", ("kda_linear_attn" if style == "kda" else "gdn_linear_attn"), "linear_attn"
    if op.family in _LATENT_ATTN_FAMILIES or (op.family in _SOFTMAX_ATTN_FAMILIES and style in {"mla", "dsa"}):
        return "latent_attention", ("dsa_attention" if style == "dsa" else "mla_attention"), "latent_attn"
    if op.family in _SOFTMAX_ATTN_FAMILIES:
        return "softmax_attention", ("swa_attention" if style == "swa" else "gqa_attention"), "softmax_attn"
    if op.family in _LINEAR_PROJ_FAMILIES:
        sub = "mlp" if block == "ffn" else (
            "mla_attention" if style in {"mla", "dsa"} else
            "kda_linear_attn" if style == "kda" else
            "gdn_linear_attn" if style == "gdn" else "gqa_attention"
        )
        return "linear_projection", sub, sibling_key or f"{block}:{op.family}"
    return "norm_residual", ("mlp" if block == "ffn" else "layernorm"), block or "elem"


def _topological_ops(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    """Preserve emission order when already topological; otherwise stable topo-sort."""
    by_id = {op.op_id: op for op in ops}
    seen: set[str] = set()
    already_topo = True
    for op in ops:
        if any(dep in by_id and dep not in seen for dep in op.deps):
            already_topo = False
            break
        seen.add(op.op_id)
    if already_topo:
        return tuple(ops)
    indeg = {op.op_id: sum(1 for dep in op.deps if dep in by_id) for op in ops}
    succs: dict[str, list[str]] = {op.op_id: [] for op in ops}
    for op in ops:
        for dep in op.deps:
            if dep in succs:
                succs[dep].append(op.op_id)
    ready = [op.op_id for op in ops if indeg[op.op_id] == 0]
    ordered: list[OpSpec] = []
    idx = 0
    while idx < len(ready):
        cur = ready[idx]
        idx += 1
        ordered.append(by_id[cur])
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(ordered) == len(ops):
        return tuple(ordered)
    present = {op.op_id for op in ordered}
    return tuple(ordered) + tuple(op for op in ops if op.op_id not in present)


def _attach_state_slots(
    draft_regions: list[dict],
    *,
    ops: Sequence[OpSpec],
    metas: dict[str, dict],
    scopes: dict[str, Literal["target", "draft", "vision", "diffusion"]],
    quant_plan: RuntimeQuantPlan,
    stack_id: str,
    default_scope: Literal["target", "draft", "vision", "diffusion"],
    recover_layers: set[tuple[str, int]],
) -> None:
    """Bind ``StateSlotRef``s 1:1 from ``RuntimeQuantPlan`` or stateless DiT layer states."""
    by_scope_layer: dict[tuple[str, int], list[dict]] = {}
    for entry in draft_regions:
        if entry["layer"] >= 0:
            by_scope_layer.setdefault((entry["scope"], entry["layer"]), []).append(entry)
    seen_slot_ids: set[str] = set()

    def _place_slot(slot: StateSlotRef) -> None:
        if slot.slot_id in seen_slot_ids:
            return
        candidates = by_scope_layer.get((slot.scope, slot.native_layer), ())
        if not candidates:
            return
        preferred = _SLOT_PREFERRED_REGIONS.get(slot.kind, ())
        target_reg = next(
            (reg for pref in preferred for reg in candidates if reg["kind"] == pref),
            candidates[0],
        )
        target_reg["state_slots"].append(slot)
        seen_slot_ids.add(slot.slot_id)

    is_diffusion = stack_id == "diffusion-native" or default_scope == "diffusion"
    if is_diffusion:
        for (reg_scope, layer_idx) in sorted(by_scope_layer):
            if reg_scope == "diffusion":
                _place_slot(StateSlotRef(
                    slot_id=f"diffusion.l{layer_idx}.stateless_dit",
                    kind="stateless_dit", scope="diffusion",
                    native_layer=layer_idx, cache_producer_key="",
                    state_action="none", rollback_depth=0,
                ))
        return
    for abi in quant_plan.all_cache_abis():
        for slot in _slots_from_cache_abi(abi):
            _place_slot(slot)
    for lkey in sorted(recover_layers):
        slot_scope, layer_idx = lkey
        if slot_scope not in {"target", "draft"}:
            continue
        already = any(
            s.kind == "recover_ssm_ring"
            for reg in by_scope_layer.get(lkey, ())
            for s in reg["state_slots"]
        )
        if not already:
            prod_key = f"{slot_scope}.l{layer_idx}.recurrent_state"
            _place_slot(StateSlotRef(
                slot_id=f"{prod_key}.recover_ssm",
                kind="recover_ssm_ring", scope=slot_scope,  # type: ignore[arg-type]
                native_layer=layer_idx, cache_producer_key=prod_key,
                state_action="commit", rollback_depth=1,
            ))


def build_semantic_regions(
    ops: Sequence[OpSpec],
    *,
    parallel: ParallelSpec,
    quant_plan: RuntimeQuantPlan,
    stack_id: str = "",
    scope: Literal["target", "draft", "vision", "diffusion"] = "target",
    source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Project already-emitted ``OpSpec``s into acyclic single-source ``SemanticRegion``s.

    Never recomputes FLOPs or memory bytes: every region is a thin structural
    boundary over existing ``OpSpec.op_id``s, ``RuntimeQuantPlan`` ``CacheStateABI``
    pointers, sibling projection keys, 6-phase MoE tags, and ``derive_reshard`` actions.
    """
    if not isinstance(quant_plan, RuntimeQuantPlan):
        raise ModelingError(f"semantic_regions_quant_plan_required:{type(quant_plan).__name__}")
    if not ops:
        return ()
    from mindie_agent.sim.prediction.frontend.body import derive_sibling_group_keys
    from mindie_agent.sim.prediction.sharding.ffn_rules import derive_moe_phase_op_ids

    ordered = _topological_ops(ops)
    eff_scope: Literal["target", "draft", "vision", "diffusion"] = (
        "diffusion" if stack_id == "diffusion-native" else scope
    )
    metas = {op.op_id: dict(op.metadata) for op in ordered}
    scopes = {op.op_id: _op_scope(op, metas[op.op_id], default_scope=eff_scope) for op in ordered}
    sibling_keys = derive_sibling_group_keys(ordered)
    moe_layers, attn_style, engram_layers, recover_layers = _layer_context_maps(
        ordered, metas, scopes, quant_plan,
    )
    draft_regions: list[dict] = []
    op_to_reg: dict[str, int] = {}
    ancestors: list[set[int]] = []
    latest_by_key: dict[tuple, int] = {}
    for op in ordered:
        meta = metas[op.op_id]
        op_sc = scopes[op.op_id]
        sib_key = sibling_keys.get(op.op_id, "")
        kind, sub_kind, gtag = _classify_op_region(
            op, meta, op_scope=op_sc, sibling_key=sib_key,
            moe_layers=moe_layers, attn_style=attn_style, engram_layers=engram_layers,
        )
        pkey = (op_sc, int(op.stage), int(op.layer), kind, sub_kind, gtag)
        dep_regs = {op_to_reg[d] for d in op.deps if d in op_to_reg}
        cand = latest_by_key.get(pkey)
        if cand is not None and not any(cand in ancestors[dr] for dr in dep_regs if dr != cand):
            draft_regions[cand]["ops"].append(op)
            if sib_key and not draft_regions[cand]["sibling_group_key"]:
                draft_regions[cand]["sibling_group_key"] = sib_key
            op_to_reg[op.op_id] = cand
            added = {a for dr in dep_regs if dr != cand for a in ancestors[dr]} - ancestors[cand]
            if added:
                for anc_set in ancestors:
                    if cand in anc_set:
                        anc_set.update(added)
        else:
            r_idx = len(draft_regions)
            draft_regions.append({
                "scope": op_sc,
                "stage": max(0, int(op.stage)),
                "layer": int(op.layer),
                "kind": kind,
                "subgraph_kind": sub_kind,
                "sibling_group_key": sib_key if kind == "linear_projection" else "",
                "ops": [op],
                "state_slots": [],
            })
            op_to_reg[op.op_id] = r_idx
            new_anc = {r_idx}
            for dr in dep_regs:
                new_anc.update(ancestors[dr])
            ancestors.append(new_anc)
            latest_by_key[pkey] = r_idx

    _attach_state_slots(
        draft_regions, ops=ordered, metas=metas, scopes=scopes,
        quant_plan=quant_plan, stack_id=stack_id, default_scope=eff_scope,
        recover_layers=recover_layers,
    )
    all_consumed = {dep for op in ordered for dep in op.deps}
    external_consumers: dict[str, bool] = {}
    for op in ordered:
        r_idx = op_to_reg[op.op_id]
        for dep in op.deps:
            if dep in op_to_reg and op_to_reg[dep] != r_idx:
                external_consumers[dep] = True

    regions: list[SemanticRegion] = []
    for idx, entry in enumerate(draft_regions):
        r_ops: list[OpSpec] = entry["ops"]
        op_ids = tuple(op.op_id for op in r_ops)
        op_id_set = set(op_ids)
        entry_ids = tuple(dict.fromkeys(
            dep for op in r_ops for dep in op.deps if dep not in op_id_set
        ))
        exit_ids = tuple(dict.fromkeys(
            op.op_id for op in r_ops
            if op.op_id in external_consumers or op.op_id not in all_consumed
        )) or (op_ids[-1],)
        reshards: list[ReshardAction] = []
        for op in r_ops:
            if op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier"):
                action = _reshard_for_collective_op(op, metas[op.op_id], parallel, source_rank=source_rank)
                if action is not None and action.irreducible:
                    reshards.append(action)
        moe_phases = derive_moe_phase_op_ids(r_ops) if entry["kind"] == "moe_block" else ()
        layer_tag = f"l{entry['layer']}" if entry["layer"] >= 0 else "boundary"
        regions.append(SemanticRegion(
            region_id=f"{entry['scope']}:s{entry['stage']}.{layer_tag}.{entry['kind']}#{idx}",
            kind=entry["kind"],
            subgraph_kind=entry["subgraph_kind"],
            scope=entry["scope"],
            stage=entry["stage"],
            layer=entry["layer"],
            op_ids=op_ids,
            entry_op_ids=entry_ids,
            exit_op_ids=exit_ids,
            sibling_group_key=entry["sibling_group_key"],
            state_slots=tuple(entry["state_slots"]),
            irreducible_reshards=tuple(reshards),
            moe_phase_op_ids=moe_phases,
        ))
    return tuple(regions)


def _iter_mask_bits(mask: int) -> list[int]:
    """Return set bit indices of ``mask`` in strictly ascending order."""
    indices: list[int] = []
    while mask:
        lsb = mask & -mask
        indices.append(lsb.bit_length() - 1)
        mask ^= lsb
    return indices


def _reattach_region_reachability(
    ordered: Sequence[OpSpec],
    succs: Mapping[str, list[str]],
    op_to_reg: Mapping[str, int],
    n_regs: int,
) -> tuple[dict[str, int], dict[str, int], list[int]]:
    """Compute bitmask op-level ancestor/descendant regions and transitive region ancestors."""
    op_anc: dict[str, int] = {}
    for op in ordered:
        anc = 0
        for dep in op.deps:
            reg = op_to_reg.get(dep)
            if reg is not None:
                anc |= 1 << reg
            dep_anc = op_anc.get(dep)
            if dep_anc:
                anc |= dep_anc
        op_anc[op.op_id] = anc
    op_desc: dict[str, int] = {}
    for op in reversed(ordered):
        desc = 0
        for nxt in succs.get(op.op_id, ()):
            reg = op_to_reg.get(nxt)
            if reg is not None:
                desc |= 1 << reg
            nxt_desc = op_desc.get(nxt)
            if nxt_desc:
                desc |= nxt_desc
        op_desc[op.op_id] = desc
    reg_preds: list[int] = [0] * n_regs
    for op in ordered:
        r_idx = op_to_reg.get(op.op_id)
        if r_idx is not None:
            reg_preds[r_idx] |= op_anc[op.op_id] & ~(1 << r_idx)
    reg_anc: list[int] = [0] * n_regs
    for idx in range(n_regs):
        anc_mask = 1 << idx
        frontier = reg_preds[idx] & ~anc_mask
        while frontier:
            anc_mask |= frontier
            next_frontier = 0
            m = frontier
            while m:
                lsb = m & -m
                cur = lsb.bit_length() - 1
                m ^= lsb
                if cur < idx:
                    anc_mask |= reg_anc[cur]
                else:
                    next_frontier |= reg_preds[cur]
            frontier = next_frontier & ~anc_mask
        reg_anc[idx] = anc_mask
    return op_anc, op_desc, reg_anc


def _reattach_candidate_regions(
    op: OpSpec,
    kept_pairs: Sequence[tuple[SemanticRegion, list[str]]],
    removed_to_kept: Mapping[str, int],
    dep_regs: set[int],
    succ_regs: set[int],
    in_regs: int,
    out_regs: int,
) -> list[int]:
    """Rank enclosing candidate regions for one newly inserted op."""
    stage = max(0, int(op.stage))
    layer = int(op.layer)
    meta = dict(op.metadata)
    is_coll = op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier")
    want_kind: SemanticRegionKind = "reshard_collective" if is_coll else "norm_residual"
    ordered_cands: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if 0 <= idx < len(kept_pairs) and idx not in seen:
            seen.add(idx)
            ordered_cands.append(idx)

    for idx in _iter_mask_bits(in_regs & out_regs):
        _add(idx)
    for key in ("fused_from", "absorbed_source_ops"):
        for src_id in (meta.get(key) or ()):
            if src_id in removed_to_kept:
                r_idx = removed_to_kept[src_id]
                reg = kept_pairs[r_idx][0]
                if reg.stage == stage and reg.layer == layer:
                    _add(r_idx)
    same_layer_neighbors = [
        idx for idx in (*sorted(dep_regs), *sorted(succ_regs))
        if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer
    ]
    for idx in same_layer_neighbors:
        if kept_pairs[idx][0].kind == want_kind:
            _add(idx)
    for idx in sorted(dep_regs):
        if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer:
            _add(idx)
    for idx in sorted(succ_regs):
        if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer:
            _add(idx)
    for idx in range(len(kept_pairs) - 1, -1, -1):
        reg = kept_pairs[idx][0]
        if reg.stage == stage and reg.layer == layer:
            _add(idx)
    return ordered_cands


def _can_attach_acyclic(
    cand: int,
    in_regs: int,
    out_regs: int,
    reg_anc: Sequence[int],
) -> bool:
    cand_bit = 1 << cand
    other_in = in_regs & ~cand_bit
    other_out = out_regs & ~cand_bit
    if other_in & other_out:
        return False
    if reg_anc[cand] & other_out:
        return False
    forbidden = cand_bit | other_out
    m = other_in
    while m:
        lsb = m & -m
        r_in = lsb.bit_length() - 1
        m ^= lsb
        if reg_anc[r_in] & forbidden:
            return False
    return True


def _attach_new_ops_acyclic(
    kept_pairs: list[tuple[SemanticRegion, list[str]]],
    op_to_reg: dict[str, int],
    removed_to_kept: Mapping[str, int],
    ordered: Sequence[OpSpec],
    new_ops: Sequence[OpSpec],
    default_scope: Literal["target", "draft", "vision", "diffusion"],
) -> None:
    """Attach newly inserted lowering ops into enclosing acyclic regions (or standalone ones)."""
    succs: dict[str, list[str]] = {op.op_id: [] for op in ordered}
    for op in ordered:
        for dep in op.deps:
            if dep in succs:
                succs[dep].append(op.op_id)
    op_anc, op_desc, reg_anc = _reattach_region_reachability(
        ordered, succs, op_to_reg, len(kept_pairs),
    )
    unattached = {op.op_id for op in new_ops}
    used_ids = {reg.region_id for reg, _ in kept_pairs}
    for op in new_ops:
        in_regs = op_anc[op.op_id]
        out_regs = op_desc[op.op_id]
        dep_regs = {op_to_reg[d] for d in op.deps if d in op_to_reg}
        succ_regs = {op_to_reg[s] for s in succs[op.op_id] if s in op_to_reg}
        chosen: int | None = None
        for cand in _reattach_candidate_regions(
            op, kept_pairs, removed_to_kept, dep_regs, succ_regs, in_regs, out_regs,
        ):
            if _can_attach_acyclic(cand, in_regs, out_regs, reg_anc):
                chosen = cand
                break
        if chosen is None:
            chosen = len(kept_pairs)
            is_coll = op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier")
            r_kind: SemanticRegionKind = "reshard_collective" if is_coll else "norm_residual"
            stage = max(0, int(op.stage))
            layer_tag = f"l{int(op.layer)}" if int(op.layer) >= 0 else "boundary"
            rid = f"{default_scope}:s{stage}.{layer_tag}.{r_kind}#reattach_{chosen}"
            while rid in used_ids:
                rid += "_x"
            used_ids.add(rid)
            kept_pairs.append((
                SemanticRegion(
                    region_id=rid,
                    kind=r_kind,
                    subgraph_kind="layernorm",
                    scope=default_scope,
                    stage=stage,
                    layer=int(op.layer),
                    op_ids=(op.op_id,),
                    entry_op_ids=(),
                    exit_op_ids=(op.op_id,),
                ),
                [],
            ))
            reg_anc.append(1 << chosen)
        kept_pairs[chosen][1].append(op.op_id)
        op_to_reg[op.op_id] = chosen
        unattached.discard(op.op_id)
        chosen_bit = 1 << chosen
        chosen_anc = reg_anc[chosen]
        m = in_regs & ~chosen_bit
        while m:
            lsb = m & -m
            r_in = lsb.bit_length() - 1
            m ^= lsb
            chosen_anc |= reg_anc[r_in]
        reg_anc[chosen] = chosen_anc
        trigger = out_regs | chosen_bit
        for r_idx in range(len(reg_anc)):
            if reg_anc[r_idx] & trigger:
                reg_anc[r_idx] |= chosen_anc
        stack = [nxt for nxt in succs[op.op_id] if nxt in unattached]
        visited: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            op_anc[cur] |= chosen_bit
            stack.extend(nxt for nxt in succs[cur] if nxt in unattached and nxt not in visited)


def _reattach_semantic_regions(
    regions: tuple[SemanticRegion, ...],
    ops: tuple[OpSpec, ...],
    *,
    parallel: ParallelSpec | None = None,
    source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Keep region ``op_ids``, boundaries, and bound reshards 1:1 grounded after lowering/attachment."""
    if not regions:
        return ()
    present = {op.op_id for op in ops}
    region_ids = {oid for r in regions for oid in r.op_ids}
    if region_ids == present and parallel is None:
        return regions
    if region_ids == present and parallel is not None:
        op_by_id = {op.op_id: op for op in ops}
        updated: list[SemanticRegion] = []
        changed = False
        for reg in regions:
            unbound = [action for action in reg.irreducible_reshards if not action.op_id]
            recomputed: list[ReshardAction] = list(unbound)
            for oid in reg.op_ids:
                op = op_by_id[oid]
                if op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier"):
                    action = _reshard_for_collective_op(op, dict(op.metadata), parallel, source_rank=source_rank)
                    if action is not None and action.irreducible:
                        recomputed.append(action)
            next_reshards = tuple(recomputed)
            if next_reshards != reg.irreducible_reshards:
                changed = True
                updated.append(replace(reg, irreducible_reshards=next_reshards))
            else:
                updated.append(reg)
        return tuple(updated) if changed else regions
    ordered = _topological_ops(ops)
    op_by_id = {op.op_id: op for op in ordered}
    order_index = {op.op_id: idx for idx, op in enumerate(ordered)}
    kept_pairs: list[tuple[SemanticRegion, list[str]]] = []
    op_to_reg: dict[str, int] = {}
    removed_to_kept: dict[str, int] = {}
    for reg in regions:
        surviving = [oid for oid in reg.op_ids if oid in present]
        if not surviving:
            continue
        r_idx = len(kept_pairs)
        kept_pairs.append((reg, surviving))
        for oid in surviving:
            op_to_reg[oid] = r_idx
        for oid in reg.op_ids:
            if oid not in present:
                removed_to_kept[oid] = r_idx
    new_ops = [op for op in ordered if op.op_id not in op_to_reg]
    if new_ops:
        default_scope = regions[0].scope
        _attach_new_ops_acyclic(
            kept_pairs, op_to_reg, removed_to_kept, ordered, new_ops, default_scope,
        )
    all_consumed = {dep for op in ordered for dep in op.deps}
    ext_used = {
        dep for op in ordered
        for dep in op.deps
        if dep in op_to_reg and op_to_reg[dep] != op_to_reg.get(op.op_id)
    }
    rebuilt: list[SemanticRegion] = []
    for reg, member_list in kept_pairs:
        surviving = tuple(sorted(dict.fromkeys(member_list), key=order_index.__getitem__))
        s_set = set(surviving)
        entry_ids = tuple(dict.fromkeys(
            dep for oid in surviving for dep in op_by_id[oid].deps if dep not in s_set
        ))
        exit_ids = tuple(dict.fromkeys(
            oid for oid in surviving if oid in ext_used or oid not in all_consumed
        )) or (surviving[-1],)
        moe_phases = tuple(
            (phase, tuple(oid for oid in oids if oid in s_set))
            for phase, oids in reg.moe_phase_op_ids
        )
        moe_phases = tuple((phase, oids) for phase, oids in moe_phases if oids)
        if parallel is not None:
            reshards: list[ReshardAction] = [
                action for action in reg.irreducible_reshards if not action.op_id
            ]
            for oid in surviving:
                op = op_by_id[oid]
                if op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier"):
                    action = _reshard_for_collective_op(op, dict(op.metadata), parallel, source_rank=source_rank)
                    if action is not None and action.irreducible:
                        reshards.append(action)
        else:
            reshards = [
                action for action in reg.irreducible_reshards
                if (not action.op_id) or (action.op_id in s_set)
            ]
        rebuilt.append(replace(
            reg,
            op_ids=surviving,
            entry_op_ids=entry_ids,
            exit_op_ids=exit_ids,
            irreducible_reshards=tuple(reshards),
            moe_phase_op_ids=moe_phases,
        ))
    return tuple(rebuilt)


def _declared_format(op, *keys):
    """Read this operator's own representation; never inherit model dtype."""
    metadata = dict(op.metadata)
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _ports_for_work(work):
    """Typed boundary ports for one executable model program.

    A barrier has readiness but no tensor payload: it gets an event port only.
    A tensor port uses that boundary's declared input/output format. If the
    operator does not declare one, the port keeps an empty dtype explicitly
    rather than substituting the model activation dtype.
    """
    consumed = {dep for op in work.ops for dep in op.deps}
    tensor_in, tensor_out, state_out = [], [], []
    event_in, event_out = [], []
    for op in work.ops:
        payload = op.family != "barrier"
        input_dtype = _declared_format(op, "input_format", "activation_format")
        output_dtype = _declared_format(op, "output_format", "output_dtype")
        if not op.deps:
            if payload:
                tensor_in.append(TensorPortSpec(
                    name="input." + op.op_id, direction="in",
                    representation=op.recipe or op.family, dtype=input_dtype,
                    scope="cohort", readiness="external"))
            event_in.append(EventPortSpec(
                name="ready." + op.op_id, direction="in", event="ready",
                scope="cohort", readiness="external"))
        if op.op_id not in consumed and op.family not in {
                "barrier", "sampling", "acceptance", "token_commit"}:
            tensor_out.append(TensorPortSpec(
                name="output." + op.op_id, direction="out",
                representation=op.recipe or op.family, dtype=output_dtype,
                scope="request", readiness="producer_complete"))
            event_out.append(EventPortSpec(
                name="complete." + op.op_id, direction="out", event="complete",
                scope="request", readiness="producer_complete"))
        if op.family == "token_commit":
            event_out.append(EventPortSpec(
                name="commit." + op.op_id, direction="out", event="commit",
                scope="request", readiness="producer_complete"))
        elif op.family in {"sampling", "acceptance"}:
            event_out.append(EventPortSpec(
                name=("sample." if op.family == "sampling" else "accept.") + op.op_id,
                direction="out", event="complete", scope="request",
                readiness="producer_complete"))
    if any(op.family == "token_commit" for op in work.ops):
        state_out.append(StatePortSpec(
            name="state.token_committed", direction="out",
            representation="token_position", scope="request",
            readiness="producer_complete"))
    return PortSet(
        tensor_in=tuple(tensor_in), tensor_out=tuple(tensor_out),
        state_out=tuple(state_out), event_in=tuple(event_in),
        event_out=tuple(event_out),
    )


def _elem_bits_for_dtype(raw: object, default_bits: int = _DEFAULT_OPERAND_BITS) -> int:
    tok = str(raw or "").strip().lower().replace("-", "_")
    if not tok:
        return default_bits
    if tok in _COMPOSITE_MX_PAYLOAD_BITS:
        return _COMPOSITE_MX_PAYLOAD_BITS[tok]
    try:
        bits = Fraction(str(float(dtype_bytes(tok)))) * _BITS_PER_BYTE
        if bits.denominator == 1 and bits.numerator >= 1:
            return bits.numerator
    except ModelingError:
        pass
    return default_bits


def _merge_half_open_intervals(intervals: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    valid = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not valid:
        return ()
    merged: list[tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _byte_intervals_for_2d_view(
    shape: tuple[int, int],
    strides: tuple[int, int],
    offset: int,
    elem_bits: int,
) -> tuple[tuple[int, int], ...]:
    """Compute exact sorted half-open byte intervals addressed by an affine 2D tensor view."""
    u, k = int(shape[0]), int(shape[1])
    if u <= 0 or k <= 0 or elem_bits <= 0:
        return ()
    s_o, s_k = int(strides[0]), int(strides[1])
    off = int(offset)
    if s_o == 0 and s_k == 0:
        lo_b = (off * elem_bits) // _BITS_PER_BYTE
        hi_b = ((off + 1) * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
        return ((lo_b, hi_b),) if lo_b >= 0 and hi_b > lo_b else ()
    if (
        (s_o == k and s_k == 1)
        or (s_k == u and s_o == 1)
        or (u == 1 and s_k == 1)
        or (k == 1 and s_o == 1)
    ):
        lo_b = (off * elem_bits) // _BITS_PER_BYTE
        hi_b = ((off + u * k) * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
        return ((lo_b, hi_b),) if lo_b >= 0 and hi_b > lo_b else ()
    if s_k == 1 and s_o >= 0 and u <= _MAX_EXPLICIT_STRIDE_ROWS:
        rows = [
            (
                ((off + idx * s_o) * elem_bits) // _BITS_PER_BYTE,
                (((off + idx * s_o + k) * elem_bits) + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE,
            )
            for idx in range(u)
        ]
        return _merge_half_open_intervals(rows)
    corners = (
        off,
        off + (u - 1) * s_o,
        off + (k - 1) * s_k,
        off + (u - 1) * s_o + (k - 1) * s_k,
    )
    lo_el = min(corners)
    hi_el = max(corners) + 1
    if lo_el < 0:
        return ()
    return (((lo_el * elem_bits) // _BITS_PER_BYTE, (hi_el * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE),)


def _chase_value_alias(
    value: Mapping[str, Any],
    outputs_by_id: Mapping[str, tuple[dict[str, Any], ...]],
) -> tuple[Mapping[str, Any], int]:
    """Chase ``alias_of`` links to the canonical materialized backing descriptor."""
    cur = value
    total_offset = int((cur.get("layout") or {}).get("offset", 0) or 0) if isinstance(cur.get("layout"), Mapping) else 0
    seen: set[str] = set()
    while True:
        alias = str(cur.get("alias_of") or "").strip()
        if not alias or alias in seen:
            break
        seen.add(alias)
        target_prod, _, target_out = alias.partition(".")
        candidates = outputs_by_id.get(target_prod) or outputs_by_id.get(alias) or ()
        if not candidates:
            break
        nxt = next(
            (cand for cand in candidates if target_out and str(cand.get("output") or "") == target_out),
            candidates[0],
        )
        nxt_layout = nxt.get("layout")
        if isinstance(nxt_layout, Mapping):
            total_offset += int(nxt_layout.get("offset", 0) or 0)
        cur = nxt
    return cur, max(0, total_offset)


def _normalize_explicit_byte_intervals(raw: Any) -> tuple[tuple[int, int], ...] | None:
    if not isinstance(raw, (tuple, list)) or not raw:
        return None
    pairs: list[tuple[int, int]] = []
    for item in raw:
        if not isinstance(item, (tuple, list)) or len(item) != _PAIR_LEN:
            return None
        lo, hi = item[0], item[1]
        if type(lo) is not int or type(hi) is not int or lo < 0 or hi <= lo:
            return None
        pairs.append((lo, hi))
    return _merge_half_open_intervals(pairs)


def _bind_explicit_contraction_port(
    port: Mapping[str, Any],
    *,
    role: Literal["a", "b"],
    expected_shape: tuple[int, int],
    default_dtype: str,
    outputs_by_id: Mapping[str, tuple[dict[str, Any], ...]],
) -> dict[str, object]:
    """Bind one explicitly declared contraction port without fabricating unproven backings."""
    raw_alloc = str(port.get("allocation_id") or port.get("storage") or "").strip()
    raw_prod = str(port.get("producer") or "").strip()
    raw_port_name = str(port.get("port") or port.get("output") or port.get("name") or "").strip()
    raw_ver = port.get("version", port.get("state_version", 0))
    version = raw_ver if type(raw_ver) is int and raw_ver >= 0 else 0
    dtype = str(port.get("dtype") or default_dtype or "bf16").strip().lower()
    elem_bits = _elem_bits_for_dtype(dtype)
    raw_shape = port.get("shape")
    shape_2d: tuple[int, int] = (
        (int(raw_shape[0]), int(raw_shape[1]))
        if isinstance(raw_shape, (tuple, list)) and len(raw_shape) == _MATRIX_2D_RANK
        and all(type(d) is int and d > 0 for d in raw_shape)
        else expected_shape
    )
    raw_strides = port.get("strides")
    explicit_strides: tuple[int, int] | None = (
        (int(raw_strides[0]), int(raw_strides[1]))
        if isinstance(raw_strides, (tuple, list)) and len(raw_strides) == _MATRIX_2D_RANK
        and all(type(s) is int for s in raw_strides)
        else None
    )
    raw_off = port.get("offset", 0)
    offset = raw_off if type(raw_off) is int and raw_off >= 0 else 0
    layout_kind = str(port.get("layout_kind") or "strided").strip().lower() or "strided"
    alloc_id = raw_alloc
    backing_kind = "explicit_allocation" if raw_alloc else ""
    if not alloc_id and raw_prod and raw_prod in outputs_by_id:
        candidates = outputs_by_id[raw_prod]
        matched = next(
            (cand for cand in candidates if raw_port_name and str(cand.get("output") or "") == raw_port_name),
            candidates[0],
        )
        root, chased_off = _chase_value_alias(matched, outputs_by_id)
        root_storage = str(root.get("storage") or "").strip()
        root_prod = str(root.get("producer") or raw_prod).strip()
        root_out = str(root.get("output") or raw_port_name or "out").strip()
        alloc_id = root_storage or f"act:{root_prod}:{root_out}"
        backing_kind = "activation_producer"
        offset += chased_off
        if explicit_strides is None and isinstance(matched.get("layout"), Mapping):
            m_strides = matched["layout"].get("strides")
            if isinstance(m_strides, (tuple, list)) and len(m_strides) == _MATRIX_2D_RANK:
                explicit_strides = (int(m_strides[0]), int(m_strides[1]))
        if root.get("state_version") is not None and type(root.get("state_version")) is int:
            version = max(0, int(root["state_version"]))
    eff_strides = explicit_strides if explicit_strides is not None else (
        (shape_2d[1], 1) if (layout_kind == "strided" and not port.get("broadcast")) else ()
    )
    explicit_intervals = _normalize_explicit_byte_intervals(port.get("byte_intervals"))
    if explicit_intervals is not None:
        byte_intervals = explicit_intervals
    elif len(eff_strides) == _MATRIX_2D_RANK:
        byte_intervals = _byte_intervals_for_2d_view(shape_2d, eff_strides, offset, elem_bits)
    else:
        span_b = (shape_2d[0] * shape_2d[1] * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
        base_b = (offset * elem_bits) // _BITS_PER_BYTE
        byte_intervals = ((base_b, base_b + span_b),) if span_b > 0 else ()
    tv_strides = eff_strides if len(eff_strides) == _MATRIX_2D_RANK else (shape_2d[1], 1)
    tv = TensorValue(
        producer=raw_prod,
        dtype=dtype or "bf16",
        layout=TensorLayout(shape_2d, tv_strides, offset, shape_2d),
        output=raw_port_name or role,
        layout_kind=layout_kind,
        storage=alloc_id,
        state_version=version,
    )
    return {
        "role": role,
        "allocation_id": alloc_id,
        "version": version,
        "shape": shape_2d,
        "strides": eff_strides,
        "offset": offset,
        "dtype": dtype,
        "elem_bits": elem_bits,
        "layout_kind": layout_kind,
        "byte_intervals": byte_intervals,
        "tensor_value": tv,
        "backing_kind": backing_kind,
        "k_injective_map": bool(port.get("k_injective_map", False)) if layout_kind != "strided" else False,
        "broadcast": bool(port.get("broadcast", False)),
        "producer": raw_prod,
        "port": raw_port_name or role,
    }


def _classify_weight_layout(
    raw_layout: str,
    *,
    wt_dtype: str,
    n: int,
    k: int,
    bits_b: int,
    weight_bytes: float,
) -> tuple[str, tuple[int, ...], tuple[int, int] | None, bool]:
    """Return ``(layout_kind, strides, block_shape, k_injective_map)`` for placed checkpoint weights."""
    has_full_bytes = weight_bytes * _BITS_PER_BYTE >= n * k * bits_b
    tok = str(raw_layout or "").strip().lower().replace("-", "_")
    wt_tok = str(wt_dtype or "").strip().lower().replace("-", "_")
    if tok in _KNOWN_STRIDED_LAYOUTS and wt_tok not in _KNOWN_PACKED_SUBBYTE_LAYOUTS:
        return "strided", (k, 1), None, has_full_bytes
    if any(tok.startswith(prefix) for prefix in _KNOWN_NZ_LAYOUT_PREFIXES):
        c0 = _FRACTAL_NZ_C0_BY_BITS.get(bits_b, _FRACTAL_NZ_M0)
        if "_c0_" in tok:
            tail = tok.rsplit("_c0_", 1)[-1]
            if tail.isdigit() and int(tail) > 0:
                c0 = int(tail)
        return "fractal_nz", (), (_FRACTAL_NZ_M0, c0), has_full_bytes
    if tok in _KNOWN_PACKED_SUBBYTE_LAYOUTS or wt_tok in _KNOWN_PACKED_SUBBYTE_LAYOUTS:
        return "packed_subbyte", (k, 1), None, has_full_bytes
    return (tok or "opaque"), (), None, False


def _bind_activation_from_producer(
    op: OpSpec,
    *,
    m: int,
    k: int,
    act_dtype: str,
    ops_by_id: Mapping[str, OpSpec],
    outputs_by_id: Mapping[str, tuple[dict[str, Any], ...]],
) -> dict[str, object] | None:
    """Resolve contraction operand A from an actual upstream materialized producer ``TensorValue``."""
    from mindie_agent.sim.prediction.values.uses import producer_input_values

    in_vals = producer_input_values(op, outputs_by_id=outputs_by_id)
    act_val = next((v for v in in_vals if v.get("role") == "activation"), None)
    if act_val is None:
        return None
    prod_id = str(act_val.get("producer") or "").strip()
    if not prod_id or prod_id not in ops_by_id:
        return None
    root, chased_off = _chase_value_alias(act_val, outputs_by_id)
    root_storage = str(root.get("storage") or "").strip()
    root_prod = str(root.get("producer") or prod_id).strip()
    root_out = str(root.get("output") or act_val.get("output") or "output").strip()
    alloc_id = root_storage or f"act:{root_prod}:{root_out}"
    ver_raw = root.get("state_version")
    version = int(ver_raw) if (type(ver_raw) is int and ver_raw >= 0) else 0
    dtype = str(act_val.get("dtype") or act_dtype or "bf16").strip().lower()
    elem_bits = _elem_bits_for_dtype(dtype)
    layout_dict = act_val.get("layout") if isinstance(act_val.get("layout"), Mapping) else {}
    raw_strides = layout_dict.get("strides")
    layout_kind = str(act_val.get("layout_kind") or "strided").strip().lower() or "strided"
    if (
        isinstance(raw_strides, (tuple, list))
        and len(raw_strides) == _MATRIX_2D_RANK
        and all(type(s) is int for s in raw_strides)
        and tuple(layout_dict.get("shape") or ()) == (m, k)
    ):
        strides: tuple[int, int] = (int(raw_strides[0]), int(raw_strides[1]))
    elif layout_kind == "strided":
        strides = (k, 1)
    else:
        strides = ()  # type: ignore[assignment]
    byte_intervals = (
        _byte_intervals_for_2d_view((m, k), strides, chased_off, elem_bits)
        if len(strides) == _MATRIX_2D_RANK
        else ((((chased_off * elem_bits) // _BITS_PER_BYTE), ((chased_off + m * k) * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE),)
    )
    tv = TensorValue(
        producer=root_prod,
        dtype=dtype or "bf16",
        layout=TensorLayout((m, k), strides if len(strides) == _MATRIX_2D_RANK else (k, 1), chased_off, (m, k)),
        output=root_out,
        layout_kind=layout_kind,
        storage=alloc_id,
        state_version=version,
    )
    return {
        "role": "a",
        "allocation_id": alloc_id,
        "version": version,
        "shape": (m, k),
        "strides": strides,
        "offset": chased_off,
        "dtype": dtype,
        "elem_bits": elem_bits,
        "layout_kind": layout_kind,
        "byte_intervals": byte_intervals,
        "tensor_value": tv,
        "backing_kind": "activation_producer",
        "k_injective_map": layout_kind == "strided",
        "broadcast": False,
        "producer": root_prod,
        "port": root_out,
    }


def _bind_placed_checkpoint_weight(
    op: OpSpec,
    meta: Mapping[str, Any],
    *,
    n: int,
    k: int,
    wt_dtype: str,
    op_scope: str,
    quant_plan: RuntimeQuantPlan | None,
) -> dict[str, object] | None:
    """Resolve contraction operand B from a placed checkpoint weight backing."""
    weight_bytes = 0.0
    for key in ("packed_weight_bytes", "weight_bytes", "weight_payload_bytes", "local_weight_bytes"):
        val = meta.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            weight_bytes = float(val)
            break
    explicit_wid = next(
        (str(meta[key]).strip() for key in _WEIGHT_ID_KEYS if isinstance(meta.get(key), str) and meta[key].strip()),
        "",
    )
    cat = str(meta.get("quant_category") or meta.get("catalog_category") or "").strip()
    p_abi = getattr(op, "precision_abi", None)
    has_quant_plan = isinstance(quant_plan, RuntimeQuantPlan)
    has_catalog_placement = bool(
        explicit_wid
        or (
            cat
            and weight_bytes > 0.0
            and (
                has_quant_plan
                or (isinstance(p_abi, TensorPrecisionABI) and bool(p_abi.weight_dtype))
            )
        )
    )
    if not has_catalog_placement or weight_bytes <= 0.0:
        return None
    decl = meta.get("catlass_problem")
    raw_base = decl.get("b_base_byte", 0) if isinstance(decl, Mapping) else getattr(decl, "b_base_byte", 0)
    raw_ver = decl.get("b_version", 0) if isinstance(decl, Mapping) else getattr(decl, "b_version", 0)
    base_byte = raw_base if type(raw_base) is int and raw_base >= 0 else 0
    meta_ver = meta.get("weight_tensor_version", meta.get("tensor_version", 0))
    version = raw_ver if (type(raw_ver) is int and raw_ver > 0) else (meta_ver if type(meta_ver) is int and meta_ver >= 0 else 0)
    alloc_id = explicit_wid or f"weight:{op_scope}:l{int(op.layer)}:{cat}:{op.op_id}"
    dtype = str(wt_dtype or "bf16").strip().lower()
    elem_bits = _elem_bits_for_dtype(dtype)
    raw_layout = str(
        (p_abi.weight_layout if isinstance(p_abi, TensorPrecisionABI) and p_abi.weight_layout else "")
        or meta.get("weight_representation")
        or op.layout
        or "strided"
    )
    layout_kind, strides, block_shape, k_injective_map = _classify_weight_layout(
        raw_layout, wt_dtype=dtype, n=n, k=k, bits_b=elem_bits, weight_bytes=weight_bytes,
    )
    span_bytes = int(math.ceil(weight_bytes - _CEIL_EPS))
    byte_intervals = ((base_byte, base_byte + span_bytes),) if span_bytes > 0 else ()
    offset_elems = (base_byte * _BITS_PER_BYTE) // elem_bits if elem_bits > 0 else 0
    tv = TensorValue(
        producer="",
        dtype=dtype or "bf16",
        layout=TensorLayout((n, k), strides if len(strides) == _MATRIX_2D_RANK else (k, 1), offset_elems, (n, k)),
        output="weight",
        quant=cat,
        layout_kind=layout_kind,
        storage=alloc_id,
        state_version=version,
    )
    binding: dict[str, object] = {
        "role": "b",
        "allocation_id": alloc_id,
        "version": version,
        "shape": (n, k),
        "strides": strides,
        "offset": offset_elems,
        "dtype": dtype,
        "elem_bits": elem_bits,
        "layout_kind": layout_kind,
        "byte_intervals": byte_intervals,
        "tensor_value": tv,
        "backing_kind": "checkpoint_weight",
        "k_injective_map": k_injective_map,
        "broadcast": False,
        "producer": "",
        "port": "weight",
    }
    if block_shape is not None:
        binding["block_shape"] = block_shape
    return binding


def bind_contraction_operands(
    ops: Sequence[OpSpec],
    *,
    quant_plan: RuntimeQuantPlan | None = None,
    scope: Literal["target", "draft", "vision", "diffusion"] = "target",
) -> dict[str, tuple[dict[str, object], dict[str, object]]]:
    """Join producer ``TensorValue`` views and placed checkpoint weights onto contraction operands.

    Pure read-only projection: never mutates ``OpSpec``s or shipping structure hashes.
    """
    from mindie_agent.sim.prediction.values.typed import produced_values

    if not ops:
        return {}
    ops_by_id = {op.op_id: op for op in ops}
    outputs_by_id: dict[str, tuple[dict[str, Any], ...]] = {
        op.op_id: tuple(produced_values(op)) for op in ops
    }
    bindings: dict[str, tuple[dict[str, object], dict[str, object]]] = {}
    for op in ops:
        meta = dict(op.metadata)
        if meta.get("program_kind") != "matmul":
            continue
        shape = getattr(op, "local_shape", ())
        if len(shape) != _GEMM_SHAPE_RANK:
            continue
        m, n, k = (int(shape[0]), int(shape[1]), int(shape[2]))
        if m <= 0 or n <= 0 or k <= 0 or int(meta.get("matrix_groups", 1) or 1) != 1:
            continue
        p_abi = getattr(op, "precision_abi", None)
        act_dt = str(
            (p_abi.input_dtype if isinstance(p_abi, TensorPrecisionABI) else "")
            or meta.get("activation_format") or meta.get("input_format") or op.dtype or "bf16"
        )
        wt_dt = str(
            (p_abi.weight_dtype if isinstance(p_abi, TensorPrecisionABI) else "")
            or meta.get("weight_format") or meta.get("weight_dtype") or op.dtype or "bf16"
        )
        raw_ports = meta.get("typed_inputs")
        if not isinstance(raw_ports, (tuple, list)):
            raw_ports = meta.get("input_ports")
        explicit_ports = tuple(p for p in (raw_ports or ()) if isinstance(p, Mapping))
        if len(explicit_ports) >= _PAIR_LEN:
            bind_a = _bind_explicit_contraction_port(
                explicit_ports[0], role="a", expected_shape=(m, k),
                default_dtype=act_dt, outputs_by_id=outputs_by_id,
            )
            bind_b = _bind_explicit_contraction_port(
                explicit_ports[1], role="b", expected_shape=(n, k),
                default_dtype=wt_dt, outputs_by_id=outputs_by_id,
            )
            bindings[op.op_id] = (bind_a, bind_b)
            continue
        op_sc = _op_scope(op, meta, default_scope=scope)
        bind_a_opt = _bind_activation_from_producer(
            op, m=m, k=k, act_dtype=act_dt, ops_by_id=ops_by_id, outputs_by_id=outputs_by_id,
        )
        bind_b_opt = _bind_placed_checkpoint_weight(
            op, meta, n=n, k=k, wt_dtype=wt_dt, op_scope=op_sc, quant_plan=quant_plan,
        )
        if bind_a_opt is not None and bind_b_opt is not None:
            bindings[op.op_id] = (bind_a_opt, bind_b_opt)
    return bindings


def program_attached_to(program, ops, *, parallel: ParallelSpec | None = None, source_rank: int | None = None):
    """Reattach one program to its final cohort-bound operator occurrences."""
    work = replace(program.work, ops=tuple(ops))
    counts = Counter(op.family for op in work.ops)
    triggers = tuple((family, counts[family], _TRIGGERS[family])
                     for family in sorted(SERVICE_FAMILIES) if counts[family])
    return replace(
        program,
        work=work,
        ports=_ports_for_work(work),
        triggers=triggers,
        semantic_regions=_reattach_semantic_regions(
            program.semantic_regions, work.ops, parallel=parallel, source_rank=source_rank,
        ),
    )


@dataclass(frozen=True)
class ModelProgram:
    """Executable model work plus its typed ports, triggers, and semantic regions.

    ``work`` stays the same ``IterationWork`` consumed by ``Execution.add``;
    the ports, triggers, and semantic regions describe assembly only and never
    add device work.
    """

    work: IterationWork
    ports: PortSet
    triggers: tuple[tuple[str, int, str], ...]
    assembly: str
    layer_scope: str
    semantic_regions: tuple[SemanticRegion, ...] = ()

    def contraction_operands(
        self,
        *,
        quant_plan: RuntimeQuantPlan | None = None,
    ) -> dict[str, tuple[dict[str, object], dict[str, object]]]:
        """Project physical contraction operand bindings without mutating ``work.ops``."""
        prog_scope: Literal["target", "draft", "vision", "diffusion"] = (
            "diffusion"
            if any(reg.scope == "diffusion" for reg in self.semantic_regions)
            else "target"
        )
        return bind_contraction_operands(self.work.ops, quant_plan=quant_plan, scope=prog_scope)

    def semantic_region_graph(self, *, graph_id: str = "model_program") -> SemanticRegionGraph:
        """Assemble the validated acyclic ``SemanticRegionGraph`` for this program."""
        slots: list[StateSlotRef] = []
        seen: set[str] = set()
        for reg in self.semantic_regions:
            for slot in reg.state_slots:
                if slot.slot_id not in seen:
                    seen.add(slot.slot_id)
                    slots.append(slot)
        graph_scope: Literal["target", "draft", "vision", "diffusion"] = (
            "diffusion"
            if any(reg.scope == "diffusion" for reg in self.semantic_regions)
            else "target"
        )
        return SemanticRegionGraph(
            graph_id=graph_id,
            scope=graph_scope,
            regions=self.semantic_regions,
            state_slots=tuple(slots),
        )

    def to_dict(self, *, include_ops=False):
        return {
            "assembly": self.assembly,
            "layer_scope": self.layer_scope,
            "valid_tokens": self.work.valid_tokens,
            "padded_tokens": self.work.padded_tokens,
            "mode": self.work.mode,
            "graph_bucket": self.work.graph_bucket,
            "replay_scope": self.work.replay_scope,
            "ports": self.ports.to_dict(),
            "unbound_tensor_ports": [
                port.name for port in (*self.ports.tensor_in, *self.ports.tensor_out)
                if not port.dtype],
            "triggers": [
                {"family": family, "occurrences": count, "trigger": trigger}
                for family, count, trigger in self.triggers
            ],
            **({"ops": [op.to_dict() for op in self.work.ops]}
               if include_ops else {}),
        }
