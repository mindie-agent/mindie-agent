# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower structural model layers and output heads.

[Role] Build attention, feedforward, residual, stage transfer, and logits work.
[Invariants] Structural builders own operator scope and causal dependencies.
[Timeouts & Locks] Traverses active layers only. No locks or device work.
[Side-Effect Policy] Builds operator records and updates caller-owned TopK maps.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol

from mindie_agent.sim.catalog.context_parallel import cp_interleave
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.engram import _lower_engram_logical
from mindie_agent.sim.catalog.qwen4_exp import _lower_ple_logical, is_qwen4_exp_ple
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.ir import op_contracts as oc
from mindie_agent.sim.ir import op_domain_contracts as odc
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_execution_contracts as oec
from mindie_agent.sim.ir.bindings import NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.feature_plan import SequenceParallelPolicy
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.feedforward import _tag_parameter_node_logical
from mindie_agent.sim.prediction.frontend import attnres_builders
from mindie_agent.sim.prediction.frontend.body_spec import (
    Residual,
    _gemm_node_logical,
    _HyperResidualBridge,
    _LogicalResidualBase,
    _opt_node_id,
    _ssa_phase_pair,
    _vector_node_logical,
    lowrank_hyper_final_mixer_logical,
    norm_logical,
    pad_draft_attention_ports_logical,
)
from mindie_agent.sim.prediction.frontend.collective_builders import vocab_collective_logical
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.features import FINAL_LAYER
from mindie_agent.sim.prediction.frontend.moe_builders import configure_moe_caller
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    bind_allgather_expert_inputs_logical,
    restore_expert_tp_output_logical,
)
from mindie_agent.sim.prediction.frontend.norm_quant_rewrite import _ascend_native_norm_quant_scopes
from mindie_agent.sim.prediction.frontend.recurrent_builders import strip_excluded_native_kda
from mindie_agent.sim.prediction.frontend.sparse_builders import before_forward_logical
from mindie_agent.sim.prediction.fusion_regions import is_residual_add_node
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.operators.recurrent.leaf import is_recover_ssm_intent
from mindie_agent.sim.prediction.sharding import sequence_parallel
from mindie_agent.sim.prediction.sharding.local_tp import (
    publish_logits_logical,
    resolve_vocab_parallel_plan,
    vocab_pad_rows_logical,
)
from mindie_agent.sim.prediction.sharding.routing import _balanced_ep_owner
from mindie_agent.sim.prediction.sharding.routing import select_realization as _select_realization
from mindie_agent.sim.prediction.ssa.params import _logical_bytes
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure import stage_map
from mindie_agent.sim.schema.common import ModelingError, align_up
from mindie_agent.sim.schema.model_types import LayerSequence, QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout

_DEFAULT_OUTPUT_PORT = PortName("output")

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from typing import TypedDict, Unpack

    from mindie_agent.sim.prediction.execution.rank_ledger import RankLedger
    from mindie_agent.sim.prediction.frontend.body_spec import (
        _ResidualContext as _SpecResidualContext,
    )
    from mindie_agent.sim.prediction.frontend.features import FeatureConfig
    from mindie_agent.sim.prediction.frontend.local_expert_reduce import LocalExpertReduce
    from mindie_agent.sim.prediction.frontend.mla_head_builders import LogicalAttentionResult
    from mindie_agent.sim.prediction.frontend.recurrent_linear_builders import LogicalLinearResult
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.prediction.operators.moe_routing.leaf import RoutingPolicy
    from mindie_agent.sim.prediction.sharding.routing import (
        BalancedRouting,
        ExplicitTokenRouting,
        RoutingRealization,
        SourceForceEplb,
    )
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    _Views = Sequence[RequestView]
    _CohortViews = Mapping[int, _Views]
    _MemberViews = tuple[tuple[RequestView, ...], ...]
    _CacheIds = dict[int | tuple[str, int], str]
    _LayerIds = dict[int, str]
    _AttentionState = tuple[_CacheIds, _LayerIds, _LayerIds, _LayerIds]
    _GbsaCache = dict[tuple[int, int, int, int, int, int, int, str], str]
    _RoutingRealization = RoutingRealization | BalancedRouting | ExplicitTokenRouting | SourceForceEplb
    _Archetype = tuple[LayerPlan, _RoutingRealization | None, tuple[str, ...], str]
    _LogicalAttentionOutput = LogicalAttentionResult | LogicalLinearResult

    class _SelectSP(Protocol):
        def __call__(self, runtime: Software, model: ModelSpec, views: _Views, /, *, tokens: int, global_tokens: int | None, rank_ledger: RankLedger | None, valid_global_tokens: int | None, allow_draft_scope: bool) -> SequenceParallelPlan | None: ...

    class _SelectRouting(Protocol):
        def __call__(self, runtime: Software, layer: LayerPlan, /, *, phase: str, tokens: int, valid_tokens: int, global_tokens: int | None, token_shards: int, valid_source_tokens: int | None, replica: int, views: _Views, source_geometry: RankLedger | None, physical_rank: int | None, query_position: int | None, explicit_physical_rank: bool, machine: Hardware | None) -> _RoutingRealization | None: ...

    class _SelectAttnRes(Protocol):
        def __call__(self, runtime: Software, /, *, model: ModelSpec, phase: str, machine: Hardware | None) -> dict[str, bool] | None: ...

    class _AttnResFactory(Protocol):
        def start(self, *, model: ModelSpec, runtime: Software, ready: str, tokens: int, mode: str, requests: tuple[str, ...], optimize_prefill: bool) -> _AttnResState: ...

    class _BodyContext(TypedDict):
        prefix: str
        plan: LayerPlan
        stage: int
        requests: tuple[str, ...]
        tokens: int
        model: ModelSpec
        mode: str
        residual_sources: tuple[str, ...]
        features: FeatureConfig | None
        source_rows_by_replica: Sequence[int] | None

    class _ResidualContext(_BodyContext):
        structure_block: str

    _ResidualLike = _LogicalResidualBase

    class _AttentionOptions(TypedDict, total=False):
        reuse_index_selection: bool
        shared_topk: _LayerIds
        dcp_cohort_views_by_member: _MemberViews | None
        dcp_local_pos: int
        physical_rank: int | None
        explicit_physical_rank: bool
        gbsa_metadata_cache: _GbsaCache | None

    class _AttentionBuilder(Protocol):
        def __call__(
            self, *, prefix: str, plan: LayerPlan, views: _Views, stage: int, deps: str,
            model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec | None, mode: str,
            padded_tokens: int, cache_ids: _CacheIds, topk_ids: _LayerIds,
            index_cache_ids: _LayerIds, candidate_ids: _LayerIds,
            stage_of: Callable[[int], int], cp_interleave_size: int,
            runtime: Software | None, policy: AttentionPolicy, machine: Hardware | None,
            **options: Unpack[_AttentionOptions],
        ) -> _LogicalAttentionOutput:
            ...

    class _FfnCall(_BodyContext):
        deps: str
        parallel: ParallelSpec
        global_tokens: int | None
        routing: RoutingPolicy
        routing_realization: _RoutingRealization | None
        moe_recipe: str
        mc2_chunks: int
        overlap_shared: bool
        runtime: Software
        sequence_plan: SequenceParallelPlan | None
        ep_owner: int | None
        tp_lane: int | None
        price_owner: NotRequired[int | None]
        pre_ffn_residual: NotRequired[str | None]

    class _FfnBuilder(Protocol):
        def __call__(
            self, *, caller: LocalExpertReduce | None = None, **options: Unpack[_FfnCall],
        ) -> tuple[tuple[LogicalOpNode, ...], str]:
            ...

    _AttnResState = attnres_builders.AttnResFrontendState


select_realization: _SelectRouting = _select_realization

_SANDWICH_MIN_NORMS_PER_LAYER = 4
_MIN_SIBLING_GROUP_MEMBERS = 2
_MUL_SLOT = Slot.of(SymbolName("Mul"))
_SIBLING_PROJECTION_FAMILIES = frozenset({"qkv_projection", "gate_up_projection", "gate_projection", "projection", "index_projection", "gemm"})
_PACKED_SIBLING_FAMILIES = frozenset({"qkv_projection", "gate_up_projection"})
_MHC_FP32_QUANT = QuantSpec(name="hc_head_fp32", weight_format="fp32", activation_format="fp32")


def _contiguous_layout(shape: tuple[int, ...]) -> odc.TensorLayoutDeclaration:
    layout = TensorLayout.contiguous(shape)
    return odc.TensorLayoutDeclaration(shape=Slot.of(shape), strides=layout.strides, storage_shape=Slot.of(shape), format="contiguous")


def _emit_pipeline_transfer_logical(
    nodes: list[LogicalOpNode], *, op_id: str, source: str, stage: int, destination: int,
    layer: int, requests: tuple[str, ...], mode: str, rows: int, width: int, dtype: str, tp: int,
    transfer_kind: Literal["activation", "residual"] = "activation", source_port: PortName = _DEFAULT_OUTPUT_PORT,
) -> str:
    del transfer_kind
    transfer_shape, elements = (rows, width), rows * width
    sliced = tp > 1 and elements > 0 and elements % tp == 0
    send_shape = (1, elements // tp) if sliced else transfer_shape
    dt, (role, _) = parse_dtype_code(dtype), _ssa_phase_pair(mode)
    builder = LogicalGraphBuilder(layer_idx=layer, role=role, stage=stage, requests=requests)
    x = builder.input("x", send_shape, dt, producer=_opt_node_id(source), port=source_port)
    builder.native_vector(((PortName("x"), x),), family=OpFamilyId("pp_p2p"), output_dtype=Slot.of(dt), name=op_id)
    (raw_transfer,) = builder.emit_logical_nodes()
    send_bytes = _logical_bytes(send_shape, dt)
    transfer = replace(
        raw_transfer, data_deps=(source,), quant_role="collective",
        logical_outputs=(TensorSpec("output", send_shape, dt, send_bytes),),
        sharding=oc.OpShardingContract(
            group_axis=Slot.of(AxisName("pp")), comm_axis=Slot.of(AxisName("pp")),
            destination_stage=Slot.of(destination), wire_bytes=Slot.of(float(send_bytes) if destination != stage else 0.0),
        ),
        ports=oc.OpPortContract(output_layout=Slot.of(_contiguous_layout(send_shape))),
    )
    nodes.append(transfer)
    if not sliced:
        return transfer.op_id
    g_builder = LogicalGraphBuilder(layer_idx=FINAL_LAYER, role=role, stage=destination, requests=requests)
    gx = g_builder.input("x", send_shape, dt, producer=NodeId(transfer.op_id))
    g_builder.collective(gx, kind="allgather", axis="tp", group_size=tp, name=f"{op_id}.tp_gather")
    (raw_gather,) = g_builder.emit_logical_nodes()
    gather = replace(
        raw_gather, data_deps=(transfer.op_id,),
        logical_outputs=(TensorSpec("output", transfer_shape, dt, _logical_bytes(transfer_shape, dt)),),
        sharding=oc.OpShardingContract(
            group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")), collective=Slot.of("allgather"),
            comm_group_size=Slot.of(tp), steps=Slot.of(tp - 1), wire_bytes=Slot.of(float((tp - 1) * send_bytes)),
        ),
        ports=oc.OpPortContract(output_layout=Slot.of(_contiguous_layout(transfer_shape))),
    )
    nodes.append(gather)
    return gather.op_id


def _logical_projection_input_logical(node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> str:
    """Resolve the canonical pre-quantized input tensor producer for sibling grouping."""
    for dep_id in node.data_deps:
        producer = by_id.get(dep_id)
        if producer is None:
            return dep_id
        if producer.semantic_kind == "quantize" and producer.data_deps:
            return producer.data_deps[0]
        if producer.semantic_kind not in _SIBLING_PROJECTION_FAMILIES:
            return dep_id
    return node.data_deps[0] if node.data_deps else ""


def _derive_sibling_group_keys_logical(nodes: Iterable[LogicalOpNode]) -> dict[str, str]:
    """Derive deterministic ``sibling_group_key`` for QKV/GateUp/QKVZBA sibling projections on SSA nodes."""
    node_list = tuple(nodes)
    by_id = {node.op_id: node for node in node_list}
    buckets: dict[tuple[str, int, int, str, str, str], list[LogicalOpNode]] = {}
    for node in node_list:
        if node.layer_idx < 0 or node.semantic_kind not in _SIBLING_PROJECTION_FAMILIES:
            continue
        lowering = node.execution.lowering
        if lowering.structure_role.text_or("") == "residual":
            continue
        block = lowering.structure_block.text_or("")
        input_id = _logical_projection_input_logical(node, by_id) if block else ""
        if not block or not input_id:
            continue
        op_scope = "draft" if (node.role == "draft" or node.op_id.startswith("draft")) else "target"
        shard_tag = node.execution.moe.ffn_category.text_or("") or ("attn_out" if node.semantic_kind in {"o_projection", "down_projection"} else "col_tp")
        buckets.setdefault((op_scope, int(node.stage), int(node.layer_idx), block, input_id, shard_tag), []).append(node)
    result: dict[str, str] = {}
    for (op_scope, stage, layer, block, input_id, shard_tag), members in buckets.items():
        has_packed = any(m.semantic_kind in _PACKED_SIBLING_FAMILIES or bool(m.ports.packed_projection_slices) for m in members)
        if len(members) < _MIN_SIBLING_GROUP_MEMBERS and not has_packed:
            continue
        group_key = f"{op_scope}:s{stage}.l{layer}.{block}.{shard_tag}:{input_id}"
        for member in members:
            result[member.op_id] = group_key
    return result


def _normalization_fact(model: ModelSpec) -> Mapping[str, JsonValue]:
    for key, value in reversed(model.catalog_facts):
        if key == "normalization" and isinstance(value, dict):
            return value
    return {}


def _has_sandwich_norm(layer: LayerPlan, model: ModelSpec) -> bool:
    """Return True iff the layer declares sandwich (4-norm) post-attention/post-FFN norms."""
    if bool(layer.has_sandwich_norm):
        return True
    norm_cfg = _normalization_fact(model)
    if not norm_cfg:
        return False
    count = norm_cfg.get("norms_per_layer") or 0
    if not isinstance(count, (int, float, str)):
        raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(count).__name__}'")
    return int(count) >= _SANDWICH_MIN_NORMS_PER_LAYER


def _mhc_mean_collapse_logical(
    model: ModelSpec, ready: str, *, prefix: str, mode: str, stage: int, tokens: int, requests: tuple[str, ...], hc_mult: int,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    mean = _vector_node_logical(
        op_id=prefix + "hc_head_mean", deps=(ready,), stage=stage, layer=FINAL_LAYER, requests=requests, phase=mode, family="mhc",
        dtype=model.activation_dtype, shape=(tokens, int(model.hidden_size)),
        execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_mult=Slot.of(hc_mult))),
    )
    return (mean,), mean.op_id


def _mhc_stream_collapse_logical(
    model: ModelSpec, ready: str, *, prefix: str, mode: str, stage: int, tokens: int, requests: tuple[str, ...], hc_mult: int,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    h = int(model.hidden_size)
    proj = _gemm_node_logical(
        op_id=prefix + "hc_head_proj", deps=(ready,), stage=stage, layer=FINAL_LAYER, requests=requests, m=tokens, n=hc_mult,
        k=hc_mult * h, quant=_MHC_FP32_QUANT, category="mhc_final_collapse", phase=mode,
        execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_mult=Slot.of(hc_mult))),
    )
    sig = _vector_node_logical(
        op_id=prefix + "hc_head_sigmoid", deps=(proj.op_id,), stage=stage, layer=FINAL_LAYER, requests=requests, phase=mode,
        family="sigmoid", dtype="fp32", shape=(tokens, hc_mult),
        execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("final_collapse_sigmoid"))),
    )
    mix = _vector_node_logical(
        op_id=prefix + "hc_head_mix", deps=(ready, sig.op_id), stage=stage, layer=FINAL_LAYER, requests=requests, phase=mode,
        family="mhc", dtype=model.activation_dtype, shape=(tokens, h),
        execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_mult=Slot.of(hc_mult), hc_role=Slot.of("final_collapse_mix"))),
    )
    return (proj, sig, mix), mix.op_id


def _sandwich_residual_nodes_logical(nodes: Sequence[LogicalOpNode], layer: LayerPlan, model: ModelSpec) -> tuple[LogicalOpNode, ...]:
    if not _has_sandwich_norm(layer, model):
        return tuple(nodes)
    return tuple(replace(node, semantic_kind="add") if is_residual_add_node(node) else node for node in nodes)


def _pre_ffn_norm_boundary_logical(node: LogicalOpNode, layer: LayerPlan, model: ModelSpec) -> LogicalOpNode:
    return replace(node, source_boundary="kernel") if _has_sandwich_norm(layer, model) else node


def _finish_sandwich_ffn_logical(
    nodes: list[LogicalOpNode], previous: str, *, name: str, layer: LayerPlan,
    stage: int, index: int, requests: tuple[str, ...], tokens: int, model: ModelSpec, mode: str,
) -> str:
    if not _has_sandwich_norm(layer, model):
        return previous
    post_ffn = norm_logical(name=name + ".post_ffn_norm", deps=(previous,), stage=stage, layer=index, requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode)
    nodes.extend(_scope_logical((post_ffn,), "ffn"))
    return post_ffn.op_id


def _emit_layer_scalar_logical(
    nodes: list[LogicalOpNode], previous: str, *, name: str, stage: int, index: int,
    requests: tuple[str, ...], tokens: int, model: ModelSpec, mode: str,
) -> str:
    normalization = _normalization_fact(model)
    if not normalization or not normalization.get("layer_scalar"):
        return previous
    shape = (tokens, model.hidden_size)
    scale = _vector_node_logical(
        op_id=name + ".layer_scalar", deps=(previous,), stage=stage, layer=index, requests=requests, phase=mode,
        family="elementwise", dtype=model.activation_dtype, shape=shape,
        execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(native_kind=_MUL_SLOT)),
        ports=oc.OpPortContract(tensor_inputs=(odc.TensorGeometry(PortName("x1"), shape=Slot.of(shape)), odc.TensorGeometry(PortName("x2"), shape=Slot.of((1,))))),
    )
    nodes.extend(_scope_logical((scale,), "ffn"))
    return scale.op_id


def _fused_parameter_views_logical(node: LogicalOpNode) -> LogicalOpNode:
    """Carry absorbed parameter operands into the logical graph's source views."""
    mega = node.execution.moe.megamoe_geometry
    if mega.present and mega.value.shared_intermediate > 0 and node.op_id.endswith(".join"):
        operands = tuple(odc.TensorGeometry(PortName(name)) for name in ("shared_gate", "shared_up", "shared_down"))
        return replace(node, ports=replace(node.ports, source_views=(*node.ports.source_views, *operands)))
    call, attention = node.execution.lowering.native_call, node.execution.attention.attention_contract
    if call.present and attention.present and attention.value.geometry.prolog.present:
        return replace(node, ports=replace(node.ports, source_views=(*node.ports.source_views, *call.value.inputs)))
    return node


def _scope_logical(nodes: Iterable[LogicalOpNode], block: str, role: str = "body") -> list[LogicalOpNode]:
    """Attach structural block/role and parameter metadata onto pure SSA ``LogicalOpNode``s."""
    blk_slot, role_slot = Slot.of(op_enums.parse_structure_block(block)), Slot.of(op_enums.parse_structure_role(role))
    return [
        _tag_parameter_node_logical(replace(
            _fused_parameter_views_logical(node),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, structure_block=blk_slot, structure_role=role_slot)),
        ))
        for node in nodes
    ]


def _strip_recover_intents_logical(nodes: Iterable[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    """Remove deferred commit intents and reconnect their consumers on pure SSA nodes."""
    seq = tuple(nodes)
    intents = {node.op_id: node for node in seq if is_recover_ssm_intent(node)}
    if not intents:
        return seq

    def resolve(dep: str, seen: frozenset[str]) -> tuple[str, ...]:
        if dep not in intents or dep in seen:
            return (dep,)
        parents = tuple(p for p in intents[dep].data_deps if p != dep)
        return tuple(item for p in parents for item in resolve(p, seen | {dep}))

    result: list[LogicalOpNode] = []
    for node in seq:
        if node.op_id in intents:
            continue
        parents = tuple({p: True for dep in node.data_deps for p in resolve(dep, frozenset())})
        result.append(replace(node, data_deps=parents) if parents != node.data_deps else node)
    return tuple(result)


def _verify_query_len(view: RequestView) -> int:
    return view.verify_query_len


def _expand_target_cohort_views(cohort_views_by_replica: _CohortViews | None, *, include_spec_tokens: bool = True) -> _CohortViews | None:
    if cohort_views_by_replica is None:
        return None
    if not include_spec_tokens:
        return {member: tuple(grp) for member, grp in cohort_views_by_replica.items()}
    return {member: tuple(replace(view, q_len=_verify_query_len(view)) for view in grp) for member, grp in cohort_views_by_replica.items()}


def _dcp_cohort_context(
    parallel: ParallelSpec, replica: int, views: _Views, cohort_views_by_replica: _CohortViews | None, *, include_spec_tokens: bool = True,
) -> tuple[_MemberViews | None, int, bool]:
    if not bool(parallel.cp_spans_dp):
        return None, 0, False
    dp_w = max(1, int(parallel.dcp_dp_width or 1))
    first = (int(replica) // dp_w) * dp_w
    members = tuple(range(first, min(int(parallel.dp), first + dp_w)))
    expanded = _expand_target_cohort_views(cohort_views_by_replica, include_spec_tokens=include_spec_tokens)
    if expanded is not None:
        by_member = tuple(tuple(expanded.get(m, ())) for m in members)
        pos = members.index(int(replica)) if int(replica) in members else 0
    else:
        by_member, pos = tuple(tuple(views) for _ in members), 0
    return by_member, pos, any(v.phase != "prefill" for grp in by_member for v in grp)


def _resolve_hc_final_collapse(model: ModelSpec) -> tuple[int, str]:
    hc_plans = [plan for plan in model.layer_plans if plan.hyper_connections and int(plan.hc_mult or 1) > 1]
    hc_mult = max((int(plan.hc_mult or 1) for plan in hc_plans), default=1)
    collapse_modes = {str(plan.hc_final_collapse or "learned").strip().lower() for plan in hc_plans}
    return hc_mult, ("none" if "none" in collapse_modes else ("mean" if "mean" in collapse_modes else "learned"))


def _select_body_sp(
    runtime: Software, model: ModelSpec, views: _Views, *, tokens: int, global_tokens: int | None,
    rank_ledger: RankLedger | None, cohort_valid: int | None, mode: str,
) -> SequenceParallelPlan | None:
    select: _SelectSP = sequence_parallel.select
    return select(runtime, model, views, tokens=tokens, global_tokens=global_tokens, rank_ledger=rank_ledger, valid_global_tokens=cohort_valid, allow_draft_scope=(mode == "draft"))


def _close_body_sp_logical(
    nodes: list[LogicalOpNode], previous: str, *, sp: SequenceParallelPlan, model: ModelSpec,
    stages: Sequence[int], prefix: str, requests: tuple[str, ...], mode: str,
    hc_collapse_before_sp_gather: bool, stage_end: int | None = None,
) -> str:
    if stage_end is None:
        stage_end = stages[-1] if stages else 0
    hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
    has_lowrank = any(plan.hc_lowrank > 0 for plan in model.layer_plans)
    gather_width = model.hidden_size
    if hc_mult > 1:
        if hc_collapse_before_sp_gather:
            if has_lowrank:
                c_nodes, previous = lowrank_hyper_final_mixer_logical(prefix=prefix + "final", deps=previous, stage=stage_end, requests=requests, tokens=sp.tokens_local, model=model, mode=mode)
                nodes.extend(c_nodes)
            elif collapse_mode == "mean":
                c_nodes, previous = _mhc_mean_collapse_logical(model, previous, prefix=prefix, mode=mode, stage=stage_end, tokens=sp.tokens_local, requests=requests, hc_mult=hc_mult)
                nodes.extend(c_nodes)
            elif collapse_mode == "learned":
                c_nodes, previous = _mhc_stream_collapse_logical(model, previous, prefix=prefix, mode=mode, stage=stage_end, tokens=sp.tokens_local, requests=requests, hc_mult=hc_mult)
                nodes.extend(c_nodes)
            else:
                gather_width = hc_mult * model.hidden_size
        else:
            gather_width = hc_mult * model.hidden_size
    gathered = sequence_parallel.allgather_logical(plan=sp, op_id=prefix + "sp_output_gather", deps=(previous,), stage=stage_end, layer=FINAL_LAYER, requests=requests, phase=mode, width=gather_width, dtype=model.activation_dtype)
    nodes.append(gathered)
    previous = gathered.op_id
    if sp.physical_global > sp.input_rows:
        trimmed = sequence_parallel.output_trim_logical(plan=sp, op_id=prefix + "sp_output_trim", deps=(previous,), stage=stage_end, layer=FINAL_LAYER, requests=requests, phase=mode, width=gather_width, dtype=model.activation_dtype)
        nodes.append(trimmed)
        previous = trimmed.op_id
    return previous


def _has_nonuniform_expert_routing(model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec) -> bool:
    ep = int(parallel.ep or 1)
    if ep <= 1 or layer.ffn != "moe" or int(layer.num_experts) <= 0:
        return False
    routing = tuple(model.expert_routing or ())
    return len(routing) > 1 and len(set(routing)) > 1


def _resolved_tp_lane(parallel: ParallelSpec, physical_rank: int | None, *, machine: Hardware | None = None) -> int | None:
    if physical_rank is None:
        return None
    if machine is None:
        raise ModelingError(f"tp_lane_requires_physical_placement:{physical_rank}")
    from mindie_agent.sim.schema.parallel import GlobalRank
    return machine.validate_placement(parallel).coord_for_physical_rank(GlobalRank(int(physical_rank))).tp_lane


def _body_output_width(
    model: ModelSpec, last_layer: LayerPlan, *, attn_state: _AttnResState | None, sp_closed: bool, hc_collapse_before_sp_gather: bool,
) -> int:
    if sp_closed:
        hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
        if hc_mult <= 1:
            return int(model.hidden_size)
        has_lowrank = any(plan.hc_lowrank > 0 for plan in model.layer_plans)
        collapsed = hc_collapse_before_sp_gather and (has_lowrank or collapse_mode in {"mean", "learned"})
        return int(model.hidden_size) if collapsed else int(hc_mult * model.hidden_size)
    if attn_state is not None:
        return int(model.hidden_size)
    return int(model.hidden_size) * (max(1, int(last_layer.hc_mult or 1)) if last_layer.hyper_connections else 1)


def _to_spec_residual_context(c: _ResidualContext) -> _SpecResidualContext:
    return {
        "prefix": c["prefix"], "plan": c["plan"], "stage": c["stage"], "requests": c["requests"],
        "tokens": c["tokens"], "model": c["model"], "mode": c["mode"],
        "structure_block": c["structure_block"], "residual_sources": c["residual_sources"], "features": c["features"],
    }


def _residual_after_logical(
    residual: _ResidualLike, context: _ResidualContext, output: str, saved: str | tuple[str, str] | None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    match residual, saved:
        case Residual(), str():
            return residual.after_logical(_to_spec_residual_context(context), output, saved)
        case _HyperResidualBridge(), (first_saved, second_saved):
            return residual.after_logical(_to_spec_residual_context(context), output, (first_saved, second_saved))
        case _:
            raise ModelingError(f"residual_saved_mismatch:{type(residual).__name__}:{type(saved).__name__}")


class _FrontendBody:
    graph: GraphPolicy
    features: FeatureConfig | None
    attention: Mapping[str, _AttentionBuilder]
    attention_policy: AttentionPolicy
    ffn: Mapping[str, _FfnBuilder]
    residuals: Mapping[str, _ResidualLike]
    routing: RoutingPolicy

    def _lower_body_attention_logical(
        self, nodes: list[LogicalOpNode], previous: str, *, common: _BodyContext, name: str,
        layer: LayerPlan, stage: int, index: int, model: ModelSpec, runtime: Software,
        views: _Views, mode: str, tokens: int, requests: tuple[str, ...], p: ParallelSpec,
        sp: SequenceParallelPlan | None, attn_state: _AttnResState | None, residual: _ResidualLike,
        caches: _CacheIds, indices: _LayerIds, topks: _LayerIds, candidates: _LayerIds,
        stages: Sequence[int], reuse_index_selection: bool, dcp_cohort_views: _MemberViews | None,
        dcp_local_pos: int, has_dcp_decode: bool, rank_ledger: RankLedger | None,
        physical_rank: int | None, explicit_physical_rank: bool, machine: Hardware | None,
        replica: int | None = None, gbsa_metadata_cache: _GbsaCache | None = None,
        enter_sp_at_output: bool = False,
    ) -> tuple[str, str, str | tuple[str, str] | None]:
        """[Cohesive-Pipeline] Lower residual, attention and CP edges for one body layer onto SSA nodes."""
        saved: str | tuple[str, str] | None = None
        if tokens:
            if attn_state is not None:
                prep_pt = attn_state.prepare_logical(prefix=name + ".attention", layer=layer, stage=stage)
                nodes.extend(_scope_logical(prep_pt.nodes, "attention", "residual"))
                hidden = prep_pt.hidden_id
            else:
                if layer.engram and is_qwen4_exp_ple(model.engram):
                    extra, previous = _lower_ple_logical(
                        prefix=name, plan=layer, stage=stage, deps=previous, model=model, parallel=p,
                        quant=require_model_quant(model), mode=mode, padded_tokens=tokens,
                        views=views, runtime=Slot.of(runtime),
                    )
                    nodes.extend(extra)
                pre, hidden, saved = residual.before_logical(
                    _to_spec_residual_context({**common, "prefix": name + ".attention", "structure_block": "attention"}),
                    previous,
                )
                nodes.extend(_scope_logical(pre, "attention", "residual"))
                if layer.hc_lowrank <= 0:
                    normalization = norm_logical(name=name + ".norm1", deps=(hidden,), stage=stage, layer=index, requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode)
                    nodes.extend(_scope_logical((normalization,), "attention"))
                    hidden = normalization.op_id
            attention_ready, sp_attn = hidden, (sp if sp and sp.applies_to_attention else None)
            if sp_attn and not enter_sp_at_output:
                gathered = sequence_parallel.allgather_logical(plan=sp_attn, op_id=name + ".attention.sp_gather", deps=(attention_ready,), stage=stage, layer=index, requests=requests, phase=mode, width=model.hidden_size, dtype=model.activation_dtype)
                nodes.extend(_scope_logical((gathered,), "attention"))
                attention_ready = gathered.op_id
                if sp_attn.physical_global != sp_attn.attention_tokens:
                    sliced = sequence_parallel.attention_input_logical(plan=sp_attn, op_id=name + ".attention.sp_input_view", deps=(attention_ready,), stage=stage, layer=index, requests=requests, phase=mode, width=model.hidden_size, dtype=model.activation_dtype)
                    nodes.extend(_scope_logical((sliced,), "attention"))
                    attention_ready = sliced.op_id
            selection_kwargs: _AttentionOptions = {}
            if reuse_index_selection and layer.attention == "mla":
                selection_kwargs["reuse_index_selection"] = True
                selection_kwargs["shared_topk"] = topks
            if dcp_cohort_views is not None and layer.attention in {"gqa", "mla"}:
                selection_kwargs["dcp_cohort_views_by_member"] = dcp_cohort_views
                selection_kwargs["dcp_local_pos"] = dcp_local_pos
            if layer.attention in {"gqa", "mla", "gdn", "kda"}:
                selection_kwargs["physical_rank"] = physical_rank if physical_rank is not None else (rank_ledger.owner if rank_ledger is not None else None)
                selection_kwargs["explicit_physical_rank"] = bool(explicit_physical_rank)
            if layer.attention == "gqa":
                selection_kwargs["gbsa_metadata_cache"] = gbsa_metadata_cache
            attention = self.attention[layer.attention](
                prefix=name, plan=layer, views=views, stage=stage, deps=attention_ready, model=model,
                parallel=p, quant=(model.quant.value if model.quant.present else None), mode=mode,
                padded_tokens=sp_attn.attention_tokens if sp_attn else tokens, cache_ids=caches, topk_ids=topks,
                index_cache_ids=indices, candidate_ids=candidates, stage_of=lambda lyr: stages[lyr],
                cp_interleave_size=cp_interleave(Slot.of(runtime)),
                runtime=runtime, policy=self.attention_policy, machine=machine, **selection_kwargs,
            )
            attn_nodes, attn_last = attention.nodes, attention.last
            if sp_attn:
                attn_nodes, attn_last = sequence_parallel.close_output_logical(
                    attn_nodes, attn_last, plan=sp_attn, width=model.hidden_size, dtype=model.activation_dtype,
                    input_rows=sp_attn.attention_tokens, machine=machine, replica=replica, physical_rank=physical_rank,
                )
            attention_rows = sp_attn.attention_tokens if sp_attn else tokens
            if mode == "draft" and layer.attention in {"gqa", "mla", "kda"} and p.cp == 1 and attention_rows > sum(v.q_len for v in views):
                attn_nodes = pad_draft_attention_ports_logical(attn_nodes, attention_rows)
            nodes.extend(_scope_logical(attn_nodes, "attention"))
            for mapping, res_id in ((caches, attention.cache_store_id), (indices, attention.index_store_id), (topks, attention.topk_id), (candidates, attention.candidate_id)):
                if res_id.present:
                    mapping[layer.index] = res_id.value
            if attention.index_store_id.present:
                caches["index", layer.index] = attention.index_store_id.value
            if enter_sp_at_output and sp_attn is not None:
                tokens = sp_attn.tokens_local
                common = {**common, "tokens": tokens}
                if isinstance(saved, str):
                    shard = sequence_parallel.input_shard_logical(plan=sp_attn, op_id=name + ".sp_shard", deps=(saved,), stage=stage, layer=index, requests=requests, phase=mode, width=model.hidden_size, dtype=model.activation_dtype)
                    if shard.semantic_kind != "barrier":
                        nodes.extend(_scope_logical((shard,), "attention"))
                        saved = shard.op_id
            attn_res_hidden = ""
            if attn_state is not None:
                res_pt = attn_state.attention_added_logical(prefix=name + ".ffn", layer=layer, stage=stage, attention_id=attn_last)
                nodes.extend(_scope_logical(res_pt.nodes, "ffn", "residual"))
                attn_res_hidden = res_pt.hidden_id
            else:
                attn_out = attn_last
                if _has_sandwich_norm(layer, model):
                    post_attn = norm_logical(name=name + ".post_attn_norm", deps=(attn_out,), stage=stage, layer=index, requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode)
                    nodes.extend(_scope_logical((post_attn,), "attention"))
                    attn_out = post_attn.op_id
                post, previous = _residual_after_logical(residual, {**common, "prefix": name + ".attention", "structure_block": "attention"}, attn_out, saved)
                nodes.extend(_scope_logical(_sandwich_residual_nodes_logical(post, layer, model), "attention", "residual"))
            if layer.engram and not is_qwen4_exp_ple(model.engram):
                if attn_state is not None:
                    raise ModelingError("attn_res_selected_with_engram_unsupported")
                extra, previous = _lower_engram_logical(
                    prefix=name, plan=layer, stage=stage, deps=previous, model=model, parallel=p,
                    quant=model.quant.value, mode=mode, padded_tokens=tokens, views=views, runtime=runtime,
                )
                nodes.extend(extra)
            if attn_state is not None:
                hidden = attn_res_hidden
            else:
                pre, hidden, saved = residual.before_logical(
                    _to_spec_residual_context({**common, "prefix": name + ".ffn", "structure_block": "ffn"}),
                    previous,
                )
                nodes.extend(_scope_logical(pre, "ffn", "residual"))
                if layer.hc_lowrank <= 0:
                    normalization = norm_logical(name=name + ".norm2", deps=(hidden,), stage=stage, layer=index, requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode)
                    nodes.extend(_scope_logical((_pre_ffn_norm_boundary_logical(normalization, layer, model),), "ffn"))
                    hidden = normalization.op_id
        elif has_dcp_decode and layer.attention in {"gqa", "mla"}:
            attention = self.attention[layer.attention](
                prefix=name, plan=layer, views=(), stage=stage, deps=previous, model=model, parallel=p,
                quant=(model.quant.value if model.quant.present else None), mode=mode, padded_tokens=0, cache_ids=caches,
                topk_ids=topks, index_cache_ids=indices, candidate_ids=candidates, stage_of=lambda lyr: stages[lyr],
                cp_interleave_size=cp_interleave(Slot.of(runtime)), runtime=runtime,
                policy=self.attention_policy, machine=machine,
                dcp_cohort_views_by_member=dcp_cohort_views, dcp_local_pos=dcp_local_pos,
                physical_rank=(physical_rank if physical_rank is not None else (rank_ledger.owner if rank_ledger is not None else None)),
                explicit_physical_rank=bool(explicit_physical_rank),
            )
            nodes.extend(_scope_logical(attention.nodes, "attention"))
            previous = hidden = attention.last
        else:
            hidden = previous
        return previous, hidden, saved

    def _lower_body_ffn_logical(
        self, nodes: list[LogicalOpNode], previous: str, hidden: str, saved: str | tuple[str, str] | None, *,
        common: _BodyContext, name: str, layer: LayerPlan, stage: int, index: int,
        model: ModelSpec, runtime: Software, views: _Views, mode: str, tokens: int,
        requests: tuple[str, ...], p: ParallelSpec, sp: SequenceParallelPlan | None,
        sequence_policy: SequenceParallelPolicy, attn_state: _AttnResState | None, residual: _ResidualLike,
        routing_global_tokens: int | None, global_tokens: int | None, routing_views: _Views | None,
        rank_ledger: RankLedger | None, physical_rank: int | None, replica: int,
        query_position: int | None, explicit_physical_rank: bool = False,
        multi_replica_ep: bool = False, machine: Hardware | None = None,
    ) -> str:
        if tokens or layer.ffn == "moe":
            routing_tokens = routing_global_tokens if routing_global_tokens is not None else global_tokens
            realization_views = routing_views if routing_views is not None else views
            sp_entry, sp_dense, sp_moe = (sp if sp and sp.stage_entry_active else None), (sp if sp and sp.applies_to_dense_ffn else None), (sp if sp and sp.applies_to_moe else None)
            realization = select_realization(
                runtime, layer, phase=mode, tokens=tokens,
                valid_tokens=(rank_ledger.valid[rank_ledger.owner] if rank_ledger and sp_entry else sp_entry.valid_per_tp[0] if sp_entry else sum(v.logical_q_len for v in views)),
                global_tokens=routing_tokens,
                token_shards=(p.tp if sp_entry and (rank_ledger is not None or routing_tokens is None or routing_tokens >= tokens * p.tp) else 1),
                valid_source_tokens=sp_entry.valid_global if sp_entry else None, replica=replica, views=realization_views,
                source_geometry=rank_ledger, physical_rank=(rank_ledger.owner if rank_ledger is not None else physical_rank),
                query_position=query_position, explicit_physical_rank=bool(explicit_physical_rank), machine=machine,
            ) if layer.ffn == "moe" else None
            ffn_tokens = tokens
            replicated_sp_dense = bool(sp_dense and layer.ffn == "dense" and sequence_policy.replicated_sp_dense_ffn)
            if sp_dense and layer.ffn == "dense" and not replicated_sp_dense:
                gathered = sequence_parallel.allgather_logical(plan=sp_dense, op_id=name + ".ffn.sp_gather", deps=(hidden,), stage=stage, layer=index, requests=requests, phase=mode, width=model.hidden_size, dtype=model.activation_dtype)
                nodes.extend(_scope_logical((gathered,), "ffn"))
                hidden, ffn_tokens = gathered.op_id, sp_dense.tokens_global
            resolved_ep_owner = rank_ledger.owner if rank_ledger is not None else (_balanced_ep_owner(p, int(physical_rank), replica=replica, machine=machine) if physical_rank is not None else None)
            per_owner_ep_pricing = bool(resolved_ep_owner is not None and (explicit_physical_rank or (multi_replica_ep and _has_nonuniform_expert_routing(model, layer, p))))
            resolved_tp_lane = _resolved_tp_lane(p, physical_rank, machine=machine) if physical_rank is not None else (0 if rank_ledger is not None else None)
            ffn_context: _BodyContext = {**common, "tokens": ffn_tokens}
            ffn_runtime, caller = configure_moe_caller(runtime, model, layer, common["features"], tokens=ffn_tokens, global_tokens=global_tokens, source_rows=common["source_rows_by_replica"], sequence_plan=sp_moe, phase=mode)
            price_owner = rank_ledger.owner if rank_ledger is not None else resolved_ep_owner if per_owner_ep_pricing else None
            ffn_builder = self.ffn[layer.ffn]
            if price_owner is not None:
                ffn_nodes, previous = ffn_builder(
                    caller=caller, **ffn_context, deps=hidden, parallel=(replace(p, tp=1) if replicated_sp_dense else p),
                    global_tokens=global_tokens, routing=self.routing, routing_realization=realization,
                    moe_recipe="alltoall" if caller is not None else runtime.moe_recipe, mc2_chunks=runtime.mc2_chunks,
                    overlap_shared=bool(runtime.multistream_overlap_shared_expert), runtime=ffn_runtime,
                    sequence_plan=(sp_moe if layer.ffn == "moe" else (None if replicated_sp_dense else sp_dense)),
                    ep_owner=resolved_ep_owner, tp_lane=resolved_tp_lane, pre_ffn_residual=saved if isinstance(saved, str) else None,
                    price_owner=price_owner,
                )
            else:
                ffn_nodes, previous = ffn_builder(
                    caller=caller, **ffn_context, deps=hidden, parallel=(replace(p, tp=1) if replicated_sp_dense else p),
                    global_tokens=global_tokens, routing=self.routing, routing_realization=realization,
                    moe_recipe="alltoall" if caller is not None else runtime.moe_recipe, mc2_chunks=runtime.mc2_chunks,
                    overlap_shared=bool(runtime.multistream_overlap_shared_expert), runtime=ffn_runtime,
                    sequence_plan=(sp_moe if layer.ffn == "moe" else (None if replicated_sp_dense else sp_dense)),
                    ep_owner=resolved_ep_owner, tp_lane=resolved_tp_lane, pre_ffn_residual=saved if isinstance(saved, str) else None,
                )
            if caller is not None:
                ffn_nodes = bind_allgather_expert_inputs_logical(
                    ffn_nodes, prefix=name, caller=caller, ep_owner=resolved_ep_owner or 0,
                )
            if layer.ffn == "moe" and p.ep == 1 and p.etp > 1 and p.tp > 1:
                ffn_nodes, previous = restore_expert_tp_output_logical(ffn_nodes, previous, prefix=name, tokens=ffn_tokens, top_k=layer.top_k)
            if sp_dense and layer.ffn == "dense" and not replicated_sp_dense:
                ffn_nodes, previous = sequence_parallel.close_output_logical(ffn_nodes, previous, plan=sp_dense, width=model.hidden_size, dtype=model.activation_dtype, machine=machine, replica=replica, physical_rank=physical_rank)
            nodes.extend(_scope_logical(ffn_nodes, "ffn"))
        if tokens:
            if attn_state is not None:
                attn_state.defer_mlp(previous)
            else:
                previous = _finish_sandwich_ffn_logical(nodes, previous, name=name, layer=layer, stage=stage, index=index, requests=requests, tokens=tokens, model=model, mode=mode)
                post, previous = _residual_after_logical(residual, {**common, "prefix": name + ".ffn", "structure_block": "ffn"}, previous, saved)
                nodes.extend(_scope_logical(_sandwich_residual_nodes_logical(post, layer, model), "ffn", "residual"))
                previous = _emit_layer_scalar_logical(nodes, previous, name=name, stage=stage, index=index, requests=requests, tokens=tokens, model=model, mode=mode)
        return previous

    @staticmethod
    def _transfer_body_stage_logical(
        nodes: list[LogicalOpNode], previous: str, residual_sources: Sequence[str], *, name: str,
        layer: LayerPlan, stage: int, index: int, stages: Sequence[int], requests: tuple[str, ...],
        mode: str, tokens: int, model: ModelSpec, attn_state: _AttnResState | None,
        sp: SequenceParallelPlan | None = None, prefix: str = "", tp: int = 1,
        carry_plain_residual: bool = False,
    ) -> tuple[str, list[str]]:
        next_stage = stages[index + 1]
        hc_mult = max(1, int(layer.hc_mult or 1)) if layer.hyper_connections else 1

        def _transfer_tensor(
            dep_id: str, *, pp_op_id: str, transfer_kind: Literal["activation", "residual"],
            channel_mult: int, gather_prefix: str, shard_op_id: str, source_port: PortName = _DEFAULT_OUTPUT_PORT,
        ) -> str:
            cur, width = dep_id, model.hidden_size * channel_mult
            if sp is not None and tokens > 0:
                gathered = sequence_parallel.allgather_logical(plan=sp, op_id=f"{gather_prefix}sp_output_gather", source_port=source_port, deps=(cur,), stage=stage, layer=index, requests=requests, phase=mode, width=model.hidden_size, dtype=model.activation_dtype, channel_multiplier=channel_mult)
                nodes.append(gathered)
                cur, source_port = gathered.op_id, _DEFAULT_OUTPUT_PORT
                if sp.physical_global > sp.input_rows:
                    trimmed = sequence_parallel.output_trim_logical(plan=sp, op_id=f"{gather_prefix}sp_output_trim", deps=(cur,), stage=stage, layer=index, requests=requests, phase=mode, width=width, dtype=model.activation_dtype)
                    nodes.append(trimmed)
                    cur = trimmed.op_id
                pp_tokens = sp.input_rows
            else:
                pp_tokens = tokens
            cur = _emit_pipeline_transfer_logical(
                nodes, op_id=pp_op_id, source=cur, stage=stage, destination=next_stage,
                layer=index, requests=requests, mode=mode, rows=pp_tokens, width=width,
                dtype=model.activation_dtype, tp=1 if sp else tp, transfer_kind=transfer_kind, source_port=source_port,
            )
            if sp is not None and tokens > 0:
                shard = sequence_parallel.input_shard_logical(plan=sp, op_id=shard_op_id, deps=(cur,), stage=next_stage, layer=FINAL_LAYER, requests=requests, phase=mode, width=model.hidden_size, dtype=model.activation_dtype, channel_multiplier=channel_mult)
                nodes.append(shard)
                cur = shard.op_id
            return cur

        seam_residual: LogicalOpNode | None = None
        if carry_plain_residual and nodes and nodes[-1].op_id == previous and is_residual_add_node(nodes[-1]):
            seam_residual = nodes.pop()
            previous, res_src = seam_residual.data_deps
            residual_sources = (*residual_sources, res_src)
        orig_previous = previous
        previous = _transfer_tensor(previous, pp_op_id=f"{name}.pp", transfer_kind="activation", channel_mult=hc_mult, gather_prefix=f"{name}.", shard_op_id=f"{prefix}s{next_stage}.sp_shard")
        transferred = {orig_previous: previous} if hc_mult == 1 else {}
        if attn_state is not None:
            if attn_state.pending_mlp_id is not None:
                attn_state.pending_mlp_id = previous
                attn_state.set_transferred_prefix(_transfer_tensor(attn_state.prefix_id, source_port=attn_state.prefix_port, pp_op_id=f"{name}.prefix_pp", transfer_kind="residual", channel_mult=1, gather_prefix=f"{name}.prefix_", shard_op_id=f"{prefix}s{next_stage}.prefix_sp_shard"))
            else:
                attn_state.set_transferred_prefix(previous)
            moved_banks = list(attn_state.bank_ids)
            for slot_idx, bank_id in enumerate(moved_banks):
                if bank_id is not None:
                    moved_banks[slot_idx] = _transfer_tensor(bank_id, pp_op_id=f"{name}.residual_pp{slot_idx}", transfer_kind="residual", channel_mult=1, gather_prefix=f"{name}.residual{slot_idx}_", shard_op_id=f"{prefix}s{next_stage}.residual{slot_idx}_sp_shard")
            attn_state.bank_ids = tuple(moved_banks)
        moved: list[str] = []
        for src_idx, source in enumerate(residual_sources):
            if source in transferred:
                moved.append(transferred[source])
                continue
            moved_id = _transfer_tensor(source, pp_op_id=f"{name}.residual_pp{src_idx}", transfer_kind="residual", channel_mult=1, gather_prefix=f"{name}.residual{src_idx}_", shard_op_id=f"{prefix}s{next_stage}.residual{src_idx}_sp_shard")
            transferred[source] = moved_id
            moved.append(moved_id)
        if seam_residual is not None:
            merged = replace(seam_residual, op_id=f"{prefix}s{next_stage}.l{index + 1}.input_residual", data_deps=(previous, moved.pop()), stage=next_stage, layer_idx=index + 1)
            nodes.extend(_scope_logical((merged,), "attention", "residual"))
            previous = merged.op_id
        return previous, moved

    def body_logical(
        self, model: ModelSpec, runtime: Software, views: _Views, *,
        prefix: str = "", ready: str = "", tokens: int | None = None, mode: str = "prefill",
        global_tokens: int | None = None, stages: Sequence[int] | None = None, replica: int = 0,
        features: FeatureConfig | None = None, source_rows_by_replica: Sequence[int] | None = None,
        routing_global_tokens: int | None = None, routing_views: _Views | None = None,
        cohort_views_by_replica: _CohortViews | None = None, physical_rank: int | None = None,
        explicit_physical_rank: bool = False, query_position: int | None = None,
        include_recover_commits: bool = False, machine: Hardware | None = None,
        layer_limit: int | None = None, topk_scope: _LayerIds | None = None,
        reuse_index_selection: bool = False, rank_ledger: RankLedger | None = None,
        hc_collapse_before_sp_gather: bool = False, draft_attention_indices: str = "",
    ) -> tuple[tuple[LogicalOpNode, ...], str]:
        """[Cohesive-Pipeline] Lower the full model layer body DAG onto pure SSA ``LogicalOpNode``s."""
        p = runtime.parallel
        if layer_limit is not None:
            model = replace(model, layer_plans=LayerSequence.from_layers(model.layer_plans[:max(1, int(layer_limit))]))
        features = self.features if features is None else features
        body_runtime = strip_excluded_native_kda(runtime)
        assert body_runtime is not None
        runtime = body_runtime
        include_spec_tokens = mode not in {"draft", "draft_prefill"}
        target_cohort_views = _expand_target_cohort_views(cohort_views_by_replica, include_spec_tokens=include_spec_tokens)
        if rank_ledger is None and target_cohort_views is not None and views and (runtime.parallel.rank_table.present or runtime.parallel.pcp > 1 or runtime.kernels.get("force_eplb_source")):
            from mindie_agent.sim.prediction.execution.rank_ledger import rank_ledger_for
            ledger_peers = {m: tuple(replace(v, draft_proposal_tokens=0) for v in grp) for m, grp in target_cohort_views.items()}
            parent = rank_ledger_for(self, model, runtime, views, tokens, ledger_peers, replica, machine, physical_rank, routing_views)
            if parent is not None:
                rank_ledger = parent
                global_tokens = routing_global_tokens = rank_ledger.physical
                source_rows_by_replica = rank_ledger.valid if runtime.kernels.get("force_eplb_source") else rank_ledger.allocated
        requests = tuple(view.request_id for view in views)
        tokens = sum(view.q_len for view in views) if tokens is None else tokens
        if tokens == 0 and p.pcp > 1 and any(v.phase == "prefill" and int(v.global_q_len or 0) > 0 for v in views):
            tokens, _ = pcp_uniform_peer_rows(views, p.pcp, local_rows=0)
        stages = stages or stage_map(model, runtime)
        nodes: list[LogicalOpNode] = []
        previous = ready
        cohort_valid = sum(int(v.global_q_len or 0) or int(v.q_len) for grp in target_cohort_views.values() for v in grp if not v.padding) if target_cohort_views is not None else None
        sp = _select_body_sp(runtime, model, views, tokens=tokens, global_tokens=global_tokens, rank_ledger=rank_ledger, cohort_valid=cohort_valid, mode=mode)
        sequence_policy = runtime.engine_feature_essence.value.sequence_parallel if runtime.engine_feature_essence.present else SequenceParallelPolicy()
        sp_entry = sp if sp and sp.stage_entry_active else None
        spine_req = runtime.spine_contract.value.requested_options if runtime.spine_contract.present else None
        superkernel_on = bool(
            spine_req is not None
            and (spine_req.enable_npugraph_ex.value_or(False) or spine_req.enable_super_kernel.value_or(False))
        )
        first_moe = next((i for i, lp in enumerate(model.layer_plans) if lp.ffn == "moe"), 0)
        deferred_sp_layer = first_moe if (
            sp_entry and first_moe > 0 and p.pp == 1 and not superkernel_on
            and all(lp.attention == "mla" for lp in model.layer_plans)
            and all(lp.ffn == "dense" for lp in model.layer_plans[:first_moe])
            and not any(lp.hyper_connections or lp.hc_mult > 1 or lp.hc_lowrank > 0 or lp.residual_block_size for lp in model.layer_plans)
        ) else 0
        if sp_entry:
            if runtime.moe_recipe not in {"allgather", "alltoall"}:
                raise ValueError("sequence_parallel_requires_unchunked_alltoall")
            global_tokens = sp_entry.cohort_tokens
            if not deferred_sp_layer:
                tokens = sp_entry.tokens_local
                if tokens:
                    shard = sequence_parallel.input_shard_logical(plan=sp_entry, op_id=prefix + "sp_shard", deps=(previous,), stage=stages[0] if stages else 0, layer=FINAL_LAYER, requests=requests, phase=mode, width=model.hidden_size, dtype=model.activation_dtype)
                    nodes.append(shard)
                    previous = shard.op_id
        caches: _CacheIds = {}
        indices: _LayerIds = {}
        topks: _LayerIds = topk_scope if topk_scope is not None else {}
        candidates: _LayerIds = {}
        gbsa_metadata_cache: _GbsaCache = {}
        residual_sources: list[str] = []
        select_attnres: _SelectAttnRes = attnres_builders.selection
        attnres = select_attnres(runtime, model=model, phase=mode, machine=machine) if (tokens and mode not in {"draft", "draft_prefill"}) else None
        attn_state: _AttnResState | None = None
        if attnres is not None:
            if len(set(stages)) != 1 and runtime.parallel.pp == 1:
                raise ModelingError("attn_res_source_caller_requires_pp1")
            state_factory: _AttnResFactory = attnres_builders.AttnResFrontendState
            attn_state = state_factory.start(model=model, runtime=runtime, ready=previous, tokens=tokens, mode=mode, requests=requests, optimize_prefill=attnres["optimize_prefill"])
        dcp_cohort_views, dcp_local_pos, has_dcp_decode = _dcp_cohort_context(p, replica, views, target_cohort_views, include_spec_tokens=include_spec_tokens)
        carry_plain_residual = (
            p.pp > 1 and attn_state is None and tokens > 0 and runtime.enable_torch_compile
            and "norm_quant" in runtime.lowering_passes and "residual_norm" in runtime.lowering_passes
            and not is_raw_eager(runtime) and _ascend_native_norm_quant_scopes(runtime.kernels)[1]
        )
        current_stage = stages[0] if stages else 0
        for index, layer in enumerate(model.layer_plans):
            stage = current_stage = stages[index]
            name, layer_sp, enter_sp_here = f"{prefix}s{stage}.l{index}", (None if index < deferred_sp_layer else sp), bool(deferred_sp_layer and index == deferred_sp_layer)
            common: _BodyContext = dict(prefix=name, plan=layer, stage=stage, requests=requests, tokens=tokens, model=model, mode=mode, residual_sources=tuple(residual_sources), features=features, source_rows_by_replica=source_rows_by_replica)
            residual = self.residuals["lowrank_hyper" if layer.hc_lowrank > 0 else "hyper" if layer.hyper_connections else "attention" if layer.residual_block_size else "plain"]
            previous, hidden, saved = self._lower_body_attention_logical(
                nodes, previous, common=common, name=name, layer=layer, stage=stage, index=index, model=model, runtime=runtime,
                views=views, mode=mode, tokens=tokens, requests=requests, p=p, sp=layer_sp, attn_state=attn_state,
                residual=residual, caches=caches, indices=indices, topks=topks, candidates=candidates, stages=stages,
                reuse_index_selection=reuse_index_selection, dcp_cohort_views=dcp_cohort_views, dcp_local_pos=dcp_local_pos,
                has_dcp_decode=has_dcp_decode, rank_ledger=rank_ledger, physical_rank=physical_rank,
                explicit_physical_rank=explicit_physical_rank, machine=machine, replica=replica,
                gbsa_metadata_cache=gbsa_metadata_cache, enter_sp_at_output=enter_sp_here,
            )
            if enter_sp_here and sp_entry is not None and tokens:
                tokens = common["tokens"] = sp_entry.tokens_local
            previous = self._lower_body_ffn_logical(
                nodes, previous, hidden, saved, common=common, name=name, layer=layer, stage=stage, index=index, model=model,
                runtime=runtime, views=views, mode=mode, tokens=tokens, requests=requests, p=p, sp=layer_sp,
                sequence_policy=sequence_policy, attn_state=attn_state, residual=residual, routing_global_tokens=routing_global_tokens,
                global_tokens=global_tokens, routing_views=routing_views, rank_ledger=rank_ledger, physical_rank=physical_rank,
                replica=replica, query_position=query_position, explicit_physical_rank=explicit_physical_rank,
                multi_replica_ep=bool(target_cohort_views and len(target_cohort_views) > 1 and p.ep_spans_dp),
                machine=machine,
            )
            if attn_state is None and layer.residual_block_size and (index + 1) % layer.residual_block_size == 0:
                residual_sources.append(previous)
            if index + 1 < len(stages) and stages[index + 1] != stage:
                previous, residual_sources = self._transfer_body_stage_logical(
                    nodes, previous, residual_sources, name=name, layer=layer, stage=stage, index=index, stages=stages,
                    requests=requests, mode=mode, tokens=tokens, model=model, attn_state=attn_state,
                    sp=sp if sp_entry else None, prefix=prefix, tp=p.tp,
                    carry_plain_residual=carry_plain_residual and not (layer.hyper_connections or layer.hc_lowrank or layer.residual_block_size),
                )
                current_stage = stages[index + 1]
        if attn_state is not None:
            last = model.layer_plans[-1]
            final_pt = attn_state.final_logical(prefix=prefix + "final", last_layer=last, stage=stages[last.index])
            nodes.extend(_scope_logical(final_pt.nodes, "ffn", "residual"))
            previous = final_pt.hidden_id
        closed_sp = sp_entry if tokens else None
        if closed_sp:
            previous = _close_body_sp_logical(nodes, previous, sp=closed_sp, model=model, stages=stages, prefix=prefix, requests=requests, mode=mode, hc_collapse_before_sp_gather=hc_collapse_before_sp_gather, stage_end=current_stage)
        target_stage = p.pp - 1
        if model.layer_plans and stages and stages[-1] != target_stage and current_stage != target_stage and 0 <= current_stage < p.pp:
            last_index, last_layer = len(model.layer_plans) - 1, model.layer_plans[-1]
            pp_width = _body_output_width(model, last_layer, attn_state=attn_state, sp_closed=closed_sp is not None, hc_collapse_before_sp_gather=hc_collapse_before_sp_gather)
            previous = _emit_pipeline_transfer_logical(
                nodes, op_id=f"{prefix}s{current_stage}.l{last_index}.pp", source=previous, stage=current_stage,
                destination=target_stage, layer=last_index, requests=requests, mode=mode,
                rows=closed_sp.input_rows if closed_sp else tokens, width=pp_width, dtype=model.activation_dtype,
                tp=1 if closed_sp else p.tp, transfer_kind="activation",
            )
        if draft_attention_indices:
            for idx, node in enumerate(nodes):
                if node.semantic_kind == "attention":
                    nodes[idx] = replace(
                        node, data_deps=(*node.data_deps, draft_attention_indices),
                        control_deps=tuple({d: True for d in (*node.control_deps, draft_attention_indices)}),
                        ports=replace(node.ports, control_edges=Slot.of((*node.ports.control_edges.value_or(()), oc.ControlEdgeRecord(NodeId(draft_attention_indices))))),
                    )
        forward_nodes = before_forward_logical([_tag_parameter_node_logical(n) for n in nodes], ready)
        return (_strip_recover_intents_logical(forward_nodes) if not include_recover_commits else forward_nodes), previous

    @staticmethod
    def final_mixer_logical(
        model: ModelSpec, ready: str, *, prefix: str, mode: str, stage: int, tokens: int,
        requests: tuple[str, ...], already_hc_collapsed: bool = False,
    ) -> tuple[tuple[LogicalOpNode, ...], str]:
        """Emit low-rank or full-stream mHC collapse before final norm as pure SSA nodes."""
        if any(plan.hc_lowrank > 0 for plan in model.layer_plans):
            if already_hc_collapsed:
                return (), ready
            return lowrank_hyper_final_mixer_logical(prefix=prefix + "final", deps=ready, stage=stage, requests=requests, tokens=tokens, model=model, mode=mode)
        hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
        prefix_nodes: tuple[LogicalOpNode, ...] = ()
        if hc_mult > 1 and tokens > 0 and not already_hc_collapsed:
            if collapse_mode == "mean":
                prefix_nodes, ready = _mhc_mean_collapse_logical(model, ready, prefix=prefix, mode=mode, stage=stage, tokens=tokens, requests=requests, hc_mult=hc_mult)
            elif collapse_mode == "learned":
                prefix_nodes, ready = _mhc_stream_collapse_logical(model, ready, prefix=prefix, mode=mode, stage=stage, tokens=tokens, requests=requests, hc_mult=hc_mult)
        final = norm_logical(name=prefix + "final_norm", deps=(ready,), stage=stage, layer=FINAL_LAYER, requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode)
        return (*prefix_nodes, final), final.op_id

    @staticmethod
    def select_hidden_logical(
        model: ModelSpec, views: _Views, ready: str, *, prefix: str = "", mode: str = "decode",
        stage: int = 0, selected_rows: int | None = None, width: int | None = None,
    ) -> LogicalOpNode:
        """Emit pure SSA hidden-row selection ``LogicalOpNode``."""
        sampled = tuple(v for v in views if v.samples and not v.padding)
        rows = int(selected_rows) if selected_rows is not None else sum(v.q_len if v.phase == "decode" else 1 for v in sampled)
        row_width = model.hidden_size if width is None else int(width)
        return _vector_node_logical(
            op_id=prefix + "select_hidden", deps=(ready,), stage=stage, layer=FINAL_LAYER,
            requests=tuple(v.request_id for v in sampled), phase=mode, family="tensor_select",
            dtype=model.activation_dtype, shape=(rows, row_width),
            execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(selection=Slot.of(odc.NativeSelection(selector_label="all_verify_rows_or_last_prefill_row")))),
        )

    def logits_logical(
        self, model: ModelSpec, runtime: Software, views: _Views, ready: str, *,
        prefix: str = "", mode: str = "decode", stage: int | None = None, sample: bool = True,
        input_tokens: int | None = None, normalized: bool = False, selected_logit_rows: int | None = None,
        vocab_padding_size: int = 0, lmhead_pad_rows: int = 0, hc_collapsed: bool = False,
        disable_tp: bool = False, machine: Hardware | None = None,
    ) -> tuple[tuple[LogicalOpNode, ...], str]:
        """Emit final norm, selection, logits GEMM, vocab collectives, and sampling as pure SSA nodes."""
        p = runtime.parallel
        stage = p.pp - 1 if stage is None else stage
        sampled = tuple(v for v in views if v.samples and not v.padding)
        rows = int(selected_logit_rows) if selected_logit_rows is not None else sum(v.q_len if v.phase == "decode" else 1 for v in sampled)
        input_tokens = sum(v.q_len for v in views) if input_tokens is None else input_tokens
        requests = tuple(v.request_id for v in sampled)
        nodes: list[LogicalOpNode] = []
        last = ready
        if not normalized and runtime.final_norm_scope == "all" and input_tokens:
            finals, last = self.final_mixer_logical(model, last, prefix=prefix, mode=mode, stage=stage, tokens=input_tokens, requests=tuple(v.request_id for v in views), already_hc_collapsed=hc_collapsed)
            nodes.extend(finals)
        lm_plan = resolve_vocab_parallel_plan(
            runtime, scope="lmhead", module_prefix=f"{prefix}lm_head",
            disable_tp=disable_tp, model=model, machine=machine,
        )
        fg, tp, head_tp = lm_plan.fg_factor, lm_plan.tp_width, lm_plan.shard_world_size
        if not rows and fg <= 1 and p.linear_sharding.width("logits") <= 1:
            return tuple(nodes), last
        no_sample_ready = last
        if rows != input_tokens:
            hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
            has_lowrank = any(plan.hc_lowrank > 0 for plan in model.layer_plans)
            select_width = (
                hc_mult * model.hidden_size
                if (not normalized and runtime.final_norm_scope == "selected" and not hc_collapsed and hc_mult > 1 and (has_lowrank or collapse_mode != "none"))
                else model.hidden_size
            )
            select = self.select_hidden_logical(model, views, last, prefix=prefix, mode=mode, stage=stage, selected_rows=rows, width=select_width)
            nodes.append(select)
            last = select.op_id
        if rows and not normalized and runtime.final_norm_scope == "selected":
            finals, last = self.final_mixer_logical(model, last, prefix=prefix, mode=mode, stage=stage, tokens=rows, requests=requests, already_hc_collapsed=hc_collapsed)
            nodes.extend(finals)
        head_rows = max(rows, int(lmhead_pad_rows or 0))
        if fg > 1 and runtime.max_num_batched_tokens > 0 and head_rows > runtime.max_num_batched_tokens:
            raise ModelingError(f"lmhead_tp_rows_exceed_capacity:{head_rows}>{runtime.max_num_batched_tokens}")
        matrix_rows = head_rows
        if head_rows > rows:
            pad = vocab_pad_rows_logical(op_id=prefix + "logits_hidden_pad", deps=(last,), stage=stage, requests=requests, phase=mode, dtype=model.activation_dtype, rows=rows, padded_rows=head_rows, width=model.hidden_size)
            nodes.append(pad)
            last = pad.op_id
        if fg > 1:
            (gather_hidden,) = vocab_collective_logical(op_id=prefix + "logits_hidden_gather", deps=(last,), stage=stage, requests=requests, phase=mode, dtype=model.activation_dtype, ranks=fg, rows=head_rows, width=model.hidden_size, family="allgather", stride=tp)
            nodes.append(gather_hidden)
            last = gather_hidden.op_id
            matrix_rows *= fg
        cols_per_rank = int(align_up(model.vocab_size, math.lcm(int(vocab_padding_size), head_tp))) // head_tp if vocab_padding_size > 0 else vocab_parallel_rows(model.vocab_size, head_tp)
        eff_vocab = head_tp * cols_per_rank
        tp_shard_vocab = fg * cols_per_rank
        logits = _tag_parameter_node_logical(
            _gemm_node_logical(
                op_id=prefix + "logits", deps=(last,), stage=stage, layer=FINAL_LAYER, requests=requests, m=matrix_rows,
                n=cols_per_rank, k=model.hidden_size, quant=require_model_quant(model), category="lm_head", phase=mode, family="logits",
                execution=oec.OpExecutionContract(token_work=oec.OpTokenWorkContract(
                    vocab_size=Slot.of(model.vocab_size), vocab_padded_size=Slot.of(eff_vocab),
                    vocab_cols_per_rank=Slot.of(cols_per_rank), selected_token_rows=Slot.of(float(rows)),
                )),
            ),
            category="lm_head",
        )
        if fg > 1:
            logits = replace(
                logits,
                sharding=replace(
                    logits.sharding, local_tp_applied=Slot.of(True),
                    local_tp_width=Slot.of(fg), local_tp_stride=Slot.of(tp),
                ),
            )
        logits_dt = logits.quant.output_format.text_or(model.activation_dtype)
        restored = logits
        if fg > 1:
            nodes.append(logits)
            (restored,) = vocab_collective_logical(
                op_id=prefix + "logits_vocab_gather", deps=(logits.op_id,), stage=stage, requests=requests,
                phase=mode, dtype=logits_dt, ranks=fg, rows=head_rows, width=cols_per_rank,
                family="alltoall", stride=tp,
            )
        if tp > 1:
            nodes.append(restored)
            dt, (role, _) = parse_dtype_code(logits_dt), _ssa_phase_pair(mode)
            g_builder = LogicalGraphBuilder(layer_idx=FINAL_LAYER, role=role, stage=stage, requests=requests)
            gx = g_builder.input("x", (head_rows, tp_shard_vocab), dt, producer=NodeId(restored.op_id))
            g_builder.collective(gx, kind="allgather", axis="tp", group_size=tp, name=prefix + "logits_gather")
            (raw_gather,) = g_builder.emit_logical_nodes()
            shard_bytes = _logical_bytes((head_rows, tp_shard_vocab), dt)
            restored = replace(
                raw_gather, data_deps=(restored.op_id,), ports=oc.EMPTY_OP_PORT_CONTRACT,
                logical_outputs=(TensorSpec("output", (head_rows, eff_vocab), dt, _logical_bytes((head_rows, eff_vocab), dt)),),
                sharding=oc.OpShardingContract(
                    group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")), collective=Slot.of("allgather"),
                    comm_group_size=Slot.of(tp), steps=Slot.of(tp - 1), wire_bytes=Slot.of(float((tp - 1) * shard_bytes)),
                ),
            )
        restored = publish_logits_logical(restored, rows=rows, vocab=model.vocab_size, storage_rows=head_rows, storage_vocab=eff_vocab)
        nodes.append(restored)
        last = restored.op_id
        if not rows and mode in {"draft", "draft_prefill"}:
            return tuple(nodes), no_sample_ready
        if not sample or not rows:
            return tuple(nodes), last
        sample_node = _vector_node_logical(op_id=prefix + "sample", deps=(last,), stage=stage, layer=FINAL_LAYER, requests=requests, phase=mode, family="sampling", dtype="fp32", shape=(rows, model.vocab_size))
        nodes.append(sample_node)
        return tuple(nodes), sample_node.op_id

def _representative_attention_logical(
    frontend: _FrontendBody, residual: _ResidualLike, *, layer: LayerPlan, rep_idx: int,
    local_views: _Views, local_requests: tuple[str, ...], local_tokens: int, mode: str, model: ModelSpec,
    runtime: Software | None, parallel: ParallelSpec, features: FeatureConfig | None,
    source_rows_by_replica: Sequence[int] | None, machine: Hardware | None, ready: str,
    attention_state: _AttentionState, physical_rank: int | None = None,
    gbsa_metadata_cache: _GbsaCache | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str, _BodyContext]:
    """Build the attention portion of a representative layer as pure SSA nodes."""
    caches, indices_map, topks, candidates = attention_state
    lyr, p, name = layer, parallel, f"s0.l{rep_idx}"
    common: _BodyContext = dict(prefix=name, plan=lyr, stage=0, requests=local_requests, tokens=local_tokens, model=model, mode=mode, residual_sources=(), features=features, source_rows_by_replica=source_rows_by_replica)
    pre_r, hidden, saved = residual.before_logical(
        _to_spec_residual_context({**common, "prefix": name + ".attention", "structure_block": "attention"}),
        ready,
    )
    norm1 = norm_logical(name=name + ".norm1", deps=(hidden,), stage=0, layer=rep_idx, requests=local_requests, tokens=local_tokens, width=model.hidden_size, model=model, mode=mode)
    attn_kwargs: _AttentionOptions = {}
    if physical_rank is not None:
        attn_kwargs["physical_rank"], attn_kwargs["explicit_physical_rank"] = int(physical_rank), False
    if lyr.attention == "gqa":
        attn_kwargs["gbsa_metadata_cache"] = gbsa_metadata_cache
    attn = frontend.attention[lyr.attention](
        prefix=name, plan=lyr, views=local_views, stage=0, deps=norm1.op_id, model=model, parallel=p,
        quant=(model.quant.value if model.quant.present else None), mode=mode, padded_tokens=local_tokens, cache_ids=caches,
        topk_ids=topks, index_cache_ids=indices_map, candidate_ids=candidates, stage_of=lambda _l: 0,
        cp_interleave_size=cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT),
        runtime=runtime, policy=frontend.attention_policy, machine=machine, **attn_kwargs,
    )
    attn_out = attn.last
    extra_norms: list[LogicalOpNode] = []
    if _has_sandwich_norm(lyr, model):
        post_attn = norm_logical(name=name + ".post_attn_norm", deps=(attn_out,), stage=0, layer=rep_idx, requests=local_requests, tokens=local_tokens, width=model.hidden_size, model=model, mode=mode)
        extra_norms.append(post_attn)
        attn_out = post_attn.op_id
    post_a, cur_prev = _residual_after_logical(residual, {**common, "prefix": name + ".attention", "structure_block": "attention"}, attn_out, saved)
    return (
        *_scope_logical(pre_r, "attention", "residual"), *_scope_logical((norm1,), "attention"),
        *_scope_logical(attn.nodes, "attention"), *_scope_logical(tuple(extra_norms), "attention"),
        *_scope_logical(_sandwich_residual_nodes_logical(post_a, lyr, model), "attention", "residual"),
    ), cur_prev, common


def _build_representative_body_logical(
    frontend: _FrontendBody, nodes: list[LogicalOpNode], *, active_rep_indices: Iterable[int],
    layers: Sequence[LayerPlan], arch_for_layer: Sequence[_Archetype], body_ready: str,
    runtime: Software, local_views: _Views, local_tokens: int, model: ModelSpec, mode: str,
    features: FeatureConfig | None, realizations: Sequence[_RoutingRealization | None],
    source_rows_by_replica: Sequence[int] | None, body_global_tokens: int | None,
    physical_rank: int | None, machine: Hardware | None, parallel: ParallelSpec,
) -> tuple[str, dict[_Archetype, str], dict[_Archetype, str], dict[_Archetype, tuple[str, tuple[LogicalOpNode, ...], str]]]:
    """Append one pure SSA representative layer per active archetype and record its boundaries."""
    cur_prev, local_requests, residual = body_ready, tuple(v.request_id for v in local_views), frontend.residuals["plain"]
    arch_input_id: dict[_Archetype, str] = {}
    arch_output_id: dict[_Archetype, str] = {}
    raw_attn_by_arch: dict[_Archetype, tuple[str, tuple[LogicalOpNode, ...], str]] = {}
    attention_state: _AttentionState = ({}, {}, {}, {})
    gbsa_metadata_cache: _GbsaCache = {}
    p = parallel
    for rep_idx in active_rep_indices:
        lyr, akey, in_id = layers[rep_idx], arch_for_layer[rep_idx], cur_prev
        arch_input_id[akey] = in_id
        attn_sub_raw, cur_prev, common = _representative_attention_logical(
            frontend, residual, layer=lyr, rep_idx=rep_idx, local_views=local_views, local_requests=local_requests,
            local_tokens=local_tokens, mode=mode, model=model, runtime=runtime, parallel=p, features=features,
            source_rows_by_replica=source_rows_by_replica, machine=machine, ready=in_id, attention_state=attention_state,
            physical_rank=physical_rank, gbsa_metadata_cache=gbsa_metadata_cache,
        )
        name = common["prefix"]
        if lyr.attention not in {"gdn", "kda", "projection_only", "unmodeled"}:
            raw_attn_by_arch[akey] = (in_id, attn_sub_raw, cur_prev)
        nodes.extend(attn_sub_raw)
        pre_f, hidden, saved = residual.before_logical(
            _to_spec_residual_context({**common, "prefix": name + ".ffn", "structure_block": "ffn"}),
            cur_prev,
        )
        nodes.extend(_scope_logical(pre_f, "ffn", "residual"))
        norm2 = norm_logical(name=name + ".norm2", deps=(hidden,), stage=0, layer=rep_idx, requests=local_requests, tokens=local_tokens, width=model.hidden_size, model=model, mode=mode)
        nodes.extend(_scope_logical((_pre_ffn_norm_boundary_logical(norm2, lyr, model),), "ffn"))
        ffn_runtime, caller = configure_moe_caller(runtime, model, lyr, features, tokens=local_tokens, global_tokens=body_global_tokens, source_rows=source_rows_by_replica, sequence_plan=None, phase=mode)
        ep_owner = _balanced_ep_owner(p, int(physical_rank), machine=machine) if physical_rank is not None and int(p.ep) > 0 else None
        ffn_nodes, cur_prev = frontend.ffn[lyr.ffn](
            caller=caller, **common, deps=norm2.op_id, parallel=p, global_tokens=body_global_tokens,
            routing=frontend.routing, routing_realization=realizations[rep_idx],
            moe_recipe="alltoall" if caller is not None else runtime.moe_recipe, mc2_chunks=runtime.mc2_chunks,
            overlap_shared=bool(runtime.multistream_overlap_shared_expert), runtime=ffn_runtime,
            sequence_plan=None,
            ep_owner=ep_owner,
            tp_lane=_resolved_tp_lane(p, physical_rank, machine=machine), pre_ffn_residual=saved if isinstance(saved, str) else None,
        )
        if caller is not None:
            ffn_nodes = bind_allgather_expert_inputs_logical(ffn_nodes, prefix=name, caller=caller, ep_owner=ep_owner or 0)
        if lyr.ffn == "moe" and p.ep == 1 and p.etp > 1 and p.tp > 1:
            ffn_nodes, cur_prev = restore_expert_tp_output_logical(ffn_nodes, cur_prev, prefix=name, tokens=local_tokens, top_k=lyr.top_k)
        nodes.extend(_scope_logical(ffn_nodes, "ffn"))
        cur_prev = _finish_sandwich_ffn_logical(nodes, cur_prev, name=name, layer=lyr, stage=0, index=rep_idx, requests=local_requests, tokens=local_tokens, model=model, mode=mode)
        post_f, cur_prev = _residual_after_logical(residual, {**common, "prefix": name + ".ffn", "structure_block": "ffn"}, cur_prev, saved)
        nodes.extend(_scope_logical(_sandwich_residual_nodes_logical(post_f, lyr, model), "ffn", "residual"))
        arch_output_id[akey] = _emit_layer_scalar_logical(nodes, cur_prev, name=name, stage=0, index=rep_idx, requests=local_requests, tokens=local_tokens, model=model, mode=mode)
    return cur_prev, arch_input_id, arch_output_id, raw_attn_by_arch
