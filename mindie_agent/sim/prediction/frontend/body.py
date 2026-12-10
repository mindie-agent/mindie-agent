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
from functools import partial
from typing import TYPE_CHECKING, NotRequired

from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.context_parallel import cp_interleave
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.engram import lower_engram
from mindie_agent.sim.catalog.ops import gemm_op, vector_op
from mindie_agent.sim.catalog.projection_roles import tag_parameter_op
from mindie_agent.sim.catalog.qwen4_exp import is_qwen4_exp_ple, lower_ple
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.feature_plan import SequenceParallelPolicy
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeSelection,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import attnres_builders
from mindie_agent.sim.prediction.frontend.body_spec import (
    lowrank_hyper_final_mixer as _lowrank_hyper_final_mixer,
)
from mindie_agent.sim.prediction.frontend.body_spec import (
    norm as _norm,
)
from mindie_agent.sim.prediction.frontend.body_spec import (
    pad_draft_attention_ports as _pad_draft_attention_ports,
)
from mindie_agent.sim.prediction.frontend.collective_builders import vocab_collective
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.features import FINAL_LAYER
from mindie_agent.sim.prediction.frontend.moe_builders import (
    bind_allgather_expert_inputs,
    configure_moe_caller,
    restore_expert_tp_output,
)
from mindie_agent.sim.prediction.frontend.norm_quant_rewrite import _ascend_native_norm_quant_scopes
from mindie_agent.sim.prediction.frontend.recurrent_builders import strip_excluded_native_kda
from mindie_agent.sim.prediction.frontend.sparse_builders import before_forward as _before_forward
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.operators.recurrent.leaf import is_recover_ssm_intent
from mindie_agent.sim.prediction.sharding import sequence_parallel
from mindie_agent.sim.prediction.sharding.local_tp import (
    publish_logits,
    vocab_pad_rows,
    vocab_tp_width,
)
from mindie_agent.sim.prediction.sharding.routing import (
    _balanced_ep_owner,
)
from mindie_agent.sim.prediction.sharding.routing import (
    select_realization as _select_realization,
)
from mindie_agent.sim.prediction.structure import stage_map
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model_types import LayerSequence, QuantSpec
from mindie_agent.sim.schema.parallel import AxisPartition, TensorShardingSpec, derive_reshard
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from typing import Protocol, TypedDict, Unpack

    from mindie_agent.sim.catalog.attention_common import AttentionResult
    from mindie_agent.sim.prediction.execution.rank_ledger import RankLedger
    from mindie_agent.sim.prediction.frontend.features import FeatureConfig
    from mindie_agent.sim.prediction.frontend.local_expert_reduce import LocalExpertReduce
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
    from mindie_agent.sim.schema.operators import OpSpec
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
    class _ReplaceAttentionOps(Protocol):
        def __call__(
            self, result: AttentionResult, /, *, ops: Sequence[OpSpec], last: str,
        ) -> AttentionResult: ...

    class _Norm(Protocol):
        def __call__(
            self, *, name: str, deps: Iterable[str], stage: int, layer: int,
            requests: tuple[str, ...], tokens: int, width: int, model: ModelSpec, mode: str,
        ) -> OpSpec: ...

    class _LowrankMixer(Protocol):
        def __call__(
            self, *, prefix: str, deps: str, stage: int, requests: tuple[str, ...],
            tokens: int, model: ModelSpec, mode: str,
        ) -> tuple[list[OpSpec], str]: ...

    class _PleBuilder(Protocol):
        def __call__(
            self, *, prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec,
            parallel: ParallelSpec, quant: QuantSpec | None, mode: str, padded_tokens: int,
            views: _Views, runtime: Slot[Software],
        ) -> tuple[list[OpSpec], str]: ...

    class _SelectSP(Protocol):
        def __call__(
            self, runtime: Software, model: ModelSpec, views: _Views, /, *,
            tokens: int, global_tokens: int | None, rank_ledger: RankLedger | None,
            valid_global_tokens: int | None, allow_draft_scope: bool,
        ) -> SequenceParallelPlan | None: ...

    class _SelectRouting(Protocol):
        def __call__(
            self, runtime: Software, layer: LayerPlan, /, *, phase: str,
            tokens: int, valid_tokens: int, global_tokens: int | None,
            token_shards: int, valid_source_tokens: int | None, replica: int, views: _Views,
            source_geometry: RankLedger | None, physical_rank: int | None,
            query_position: int | None, explicit_physical_rank: bool, machine: Hardware | None,
        ) -> _RoutingRealization | None: ...

    class _SelectAttnRes(Protocol):
        def __call__(
            self, runtime: Software, /, *, model: ModelSpec, phase: str, machine: Hardware | None,
        ) -> dict[str, bool] | None: ...

    class _AttnResFactory(Protocol):
        def start(
            self, *, model: ModelSpec, runtime: Software, ready: str, tokens: int,
            mode: str, requests: tuple[str, ...], optimize_prefill: bool,
        ) -> _AttnResState: ...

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

    class _ResidualBuilder(Protocol):
        def before(self, context: _ResidualContext, ready: str, /) -> tuple[Sequence[OpSpec], str, str]: ...
        def after(
            self, context: _ResidualContext, output: str, saved: str | None, /,
        ) -> tuple[Sequence[OpSpec], str]: ...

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
            index_cache_ids: _LayerIds, candidate_ids: _LayerIds, stage_of: Callable[[int], int],
            cp_interleave_size: int, runtime: Software | None, policy: AttentionPolicy,
            machine: Hardware | None, **options: Unpack[_AttentionOptions],
        ) -> AttentionResult: ...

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
        ) -> tuple[Sequence[OpSpec], str]: ...

    class _AttnResPoint(Protocol):
        @property
        def ops(self) -> Sequence[OpSpec]: ...
        @property
        def hidden_id(self) -> str: ...

    class _AttnResState(Protocol):
        pending_mlp_id: str | None
        prefix_id: str
        bank_ids: tuple[str | None, ...]

        def prepare(self, *, prefix: str, layer: LayerPlan, stage: int) -> _AttnResPoint: ...
        def attention_added(
            self, *, prefix: str, layer: LayerPlan, stage: int, attention_id: str,
        ) -> _AttnResPoint: ...
        def defer_mlp(self, mlp_id: str, /) -> None: ...
        def final(self, *, prefix: str, last_layer: LayerPlan, stage: int) -> _AttnResPoint: ...


norm: _Norm = _norm
lowrank_hyper_final_mixer: _LowrankMixer = _lowrank_hyper_final_mixer
before_forward: Callable[[list[OpSpec], str], list[OpSpec]] = _before_forward
select_realization: _SelectRouting = _select_realization

_SAMPLING_OPS_PER_LOGIT = 5
_HIDDEN_SELECTION_INDEX_BYTES = 8
_HC_COLLAPSE_SIGMOID_OPS = 4
_HC_COLLAPSE_FP32_BYTES = 4
_SANDWICH_MIN_NORMS_PER_LAYER = 4
_SIBLING_PROJECTION_FAMILIES = frozenset({
    "qkv_projection",
    "gate_up_projection",
    "gate_projection",
    "projection",
    "index_projection",
    "gemm",
})
_PACKED_SIBLING_FAMILIES = frozenset({"qkv_projection", "gate_up_projection"})


def _derive_pp_link_bytes(
    *, role: str, rows: int, width: int, elem_bytes: int | float | None, stage_delta: int,
) -> int:
    """Delegate PP point-to-point directional bytes to single-source ``derive_reshard``."""
    spec = TensorShardingSpec(
        tensor_role=role,
        logical_shape=(max(0, int(rows)), max(0, int(width))),
        partitions=(AxisPartition("stage", "pp", 1),),
    )
    return derive_reshard(
        spec, spec, elem_bytes=Slot.of(elem_bytes) if elem_bytes is not None else Slot(), pp_stage_delta=int(stage_delta),
    ).directional_bytes_per_rank


def _derive_tp_allgather_link_bytes(
    *, role: str, rows: int, width: int, tp: int, elem_bytes: int | float | None,
) -> int:
    """Delegate TP AllGather directional bytes to single-source ``derive_reshard``."""
    shape = (max(0, int(rows)), max(0, int(width)))
    src = TensorShardingSpec(
        tensor_role=role,
        logical_shape=shape,
        partitions=(AxisPartition("vocab", "tp", max(1, int(tp)), dim=Slot.of(1)),),
    )
    dst = TensorShardingSpec(
        tensor_role=role,
        logical_shape=shape,
        partitions=(AxisPartition("vocab", "replicated", 1, dim=Slot.of(1)),),
    )
    return derive_reshard(
        src, dst, elem_bytes=Slot.of(elem_bytes) if elem_bytes is not None else Slot(),
    ).directional_bytes_per_rank


def _contiguous_layout(shape: tuple[int, ...]) -> TensorLayoutDeclaration:
    layout = TensorLayout.contiguous(shape)
    return TensorLayoutDeclaration(
        shape=Slot.of(shape), strides=layout.strides, storage_shape=Slot.of(shape), format="contiguous",
    )


def _emit_pipeline_transfer(
    ops: list[OpSpec], *, op_id: str, source: str, stage: int, destination: int,
    layer: int, requests: tuple[str, ...], mode: str, recipe: str,
    rows: int, width: int, dtype: str, tp: int,
) -> str:
    transfer_shape = (rows, width)
    elements = rows * width
    sliced = tp > 1 and elements > 0 and elements % tp == 0
    send_shape = (1, elements // tp) if sliced else transfer_shape
    element_bytes = dtype_bytes(dtype)
    transfer = comm_op(
        op_id=op_id, deps=(source,), stage=stage, layer=layer, requests=requests,
        family="pp_p2p", phase=mode, recipe=recipe, shape=send_shape, dtype=dtype,
        link_bytes=_derive_pp_link_bytes(
            role=recipe, rows=send_shape[0], width=send_shape[1],
            elem_bytes=element_bytes, stage_delta=destination - stage,
        ),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("pp")), destination_stage=Slot.of(destination)),
        ports=OpPortContract(output_layout=Slot.of(_contiguous_layout(send_shape))),
    )
    ops.append(transfer)
    if not sliced:
        return transfer.op_id
    gather = comm_op(
        op_id=f"{op_id}.tp_gather", deps=(transfer.op_id,), stage=destination, layer=-1,
        requests=requests, family="allgather", phase=mode, recipe="pipeline_tp_allgather", dtype=dtype,
        shape=transfer_shape, link_bytes=_derive_tp_allgather_link_bytes(
            role=recipe, rows=1, width=elements, tp=tp, elem_bytes=element_bytes,
        ),
        # Transport includes capture padding in both the slice and the restore.
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), steps=Slot.of(tp - 1)),
        ports=OpPortContract(output_layout=Slot.of(_contiguous_layout(transfer_shape))),
    )
    ops.append(gather)
    return gather.op_id


def _logical_projection_input(op: OpSpec, by_id: Mapping[str, OpSpec]) -> str:
    """Resolve the canonical pre-quantized input tensor producer for sibling grouping."""
    for dep_id in op.deps:
        producer = by_id.get(dep_id)
        if producer is None:
            return dep_id
        if producer.family == "quantize" and producer.deps:
            return producer.deps[0]
        if producer.family not in _SIBLING_PROJECTION_FAMILIES:
            return dep_id
    return op.deps[0] if op.deps else ""


def derive_sibling_group_keys(ops: Iterable[OpSpec]) -> dict[str, str]:
    """Derive deterministic ``sibling_group_key`` for QKV/GateUp/QKVZBA sibling projections.

    Pure structural projection over already-emitted ``OpSpec``s: shares input
    producer, layer/stage/block scope, and sharding signature without mutating
    any ``OpSpec`` metadata (zero ``graph_id`` or ``T_sim`` drift).
    """
    by_id = {op.op_id: op for op in ops}
    buckets: dict[tuple[str, int, int, str, str, str], list[OpSpec]] = {}
    for op in ops:
        if op.layer < 0 or op.family not in _SIBLING_PROJECTION_FAMILIES:
            continue
        lowering = op.execution.lowering
        if lowering.structure_role.text_or("") == "residual":
            continue
        block = lowering.structure_block.text_or("")
        if not block:
            continue
        input_id = _logical_projection_input(op, by_id)
        if not input_id:
            continue
        op_scope = (
            "draft"
            if (op.phase in {"draft", "draft_prefill"} or op.op_id.startswith("draft"))
            else "target"
        )
        shard_tag = op.execution.moe.ffn_category.text_or("") or (
            "attn_out" if op.family in {"o_projection", "down_projection"} else "col_tp"
        )
        key = (op_scope, int(op.stage), int(op.layer), block, input_id, shard_tag)
        buckets.setdefault(key, []).append(op)
    result: dict[str, str] = {}
    for (op_scope, stage, layer, block, input_id, shard_tag), members in buckets.items():
        has_packed = any(
            m.family in _PACKED_SIBLING_FAMILIES
            or bool(m.ports.packed_projection_slices)
            for m in members
        )
        if len(members) < 2 and not has_packed:
            continue
        group_key = f"{op_scope}:s{stage}.l{layer}.{block}.{shard_tag}:{input_id}"
        for member in members:
            result[member.op_id] = group_key
    return result


def _has_sandwich_norm(layer: LayerPlan, model: ModelSpec) -> bool:
    """Return True iff the layer declares sandwich (4-norm) post-attention/post-FFN norms."""
    if bool(layer.has_sandwich_norm):
        return True
    facts = dict(model.catalog_facts or ())
    norm_cfg = facts.get("normalization")
    if not isinstance(norm_cfg, dict):
        return False
    count = norm_cfg.get("norms_per_layer") or 0
    if not isinstance(count, (int, float, str)):
        raise TypeError(
            "int() argument must be a string, a bytes-like object or a real number, "
            f"not '{type(count).__name__}'"
        )
    return int(count) >= _SANDWICH_MIN_NORMS_PER_LAYER


def _mhc_mean_collapse_ops(
    model: ModelSpec, ready: str, *, prefix: str, mode: str, stage: int, tokens: int,
    requests: tuple[str, ...], hc_mult: int,
) -> tuple[list[OpSpec], str]:
    """Parameterless ``x.mean(dim=1)`` contraction across ``hc_mult`` streams (0 matrix FLOPs)."""
    h = int(model.hidden_size)
    act_bytes = dtype_bytes(model.activation_dtype)
    mean = vector_op(
        op_id=prefix + "hc_head_mean", deps=(ready,), stage=stage,
        layer=FINAL_LAYER, requests=requests,
        elements=tokens * h, ops_per_element=hc_mult,
        dtype=model.activation_dtype, family="mhc", phase=mode,
        recipe="hc_final_collapse_mean", shape=Slot.of((tokens, h)),
        read_bytes_override=Slot.of(tokens * hc_mult * h * act_bytes),
        write_bytes_override=Slot.of(tokens * h * act_bytes),
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult)),
        ),
    )
    return [mean], mean.op_id


def _mhc_stream_collapse_ops(
    model: ModelSpec, ready: str, *, prefix: str, mode: str, stage: int, tokens: int,
    requests: tuple[str, ...], hc_mult: int,
) -> tuple[list[OpSpec], str]:
    """Collapse ``hc_mult`` hyper-connection streams into one hidden state before final norm."""
    h = int(model.hidden_size)
    act_bytes = dtype_bytes(model.activation_dtype)
    fp32_quant = QuantSpec(name="hc_head_fp32", weight_format="fp32", activation_format="fp32")
    proj = gemm_op(
        op_id=prefix + "hc_head_proj", deps=(ready,), stage=stage,
        layer=FINAL_LAYER, requests=requests,
        m=tokens, n=hc_mult, k=hc_mult * h, quant=fp32_quant,
        category="mhc_final_collapse", phase=mode, family="gemm",
        recipe="hc_final_collapse_proj",
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult)),
        ),
    )
    sig = vector_op(
        op_id=prefix + "hc_head_sigmoid", deps=(proj.op_id,), stage=stage,
        layer=FINAL_LAYER, requests=requests,
        elements=tokens * hc_mult, ops_per_element=_HC_COLLAPSE_SIGMOID_OPS,
        dtype="fp32", family="sigmoid", phase=mode, recipe="hc_final_collapse_sigmoid",
        shape=Slot.of((tokens, hc_mult)),
    )
    mix = vector_op(
        op_id=prefix + "hc_head_mix", deps=(ready, sig.op_id), stage=stage,
        layer=FINAL_LAYER, requests=requests,
        elements=tokens * h, ops_per_element=2 * hc_mult,
        dtype=model.activation_dtype, family="mhc", phase=mode,
        recipe="hc_final_collapse_mix", shape=Slot.of((tokens, h)),
        read_bytes_override=(Slot.of(tokens * hc_mult * h * act_bytes
                             + tokens * hc_mult * _HC_COLLAPSE_FP32_BYTES)),
        write_bytes_override=Slot.of(tokens * h * act_bytes),
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult)),
        ),
    )
    return [proj, sig, mix], mix.op_id


def _sandwich_residual_ops(
    ops: Sequence[OpSpec], layer: LayerPlan, model: ModelSpec,
) -> Sequence[OpSpec]:
    if not _has_sandwich_norm(layer, model):
        return ops
    # The sandwich exposes this Add between independently materialized norms.
    # The residual_norm rewrite owns only the residual_add recipe.
    return [
        replace(op, family="add", recipe="sandwich_residual_add")
        if op.recipe == "residual_add" else op
        for op in ops
    ]


def _pre_ffn_norm_boundary(op: OpSpec, layer: LayerPlan, model: ModelSpec) -> OpSpec:
    # Preserve the checkpoint weight read at the independently materialized norm.
    return replace(op, source_boundary="kernel") if _has_sandwich_norm(layer, model) else op


def _finish_sandwich_ffn(
    ops: list[OpSpec], previous: str, *, name: str, layer: LayerPlan,
    stage: int, index: int, requests: tuple[str, ...], tokens: int, model: ModelSpec, mode: str,
) -> str:
    if not _has_sandwich_norm(layer, model):
        return previous
    post_ffn = norm(
        name=name + ".post_ffn_norm", deps=(previous,), stage=stage, layer=index,
        requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode,
    )
    ops.extend(_scope((post_ffn,), "ffn"))
    return post_ffn.op_id


def _emit_layer_scalar(
    ops: list[OpSpec], previous: str, *, name: str, stage: int, index: int,
    requests: tuple[str, ...], tokens: int, model: ModelSpec, mode: str,
) -> str:
    normalization = declared_field(model.catalog_facts, "normalization").value_or({})
    if not isinstance(normalization, dict) or not normalization.get("layer_scalar"):
        return previous
    shape = (tokens, model.hidden_size)
    elements = math.prod(shape)
    act_bytes = dtype_bytes(model.activation_dtype)
    scale = vector_op(
        op_id=name + ".layer_scalar", deps=(previous,), stage=stage, layer=index,
        requests=requests, elements=elements, ops_per_element=1, dtype=model.activation_dtype,
        family="elementwise", phase=mode, recipe="layer_scalar", shape=Slot.of(shape),
        read_bytes_override=Slot.of((elements + 1) * act_bytes),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Mul")))),
        ports=OpPortContract(tensor_inputs=(
            TensorGeometry(PortName("x1"), shape=Slot.of(shape)),
            TensorGeometry(PortName("x2"), shape=Slot.of((1,))),
        )),
    )
    ops.extend(_scope((scale,), "ffn"))
    return scale.op_id


def _scope(ops: Iterable[OpSpec], block: str, role: str = "body") -> list[OpSpec]:
    """The composing builder owns scope; operator names do not identify it."""
    return [
        tag_parameter_op(_fused_parameter_views(op).with_execution(replace(
            op.execution,
            lowering=replace(
                op.execution.lowering, structure_block=Slot.of(op_enums.parse_structure_block(block)), structure_role=Slot.of(op_enums.parse_structure_role(role)),
            ),
        )))
        for op in ops
    ]


def _fused_parameter_views(op: OpSpec) -> OpSpec:
    """Carry absorbed parameter operands into the logical graph's source views."""
    mega = op.execution.moe.megamoe_geometry
    if mega.present and mega.value.shared_intermediate > 0 and op.op_id.endswith(".join"):
        operands = tuple(TensorGeometry(PortName(name)) for name in ("shared_gate", "shared_up", "shared_down"))
        return op.with_ports(replace(op.ports, source_views=(*op.ports.source_views, *operands)))
    call = op.execution.lowering.native_call
    attention = op.execution.attention.attention_contract
    if call.present and attention.present and attention.value.geometry.prolog.present:
        return op.with_ports(replace(op.ports, source_views=(*op.ports.source_views, *call.value.inputs)))
    return op


def _strip_recover_intents(ops: Iterable[OpSpec]) -> tuple[OpSpec, ...]:
    """Remove deferred commit intents and reconnect their consumers.

    A body/model assembly prices only forward work; the post-acceptance state
    publication belongs to the service assembly, so a leftover deferred intent
    must never make a pure body depend on a sampling event.
    """
    intents = {op.op_id: op for op in ops if is_recover_ssm_intent(op)}
    if not intents:
        return tuple(ops)

    def resolve(dep: str, seen: frozenset[str]) -> tuple[str, ...]:
        if dep not in intents or dep in seen:
            return (dep,)
        parents = tuple(
            parent for parent in intents[dep].deps
            if parent != dep)
        return tuple(
            item for parent in parents
            for item in resolve(parent, seen | {dep}))

    result = []
    for op in ops:
        if op.op_id in intents:
            continue
        parents: dict[str, None] = dict.fromkeys(
            parent for dep in op.deps for parent in resolve(dep, frozenset()))
        deps = tuple(parents)
        result.append(replace(op, deps=deps) if deps != op.deps else op)
    return tuple(result)


def _verify_query_len(view: RequestView) -> int:
    """Expand decode query length by proposal count ONCE without double-counting."""
    return view.verify_query_len


def _expand_target_cohort_views(
    cohort_views_by_replica: _CohortViews | None, *, include_spec_tokens: bool = True,
) -> _CohortViews | None:
    """Expand speculative verification rows once across every DP cohort member."""
    if cohort_views_by_replica is None:
        return None
    if not include_spec_tokens:
        return {member: tuple(grp) for member, grp in cohort_views_by_replica.items()}
    return {
        member: tuple(
            replace(view, q_len=_verify_query_len(view))
            for view in grp
        )
        for member, grp in cohort_views_by_replica.items()
    }


def _dcp_cohort_context(
    parallel: ParallelSpec, replica: int, views: _Views, cohort_views_by_replica: _CohortViews | None,
    *, include_spec_tokens: bool = True,
) -> tuple[_MemberViews | None, int, bool]:
    """Resolve cross-DP DCP cohort member views and local position for one replica."""
    if not bool(parallel.cp_spans_dp):
        return None, 0, False
    dp_w = max(1, int(parallel.dcp_dp_width or 1))
    first = (int(replica) // dp_w) * dp_w
    members = tuple(range(first, min(int(parallel.dp), first + dp_w)))
    expanded = _expand_target_cohort_views(
        cohort_views_by_replica, include_spec_tokens=include_spec_tokens,
    )
    if expanded is not None:
        by_member = tuple(tuple(expanded.get(m, ())) for m in members)
        pos = members.index(int(replica)) if int(replica) in members else 0
    else:
        by_member = tuple(tuple(views) for _ in members)
        pos = 0
    has_decode = any(v.phase != "prefill" for grp in by_member for v in grp)
    return by_member, pos, has_decode


def _resolve_hc_final_collapse(model: ModelSpec) -> tuple[int, str]:
    """Return ``(hc_mult, collapse_mode)`` across active hyper-connection layers."""
    hc_plans = [
        plan for plan in model.layer_plans
        if plan.hyper_connections and int(plan.hc_mult or 1) > 1
    ]
    hc_mult = max((int(plan.hc_mult or 1) for plan in hc_plans), default=1)
    collapse_modes = {
        str(plan.hc_final_collapse or "learned").strip().lower()
        for plan in hc_plans
    }
    collapse_mode = (
        "none" if "none" in collapse_modes
        else "mean" if "mean" in collapse_modes
        else "learned"
    )
    return hc_mult, collapse_mode


def _select_body_sp(
    runtime: Software, model: ModelSpec, views: _Views, *, tokens: int, global_tokens: int | None,
    rank_ledger: RankLedger | None, cohort_valid: int | None, mode: str,
) -> SequenceParallelPlan | None:
    """Resolve sequence-parallel plan directly through canonical W1 selector."""
    select: _SelectSP = sequence_parallel.select
    return select(
        runtime, model, views, tokens=tokens,
        global_tokens=global_tokens, rank_ledger=rank_ledger,
        valid_global_tokens=cohort_valid,
        allow_draft_scope=(mode == "draft"),
    )


def _close_body_sp(
    ops: list[OpSpec], previous: str, *, sp: SequenceParallelPlan, model: ModelSpec,
    stages: Sequence[int], prefix: str, requests: tuple[str, ...], mode: str,
    hc_collapse_before_sp_gather: bool, stage_end: int | None = None,
) -> str:
    """Emit optional pre-gather mHC collapse, SP output AllGather, and trim."""
    if stage_end is None:
        stage_end = stages[-1] if stages else 0
    hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
    has_lowrank = any(plan.hc_lowrank > 0 for plan in model.layer_plans)
    gather_width = model.hidden_size
    if hc_mult > 1:
        if hc_collapse_before_sp_gather:
            if has_lowrank:
                c_ops, previous = lowrank_hyper_final_mixer(
                    prefix=prefix + "final", deps=previous, stage=stage_end,
                    requests=requests, tokens=sp.tokens_local, model=model, mode=mode,
                )
                ops.extend(c_ops)
            elif collapse_mode == "mean":
                c_ops, previous = _mhc_mean_collapse_ops(
                    model, previous, prefix=prefix, mode=mode, stage=stage_end,
                    tokens=sp.tokens_local, requests=requests, hc_mult=hc_mult,
                )
                ops.extend(c_ops)
            elif collapse_mode == "learned":
                c_ops, previous = _mhc_stream_collapse_ops(
                    model, previous, prefix=prefix, mode=mode, stage=stage_end,
                    tokens=sp.tokens_local, requests=requests, hc_mult=hc_mult,
                )
                ops.extend(c_ops)
            else:
                gather_width = hc_mult * model.hidden_size
        else:
            gather_width = hc_mult * model.hidden_size
    gathered = sequence_parallel.allgather(
        plan=sp, op_id=prefix + "sp_output_gather", deps=(previous,),
        stage=stage_end, layer=-1, requests=requests, phase=mode,
        width=gather_width, dtype=model.activation_dtype)
    ops.append(gathered)
    previous = gathered.op_id
    physical_rows: int = sp.physical_global
    if physical_rows > sp.input_rows:
        trimmed = sequence_parallel.output_trim(
            plan=sp, op_id=prefix + "sp_output_trim", deps=(previous,),
            stage=stage_end, layer=-1, requests=requests, phase=mode,
            width=gather_width, dtype=model.activation_dtype)
        ops.append(trimmed)
        previous = trimmed.op_id
    return previous


def _has_nonuniform_expert_routing(model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec) -> bool:
    """True when declared expert routing assigns unequal probability across EP ranks."""
    ep = int(parallel.ep or 1)
    if ep <= 1 or layer.ffn != "moe" or int(layer.num_experts) <= 0:
        return False
    routing = tuple(model.expert_routing or ())
    return len(routing) > 1 and len(set(routing)) > 1


def _resolved_tp_lane(
    parallel: ParallelSpec, physical_rank: int | None, *, machine: Hardware | None = None,
) -> int | None:
    """Resolve an explicit physical rank to its placement TP lane ``0..tp-1``."""
    if physical_rank is None:
        return None
    if machine is None:
        raise ModelingError(f"tp_lane_requires_physical_placement:{physical_rank}")
    from mindie_agent.sim.schema.parallel import GlobalRank
    placement = machine.validate_placement(parallel)
    return placement.coord_for_physical_rank(GlobalRank(int(physical_rank))).tp_lane


def _body_output_width(
    model: ModelSpec, last_layer: LayerPlan, *, attn_state: _AttnResState | None,
    sp_closed: bool, hc_collapse_before_sp_gather: bool,
) -> int:
    """Hidden channel width produced at the end of ``body`` before final norm/logits."""
    if sp_closed:
        hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
        if hc_mult <= 1:
            return int(model.hidden_size)
        has_lowrank = any(plan.hc_lowrank > 0 for plan in model.layer_plans)
        collapsed = hc_collapse_before_sp_gather and (has_lowrank or collapse_mode in {"mean", "learned"})
        return int(model.hidden_size) if collapsed else int(hc_mult * model.hidden_size)
    if attn_state is not None:
        return int(model.hidden_size)
    hc_mult = (
        max(1, int(last_layer.hc_mult or 1))
        if last_layer.hyper_connections else 1
    )
    return int(model.hidden_size) * hc_mult


class _FrontendBody:
    graph: GraphPolicy
    _prev_work_ops: tuple[OpSpec, ...] | None
    features: FeatureConfig | None
    attention: Mapping[str, _AttentionBuilder]
    attention_policy: AttentionPolicy
    ffn: Mapping[str, _FfnBuilder]
    residuals: Mapping[str, _ResidualBuilder]
    routing: RoutingPolicy

    def _reuse_identical_ops(self, ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]:
        ops = tuple(tag_parameter_op(op) for op in ops)
        prev = self._prev_work_ops
        if prev is not None and len(prev) == len(ops):
            reused = tuple(
                p_op if p_op == n_op else n_op
                for p_op, n_op in zip(prev, ops, strict=True)
            )
            self._prev_work_ops = reused
            return reused
        self._prev_work_ops = ops
        return ops


    def _lower_body_attention(
        self, ops: list[OpSpec], previous: str, *, common: _BodyContext, name: str,
        layer: LayerPlan, stage: int, index: int, model: ModelSpec, runtime: Software,
        views: _Views, mode: str, tokens: int, requests: tuple[str, ...], p: ParallelSpec,
        sp: SequenceParallelPlan | None, attn_state: _AttnResState | None, residual: _ResidualBuilder,
        caches: _CacheIds, indices: _LayerIds, topks: _LayerIds, candidates: _LayerIds,
        stages: Sequence[int], reuse_index_selection: bool, dcp_cohort_views: _MemberViews | None,
        dcp_local_pos: int, has_dcp_decode: bool, rank_ledger: RankLedger | None,
        physical_rank: int | None, explicit_physical_rank: bool, machine: Hardware | None,
        replica: int | None = None, gbsa_metadata_cache: _GbsaCache | None = None,
    ) -> tuple[str, str, str | None]:
        """[Cohesive-Pipeline] Lower the residual, attention and context-parallel edges for one body layer."""
        saved = None
        if tokens:
            if attn_state is not None:
                prepared = attn_state.prepare(
                    prefix=name + ".attention", layer=layer, stage=stage)
                ops.extend(_scope(prepared.ops, "attention", "residual"))
                hidden = prepared.hidden_id
            else:
                if layer.engram and is_qwen4_exp_ple(model.engram):
                    # Preserve the caller's nullable quantization argument. PLE
                    # validates the table before its projection consumes quant.
                    build_ple: _PleBuilder = partial(lower_ple)
                    extra, previous = build_ple(
                        prefix=name, plan=layer, stage=stage, deps=previous,
                        model=model, parallel=p, quant=(model.quant.value if model.quant.present else None), mode=mode,
                        padded_tokens=tokens, views=views, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT)
                    ops.extend(extra)
                pre, hidden, saved = residual.before(
                    {**common, "prefix": name + ".attention", "structure_block": "attention"}, previous)
                ops.extend(_scope(pre, "attention", "residual"))
                if layer.hc_lowrank <= 0:
                    normalization = norm(
                        name=name + ".norm1", deps=(hidden,), stage=stage, layer=index,
                        requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode,
                    )
                    ops.extend(_scope((normalization,), "attention"))
                    hidden = normalization.op_id
            attention_ready = hidden
            sp_attn = sp if sp and sp.applies_to_attention else None
            if sp_attn:
                gathered = sequence_parallel.allgather(
                    plan=sp_attn, op_id=name + ".attention.sp_gather",
                    deps=(attention_ready,), stage=stage, layer=index,
                    requests=requests, phase=mode, width=model.hidden_size,
                    dtype=model.activation_dtype)
                ops.extend(_scope((gathered,), "attention"))
                attention_ready = gathered.op_id
                physical_rows: int = sp_attn.physical_global
                if physical_rows != sp_attn.attention_tokens:
                    sliced = sequence_parallel.attention_input(
                        plan=sp_attn, op_id=name + ".attention.sp_input_view",
                        deps=(attention_ready,), stage=stage, layer=index,
                        requests=requests, phase=mode, width=model.hidden_size,
                        dtype=model.activation_dtype)
                    ops.extend(_scope((sliced,), "attention"))
                    attention_ready = sliced.op_id
            selection_kwargs: _AttentionOptions = {}
            if reuse_index_selection and layer.attention == "mla":
                selection_kwargs["reuse_index_selection"] = True
                selection_kwargs["shared_topk"] = topks
            if dcp_cohort_views is not None and layer.attention in {"gqa", "mla"}:
                selection_kwargs["dcp_cohort_views_by_member"] = dcp_cohort_views
                selection_kwargs["dcp_local_pos"] = dcp_local_pos
            if layer.attention in {"gqa", "mla", "gdn", "kda"}:
                selection_kwargs["physical_rank"] = (
                    physical_rank if physical_rank is not None
                    else (rank_ledger.owner if rank_ledger is not None else None)
                )
                selection_kwargs["explicit_physical_rank"] = bool(explicit_physical_rank)
            if layer.attention == "gqa":
                selection_kwargs["gbsa_metadata_cache"] = gbsa_metadata_cache
            attention = self.attention[layer.attention](
                prefix=name, plan=layer, views=views, stage=stage, deps=attention_ready,
                model=model, parallel=p, quant=(model.quant.value if model.quant.present else None), mode=mode,
                padded_tokens=sp_attn.attention_tokens if sp_attn else tokens,
                cache_ids=caches, topk_ids=topks, index_cache_ids=indices,
                candidate_ids=candidates, stage_of=lambda layer: stages[layer],
                cp_interleave_size=cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT), runtime=runtime,
                policy=self.attention_policy, machine=machine,
                **selection_kwargs,
            )
            if sp_attn:
                attention_ops, attention_last = sequence_parallel.close_output(
                    attention.ops, attention.last, plan=sp_attn, width=model.hidden_size,
                    dtype=model.activation_dtype, input_rows=sp_attn.attention_tokens,
                    machine=machine, replica=replica, physical_rank=physical_rank)
                replace_ops: _ReplaceAttentionOps = replace
                attention = replace_ops(attention, ops=attention_ops, last=attention_last)
            attention_rows = sp_attn.attention_tokens if sp_attn else tokens
            if (mode == "draft" and layer.attention in {"gqa", "mla", "kda"} and p.cp == 1
                    and attention_rows > sum(view.q_len for view in views)):
                attention = replace(attention, ops=_pad_draft_attention_ports(attention.ops, attention_rows))
            ops.extend(_scope(attention.ops, "attention"))
            for mapping, result in ((caches, attention.cache_store_id), (indices, attention.index_store_id),
                                    (topks, attention.topk_id), (candidates, attention.candidate_id)):
                if result.present:
                    mapping[layer.index] = result.value
            if attention.index_store_id.present:
                caches["index", layer.index] = attention.index_store_id.value
            if attn_state is not None:
                attn_res = attn_state.attention_added(
                    prefix=name + ".ffn", layer=layer, stage=stage,
                    attention_id=attention.last)
                ops.extend(_scope(attn_res.ops, "ffn", "residual"))
            else:
                attn_out = attention.last
                if _has_sandwich_norm(layer, model):
                    post_attn = norm(
                        name=name + ".post_attn_norm", deps=(attn_out,), stage=stage,
                        layer=index, requests=requests, tokens=tokens,
                        width=model.hidden_size, model=model, mode=mode,
                    )
                    ops.extend(_scope((post_attn,), "attention"))
                    attn_out = post_attn.op_id
                post, previous = residual.after({**common, "prefix": name + ".attention",
                                                "structure_block": "attention"},
                                                attn_out, saved)
                ops.extend(_scope(_sandwich_residual_ops(post, layer, model), "attention", "residual"))
            if layer.engram and not is_qwen4_exp_ple(model.engram):
                if attn_state is not None:
                    raise ModelingError("attn_res_selected_with_engram_unsupported")
                extra, previous = lower_engram(
                    prefix=name, plan=layer, stage=stage, deps=previous,
                    model=model, parallel=p, quant=model.quant.value, mode=mode,
                    padded_tokens=tokens, views=views, runtime=runtime,
                )
                ops.extend(extra)
            if attn_state is not None:
                hidden = attn_res.hidden_id
            else:
                pre, hidden, saved = residual.before(
                    {**common, "prefix": name + ".ffn", "structure_block": "ffn"}, previous)
                ops.extend(_scope(pre, "ffn", "residual"))
                if layer.hc_lowrank <= 0:
                    normalization = norm(
                        name=name + ".norm2", deps=(hidden,), stage=stage, layer=index,
                        requests=requests, tokens=tokens, width=model.hidden_size, model=model, mode=mode,
                    )
                    ops.extend(_scope((_pre_ffn_norm_boundary(normalization, layer, model),), "ffn"))
                    hidden = normalization.op_id
        elif has_dcp_decode and layer.attention in {"gqa", "mla"}:
            attention = self.attention[layer.attention](
                prefix=name, plan=layer, views=(), stage=stage, deps=previous,
                model=model, parallel=p, quant=(model.quant.value if model.quant.present else None), mode=mode,
                padded_tokens=0, cache_ids=caches, topk_ids=topks,
                index_cache_ids=indices, candidate_ids=candidates,
                stage_of=lambda layer: stages[layer],
                cp_interleave_size=cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT), runtime=runtime,
                policy=self.attention_policy, machine=machine,
                dcp_cohort_views_by_member=dcp_cohort_views,
                dcp_local_pos=dcp_local_pos,
                physical_rank=(
                    physical_rank if physical_rank is not None
                    else (rank_ledger.owner if rank_ledger is not None else None)
                ),
                explicit_physical_rank=bool(explicit_physical_rank),
            )
            ops.extend(_scope(attention.ops, "attention"))
            previous = attention.last
            hidden = previous
        else:
            hidden = previous
        return previous, hidden, saved

    def _lower_body_ffn(
        self, ops: list[OpSpec], previous: str, hidden: str, saved: str | None, *,
        common: _BodyContext, name: str, layer: LayerPlan, stage: int, index: int,
        model: ModelSpec, runtime: Software, views: _Views, mode: str, tokens: int,
        requests: tuple[str, ...], p: ParallelSpec, sp: SequenceParallelPlan | None,
        sequence_policy: SequenceParallelPolicy,
        attn_state: _AttnResState | None, residual: _ResidualBuilder,
        routing_global_tokens: int | None, global_tokens: int | None, routing_views: _Views | None,
        rank_ledger: RankLedger | None, physical_rank: int | None, replica: int,
        query_position: int | None, explicit_physical_rank: bool = False,
        multi_replica_ep: bool = False, machine: Hardware | None = None,
    ) -> str:
        if tokens or layer.ffn == "moe":
            routing_tokens = (routing_global_tokens
                              if routing_global_tokens is not None
                              else global_tokens)
            # explicit token ledgers match genuine serving request views or
            # an optional target-graph correlation passed by the caller.
            realization_views = routing_views if routing_views is not None else views
            sp_entry = sp if sp and sp.stage_entry_active else None
            sp_dense = sp if sp and sp.applies_to_dense_ffn else None
            sp_moe = sp if sp and sp.applies_to_moe else None
            realization = (select_realization(
                runtime, layer, phase=mode, tokens=tokens,
                valid_tokens=(rank_ledger.valid[rank_ledger.owner] if rank_ledger and sp_entry else
                              sp_entry.valid_per_tp[0] if sp_entry else sum(view.logical_q_len for view in views)),
                global_tokens=routing_tokens,
                token_shards=(p.tp if sp_entry and (rank_ledger is not None or routing_tokens is None
                                                    or routing_tokens >= tokens * p.tp) else 1),
                valid_source_tokens=sp_entry.valid_global if sp_entry else None, replica=replica,
                views=realization_views, source_geometry=rank_ledger,
                physical_rank=(rank_ledger.owner if rank_ledger is not None else physical_rank),
                query_position=query_position,
                explicit_physical_rank=bool(explicit_physical_rank), machine=machine)
                if layer.ffn == "moe" else None)
            ffn_tokens = tokens
            replicated_sp_dense = bool(
                sp_dense and layer.ffn == "dense"
                and sequence_policy.replicated_sp_dense_ffn
            )
            if sp_dense and layer.ffn == "dense" and not replicated_sp_dense:
                gathered = sequence_parallel.allgather(
                    plan=sp_dense, op_id=name + ".ffn.sp_gather", deps=(hidden,),
                    stage=stage, layer=index, requests=requests, phase=mode,
                    width=model.hidden_size, dtype=model.activation_dtype)
                ops.extend(_scope((gathered,), "ffn"))
                hidden, ffn_tokens = gathered.op_id, sp_dense.tokens_global
            resolved_ep_owner = (
                rank_ledger.owner if rank_ledger is not None else
                _balanced_ep_owner(p, int(physical_rank), replica=replica, machine=machine)
                if physical_rank is not None else None
            )
            per_owner_ep_pricing = bool(
                resolved_ep_owner is not None
                and (
                    explicit_physical_rank
                    or (multi_replica_ep and _has_nonuniform_expert_routing(model, layer, p))
                )
            )
            resolved_tp_lane = (
                _resolved_tp_lane(p, physical_rank, machine=machine)
                if physical_rank is not None
                else (0 if rank_ledger is not None else None)
            )
            ffn_context: _BodyContext = {**common, "tokens": ffn_tokens}
            ffn_runtime, caller = configure_moe_caller(
                runtime, model, layer, common["features"], tokens=ffn_tokens,
                global_tokens=global_tokens, source_rows=common["source_rows_by_replica"],
                sequence_plan=sp_moe, phase=mode,
            )
            ffn_ops, previous = self.ffn[layer.ffn](
                **ffn_context,
                deps=hidden, parallel=(replace(p, tp=1) if replicated_sp_dense else p),
                global_tokens=global_tokens,
                routing=self.routing, routing_realization=realization,
                moe_recipe="alltoall" if caller is not None else runtime.moe_recipe,
                mc2_chunks=runtime.mc2_chunks, caller=caller,
                overlap_shared=bool(runtime.multistream_overlap_shared_expert),
                runtime=ffn_runtime,
                sequence_plan=(sp_moe if layer.ffn == "moe" else (None if replicated_sp_dense else sp_dense)),
                ep_owner=resolved_ep_owner,
                tp_lane=resolved_tp_lane, pre_ffn_residual=saved,
                price_owner=(rank_ledger.owner if rank_ledger is not None else
                             resolved_ep_owner if per_owner_ep_pricing else None),
            )
            if caller is not None:
                ffn_ops = bind_allgather_expert_inputs(ffn_ops, prefix=name)
            if layer.ffn == "moe" and p.ep == 1 and p.etp > 1 and p.tp > 1:
                ffn_ops, previous = restore_expert_tp_output(
                    ffn_ops, previous, prefix=name, tokens=ffn_tokens, top_k=layer.top_k,
                )
            if sp_dense and layer.ffn == "dense" and not replicated_sp_dense:
                ffn_ops, previous = sequence_parallel.close_output(
                    ffn_ops, previous, plan=sp_dense, width=model.hidden_size,
                    dtype=model.activation_dtype,
                    machine=machine, replica=replica, physical_rank=physical_rank)
            ops.extend(_scope(ffn_ops, "ffn"))
        if tokens:
            if attn_state is not None:
                attn_state.defer_mlp(previous)
            else:
                previous = _finish_sandwich_ffn(
                    ops, previous, name=name, layer=layer, stage=stage,
                    index=index, requests=requests, tokens=tokens, model=model, mode=mode,
                )
                post, previous = residual.after(
                    {**common, "prefix": name + ".ffn", "structure_block": "ffn"}, previous, saved)
                ops.extend(_scope(_sandwich_residual_ops(post, layer, model), "ffn", "residual"))
                previous = _emit_layer_scalar(
                    ops, previous, name=name, stage=stage, index=index,
                    requests=requests, tokens=tokens, model=model, mode=mode,
                )
        return previous

    @staticmethod
    def _transfer_body_stage(
        ops: list[OpSpec], previous: str, residual_sources: Sequence[str], *, name: str,
        layer: LayerPlan, stage: int, index: int, stages: Sequence[int], requests: tuple[str, ...],
        mode: str, tokens: int, model: ModelSpec, attn_state: _AttnResState | None,
        sp: SequenceParallelPlan | None = None, prefix: str = "", tp: int = 1,
        carry_plain_residual: bool = False,
    ) -> tuple[str, list[str]]:
        next_stage = stages[index + 1]
        hc_mult = (
            max(1, int(layer.hc_mult or 1))
            if layer.hyper_connections else 1
        )
        def _transfer_tensor(
            dep_id: str, *, pp_op_id: str, recipe: str, channel_mult: int,
            gather_prefix: str, shard_op_id: str,
        ) -> str:
            cur = dep_id
            width = model.hidden_size * channel_mult
            if sp is not None and tokens > 0:
                gathered = sequence_parallel.allgather(
                    plan=sp, op_id=f"{gather_prefix}sp_output_gather", deps=(cur,),
                    stage=stage, layer=index, requests=requests, phase=mode,
                    width=model.hidden_size, dtype=model.activation_dtype,
                    channel_multiplier=channel_mult,
                )
                ops.append(gathered)
                cur = gathered.op_id
                physical_rows: int = sp.physical_global
                if physical_rows > sp.input_rows:
                    trimmed = sequence_parallel.output_trim(
                        plan=sp, op_id=f"{gather_prefix}sp_output_trim", deps=(cur,),
                        stage=stage, layer=index, requests=requests, phase=mode,
                        width=width, dtype=model.activation_dtype,
                    )
                    ops.append(trimmed)
                    cur = trimmed.op_id
                pp_tokens = sp.input_rows
            else:
                pp_tokens = tokens
            cur = _emit_pipeline_transfer(
                ops, op_id=pp_op_id, source=cur, stage=stage, destination=next_stage,
                layer=index, requests=requests, mode=mode, recipe=recipe,
                rows=pp_tokens, width=width, dtype=model.activation_dtype, tp=1 if sp else tp,
            )
            if sp is not None and tokens > 0:
                shard = sequence_parallel.input_shard(
                    plan=sp, op_id=shard_op_id, deps=(cur,),
                    stage=next_stage, layer=-1, requests=requests, phase=mode,
                    width=model.hidden_size, dtype=model.activation_dtype,
                    channel_multiplier=channel_mult,
                )
                ops.append(shard)
                cur = shard.op_id
            return cur

        seam_residual = None
        if (
            carry_plain_residual and ops and ops[-1].op_id == previous
            and ops[-1].recipe == "residual_add"
        ):
            seam_residual = ops.pop()
            previous, residual = seam_residual.deps
            residual_sources = (*residual_sources, residual)
        orig_previous = previous
        previous = _transfer_tensor(
            previous, pp_op_id=f"{name}.pp", recipe="pipeline_send",
            channel_mult=hc_mult, gather_prefix=f"{name}.",
            shard_op_id=f"{prefix}s{next_stage}.sp_shard",
        )
        transferred = {orig_previous: previous} if hc_mult == 1 else {}
        if attn_state is not None:
            if attn_state.pending_mlp_id is not None:
                attn_state.pending_mlp_id = previous
                attn_state.prefix_id = _transfer_tensor(
                    attn_state.prefix_id, pp_op_id=f"{name}.prefix_pp",
                    recipe="pipeline_residual_send", channel_mult=1,
                    gather_prefix=f"{name}.prefix_",
                    shard_op_id=f"{prefix}s{next_stage}.prefix_sp_shard",
                )
            else:
                attn_state.prefix_id = previous
            moved_banks = list(attn_state.bank_ids)
            for slot_idx, bank_id in enumerate(moved_banks):
                if bank_id is not None:
                    moved_banks[slot_idx] = _transfer_tensor(
                        bank_id, pp_op_id=f"{name}.residual_pp{slot_idx}",
                        recipe="pipeline_residual_send", channel_mult=1,
                        gather_prefix=f"{name}.residual{slot_idx}_",
                        shard_op_id=f"{prefix}s{next_stage}.residual{slot_idx}_sp_shard",
                    )
            attn_state.bank_ids = tuple(moved_banks)
        moved = []
        for source_index, source in enumerate(residual_sources):
            if source in transferred:
                moved.append(transferred[source])
                continue
            moved_id = _transfer_tensor(
                source, pp_op_id=f"{name}.residual_pp{source_index}",
                recipe="pipeline_residual_send", channel_mult=1,
                gather_prefix=f"{name}.residual{source_index}_",
                shard_op_id=f"{prefix}s{next_stage}.residual{source_index}_sp_shard",
            )
            transferred[source] = moved_id
            moved.append(moved_id)
        if seam_residual is not None:
            # The receiving layer's input norm can fuse the deferred add.
            merged = replace(
                seam_residual, op_id=f"{prefix}s{next_stage}.l{index + 1}.input_residual",
                deps=(previous, moved.pop()), stage=next_stage, layer=index + 1,
            )
            ops.extend(_scope((merged,), "attention", "residual"))
            previous = merged.op_id
        return previous, moved

    def body(
        self, model: ModelSpec, runtime: Software, views: _Views, *,
        prefix: str = "", ready: str = "", tokens: int | None = None,
        mode: str = "prefill", global_tokens: int | None = None, stages: Sequence[int] | None = None,
        replica: int = 0, features: FeatureConfig | None = None,
        source_rows_by_replica: Sequence[int] | None = None,
        routing_global_tokens: int | None = None, routing_views: _Views | None = None,
        cohort_views_by_replica: _CohortViews | None = None,
        physical_rank: int | None = None, explicit_physical_rank: bool = False,
        query_position: int | None = None,
        include_recover_commits: bool = False, machine: Hardware | None = None,
        layer_limit: int | None = None, topk_scope: _LayerIds | None = None,
        reuse_index_selection: bool = False, rank_ledger: RankLedger | None = None,
        hc_collapse_before_sp_gather: bool = False,
        draft_attention_indices: str = "",
    ) -> tuple[list[OpSpec] | tuple[OpSpec, ...], str]:
        """[Cohesive-Pipeline] Lower the full model layer body DAG with coupled residual, CP, and routing state."""
        p = runtime.parallel
        if layer_limit is not None:
            limit = max(1, int(layer_limit))
            model = replace(model, layer_plans=LayerSequence.from_layers(model.layer_plans[:limit]))
        features = self.features if features is None else features
        # An explicit mechanism exclusion owns every selector it can install,
        # including the structural body default resolved before this call.
        body_runtime = strip_excluded_native_kda(runtime)
        assert body_runtime is not None
        runtime = body_runtime
        include_spec_tokens = mode not in {"draft", "draft_prefill"}
        target_cohort_views = _expand_target_cohort_views(
            cohort_views_by_replica, include_spec_tokens=include_spec_tokens,
        )
        if (rank_ledger is None and target_cohort_views is not None and views
                and (runtime.parallel.rank_table.present
                     or runtime.parallel.pcp > 1 or runtime.kernels.get("force_eplb_source"))):
            from mindie_agent.sim.prediction.execution.rank_ledger import rank_ledger_for
            ledger_peers = {
                m: tuple(replace(v, draft_proposal_tokens=0) for v in grp)
                for m, grp in target_cohort_views.items()
            }
            parent = rank_ledger_for(self, model, runtime, views, tokens,
                                     ledger_peers, replica, machine,
                                     physical_rank, routing_views)
            if parent is not None:
                rank_ledger = parent
                global_tokens = routing_global_tokens = rank_ledger.physical
                source_rows_by_replica = (rank_ledger.valid if runtime.kernels.get(
                    "force_eplb_source") else rank_ledger.allocated)
        requests = tuple(view.request_id for view in views)
        tokens = sum(view.q_len for view in views) if tokens is None else tokens
        if (tokens == 0 and p.pcp > 1
                and any(v.phase == "prefill" and int(v.global_q_len or 0) > 0
                        for v in views)):
            tokens, _ = pcp_uniform_peer_rows(views, p.pcp, local_rows=0)
        stages = stages or stage_map(model, runtime)
        ops: list[OpSpec] = []
        previous = ready
        cohort_valid = (
            sum(
                int(view.global_q_len or 0) or int(view.q_len)
                for grp in target_cohort_views.values()
                for view in grp if not view.padding
            )
            if target_cohort_views is not None else None
        )
        sp = _select_body_sp(
            runtime, model, views, tokens=tokens,
            global_tokens=global_tokens, rank_ledger=rank_ledger,
            cohort_valid=cohort_valid, mode=mode,
        )
        sequence_policy = (
            runtime.engine_feature_essence.value.sequence_parallel
            if runtime.engine_feature_essence.present
            else SequenceParallelPolicy()
        )
        sp_entry = sp if sp and sp.stage_entry_active else None
        if sp_entry:
            if runtime.moe_recipe not in {"allgather", "alltoall"}:
                raise ValueError("sequence_parallel_requires_unchunked_alltoall")
            tokens, global_tokens = sp_entry.tokens_local, sp_entry.cohort_tokens
            if tokens:
                shard = sequence_parallel.input_shard(
                    plan=sp_entry, op_id=prefix + "sp_shard", deps=(previous,),
                    stage=stages[0] if stages else 0, layer=-1, requests=requests, phase=mode,
                    width=model.hidden_size, dtype=model.activation_dtype)
                ops.append(shard)
                previous = shard.op_id
        caches: _CacheIds = {}
        indices: _LayerIds = {}
        topks: _LayerIds = {}
        candidates: _LayerIds = {}
        gbsa_metadata_cache: _GbsaCache = {}
        if topk_scope is not None:
            # Reuse a TopK selection produced by an earlier proposal step.
            topks = topk_scope
        residual_sources: list[str] = []
        select_attnres: _SelectAttnRes = attnres_builders.selection
        attnres = (select_attnres(
            runtime, model=model, phase=mode, machine=machine)
            if (tokens and mode not in {"draft", "draft_prefill"}) else None)
        attn_state: _AttnResState | None = None
        if attnres is not None:
            if len(set(stages)) != 1 and runtime.parallel.pp == 1:
                raise ModelingError("attn_res_source_caller_requires_pp1")
            state_factory: _AttnResFactory = attnres_builders.AttnResFrontendState
            attn_state = state_factory.start(
                model=model, runtime=runtime, ready=previous, tokens=tokens,
                mode=mode, requests=requests,
                optimize_prefill=attnres["optimize_prefill"])
        dcp_cohort_views, dcp_local_pos, has_dcp_decode = _dcp_cohort_context(
            p, replica, views, target_cohort_views, include_spec_tokens=include_spec_tokens)
        # With a native fused residual norm and quantizer, the next stage
        # consumes the unfused FFN output and the accumulated residual.
        carry_plain_residual = (
            p.pp > 1 and attn_state is None and tokens > 0
            and runtime.enable_torch_compile
            and "norm_quant" in runtime.lowering_passes
            and "residual_norm" in runtime.lowering_passes
            and not is_raw_eager(runtime)
            and _ascend_native_norm_quant_scopes(runtime.kernels)[1]
        )
        current_stage = stages[0] if stages else 0
        for index, layer in enumerate(model.layer_plans):
            stage = stages[index]
            current_stage = stage
            name = f"{prefix}s{stage}.l{index}"
            common: _BodyContext = dict(prefix=name, plan=layer, stage=stage, requests=requests,
                          tokens=tokens, model=model, mode=mode,
                          residual_sources=tuple(residual_sources),
                          features=features,
                          source_rows_by_replica=source_rows_by_replica)
            residual = self.residuals["lowrank_hyper" if layer.hc_lowrank > 0 else
                                      "hyper" if layer.hyper_connections else
                                      "attention" if layer.residual_block_size else "plain"]
            previous, hidden, saved = self._lower_body_attention(
                ops, previous, common=common, name=name, layer=layer, stage=stage,
                index=index, model=model, runtime=runtime, views=views, mode=mode,
                tokens=tokens, requests=requests, p=p, sp=sp, attn_state=attn_state,
                residual=residual, caches=caches, indices=indices, topks=topks,
                candidates=candidates, stages=stages, reuse_index_selection=reuse_index_selection,
                dcp_cohort_views=dcp_cohort_views, dcp_local_pos=dcp_local_pos,
                has_dcp_decode=has_dcp_decode, rank_ledger=rank_ledger,
                physical_rank=physical_rank, explicit_physical_rank=explicit_physical_rank,
                machine=machine, replica=replica, gbsa_metadata_cache=gbsa_metadata_cache,
            )
            previous = self._lower_body_ffn(
                ops, previous, hidden, saved, common=common, name=name, layer=layer,
                stage=stage, index=index, model=model, runtime=runtime, views=views,
                mode=mode, tokens=tokens, requests=requests, p=p, sp=sp, sequence_policy=sequence_policy,
                attn_state=attn_state, residual=residual, routing_global_tokens=routing_global_tokens,
                global_tokens=global_tokens, routing_views=routing_views, rank_ledger=rank_ledger,
                physical_rank=physical_rank, replica=replica, query_position=query_position,
                explicit_physical_rank=explicit_physical_rank,
                multi_replica_ep=bool(target_cohort_views and len(target_cohort_views) > 1 and p.ep_spans_dp),
                machine=machine,
            )
            if attn_state is None and layer.residual_block_size and (index + 1) % layer.residual_block_size == 0:
                residual_sources.append(previous)
            if index + 1 < len(stages) and stages[index + 1] != stage:
                previous, residual_sources = self._transfer_body_stage(
                    ops, previous, residual_sources, name=name, layer=layer,
                    stage=stage, index=index, stages=stages, requests=requests,
                    mode=mode, tokens=tokens, model=model, attn_state=attn_state,
                    sp=sp if sp_entry else None, prefix=prefix, tp=p.tp,
                    carry_plain_residual=(
                        carry_plain_residual
                        and not (layer.hyper_connections or layer.hc_lowrank or layer.residual_block_size)
                    ),
                )
                current_stage = stages[index + 1]
        if attn_state is not None:
            last = model.layer_plans[-1]
            final = attn_state.final(prefix=prefix + "final", last_layer=last,
                                     stage=stages[last.index])
            ops.extend(_scope(final.ops, "ffn", "residual"))
            previous = final.hidden_id
        closed_sp = sp_entry if tokens else None
        if closed_sp:
            previous = _close_body_sp(
                ops, previous, sp=closed_sp, model=model, stages=stages,
                prefix=prefix, requests=requests, mode=mode,
                hc_collapse_before_sp_gather=hc_collapse_before_sp_gather,
                stage_end=current_stage,
            )
        target_stage = p.pp - 1
        if (
            model.layer_plans
            and stages
            and stages[-1] != target_stage
            and current_stage != target_stage
            and 0 <= current_stage < p.pp
        ):
            last_index = len(model.layer_plans) - 1
            last_layer = model.layer_plans[-1]
            pp_tokens = closed_sp.input_rows if closed_sp else tokens
            pp_width = _body_output_width(
                model, last_layer, attn_state=attn_state,
                sp_closed=closed_sp is not None,
                hc_collapse_before_sp_gather=hc_collapse_before_sp_gather,
            )
            previous = _emit_pipeline_transfer(
                ops, op_id=f"{prefix}s{current_stage}.l{last_index}.pp", source=previous,
                stage=current_stage, destination=target_stage, layer=last_index,
                requests=requests, mode=mode, recipe="pipeline_send",
                rows=pp_tokens, width=pp_width, dtype=model.activation_dtype,
                tp=1 if closed_sp else p.tp,
            )
        if draft_attention_indices:
            for index, op in enumerate(ops):
                if op.family == "attention":
                    ops[index] = replace(
                        op, deps=(*op.deps, draft_attention_indices),
                        ports=replace(op.ports, control_edges=Slot.of((
                            *op.ports.control_edges.value_or(()),
                            ControlEdgeRecord(NodeId(draft_attention_indices)),
                        ))),
                    )
        forward_ops: list[OpSpec] = before_forward([tag_parameter_op(op) for op in ops], ready)
        if not include_recover_commits:
            return _strip_recover_intents(forward_ops), previous
        return forward_ops, previous

    @staticmethod
    def final_mixer(
        model: ModelSpec, ready: str, *, prefix: str, mode: str, stage: int,
        tokens: int, requests: tuple[str, ...], already_hc_collapsed: bool = False,
    ) -> tuple[list[OpSpec], str]:
        """Emit low-rank or full-stream mHC collapse before final norm, or plain final norm."""
        if any(plan.hc_lowrank > 0 for plan in model.layer_plans):
            if already_hc_collapsed:
                return [], ready
            return lowrank_hyper_final_mixer(
                prefix=prefix + "final", deps=ready, stage=stage,
                requests=requests, tokens=tokens, model=model, mode=mode)
        hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
        prefix_ops: list[OpSpec] = []
        if hc_mult > 1 and tokens > 0 and not already_hc_collapsed:
            if collapse_mode == "mean":
                prefix_ops, ready = _mhc_mean_collapse_ops(
                    model, ready, prefix=prefix, mode=mode, stage=stage,
                    tokens=tokens, requests=requests, hc_mult=hc_mult,
                )
            elif collapse_mode == "learned":
                prefix_ops, ready = _mhc_stream_collapse_ops(
                    model, ready, prefix=prefix, mode=mode, stage=stage,
                    tokens=tokens, requests=requests, hc_mult=hc_mult,
                )
        final = norm(name=prefix + "final_norm", deps=(ready,), stage=stage,
                     layer=FINAL_LAYER, requests=requests, tokens=tokens,
                     width=model.hidden_size, model=model, mode=mode)
        return [*prefix_ops, final], final.op_id

    def logits(
        self, model: ModelSpec, runtime: Software, views: _Views, ready: str, *,
        prefix: str = "", mode: str = "decode", stage: int | None = None, sample: bool = True,
        input_tokens: int | None = None, normalized: bool = False, selected_logit_rows: int | None = None,
        vocab_padding_size: int = 0, lmhead_pad_rows: int = 0, hc_collapsed: bool = False,
    ) -> tuple[list[OpSpec], str]:
        p = runtime.parallel
        stage = p.pp - 1 if stage is None else stage
        sampled = tuple(view for view in views if view.samples and not view.padding)
        rows = (
            int(selected_logit_rows)
            if selected_logit_rows is not None
            else sum(view.q_len if view.phase == "decode" else 1 for view in sampled)
        )
        input_tokens = sum(view.q_len for view in views) if input_tokens is None else input_tokens
        requests = tuple(view.request_id for view in sampled)
        ops: list[OpSpec] = []
        last = ready
        if not normalized and runtime.final_norm_scope == "all" and input_tokens:
            finals, last = self.final_mixer(
                model, last, prefix=prefix, mode=mode,
                stage=stage, tokens=input_tokens, requests=tuple(view.request_id for view in views),
                already_hc_collapsed=hc_collapsed,
            )
            ops.extend(finals)
        vocab_tp = vocab_tp_width(runtime, scope="lmhead")
        if not rows and vocab_tp <= 1 and p.linear_sharding.width("logits") <= 1:
            return ops, last
        no_sample_ready = last
        if rows != input_tokens:
            hc_mult, collapse_mode = _resolve_hc_final_collapse(model)
            has_lowrank = any(plan.hc_lowrank > 0 for plan in model.layer_plans)
            select_width = (
                hc_mult * model.hidden_size
                if (
                    not normalized
                    and runtime.final_norm_scope == "selected"
                    and not hc_collapsed
                    and hc_mult > 1
                    and (has_lowrank or collapse_mode != "none")
                )
                else model.hidden_size
            )
            select = self.select_hidden(
                model, views, last, prefix=prefix, mode=mode, stage=stage,
                selected_rows=rows, width=select_width,
            )
            ops.append(select)
            last = select.op_id
        if rows and not normalized and runtime.final_norm_scope == "selected":
            finals, last = self.final_mixer(
                model, last, prefix=prefix, mode=mode,
                stage=stage, tokens=rows, requests=requests,
                already_hc_collapsed=hc_collapsed,
            )
            ops.extend(finals)
        head_rows = max(rows, int(lmhead_pad_rows or 0))
        head_tp = vocab_tp if vocab_tp > 1 else p.tp
        matrix_rows = head_rows
        if head_rows > rows:
            pad = vocab_pad_rows(
                op_id=prefix + "logits_hidden_pad", deps=(last,), stage=stage, requests=requests,
                phase=mode, dtype=model.activation_dtype, rows=rows, padded_rows=head_rows,
                width=model.hidden_size,
            )
            ops.append(pad)
            last = pad.op_id
        if vocab_tp > 1:
            gather_hidden = vocab_collective(
                op_id=prefix + "logits_hidden_gather", deps=(last,), stage=stage, requests=requests,
                phase=mode, dtype=model.activation_dtype, ranks=vocab_tp, rows=head_rows,
                width=model.hidden_size, family="allgather", stride=p.tp,
            )
            ops.append(gather_hidden)
            last = gather_hidden.op_id
            matrix_rows *= vocab_tp
        if vocab_padding_size > 0:
            alignment = math.lcm(int(vocab_padding_size), head_tp)
            cols_per_rank = int(align_up(model.vocab_size, alignment)) // head_tp
            eff_vocab = head_tp * cols_per_rank
        else:
            cols_per_rank = vocab_parallel_rows(model.vocab_size, head_tp)
            eff_vocab = head_tp * cols_per_rank
        logits = gemm_op(
            op_id=prefix + "logits", deps=(last,), stage=stage, layer=-1, requests=requests,
            m=matrix_rows, n=cols_per_rank, k=model.hidden_size, quant=require_model_quant(model),
            category="lm_head", phase=mode, family="logits", recipe="vocab_logits",
            execution=OpExecutionContract(
                token_work=OpTokenWorkContract(
                    vocab_size=Slot.of(model.vocab_size),
                    vocab_padded_size=Slot.of(eff_vocab),
                    vocab_cols_per_rank=Slot.of(cols_per_rank),
                    selected_token_rows=Slot.of(float(rows)),
                ),
            ),
        )
        logits = tag_parameter_op(logits, category="lm_head")
        if vocab_tp > 1:
            logits = logits.with_sharding(replace(logits.sharding, local_tp_applied=Slot.of(True)))
            restored = vocab_collective(
                op_id=prefix + "logits_vocab_gather", deps=(logits.op_id,), stage=stage, requests=requests,
                phase=mode, dtype=logits.quant.output_format.value, ranks=vocab_tp, rows=head_rows,
                width=cols_per_rank, family="alltoall", stride=p.tp,
            )
        elif head_tp > 1:
            restored = comm_op(
                op_id=prefix + "logits_gather", deps=(logits.op_id,), stage=stage, layer=-1, requests=requests,
                family="allgather", phase=mode, recipe="ring_allgather",
                dtype=model.activation_dtype,
                link_bytes=_derive_tp_allgather_link_bytes(
                    role="logits", rows=head_rows, width=eff_vocab,
                    tp=head_tp, elem_bytes=dtype_bytes(model.activation_dtype),
                ),
                shape=(head_rows, eff_vocab),
                sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName('tp')),
                    steps=Slot.of(head_tp - 1),
                ),
            )
        else:
            restored = logits
        if head_tp > 1:
            ops.append(logits)
        restored = publish_logits(restored, rows=rows, vocab=model.vocab_size,
                                  storage_rows=head_rows, storage_vocab=eff_vocab)
        ops.append(restored)
        last = restored.op_id
        if not rows and mode in {"draft", "draft_prefill"}:
            return ops, no_sample_ready
        if not sample or not rows:
            return ops, last
        sample_op = vector_op(
            op_id=prefix + "sample", deps=(last,), stage=stage, layer=-1, requests=requests,
            elements=rows * model.vocab_size, ops_per_element=_SAMPLING_OPS_PER_LOGIT, dtype="fp32",
            family="sampling", phase=mode, recipe="sample_logits", shape=Slot.of((rows, model.vocab_size)),
        )
        ops.append(sample_op)
        return ops, sample_op.op_id

    @staticmethod
    def select_hidden(
        model: ModelSpec, views: _Views, ready: str, *, prefix: str = "", mode: str = "decode",
        stage: int = 0, selected_rows: int | None = None, width: int | None = None,
    ) -> OpSpec:
        sampled = tuple(view for view in views if view.samples and not view.padding)
        rows = (
            int(selected_rows)
            if selected_rows is not None
            else sum(view.q_len if view.phase == "decode" else 1 for view in sampled)
        )
        row_width = model.hidden_size if width is None else int(width)
        payload = rows * row_width * dtype_bytes(model.activation_dtype)
        return vector_op(
            op_id=prefix + "select_hidden", deps=(ready,), stage=stage, layer=-1,
            requests=tuple(view.request_id for view in sampled), elements=rows * row_width,
            ops_per_element=0, dtype=model.activation_dtype, family="tensor_select", phase=mode,
            recipe="select_hidden", shape=Slot.of((rows, row_width)),
            read_bytes_override=Slot.of(payload + rows * _HIDDEN_SELECTION_INDEX_BYTES), write_bytes_override=Slot.of(payload),
            execution=OpExecutionContract(lowering=OpLoweringContract(
                selection=Slot.of(NativeSelection(selector_label="all_verify_rows_or_last_prefill_row")),
            )),
        )


def _representative_attention(
    frontend: _FrontendBody, residual: _ResidualBuilder, *, layer: LayerPlan, rep_idx: int,
    local_views: _Views, local_requests: tuple[str, ...], local_tokens: int, mode: str, model: ModelSpec,
    runtime: Software | None, parallel: ParallelSpec, features: FeatureConfig | None,
    source_rows_by_replica: Sequence[int] | None, machine: Hardware | None, ready: str,
    attention_state: _AttentionState, physical_rank: int | None = None,
    gbsa_metadata_cache: _GbsaCache | None = None,
) -> tuple[list[OpSpec], str, _BodyContext]:
    """Build the attention portion of a representative layer, including residuals."""
    caches, indices_map, topks, candidates = attention_state
    lyr = layer
    p = parallel
    cur_prev = ready
    name = f"s0.l{rep_idx}"
    common: _BodyContext = dict(
        prefix=name, plan=lyr, stage=0, requests=local_requests,
        tokens=local_tokens, model=model, mode=mode,
        residual_sources=(), features=features,
        source_rows_by_replica=source_rows_by_replica,
    )
    pre_r, hidden, saved = residual.before(
        {**common, "prefix": name + ".attention", "structure_block": "attention"},
        cur_prev,
    )
    norm1 = norm(
        name=name + ".norm1", deps=(hidden,), stage=0, layer=rep_idx,
        requests=local_requests, tokens=local_tokens,
        width=model.hidden_size, model=model, mode=mode,
    )
    attn_kwargs: _AttentionOptions = {}
    if physical_rank is not None:
        attn_kwargs["physical_rank"] = int(physical_rank)
        attn_kwargs["explicit_physical_rank"] = False
    if lyr.attention == "gqa":
        attn_kwargs["gbsa_metadata_cache"] = gbsa_metadata_cache
    attn = frontend.attention[lyr.attention](
        prefix=name, plan=lyr, views=local_views, stage=0,
        deps=norm1.op_id, model=model, parallel=p, quant=(model.quant.value if model.quant.present else None),
        mode=mode, padded_tokens=local_tokens,
        cache_ids=caches, topk_ids=topks, index_cache_ids=indices_map,
        candidate_ids=candidates, stage_of=lambda _l: 0,
        cp_interleave_size=cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT), runtime=runtime,
        policy=frontend.attention_policy, machine=machine,
        **attn_kwargs,
    )
    attn_out = attn.last
    extra_norms: list[OpSpec] = []
    if _has_sandwich_norm(lyr, model):
        post_attn = norm(
            name=name + ".post_attn_norm", deps=(attn_out,), stage=0,
            layer=rep_idx, requests=local_requests, tokens=local_tokens,
            width=model.hidden_size, model=model, mode=mode,
        )
        extra_norms.append(post_attn)
        attn_out = post_attn.op_id
    post_a, cur_prev = residual.after(
        {**common, "prefix": name + ".attention", "structure_block": "attention"},
        attn_out, saved,
    )
    attn_sub_raw = [
        *_scope(pre_r, "attention", "residual"),
        *_scope((norm1,), "attention"),
        *_scope(attn.ops, "attention"),
        *_scope(tuple(extra_norms), "attention"),
        *_scope(_sandwich_residual_ops(post_a, lyr, model), "attention", "residual"),
    ]
    return attn_sub_raw, cur_prev, common


def _build_representative_body(
    frontend: _FrontendBody, ops: list[OpSpec], *, active_rep_indices: Iterable[int],
    layers: Sequence[LayerPlan], arch_for_layer: Sequence[_Archetype], body_ready: str,
    runtime: Software, local_views: _Views, local_tokens: int, model: ModelSpec, mode: str,
    features: FeatureConfig | None, realizations: Sequence[_RoutingRealization | None],
    source_rows_by_replica: Sequence[int] | None, body_global_tokens: int | None,
    physical_rank: int | None, machine: Hardware | None, parallel: ParallelSpec,
) -> tuple[str, dict[_Archetype, str], dict[_Archetype, str], dict[_Archetype, tuple[str, list[OpSpec], str]]]:
    """Append one raw layer per active archetype and record its boundaries."""
    cur_prev = body_ready
    arch_input_id, arch_output_id, raw_attn_by_arch = {}, {}, {}
    local_requests = tuple(v.request_id for v in local_views)
    residual = frontend.residuals["plain"]
    attention_state: _AttentionState = ({}, {}, {}, {})
    gbsa_metadata_cache: _GbsaCache = {}
    p = parallel
    for rep_idx in active_rep_indices:
        lyr = layers[rep_idx]
        akey = arch_for_layer[rep_idx]
        in_id = cur_prev
        arch_input_id[akey] = in_id
        attn_sub_raw, cur_prev, common = _representative_attention(
            frontend, residual, layer=lyr, rep_idx=rep_idx, local_views=local_views,
            local_requests=local_requests, local_tokens=local_tokens, mode=mode, model=model,
            runtime=runtime, parallel=p, features=features,
            source_rows_by_replica=source_rows_by_replica, machine=machine,
            ready=in_id, attention_state=attention_state, physical_rank=physical_rank,
            gbsa_metadata_cache=gbsa_metadata_cache,
        )
        name = common["prefix"]
        if lyr.attention not in {"gdn", "kda", "projection_only", "unmodeled"}:
            raw_attn_by_arch[akey] = (in_id, attn_sub_raw, cur_prev)
        ops.extend(attn_sub_raw)
        pre_f, hidden, saved = residual.before(
            {**common, "prefix": name + ".ffn", "structure_block": "ffn"},
            cur_prev,
        )
        ops.extend(_scope(pre_f, "ffn", "residual"))
        norm2 = norm(
            name=name + ".norm2", deps=(hidden,), stage=0, layer=rep_idx,
            requests=local_requests, tokens=local_tokens,
            width=model.hidden_size, model=model, mode=mode,
        )
        ops.extend(_scope((_pre_ffn_norm_boundary(norm2, lyr, model),), "ffn"))
        ffn_runtime, caller = configure_moe_caller(
            runtime, model, lyr, features, tokens=local_tokens, global_tokens=body_global_tokens,
            source_rows=source_rows_by_replica, sequence_plan=None, phase=mode,
        )
        ffn_ops, cur_prev = frontend.ffn[lyr.ffn](
            **common, deps=norm2.op_id, parallel=p,
            global_tokens=body_global_tokens, routing=frontend.routing,
            routing_realization=realizations[rep_idx],
            moe_recipe="alltoall" if caller is not None else runtime.moe_recipe,
            mc2_chunks=runtime.mc2_chunks, caller=caller,
            overlap_shared=bool(runtime.multistream_overlap_shared_expert),
            runtime=ffn_runtime, sequence_plan=None,
            ep_owner=(
                _balanced_ep_owner(p, int(physical_rank), machine=machine)
                if physical_rank is not None and int(p.ep) > 0
                else None
            ),
            tp_lane=_resolved_tp_lane(p, physical_rank, machine=machine),
            pre_ffn_residual=saved,
        )
        if caller is not None:
            ffn_ops = bind_allgather_expert_inputs(ffn_ops, prefix=name)
        if lyr.ffn == "moe" and p.ep == 1 and p.etp > 1 and p.tp > 1:
            ffn_ops, cur_prev = restore_expert_tp_output(
                ffn_ops, cur_prev, prefix=name, tokens=local_tokens, top_k=lyr.top_k,
            )
        ops.extend(_scope(ffn_ops, "ffn"))
        cur_prev = _finish_sandwich_ffn(
            ops, cur_prev, name=name, layer=lyr, stage=0, index=rep_idx,
            requests=local_requests, tokens=local_tokens, model=model, mode=mode,
        )
        post_f, cur_prev = residual.after(
            {**common, "prefix": name + ".ffn", "structure_block": "ffn"},
            cur_prev, saved,
        )
        ops.extend(_scope(_sandwich_residual_ops(post_f, lyr, model), "ffn", "residual"))
        arch_output_id[akey] = _emit_layer_scalar(
            ops, cur_prev, name=name, stage=0, index=rep_idx,
            requests=local_requests, tokens=local_tokens, model=model, mode=mode,
        )

    return cur_prev, arch_input_id, arch_output_id, raw_attn_by_arch
