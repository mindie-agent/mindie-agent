# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense and routed feed-forward programs.

[Role] Describe router, packing, dispatch, expert matrices, combine and shared work.
[Invariants] Routing conserves top-k assignments; zero-token experts do not read
  matrices. Expected routing is a declared probability model, not a measured
  efficiency. Expert and tensor parallelism shard different dimensions.
[Timeouts & Locks] O(experts) arithmetic per layer, no histories or I/O.
[Side-Effect Policy] Constructs operator records only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, Unpack, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry
from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.expert_slots import (
    FUSED_MC2_MEGAMOE_SHARED,
    _normalize_arch_family,
    resolve_moe_route_policy,
)
from mindie_agent.sim.catalog.ops import barrier_op, vector_op
from mindie_agent.sim.catalog.ops import gemm_op as _gemm_op
from mindie_agent.sim.catalog.projection_roles import tag_parameter_op
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, ResolvedAbiCapability
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.hub_contracts import MoeTransportBindingContract
from mindie_agent.sim.ir.leaf_specs import clipped_swiglu_gate_passes
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import ExpertAssignmentLedger, MemoryAccessDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    ActivationInputSegment,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import ActivationScalarSpec, NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import moe_payloads, moe_transport_config
from mindie_agent.sim.prediction.frontend.body_spec import norm
from mindie_agent.sim.prediction.frontend.expert_overlap import (
    overlap_row_cut,
    split_ep_alltoall_combine_overlap,
    split_ep_alltoall_dispatch_overlap,
)
from mindie_agent.sim.prediction.frontend.expert_parallelism import (
    ep_exchange_factor,
    resolve_exchange_options,
    scale_exchange_stages,
)
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.frontend.gated_activation import (
    declare_situ_quant,
    gated_activation,
    situ_eager_chain,
    unfused_geglu,
    uses_unfused_geglu,
)
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    LocalBankRouting,
    LocalExpertReduce,
)
from mindie_agent.sim.prediction.frontend.mc2_v2_calls import receive_capacity
from mindie_agent.sim.prediction.frontend.moe_builders import (
    absorb_init_routing,
    build_local_expert_reduce,
    build_selection,
    build_transport_histogram,
    build_transport_quantizer,
    cann_native_active,
    dispatch_quantizes_internally,
    with_effective_moe_protocol,
)
from mindie_agent.sim.prediction.frontend.moe_builders import select_moe_comm as select_moe_comm
from mindie_agent.sim.prediction.frontend.moe_communication import (
    ARCH22_PROTOCOL,
    MoeSelectionFeatures,
    NativeMoeProtocol,
)
from mindie_agent.sim.prediction.frontend.moe_native_calls import lower_native_moe
from mindie_agent.sim.prediction.frontend.moe_payloads import _PeerRouteId
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    has_parallel_dense_moe,
    sandwich_router_input,
    sandwich_router_selection,
)
from mindie_agent.sim.prediction.frontend.moe_transport_builders import (
    select_token_partition,
    split_ep_alltoall_down_overlap,
    split_ep_alltoall_up_overlap,
)
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.operators.moe_routing.leaf import RoutingPolicy as _RoutingPolicy
from mindie_agent.sim.prediction.operators.moe_routing.leaf import (
    eplb_slots_active,
    kernel_moe_token_unpermute_work,
)
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes, inclusion_probability
from mindie_agent.sim.schema.json_codec import JsonValue, declared_field
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.operators import OpSpec, declared_control_order
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import StackPairs, StackValue

from .sharding.ffn_rules import (
    bind_expert_slots,
    bind_transport_gate,
    declare_gate_up_fusion_group,
    routed_expert_work,
    router_gemm,
)
from .sharding.routing import (
    BalancedRouting,
    ExpertCounts,
    ExplicitTokenRouting,
    RoutingRealization,
    SourceForceEplb,
    _explicit_ledger,
    expert_assignment_ledger,
)
from .sharding.sequence_parallel import SequenceParallelPlan

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.expert_overlap import _ReceivedValueContract
    from mindie_agent.sim.prediction.frontend.expert_parallelism import _ExchangeOptions
    from mindie_agent.sim.prediction.frontend.moe_builders import _LocalReduceOptions
    from mindie_agent.sim.prediction.frontend.moe_caller_plan import AllGatherTokenPartition
    from mindie_agent.sim.prediction.frontend.moe_communication import _MoeFeatures
    from mindie_agent.sim.prediction.frontend.moe_native_calls import _NativeSelection
    from mindie_agent.sim.prediction.frontend.moe_transport_builders import (
        _MaskedSourceTraffic,
        _MoeTokenPartition,
    )
    from mindie_agent.sim.prediction.frontend.moe_transport_config import _ExchangeConfigPairs

    _TokenPartition = _MoeTokenPartition | AllGatherTokenPartition
    _SourceTraffic = ExplicitTokenRouting | SourceForceEplb | _MaskedSourceTraffic

_RoutingLedger = BalancedRouting | ExplicitTokenRouting | RoutingRealization | SourceForceEplb
_Realization = _RoutingLedger | LocalBankRouting
_FfnResult = tuple[list[OpSpec], str]
_CollectiveFields = tuple[tuple[str, JsonValue | tuple[int, ...] | tuple[str, ...] | Mapping[str, int]], ...]


@dataclass(frozen=True, slots=True)
class _PeerTraffic:
    source: _SourceTraffic

    @property
    def basis(self) -> str:
        return self.source.basis

    def payload_matrix(self, row_bytes: float, *, reverse: bool = False) -> tuple[tuple[float, ...], ...]:
        return self.source.payload_matrix(row_bytes, reverse=reverse)

    def to_dict(self) -> Mapping[str, tuple[int, ...]]:
        # The collective builder consumes the source mask alongside the matrix.
        source = self.source
        if isinstance(source, SourceForceEplb):
            return {"valid_tokens_per_rank": source.valid_tokens_per_rank}
        if isinstance(source, ExplicitTokenRouting):
            return {}
        return {"valid_tokens_per_rank": source.partition.valid_per_rank}


def _overlap_options(options: _ExchangeOptions) -> dict[str, float]:
    fields: dict[str, float] = {"overlap": options["overlap"], "ep_alltoall": options["ep_alltoall"]}
    if "ep" in options:
        fields["ep"] = options["ep"]
    return fields


@runtime_checkable
class _ActivationMode(Protocol):
    @property
    def is_act_and_mul(self) -> bool | None: ...


@runtime_checkable
class _NamedRouting(Protocol):
    @property
    def kind(self) -> str: ...


@dataclass(frozen=True, slots=True)
class RoutingPolicy(_RoutingPolicy):
    """Feed-forward routing policy using the governed expert slot planner."""


INVERSE_INDEX_DTYPE: op_enums.NumericFormat = "int32"
_PACK_ROUTING_INDEX_BYTES = 4
DEFAULT_MC2_CHUNKS = 4


class _FfnProjection(TypedDict):
    op_id: str
    deps: tuple[str, ...]
    stage: int
    layer: int
    requests: tuple[str, ...]
    m: int
    n: int
    k: int
    quant: QuantSpec
    category: str
    phase: str
    recipe: NotRequired[str]
    family: NotRequired[str]
    execution: NotRequired[OpExecutionContract]
    weight_bytes_override: NotRequired[Slot[float]]


def gemm_op(**kwargs: Unpack[_FfnProjection]) -> OpSpec:
    return tag_parameter_op(_gemm_op(**kwargs), category=kwargs["category"])


class _SelectionInputs(TypedDict):
    prefix: str
    plan: LayerPlan
    logits_input: str
    stage: int
    requests: tuple[str, ...]
    tokens: int
    mode: str


class _NormInputs(TypedDict):
    stage: int
    layer: int
    requests: tuple[str, ...]
    tokens: int
    width: int
    model: ModelSpec
    mode: str


class _ProjectionInputs(TypedDict):
    stage: int
    layer: int
    requests: tuple[str, ...]
    quant: QuantSpec
    category: str
    phase: str
    m: int


class _RoutedWorkInputs(TypedDict):
    local_rows: float
    active_experts: float
    local_experts: int
    local_ep_rank: int
    routing_realization: _Realization | None
    routing_metadata: StackPairs
    balanced: bool
    routing_valid_tokens: int
    assignment_ledger: Slot[ExpertAssignmentLedger]


class _MoeOptions(TypedDict, total=False):
    routing: _RoutingPolicy | None
    routing_realization: _RoutingLedger | None
    overlap_shared: bool
    runtime: Software | None
    reduce_after_join: bool
    sequence_plan: SequenceParallelPlan | None
    sp_tokens: int | None
    features: _MoeFeatures | FeatureConfig | MoeSelectionFeatures | None
    source_rows_by_replica: Sequence[int] | None
    destination_rows_by_rank: Sequence[int] | None
    ep_owner: int | None
    price_owner: int | None
    tp_lane: int | None
    pre_ffn_residual: str | None
    residual_sources: tuple[str, ...]


class _MoeContext(_MoeOptions):
    plan: LayerPlan
    parallel: ParallelSpec
    model: ModelSpec
    deps: str
    stage: int
    requests: tuple[str, ...]
    mode: str


class _MoeInvocation(_MoeContext):
    prefix: str
    tokens: int
    global_tokens: NotRequired[int | None]


def tp_join_reduce(
    *, chunks: int = DEFAULT_MC2_CHUNKS, caller: LocalExpertReduce | None = None, **kwargs: Unpack[_MoeInvocation],
) -> _FfnResult:
    """Reduce TP-sharded expert and shared outputs together after the linear combine."""
    plan, parallel, model = kwargs["plan"], kwargs["parallel"], kwargs["model"]
    if (parallel.ep != 1 or parallel.dp != 1 or parallel.cp != 1
            or parallel.pcp < 1 or parallel.pp < 1):
        raise ModelingError("tp_join_reduce_requires_tp_only_non_sequence_parallel")
    if plan.expert_latent_size not in (0, None, model.hidden_size):
        raise ModelingError("tp_join_reduce_cannot_defer_across_routed_output_transform")
    if "reduce_after_join" in kwargs:
        raise TypeError("alltoall() got multiple values for keyword argument 'reduce_after_join'")
    kwargs["reduce_after_join"] = True
    return alltoall(caller=caller, **kwargs)


def _resolve_alltoall_moe_route(
    model: ModelSpec, parallel: ParallelSpec, runtime: Software | None, *, overlap_shared: bool,
) -> tuple[bool, int | None]:
    """Resolve effective MoE route & mutex once before shared-expert stream assignment."""
    entries = runtime.metadata if runtime is not None else ()
    raw_mso = runtime.multistream_overlap_shared_expert if runtime is not None else overlap_shared
    if runtime is not None and runtime.resolved_moe_comm.present:
        return raw_mso and runtime.resolved_moe_comm.value.enable_fused_mc2 == 0, None
    va_profile = declared_field(entries, "va_profile").value_or({})
    arch = declared_field(entries, "arch_family").value_or("") or (va_profile.get("hardware_arch") if isinstance(va_profile, Mapping) else "")
    stack_options = declared_field(entries, "stack_extra_config").value_or({})
    raw_fused = stack_options.get("enable_fused_mc2") if isinstance(stack_options, Mapping) else None
    if raw_fused is not None and type(raw_fused) is not int:
        raise ModelingError(f"invalid_enable_fused_mc2:{raw_fused!r}")
    mega_req = bool(declared_field(entries, "moe_mega_moe_supported").value_or(False))
    route = resolve_moe_route_policy(
        arch=str(arch or ""),
        model=model,
        requested_fused_mc2=Slot.of(raw_fused) if raw_fused is not None else EMPTY_SLOT,
        requested_mso=raw_mso,
        tp=int(parallel.tp or 1),
        enable_shared_expert_dp=bool(declared_field(entries, "enable_shared_expert_dp").value_or(False)),
        strict_level3=(not is_raw_eager(runtime) and raw_fused == FUSED_MC2_MEGAMOE_SHARED),
        mega_moe_requested=mega_req,
    )
    effective = route["effective_enable_fused_mc2"]
    return bool(route["effective_multistream_overlap_shared_expert"]), (
        effective if isinstance(effective, int) and effective != raw_fused else None
    )


_LATENT_RMSNORM_OPS_PER_ELEMENT = 5


def _latent_norm(
    prefix: str, source: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    tokens: int, latent: int, model: ModelSpec, mode: str,
) -> OpSpec:
    return vector_op(
        op_id=prefix + ".latent_norm", deps=(source,), stage=stage, layer=plan.index,
        requests=requests, elements=tokens * latent, ops_per_element=_LATENT_RMSNORM_OPS_PER_ELEMENT,
        dtype=model.activation_dtype, family="rmsnorm", phase=mode, recipe="latent_norm",
        shape=Slot.of((tokens, latent)),
        read_bytes_override=Slot.of((tokens + 1) * latent * dtype_bytes(model.activation_dtype)),
        write_bytes_override=Slot.of(tokens * latent * dtype_bytes(model.activation_dtype)),
        execution=OpExecutionContract(pointwise=OpPointwiseContract(
            reduction_width=Slot.of(latent), norm_has_weight=Slot.of(True), norm_eps=Slot.of(model.norm_eps),
        )),
    ).with_semantics(NormPointwiseSemantics(
        op_kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=0.0, has_weight=True,
        has_norm_bias=False, residual_order="none", gated_norm_order="none",
        variance_reduction=EMPTY_SLOT, activation=ActivationScalarSpec("none"), cast_spec=EMPTY_SLOT,
    ))


def _runtime_arch_upper(runtime: Software | None) -> str:
    if runtime is None:
        return ""
    label = str(declared_field(runtime.metadata, "arch_family").value_or("") or "").strip()
    return (_normalize_arch_family(label) or label).upper()


def validate_m10_moe_activation_legality(plan: LayerPlan) -> None:
    """Enforce hardware-verified M10 MoE ``is_act_and_mul=False`` guard (e.g. ``relu2``)."""
    act = str(plan.ffn_activation or "").strip().lower()
    is_act_and_mul = plan.is_act_and_mul if isinstance(plan, _ActivationMode) else None
    if (plan.ffn == "moe"
            and (act in {"relu2", "relu_squared"} or is_act_and_mul is False)):
        raise ModelingError(f"m10_moe_requires_is_act_and_mul:activation={act!r}")


_CLIPPED_CLAMP_OPS_PER_ELEM = 3
_CLIPPED_CLAMP_GATE_UP_FACTOR = 2
_FLOAT_LINEAR_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_SITU_UNFUSED_CLIPPED_KERNELS: tuple[str, ...] = (
    "Cast", "Slice", "RealDiv", "Tanh", "Mul", "Slice", "Sigmoid", "Mul",
    "Slice", "RealDiv", "Tanh", "Mul", "Mul", "Cast",
)
_SITU_UNFUSED_PLAIN_KERNELS: tuple[str, ...] = (
    "Cast", "Slice", "RealDiv", "Tanh", "Mul", "Slice", "Sigmoid", "Mul",
    "Slice", "Mul", "Cast",
)
_SITU_GATE_SLICE_RECIPES: frozenset[str] = frozenset({
    "situ_gate_slice", "situ_sig_slice", "situ_up_slice",
})
_SITU_FP32_DTYPES: frozenset[str] = frozenset({"fp32", "float32"})
_SITU_SLICE_AXIS = -1
_SITU_EAGER_RECIPE_ABI: Mapping[str, str] = MappingProxyType({
    "situ_cast_fp32": cann_symbols.Cast,
    "situ_gate_slice": cann_symbols.InplaceCopy,
    "situ_sig_slice": cann_symbols.InplaceCopy,
    "situ_up_slice": cann_symbols.InplaceCopy,
    "situ_gate_div": cann_symbols.Divs,
    "situ_up_div": cann_symbols.Divs,
    "situ_gate_tanh": cann_symbols.Tanh,
    "situ_up_tanh": cann_symbols.Tanh,
    "situ_gate_scale": cann_symbols.Muls,
    "situ_up_scale": cann_symbols.Muls,
    "situ_gate_sigmoid": cann_symbols.Sigmoid,
    "situ_gate_mul": cann_symbols.Mul,
    "situ_prod_mul": cann_symbols.Mul,
    "situ_cast_out": cann_symbols.Cast,
})


def _is_unquantized_linear(layer_quant: QuantSpec | None, category: str) -> bool:
    """Return True iff both weight and activation formats for ``category`` are unquantized floats."""
    if layer_quant is None:
        return True
    from mindie_agent.sim.catalog.ops import compute_dtype_for

    q = layer_quant.for_category(category)
    wf = str(q.format_for(category) or "").strip().lower().replace("-", "_")
    _, act_raw = compute_dtype_for(q, category)
    af = str(act_raw or "").strip().lower().replace("-", "_")
    return wf in _FLOAT_LINEAR_FORMATS and af in _FLOAT_LINEAR_FORMATS


def _is_swigluoai_plan(plan: LayerPlan) -> bool:
    """True when ``plan`` carries OAI alpha/beta SwiGLU scalars outside plain clipped SwiGLU."""
    act = str(plan.ffn_activation or "").strip().lower()
    alpha = float(plan.swiglu_alpha or 1.0)
    beta = float(plan.swiglu_beta or 0.0)
    return act == "swigluoai" or alpha != 1.0 or beta != 0.0


def _clipped_swiglu_eager_chain(
    *, plan: LayerPlan, rows: float, width: int, op_id: str, deps: tuple[str, ...],
    stage: int, requests: tuple[str, ...], dtype: str, phase: str, recipe: str,
) -> tuple[OpSpec, ...]:
    """Emit materialized unfused ``clipped_swiglu`` / ``swigluoai`` eager chain (``device_op.py:1525``).

    Conserves the exact total clamped expression vector ops across all emitted ops:
    * ``clamp_gate_up`` (``ClipByValue``, 4*T*W*dt HBM) charges three clamp operations per gate/up pair.
    * When OAI ``alpha``/``beta`` scalars are active (``swigluoai``), an explicit
      ``gate_sigmoid`` stage (``Mul`` + ``Sigmoid`` + ``Mul``, 2*T*W*dt HBM) materializes
      the intermediate ``gate * sigmoid(alpha * gate)`` pass before the final ``(up + beta)``
      product pass (3*T*W*dt HBM), totaling 3 HBM round-trips (9*T*W*dt = 3x fused).
    * Plain clamped ``silu`` terminates directly in the downstream SwiGLU op (7*T*W*dt).
    """
    elem_b = dtype_bytes(dtype)
    out_elems = max(0, int(rows)) * max(0, int(width))
    gate_up_elems = out_elems * _CLIPPED_CLAMP_GATE_UP_FACTOR
    clamp = vector_op(
        op_id=op_id + ".clamp_gate_up",
        deps=deps,
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=out_elems,
        ops_per_element=_CLIPPED_CLAMP_OPS_PER_ELEM,
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_clamp",
        shape=Slot.of((int(rows), int(width) * _CLIPPED_CLAMP_GATE_UP_FACTOR)),
        read_bytes_override=Slot.of(gate_up_elems * elem_b),
        write_bytes_override=Slot.of(gate_up_elems * elem_b),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kinds=(SymbolName("ClipByValue"),)),
            pointwise=OpPointwiseContract(clipped_swiglu_stage=Slot.of("clamp_gate_up")),
        ),
    )
    if _is_swigluoai_plan(plan):
        alpha = float(plan.swiglu_alpha or 1.0)
        sig_ops = clipped_swiglu_gate_passes(alpha)
        gate_sigmoid = vector_op(
            op_id=op_id + ".gate_sigmoid",
            deps=(clamp.op_id,),
            stage=stage,
            layer=plan.index,
            requests=requests,
            elements=out_elems,
            ops_per_element=sig_ops,
            dtype=dtype,
            family="elementwise",
            phase=phase,
            recipe="clipped_swiglu_sigmoid",
            shape=Slot.of((int(rows), int(width))),
            read_bytes_override=Slot.of(out_elems * elem_b),
            write_bytes_override=Slot.of(out_elems * elem_b),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(
                    native_kinds=tuple(SymbolName(kind) for kind in ("Mul", "Sigmoid", "Mul")),
                    vector_sfu_primitive=Slot.of("P08_vec_sfu"), vector_launch_ownership=Slot.of("row_owned"),
                ),
                pointwise=OpPointwiseContract(clipped_swiglu_stage=Slot.of("gate_sigmoid")),
            ),
        )
        act = gated_activation(
            plan=plan, rows=rows, width=width, op_id=op_id, deps=(gate_sigmoid.op_id,),
            stage=stage, requests=requests, dtype=dtype, phase=phase, recipe=recipe,
        )
        act = replace(
            act,
            vector_ops=max(
                0.0,
                float(act.vector_ops) - float(clamp.vector_ops) - float(gate_sigmoid.vector_ops),
            ),
        )
        return (clamp, replace(gate_sigmoid, semantics=act.semantics), act)
    act = gated_activation(
        plan=plan, rows=rows, width=width, op_id=op_id, deps=(clamp.op_id,),
        stage=stage, requests=requests, dtype=dtype, phase=phase, recipe=recipe,
    )
    act = replace(act, vector_ops=max(0.0, float(act.vector_ops) - float(clamp.vector_ops)))
    return (clamp, act)


def _linear_act_dtype(layer_quant: QuantSpec | None, category: str) -> str:
    """Return normalized activation format for ``category``."""
    if layer_quant is None:
        return "bf16"
    from mindie_agent.sim.catalog.ops import compute_dtype_for

    q = layer_quant.for_category(category)
    _, act_raw = compute_dtype_for(q, category)
    return str(act_raw or "").strip().lower().replace("-", "_")


_SITU_ABI_PROBE_DEFAULT_WIDTH = 256


def _verify_dequant_situ_quant_abi(
    reg: ProbedAbiRegistry, arch: str, *, width: int = _SITU_ABI_PROBE_DEFAULT_WIDTH, input_dtype: str = "bf16",
) -> bool:
    """Verify full input+output ``aclnnDequantSituQuant`` tuple via ``ProbedAbiRegistry.verify``."""
    from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig

    snapshot = reg.get_snapshot(arch)
    even_w = max(2, int(width) if int(width) % 2 == 0 else int(width) + 1)
    norm_in = input_dtype.strip().lower().replace("-", "_")
    if not norm_in:
        raise ModelingError("situ_abi_input_dtype_required")
    eff_in = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(norm_in, norm_in)
    in_qmode = "per_token_int8" if eff_in in {"int8", "int32"} else "dense"
    in_scale = "fp32" if eff_in in {"int8", "int32"} else "none"
    in_scale_shape = (1,) if in_scale != "none" else ()
    query = AbiQueryKey.create(
        soc_arch=arch,
        sku_id=snapshot.sku_id,
        abi_id=cann_symbols.DequantSituQuant,
        graph_motif="dequant_situ_quant",
        model_scope="target",
        draft_quant_mode="none",
        pr_track="shipping",
        operands=(OperandPortSig.create(
            role="x", dtype=eff_in, layout="ND", transposed=False,
            shape=(1, even_w), quant_mode=in_qmode, group_shape=(),
            scale_dtype=in_scale, scale_shape=in_scale_shape,
        ),),
        outputs=(
            OperandPortSig.create(
                role="y", dtype="int8", layout="ND", transposed=False,
                shape=(1, even_w // 2), quant_mode="per_token_int8", group_shape=(),
                scale_dtype="fp32", scale_shape=(1,),
            ),
            OperandPortSig.create(
                role="y_scale", dtype="fp32", layout="ND", transposed=False,
                shape=(1,), quant_mode="none", group_shape=(),
                scale_dtype="none", scale_shape=(),
            ),
        ),
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind="situ",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=0,
        shared_experts_per_rank=0,
        top_k=0,
        moe_expert_num=0,
        qk_rope_head_dim=0,
        mla_variant="none",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype="bf16",
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=True,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=snapshot.stack_or_cann_version,
    )
    return reg.verify(query).status == "admitted_shipping"


@dataclass(frozen=True, slots=True)
class _ActivationAbi:
    unfuse_situ: bool = False
    unfuse_clipped: bool = False
    symbol: str = ""
    kernels: tuple[str, ...] = ()
    output_dtypes: tuple[DTypeCode, ...] = ()


def _activation_abi_lowering(
    plan: LayerPlan, runtime: Software | None, layer_quant: QuantSpec, category: str, *,
    activation_dtype: str | None = None,
    output_dtype: str | None = None,
) -> _ActivationAbi:
    """Resolve shipping CANN vs unfused activation lowering strictly via ``ProbedAbiRegistry``.

    ``aclnnDequantSituQuant`` requires INT8 + FP32 quantized output ports
    (``dequant_situ_quant_def.cpp:61``) verified via ``ProbedAbiRegistry.verify()``
    and is NEVER claimed on BF16 dense or non-INT8 (MXFP4/FP8) down projections.
    """
    act = str(plan.ffn_activation or "").strip().lower()
    arch = _runtime_arch_upper(runtime)
    if not arch:
        return _ActivationAbi()
    reg = resolve_abi_registry()
    if arch not in reg.archs:
        raise ModelingError(f"unsupported_activation_abi_arch:{arch!r}")
    is_unquantized = _is_unquantized_linear(layer_quant, category)
    act_fmt = _linear_act_dtype(layer_quant, category)
    if act == "situ":
        inter_w = int(
            plan.moe_intermediate_size
            or plan.intermediate_size
            or _SITU_ABI_PROBE_DEFAULT_WIDTH
        )
        in_dtype = str(activation_dtype or act_fmt).strip().lower()
        if (not is_unquantized
                and act_fmt == "int8"
                and _verify_dequant_situ_quant_abi(
                    reg, arch, width=inter_w * 2, input_dtype=in_dtype,
                )):
            return _ActivationAbi(
                symbol=cann_symbols.DequantSituQuant,
                kernels=("DequantSituQuant",),
                output_dtypes=(DTypeCode.INT8, DTypeCode.FP32),
            )
        kernels: tuple[str, ...] = ()
        if is_unquantized:
            has_linear_beta = plan.activation_situ_linear_beta.present
            kernels = (
                _SITU_UNFUSED_CLIPPED_KERNELS
                if has_linear_beta
                else _SITU_UNFUSED_PLAIN_KERNELS
            )
            in_dtype = str(activation_dtype or act_fmt or "").strip().lower()
            out_dtype = str(output_dtype or activation_dtype or act_fmt or "").strip().lower()
            if in_dtype in _SITU_FP32_DTYPES and kernels and kernels[0] == "Cast":
                kernels = kernels[1:]
            if out_dtype in _SITU_FP32_DTYPES and kernels and kernels[-1] == "Cast":
                kernels = kernels[:-1]
        return _ActivationAbi(unfuse_situ=is_unquantized, kernels=kernels)
    is_oai = _is_swigluoai_plan(plan)
    has_clip = act == "swigluoai" or (act == "silu" and float(plan.swiglu_limit or 0) > 0.0)
    if has_clip:
        if (not is_oai or arch == "A3") and reg.is_shipping_available(
            cann_symbols.ClippedSwiglu, arch, activation=Slot.of("clipped_swiglu"),
        ):
            return _ActivationAbi(symbol=cann_symbols.ClippedSwiglu, kernels=("ClippedSwiglu",))
        # When unfused into the eager chain, clamp_gate_up owns ClipByValue
        # (and gate_sigmoid owns Mul+Sigmoid+Mul for swigluoai); the downstream
        # activation owns only the remaining tail kernels (no double-counted kinds).
        if is_unquantized or is_oai:
            tail_kinds = ("Add", "Mul") if is_oai else ("Sigmoid", "Mul", "Add")
            return _ActivationAbi(unfuse_clipped=True, kernels=tail_kinds)
        return _ActivationAbi(kernels=("ClipByValue", "Sigmoid", "Mul", "Add"))
    return _ActivationAbi()


def _with_activation_abi(op: OpSpec, abi: _ActivationAbi, *, eager_situ: bool = False) -> OpSpec:
    if eager_situ or not (abi.symbol or abi.kernels):
        return op
    execution = op.execution
    lowering = execution.lowering
    operands = execution.operands.value_or(OperandExecutionDeclaration())
    return op.with_execution(replace(
        execution,
        lowering=replace(
            lowering,
            aclnn_symbol=Slot.of(SymbolName(abi.symbol)) if abi.symbol else lowering.aclnn_symbol,
            native_kinds=tuple(SymbolName(kernel) for kernel in abi.kernels),
        ),
        operands=Slot.of(replace(
            operands, activation_output_dtypes=Slot.of(abi.output_dtypes) if abi.output_dtypes else EMPTY_SLOT,
        )),
    ))


def _with_activation_role(op: OpSpec, category: str) -> OpSpec:
    return op.with_execution(replace(
        op.execution, moe=replace(op.execution.moe, ffn_role=Slot.of("activation"),
                                  ffn_category=Slot.of(op_enums.parse_ffn_category(category))),
    ))


def _bind_dequant_situ_quant_outputs(activation: OpSpec, *, rows: float, width: int) -> OpSpec:
    """Align native ``aclnnDequantSituQuant`` op to its INT8 payload + FP32 scale outputs."""
    symbol = activation.execution.lowering.aclnn_symbol
    if not symbol.present or symbol.value.value != cann_symbols.DequantSituQuant:
        return activation
    operands = activation.execution.operands.value_or(OperandExecutionDeclaration())
    out_dtypes = operands.activation_output_dtypes.value_or(())
    if len(out_dtypes) != 2:
        return activation
    payload_dtype, scale_dtype = out_dtypes
    shape_rows = math.ceil(rows)
    scale_bytes = float(rows * dtype_bytes(scale_dtype.value))
    write_bytes = float(rows * width * dtype_bytes(payload_dtype.value) + scale_bytes)
    returns = tuple({key: None for key in (*activation.returns, "activation_scales")})
    return replace(
        activation,
        returns=returns,
        mte3_bytes=write_bytes,
        hbm_bytes=float(activation.mte2_bytes) + write_bytes,
        ports=replace(activation.ports, primary_output=Slot.of(PortName("payload"))),
        quant=replace(
            activation.quant, output_format=Slot.of(op_enums.parse_numeric_format(payload_dtype.value)),
            activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_dtype.value)), activation_scale_shape=Slot.of((shape_rows, 1)),
            activation_scale_bytes=Slot.of(scale_bytes),
        ),
    )


def _bind_explicit_quantized_consumer(consumer: OpSpec, activation: OpSpec) -> OpSpec:
    """Mark a quantized matrix consumer as already fed by native ``aclnnDequantSituQuant``."""
    act_quant, cons_quant = activation.quant, consumer.quant
    symbol = activation.execution.lowering.aclnn_symbol
    if (not symbol.present or symbol.value.value != cann_symbols.DequantSituQuant
            or consumer.ports.activation_producer.present
            or not cons_quant.activation_format.present
            or cons_quant.activation_format.value.value != act_quant.output_format.text_or()):
        return consumer
    act_scale_fmt = act_quant.activation_scale_format.text_or().strip().lower()
    if not act_scale_fmt:
        raise ModelingError(f"situ_activation_scale_dtype_required:{activation.op_id}")
    cons_scale_fmt = cons_quant.activation_scale_format.text_or(act_scale_fmt).strip().lower()
    if cons_scale_fmt != act_scale_fmt:
        return consumer
    cons_group = cons_quant.activation_group_size.value_or(0)
    cols = consumer.local_shape[-1] if consumer.local_shape else 0
    if 0 < cons_group < cols:
        return consumer
    act_scale_shape = act_quant.activation_scale_shape.value_or(())
    cons_scale_shape = cons_quant.activation_scale_shape.value_or(())
    if act_scale_shape and cons_scale_shape and math.prod(cons_scale_shape) != math.prod(act_scale_shape):
        return consumer
    act_scale_bytes = act_quant.activation_scale_bytes
    cons_scale_bytes = cons_quant.activation_scale_bytes
    if act_scale_bytes.present and cons_scale_bytes.present and not math.isclose(
        cons_scale_bytes.value, act_scale_bytes.value, rel_tol=1e-9, abs_tol=1e-9,
    ):
        return consumer
    from .program.implementation_audit import input_ports
    from .values.rewrite import set_input_ports

    updated = consumer.with_ports(replace(consumer.ports, activation_producer=Slot.of(NodeId(activation.op_id))))
    existing = [entry for entry in input_ports(updated) if entry.get("op") != activation.op_id]
    new_ports = [
        {"op": activation.op_id, "output": "payload", "source_op": activation.op_id},
        {"op": activation.op_id, "output": "activation_scales", "source_op": activation.op_id},
    ]
    return set_input_ports(updated, tuple(existing + new_ports))


def _normalize_situ_eager_chain(
    act_ops: list[OpSpec],
    *,
    input_dtype: str,
    output_dtype: str,
) -> list[OpSpec]:
    """Bind canonical CANN ``aclnn*`` symbols and slice/cast metadata on eager SiTU ops.

    Preserves the exact ``SituAndMul.forward_native`` FP32 eager decomposition while
    ensuring strided slice materializations (``situ_{gate,sig,up}_slice``) stay
    explicitly bound to ``tensor_copy`` / ``aclnnInplaceCopy`` (never ``aclnnClamp``).
    """
    normalized = []
    for op in act_ops:
        execution = op.execution
        cann_sym = _SITU_EAGER_RECIPE_ABI.get(op.recipe)
        lowering = execution.lowering
        if cann_sym:
            lowering = replace(lowering, aclnn_symbol=Slot.of(SymbolName(cann_sym)))
        if op.recipe in _SITU_GATE_SLICE_RECIPES:
            lowering = replace(lowering, tensor_copy_kind=Slot.of("strided_slice"))
        normalized.append(replace(
            op,
            execution=replace(
                execution, lowering=lowering,
                fusion=replace(execution.fusion, activation_fusion_mode=Slot.of("unfused_situ_eager_chain")),
            ),
            quant=replace(
                op.quant,
                input_format=Slot.of(op_enums.parse_numeric_format(input_dtype) if op.recipe == "situ_cast_fp32" else "fp32"),
                output_format=Slot.of(op_enums.parse_numeric_format(output_dtype) if op.recipe == "situ_cast_out" else "fp32"),
            ),
        ))
    return normalized


def _dense_projection_quant_signature(layer_quant: QuantSpec, category: str) -> tuple[str | int | float | bool | tuple[int, ...], ...]:
    resolved = layer_quant.for_category(category)
    return (
        resolved.format_for(category),
        resolved.source_format_for(category),
        resolved.activation_format,
        resolved.weight_block,
        resolved.expert_block,
        resolved.scale_format,
        resolved.scale_bytes,
        resolved.activation_group_size,
        resolved.activation_scale_format,
        resolved.activation_scale_pack,
        resolved.output_format,
        resolved.runtime_weight_scale_format,
        resolved.runtime_weight_scale_bytes,
        resolved.runtime_activation_scale_format,
        resolved.runtime_int8_weight_metadata,
        resolved.int8_weight_metadata,
        resolved.weight_symmetric,
    )


def _resolve_dense_ffn_categories(layer_quant: QuantSpec | None, category: str) -> tuple[str, str, str, bool]:
    """Resolve ``(gate_cat, up_cat, down_cat, split_gate_up)`` preserving flat ``dense_mlp`` when uniform."""
    if category != "dense_mlp" or layer_quant is None:
        return category, category, category, False
    parent_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp")
    gate_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp.gate")
    up_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp.up")
    down_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp.down")
    if gate_sig == up_sig == down_sig == parent_sig:
        return "dense_mlp", "dense_mlp", "dense_mlp", False
    return "dense_mlp.gate", "dense_mlp.up", "dense_mlp.down", gate_sig != up_sig


def _cast_split_branch(
    producer: OpSpec, *, suffix: str, src_dtype: str, dst_dtype: str,
    tokens: int, width: int, stage: int, layer: int, requests: tuple[str, ...], phase: str,
) -> OpSpec:
    count = tokens * width
    return vector_op(
        op_id=producer.op_id + suffix,
        deps=(producer.op_id,),
        stage=stage,
        layer=layer,
        requests=requests,
        elements=math.ceil(count),
        ops_per_element=1,
        vector_ops_override=Slot.of(count) if count is not None else EMPTY_SLOT,
        dtype=dst_dtype,
        family="cast",
        phase=phase,
        recipe="dense_gate_up_cast",
        shape=Slot.of((math.ceil(tokens), width)),
        read_bytes_override=Slot.of(count * dtype_bytes(src_dtype)),
        write_bytes_override=Slot.of(count * dtype_bytes(dst_dtype)),
        quant_contract=OpQuantContract(source_dtype=Slot.of(DTypeCode(src_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(dst_dtype))),
    )


def _projection_output_format(op: OpSpec, default: str) -> str:
    if op.quant.output_format.present:
        return op.quant.output_format.value
    if op.precision_abi.present and op.precision_abi.value.output_dtype:
        return op.precision_abi.value.output_dtype
    return op.dtype or default


class _DenseContext(TypedDict, total=False):
    """Shared frontend arguments that only the MoE builder consumes."""

    features: FeatureConfig | None
    residual_sources: tuple[str, ...]
    source_rows_by_replica: Sequence[int] | None
    global_tokens: int | None
    routing: _RoutingPolicy | None
    routing_realization: ExpertCounts | None
    moe_recipe: str
    mc2_chunks: int
    overlap_shared: bool
    sequence_plan: SequenceParallelPlan | None
    ep_owner: int | None
    tp_lane: int | None
    price_owner: int | None
    pre_ffn_residual: str | None


def dense(
    *, prefix: str, plan: LayerPlan, deps: str, stage: int, requests: tuple[str, ...], tokens: int,
    model: ModelSpec, parallel: ParallelSpec, mode: str, category: str = "dense_mlp",
    runtime: Software | None = None, reduce_output: bool = True, **_: Unpack[_DenseContext],
) -> tuple[list[OpSpec], str]:
    # A declared selector is configuration even when this FFN is dense. Validate
    # it here so an unsupported declaration cannot sit silently unused.
    from mindie_agent.sim.catalog.quant import projection_quant

    moe_transport_config.select(runtime)
    layer_quant = projection_quant(model.quant.value, plan)
    width = math.ceil(plan.intermediate_size / parallel.tp)
    gate_cat, up_cat, down_cat, split_gate_up = _resolve_dense_ffn_categories(layer_quant, category)
    if split_gate_up:
        gate_proj = gemm_op(
            op_id=prefix + ".gate", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=width, k=model.hidden_size,
            quant=layer_quant, category=gate_cat, phase=mode,
            family="gate_up_projection", recipe="dense_gate_up",
            execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("gate_up"), ffn_category=Slot.of(op_enums.parse_ffn_category(category)))),
        )
        up_proj = gemm_op(
            op_id=prefix + ".up", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=width, k=model.hidden_size,
            quant=layer_quant, category=up_cat, phase=mode,
            family="gate_up_projection", recipe="dense_gate_up",
            execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("gate_up"), ffn_category=Slot.of(op_enums.parse_ffn_category(category)))),
        )
        gate_ops = [gate_proj, up_proj]
        gate_out = _projection_output_format(gate_proj, model.activation_dtype)
        up_out = _projection_output_format(up_proj, model.activation_dtype)
        gate_dep_id, up_dep_id = gate_proj.op_id, up_proj.op_id
        if gate_out != up_out:
            gate_in_dtype = model.activation_dtype
            if gate_out != gate_in_dtype:
                gate_cast = _cast_split_branch(
                    gate_proj, suffix=".cast", src_dtype=gate_out, dst_dtype=gate_in_dtype,
                    tokens=tokens, width=width, stage=stage, layer=plan.index,
                    requests=requests, phase=mode,
                )
                gate_ops.append(gate_cast)
                gate_dep_id = gate_cast.op_id
            if up_out != gate_in_dtype:
                up_cast = _cast_split_branch(
                    up_proj, suffix=".cast", src_dtype=up_out, dst_dtype=gate_in_dtype,
                    tokens=tokens, width=width, stage=stage, layer=plan.index,
                    requests=requests, phase=mode,
                )
                gate_ops.append(up_cast)
                up_dep_id = up_cast.op_id
        else:
            gate_in_dtype = gate_out
        act_deps: tuple[str, ...] = (gate_dep_id, up_dep_id)
    else:
        gate = gemm_op(
            op_id=prefix + ".gate_up", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=2 * width, k=model.hidden_size,
            quant=layer_quant, category=gate_cat, phase=mode,
            family="gate_up_projection", recipe="dense_gate_up",
            execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("gate_up"), ffn_category=Slot.of(op_enums.parse_ffn_category(category)))),
        )
        gate_ops = [gate]
        act_deps = (gate.op_id,)
        gate_in_dtype = _projection_output_format(gate, model.activation_dtype)
    act_id = prefix + (".situ" if plan.ffn_activation == "situ" else ".swiglu")
    activation_abi = _activation_abi_lowering(
        plan, runtime, layer_quant, down_cat,
        activation_dtype=gate_in_dtype, output_dtype=model.activation_dtype,
    )
    if plan.ffn_activation == "situ" and (is_raw_eager(runtime) or activation_abi.unfuse_situ):
        act_ops = _normalize_situ_eager_chain(
            list(situ_eager_chain(
                plan=plan, rows=tokens, width=width, op_id=act_id,
                deps=act_deps, stage=stage, requests=requests,
                dtype=gate_in_dtype, output_dtype=model.activation_dtype, phase=mode,
            )),
            input_dtype=gate_in_dtype,
            output_dtype=model.activation_dtype,
        )
        # situ_eager_chain already emits every individual kernel op; strip collapsed native_kinds
        # and fused DequantSituQuant ABI claims on the unfused eager path.
        act_ops[-1] = _with_activation_role(act_ops[-1], category)
        activation = act_ops[-1]
    elif uses_unfused_geglu(plan):
        act_ops = unfused_geglu(
            op_id=act_id, deps=act_deps, rows=tokens, width=width, stage=stage, layer=plan.index,
            requests=requests, dtype=gate_in_dtype, phase=mode, split_projection=split_gate_up,
        )
        act_ops[-1] = _with_activation_role(act_ops[-1], category)
        activation = act_ops[-1]
    elif activation_abi.unfuse_clipped:
        act_ops = list(_clipped_swiglu_eager_chain(
            plan=plan, rows=tokens, width=width, op_id=act_id,
            deps=act_deps, stage=stage, requests=requests,
            dtype=model.activation_dtype, phase=mode, recipe="swiglu",
        ))
        act_ops[-1] = _with_activation_role(act_ops[-1], category)
        activation = act_ops[-1]
    else:
        activation = gated_activation(
            plan=plan, rows=tokens, width=width, op_id=act_id,
            deps=act_deps, stage=stage,
            requests=requests, dtype=model.activation_dtype, phase=mode, recipe="swiglu",
        )
        if dtype_bytes(gate_in_dtype) != dtype_bytes(model.activation_dtype):
            in_read = float(2 * tokens * width * dtype_bytes(gate_in_dtype))
            activation = replace(
                activation,
                mte2_bytes=in_read,
                hbm_bytes=in_read + float(activation.mte3_bytes),
            )
        activation = _with_activation_abi(_with_activation_role(activation, category), activation_abi)
        activation = _bind_dequant_situ_quant_outputs(activation, rows=tokens, width=width)
        act_ops = [activation]
    down = gemm_op(
        op_id=prefix + ".down", deps=(activation.op_id,), stage=stage, layer=plan.index,
        requests=requests, m=tokens, n=model.hidden_size, k=width,
        quant=layer_quant, category=down_cat, phase=mode,
        family="down_projection", recipe="dense_down",
        execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("down"), ffn_category=Slot.of(op_enums.parse_ffn_category(category)))),
    )
    down = _bind_explicit_quantized_consumer(down, activation)
    ops, last = [*gate_ops, *act_ops, down], down.op_id
    declare_situ_quant(ops, key=prefix + ".situ_quant", activation=activation,
                       consumer=down, runtime=runtime, rows=tokens, width=width)
    if parallel.tp > 1 and reduce_output:
        reduction = comm_op(
            op_id=prefix + ".tp", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, family="allreduce", phase=mode, recipe="ring_allreduce",
            link_bytes=2 * (parallel.tp - 1) / parallel.tp * tokens * model.hidden_size
                       * dtype_bytes(model.activation_dtype), shape=(tokens, model.hidden_size),
            dtype=model.activation_dtype,
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), steps=Slot.of(2 * (parallel.tp - 1))),
        )
        ops.append(reduction)
        last = reduction.op_id
    return ops, last


def _zero_expert_count(plan: LayerPlan, model: ModelSpec) -> int:
    """Number of zero/identity MoE slots competing in routing (e.g. LongCat)."""
    declared = plan.zero_expert_num or model.zero_expert_num
    if declared:
        return max(0, declared)
    value = declared_field(model.catalog_facts, "zero_expert_num").value_or(0) or 0
    if not isinstance(value, (int, float, str)):
        raise TypeError(f"zero_expert_num must be numeric, got {type(value).__name__}")
    return max(0, int(value))


_ROW_CEIL_REL_TOL = 1e-12


def _ceil_rows(value: float) -> int:
    """Integer row ceiling tolerating relative floating-point noise above an integer."""
    if value <= 0.0:
        return 0
    tol = _ROW_CEIL_REL_TOL * max(1.0, abs(value))
    return max(1, int(math.ceil(value - tol)))


def _route_expert_rows(
    plan: LayerPlan, model: ModelSpec, parallel: ParallelSpec, runtime: Software | None, routing: _RoutingPolicy, routing_realization: _RoutingLedger | None, *,
    caller: LocalExpertReduce | None, token_partition: _TokenPartition | None, sequence_plan: SequenceParallelPlan | None, group_tokens: int, ep_owner: int | None, price_owner: int | None,
) -> tuple[_Realization | None, float, float, StackPairs, int, int, int, int, dict[str, JsonValue], bool, bool, tuple[int, ...] | None, int]:
    local_experts = max(1, (int(plan.num_experts) + int(parallel.ep) - 1)
                        // int(parallel.ep))
    zero_experts = _zero_expert_count(plan, model)
    routing_group_tokens = (
        sequence_plan.valid_cohort_tokens
        if (routing_realization is None
            and sequence_plan is not None
            and sequence_plan.padding == "right_to_tp"
            and 0 < sequence_plan.valid_cohort_tokens < group_tokens)
        else group_tokens
    )
    partitions = (sequence_plan.source_partitions if sequence_plan else
                  routing_realization.source_partitions
                  if isinstance(routing_realization, (BalancedRouting, ExplicitTokenRouting, SourceForceEplb))
                  else min(parallel.tp, parallel.ep))
    realized: _Realization | None
    routing_metadata: StackPairs
    if caller is not None:
        # One replicated source owns the complete token selection; the native
        # ledger is projected onto this rank's contiguous expert bank.
        projected = caller.prepare(
            routing, model, plan, parallel, routing_group_tokens,
            routing_realization, runtime=runtime)
        realized = projected.routing_realization
        local_rows, active = projected.local_rows, projected.active
        routing_metadata = tuple((key, project_json(value)) for key, value in projected.routing_metadata)
        partitions = 1
    else:
        if token_partition:
            partitions = 1
            if isinstance(routing_realization, (BalancedRouting, SourceForceEplb)):
                # These ledgers carry an explicit source-partition field.
                routing_realization = replace(routing_realization, source_partitions=1)
            elif routing_realization is not None:
                raise TypeError(f"{type(routing_realization).__name__} has no source_partitions field")
        realized = routing_realization
        if routing_realization is None and type(routing) is RoutingPolicy:
            local_rows, active = routing.local(
                model, plan, parallel, routing_group_tokens,
                owner=price_owner, runtime=runtime, zero_experts=zero_experts,
            )
        elif routing_realization is None:
            local_rows, active = routing.local(model, plan, parallel, routing_group_tokens)
            if zero_experts > 0 and int(plan.num_experts) > 0:
                total_experts = int(plan.num_experts) + zero_experts
                local_rows = float(local_rows) * (float(plan.num_experts) / float(total_experts))
                p_real = (
                    min(1.0, float(plan.top_k) / float(total_experts))
                    if int(plan.top_k) > 0 else 0.0
                )
                active = float(local_experts) * inclusion_probability(float(routing_group_tokens), p_real)
        else:
            local_rows, active = routing_realization.rows, routing_realization.active
        routing_metadata = (
            (("routing_basis", "probability_moments"), ("expected_rows", local_rows),
             ("expected_active_experts", active))
            if routing_realization is None else
            (("routing_basis", routing_realization.basis),
             ("routing_realization", project_json(routing_realization.to_dict()))))
        routing_metadata += (
            ("routing_valid_tokens", int(routing_group_tokens)),
            ("routing_policy_kind", routing.kind if isinstance(routing, _NamedRouting) else type(routing).__name__),
            ("routing_price_owner", project_json(price_owner)),
            ("routing_bank_ids", tuple(range(local_experts))),
            ("routing_eplb_active", bool(eplb_slots_active(parallel, runtime))),
        )
        if zero_experts > 0:
            routing_metadata += (("zero_expert_num", zero_experts),)
    if token_partition:
        routing_metadata += token_partition.metadata()
    # The local EP owner this graph represents. Base and redundant physical
    # slots are a property of that owner, not of the logical expert ledger.
    local_ep_rank = (realized.representative_rank
        if isinstance(realized, (BalancedRouting, ExplicitTokenRouting, SourceForceEplb, LocalBankRouting))
        else 0)
    if realized is None and ep_owner is not None:
        # Probability routing has no explicit representative rank.  The
        # physical EP owner still decides which redundant slot bank this graph
        # represents; pricing every replica as owner zero is not a copy.
        local_ep_rank = int(ep_owner) % max(1, int(parallel.ep))
    destination_rows = (
        tuple(int(value) for value in realized.rank_assignment_rows)
        if isinstance(realized, (BalancedRouting, ExplicitTokenRouting, SourceForceEplb, LocalBankRouting))
        else None)
    receive_rows = _ceil_rows(local_rows) if destination_rows is None else (
        destination_rows[local_ep_rank] if 0 <= local_ep_rank < len(destination_rows) else 0
    )
    runtime_routing = dict(runtime.routing) if runtime is not None else {}
    has_slots = (
        int(parallel.redundant_experts_per_rank or 0) > 0
        or "expert_slot_map" in runtime_routing
        or (int(plan.num_experts) > 0 and int(parallel.ep) > 0
            and int(plan.num_experts) % int(parallel.ep) != 0))
    balanced = (realized is not None
                and realized.basis in {"forced_balanced_integer_counts",
                                                  "source_force_eplb_masked_integer_counts"})
    return (realized, local_rows, active, routing_metadata, partitions,
            local_experts, local_ep_rank, receive_rows, runtime_routing, has_slots,
            balanced, destination_rows, int(routing_group_tokens))


def _pack_routed_inputs(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str, runtime: Software | None,
    deps: str, tokens: int, full_tokens: int, hidden: int, latent: int, transport: moe_transport_config.Transport | None, token_partition: _TokenPartition | None, sequence_plan: SequenceParallelPlan | None,
    routing_realization: _Realization | None, local_rows: float, partitions: int, caller: LocalExpertReduce | None, ep_owner: int | None = None,
    tp_lane: int | None = None, router_input: str | None = None,
) -> tuple[list[OpSpec], OpSpec, str, int, str, float, str | None, _ExchangeOptions, float, _SourceTraffic | None, int, float | None, str | None]:
    zero_experts = _zero_expert_count(plan, model)
    router_plan = (
        replace(plan, num_experts=int(plan.num_experts) + zero_experts)
        if zero_experts > 0 else plan
    )
    router_prefix, router, weight_dtype, weight_bytes = router_gemm(
        prefix=prefix, plan=router_plan, deps=router_input or deps, stage=stage, requests=requests,
        tokens=tokens, model=model, hidden=hidden, mode=mode)
    router = tag_parameter_op(router)
    latent_source = deps
    latent_ops: list[OpSpec] = []
    if latent != hidden and tokens:
        from mindie_agent.sim.catalog.quant import projection_quant

        projection = gemm_op(
            op_id=prefix + ".latent_down", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=latent, k=hidden, quant=projection_quant(model.quant.value, plan),
            category="latent_moe", phase=mode, family="projection", recipe="latent_projection",
        )
        latent_ops.append(projection)
        latent_source = projection.op_id
        if plan.expert_latent_norm_position == "pre":
            latent_norm = _latent_norm(
                prefix, latent_source, stage, plan, requests, tokens, latent, model, mode)
            latent_ops.append(latent_norm)
            latent_source = latent_norm.op_id
    routed_input, logits_input = latent_source, router.op_id
    logits_dtype, logits_bytes = weight_dtype, weight_bytes
    partition_views: tuple[OpSpec, ...] = ()
    if token_partition:
        partition_views = token_partition.prepare(
            prefix=prefix, input_id=latent_source, logits_id=router.op_id, width=latent,
            experts=router_plan.num_experts, stage=stage, layer=plan.index,
            requests=requests, phase=mode, dtype=model.activation_dtype,
            logits_dtype=weight_dtype)
        routed_input, logits_input = (op.op_id for op in partition_views[-2:])
        tokens = token_partition.local_rows
        if partition_views[-1].dtype:
            logits_dtype = partition_views[-1].dtype
            logits_bytes = dtype_bytes(logits_dtype)
    selection_args: _SelectionInputs = {
        "prefix": prefix, "plan": router_plan, "logits_input": logits_input,
        "stage": stage, "requests": requests, "tokens": tokens, "mode": mode,
    }
    weights_producer: str | None
    if router_input is not None:
        selection_ops, select, ids_producer, weights_producer = sandwich_router_selection(**selection_args)
    else:
        selection = build_selection(
            **selection_args, weight_dtype=logits_dtype, weight_bytes=logits_bytes, runtime=runtime,
            vocab_size=model.vocab_size,
        )
        if selection.select is None:
            raise ModelingError("moe_selection_operator_required")
        select, selection_ops = selection.select, list(selection.ops)
        ids_producer, weights_producer = selection.ids_producer, selection.weights_producer
    selection_quant = select.quant
    weight_dtype = (
        selection_quant.router_weight_dtype.value.value if selection_quant.router_weight_dtype.present
        else selection_quant.output_format.text_or(logits_dtype)
    )
    weight_bytes = dtype_bytes(weight_dtype)
    # An idle cohort representative owns no local hidden-state row.
    partition_ops = [*latent_ops, *partition_views] if token_partition else []
    ops = [*router_prefix, router, *partition_ops, *selection_ops] if tokens else []
    if not tokens:
        ids_producer, weights_producer = select.op_id, None
    exchange_options = resolve_exchange_options(runtime, transport, layer_scope=plan.scope)
    exchange_factor = ep_exchange_factor(
        options=exchange_options, ep=parallel.ep, top_k=plan.top_k,
        tokens=tokens, hidden=latent,
        dtype_bytes_val=(transport.element_bytes(latent) if transport is not None
                         else dtype_bytes(model.activation_dtype)),
        num_experts=plan.num_experts)
    source_traffic, payload_tokens = source_issuance(
        routing_realization=routing_realization, token_partition=token_partition,
        sequence_plan=sequence_plan, plan=plan, tokens=tokens,
        full_tokens=full_tokens, ep_owner=ep_owner, tp_lane=tp_lane, parallel=parallel)
    transport_rows = None
    transport_histogram_gather = None
    if transport is not None:
        # Count/quantize the same valid source rows the pack and explicit peer
        # ledger use.  ``tokens`` may be a graph bucket while an exact route
        # owns fewer valid source rows; reusing the bucket multiplies both
        # histogram and FP32/INT8 scale work without any routed payload.
        transport_rows = moe_transport_config.transport_source_rows(
            payload_tokens, plan.top_k, partitions)
        transport_ops, transport_histogram_gather = build_transport_histogram(
            prefix=prefix, plan=plan, stage=stage, requests=requests,
            rows=transport_rows, ep=parallel.ep, deps=deps,
            ids_producer=ids_producer if tokens else None,
            realization=routing_realization, mode=mode, transport=transport)
        ops.extend(transport_ops)
    if not token_partition:
        ops.extend(latent_ops)
    source = routed_input
    act_elem_bytes = dtype_bytes(model.activation_dtype)
    pack_read = payload_tokens * (latent * act_elem_bytes + plan.top_k * _PACK_ROUTING_INDEX_BYTES)
    pack_write = payload_tokens * plan.top_k * (latent * act_elem_bytes + _PACK_ROUTING_INDEX_BYTES)
    pack_ops = None
    if caller is not None:
        pack_read, pack_write, pack_ops = caller.pack_work(
            rows=tokens, latent=latent, local_rows=local_rows,
            weight_bytes=int(weight_bytes), act_bytes=dtype_bytes(model.activation_dtype))
    packing = vector_op(
        op_id=prefix + ".pack",
        deps=tuple({key: None for key in (source, select.op_id, ids_producer)}) if tokens else (deps,),
        stage=stage, layer=plan.index, requests=requests,
        elements=payload_tokens * plan.top_k, ops_per_element=1,
        vector_ops_override=Slot.of(pack_ops) if pack_ops is not None else EMPTY_SLOT,
        dtype=model.activation_dtype, family="routing", phase=mode, recipe="route_pack",
        read_bytes_override=Slot.of(pack_read) if pack_read is not None else EMPTY_SLOT, write_bytes_override=Slot.of(pack_write) if pack_write is not None else EMPTY_SLOT,
        shape=Slot.of((tokens, plan.top_k)),
        ports=OpPortContract(
            topk_ids_producer=Slot.of(NodeId(ids_producer)), payload_producer=Slot.of(NodeId(source)),
        ),
        quant_contract=OpQuantContract(
            topk_ids_dtype=Slot.of(DTypeCode("int32")), packed_layout=Slot.of("expert_grouped"),
        ),
        execution=OpExecutionContract(
            moe=OpMoeContract(
                num_experts=Slot.of(plan.num_experts), top_k=Slot.of(plan.top_k),
                assignment_ledger=expert_assignment_ledger(routing_realization),
                routing_basis=Slot.of(op_enums.parse_moe_routing_basis(routing_realization.basis) if routing_realization is not None else "probability_moments"),
            ),
        ),
    )
    if transport_histogram_gather is not None:
        packing = replace(packing, deps=tuple({key: None for key in (
            *packing.deps, transport_histogram_gather)}))
    ops.append(packing)
    last = packing.op_id
    return (ops, packing, last, tokens, weight_dtype, weight_bytes, weights_producer,
            exchange_options, exchange_factor, source_traffic, payload_tokens,
            transport_rows, transport_histogram_gather)


def _physical_local_experts(plan: LayerPlan, parallel: ParallelSpec) -> int:
    ep = max(1, int(parallel.ep))
    return math.ceil(int(plan.num_experts) / ep) + int(
        parallel.redundant_experts_per_rank or 0
    )


def _rescale_ep_alltoall_slot_weights(ops: list[OpSpec]) -> list[OpSpec]:
    """Preserve EP row/column weight split scaling after expert-slot binding."""
    updated = []
    for op in ops:
        scale = op.sharding.ep_alltoall_weight_scale.value_or(1.0)
        moe = op.execution.moe
        bound = moe.routed_weight_read_bytes.value_or(0.0)
        if scale >= 1.0 or bound <= 0.0:
            updated.append(op)
            continue
        scaled = bound * scale
        delta = scaled - bound
        packed = op.quant.packed_weight_bytes
        updated.append(replace(
            op,
            mte2_bytes=max(0.0, op.mte2_bytes + delta),
            hbm_bytes=max(0.0, op.hbm_bytes + delta),
            quant=replace(op.quant, packed_weight_bytes=Slot.of(int(packed.value * scale))
                          if packed.present else packed),
            execution=replace(op.execution, moe=replace(moe, routed_weight_read_bytes=Slot.of(scaled))),
        ))
    return updated


def _dispatch_explicit_transport(
    ops: list[OpSpec], packing: OpSpec, *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], parallel: ParallelSpec, mode: str,
    transport: moe_transport_config.Transport, transport_rows: float, transport_histogram_gather: str | None, latent: int, partitions: int,
    exchange_options: _ExchangeOptions, exchange_factor: float, receive_rows: int, phys_local_experts: int,
    mc2_mask_pad_id: str | None,
) -> tuple[OpSpec, str, str | None, str | None, OpSpec | None, str | None, bool]:
    """Lower explicit moe_transport quantize, scale/payload dispatch, and reorder."""
    mask_pad_consumed = False
    dispatch_overlap_id = None
    transport_quantized = build_transport_quantizer(
        prefix=prefix, plan=plan, stage=stage, requests=requests,
        pack=packing, transport=transport, rows=transport_rows,
        width=latent, partitions=partitions, mode=mode)
    if transport_quantized is not None:
        ops.append(transport_quantized)
    else:
        # Unquantized pass-through: declare packed activation output shape on
        # pack so downstream gate consumers see (rows, latent) instead of
        # routing index geometry (tokens, top_k).
        pack_rows = _ceil_rows(transport_rows)
        packing = replace(
            packing,
            ports=replace(packing.ports, output_shape=Slot.of((pack_rows, latent))),
        )
        pack_idx = next(
            (i for i in range(len(ops) - 1, -1, -1) if ops[i].op_id == packing.op_id),
            len(ops) - 1,
        )
        ops[pack_idx] = packing
    transport_input = transport_quantized if transport_quantized is not None else packing
    exchange_ops, transport_scale, transport_payload = moe_payloads.dispatch(
        prefix=prefix, plan=plan, stage=stage, requests=requests,
        quantized=transport_input, transport=transport,
        rows=transport_rows, width=latent, ep=parallel.ep,
        partitions=partitions, mode=mode,
        hist_gather=transport_histogram_gather,
        receive_rows=receive_rows,
        local_experts=phys_local_experts)
    for exchange_op in exchange_ops:
        if mc2_mask_pad_id is not None and not mask_pad_consumed:
            exchange_op = replace(
                exchange_op,
                deps=tuple({key: None for key in (*exchange_op.deps, mc2_mask_pad_id)}),
                execution=replace(
                    exchange_op.execution,
                    moe=replace(exchange_op.execution.moe, mc2_active_mask_producer=Slot.of(NodeId(mc2_mask_pad_id))),
                ),
            )
            mask_pad_consumed = True
        if exchange_op.recipe == "expert_scale_dispatch":
            stages = scale_exchange_stages(
                exchange_op, exchange_factor * exchange_options["eplb"],
                exchange_options, ep=parallel.ep, top_k=plan.top_k,
                num_experts=plan.num_experts)
            ops.extend(stages)
        elif exchange_op.recipe == "expert_quantized_dispatch":
            stages = scale_exchange_stages(
                exchange_op, exchange_factor * exchange_options["eplb"],
                exchange_options, ep=parallel.ep, top_k=plan.top_k,
                num_experts=plan.num_experts)
            ops.extend(stages[:-1])
            final_stage = stages[-1]
            transport_cut = overlap_row_cut(
                final_stage.local_shape[0], exchange_options["overlap"])
            split_ops, dispatch_overlap_id = split_ep_alltoall_dispatch_overlap(
                final_stage, _overlap_options(exchange_options), row_cut=transport_cut)
            ops.extend(split_ops)
        elif exchange_op.recipe == "moe_receive_reorder":
            if dispatch_overlap_id is not None:
                exchange_op = replace(
                    exchange_op,
                    deps=tuple({key: None for key in (*exchange_op.deps, dispatch_overlap_id)}),
                )
            ops.append(exchange_op)
        else:
            ops.append(exchange_op)
    if mc2_mask_pad_id is not None and not mask_pad_consumed:
        if transport_quantized is not None:
            transport_quantized = replace(
                transport_quantized,
                deps=tuple({key: None for key in (*transport_quantized.deps, mc2_mask_pad_id)}),
                execution=replace(
                    transport_quantized.execution,
                    moe=replace(transport_quantized.execution.moe, mc2_active_mask_producer=Slot.of(NodeId(mc2_mask_pad_id))),
                ),
            )
            ops[-1] = transport_quantized
        else:
            packing = replace(
                packing,
                deps=tuple({key: None for key in (*packing.deps, mc2_mask_pad_id)}),
                execution=replace(
                    packing.execution,
                    moe=replace(packing.execution.moe, mc2_active_mask_producer=Slot.of(NodeId(mc2_mask_pad_id))),
                ),
            )
            pack_idx = next(
                (i for i in range(len(ops) - 1, -1, -1) if ops[i].op_id == packing.op_id),
                len(ops) - 1,
            )
            ops[pack_idx] = packing
        mask_pad_consumed = True
    last = str(transport_payload) if transport_payload is not None else transport_input.op_id
    return (packing, last, transport_scale, transport_payload, transport_quantized,
            dispatch_overlap_id, mask_pad_consumed)


def bind_moe_transport(op: OpSpec, runtime: Software, abi: ResolvedAbiCapability) -> MoeTransportBindingContract:
    """Bind the emitted routed transport geometry to its admitted ABI."""
    policy = declared_field(runtime.metadata, "moe_dispatch_quantization").value_or("none")
    if policy == "none":
        binding = MoeTransportBindingContract("none", abi)
    elif policy == "routed_expert":
        binding = MoeTransportBindingContract("routed_expert", abi)
    else:
        raise ModelingError(f"moe_transport_quant_policy_invalid:{policy}")
    mode = op.quant.comm_quant_mode
    if mode.present and mode.value != str(binding.comm_quant_mode):
        raise ModelingError(f"moe_transport_quant_mode_mismatch:{op.op_id}:{mode.value}:{binding.comm_quant_mode}")
    return binding


def _dispatch_routed_inputs(
    ops: list[OpSpec], packing: OpSpec, last: str, *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str, runtime: Software | None,
    transport: moe_transport_config.Transport | None, transport_rows: float | None, transport_histogram_gather: str | None, latent: int, tokens: int, payload_tokens: int,
    partitions: int, routing_realization: _Realization | None, source_traffic: _SourceTraffic | None, exchange: bool, exchange_options: _ExchangeOptions,
    exchange_factor: float, local_rows: float, receive_rows: int, mc2_mask_pad_id: str | None = None,
    token_partition: _TokenPartition | None = None, native_protocol: NativeMoeProtocol | None = None,
) -> tuple[OpSpec, str, str | None, str | None, OpSpec | None, str | None, _ReceivedValueContract | None, tuple[int, int] | None, OpSpec | None, _ExchangeConfigPairs, _ExchangeConfigPairs, float, float, _CollectiveFields, bool, str | None]:
    transport_scale = transport_payload = transport_quantized = None
    quantization = declared_field(runtime.metadata, "moe_dispatch_quantization").value_or("none") if runtime is not None else "none"
    if quantization not in {"none", "routed_expert"}:
        raise ModelingError(f"unknown_moe_dispatch_quantization:{quantization}")
    dispatch_overlap_id = None
    dispatch_source = None
    gate_row_cut = None
    default_reorder_id = None
    mask_pad_consumed = False
    phys_local_experts = _physical_local_experts(plan, parallel)
    if transport is not None:
        assert transport_rows is not None
        (packing, last, transport_scale, transport_payload, transport_quantized,
         dispatch_overlap_id, mask_pad_consumed) = _dispatch_explicit_transport(
            ops, packing, prefix=prefix, plan=plan, stage=stage, requests=requests,
            parallel=parallel, mode=mode, transport=transport,
            transport_rows=transport_rows,
            transport_histogram_gather=transport_histogram_gather, latent=latent,
            partitions=partitions, exchange_options=exchange_options,
            exchange_factor=exchange_factor, receive_rows=receive_rows,
            phys_local_experts=phys_local_experts, mc2_mask_pad_id=mc2_mask_pad_id,
        )
    # One logical source assignment belongs to one local EP rank. Both routing
    # paths use the same token-to-EP-rank ownership, so the declared volume is
    # per physical source rank rather than a replicated TP total. ETP groups
    # still need their own copies; they are separate expert shards.
    source_partitions = partitions
    routing_basis = routing_realization.basis if routing_realization is not None else "probability_moments"
    dispatch_row_bytes, combine_row_bytes, dispatch_quant_meta, combine_quant_meta, pack_quant = (
        moe_transport_config.default_exchange_contract(
            model, runtime, plan, transport, latent, ep=parallel.ep, prefix=prefix,
            stage=stage, requests=requests, pack=packing, tokens=payload_tokens,
            partitions=partitions, mode=mode))
    absorbed_routing = None
    if pack_quant is not None:
        absorbed_pack, retired = (
            absorb_init_routing(
                pack=packing, quantizer=pack_quant, ep=parallel.ep,
                dispatch_owns_quant=dispatch_quantizes_internally(runtime),
                runtime=runtime, all2all_backend="alltoall" if native_protocol is None and exchange else None,
            )
            if cann_native_active(runtime) else (packing, None))
        if retired is not None:
            assert absorbed_pack is not None
            pack_idx = next(
                (i for i in range(len(ops) - 1, -1, -1) if ops[i].op_id == packing.op_id),
                len(ops) - 1,
            )
            packing = absorbed_pack
            ops[pack_idx] = packing
            last = packing.op_id
            absorbed_routing = packing
        else:
            ops.append(pack_quant)
            last = pack_quant.op_id
    # A declared source assignment is partitioned across its physical source
    # ranks for every routing path.  The old implicit min(tp, ep) special case
    # charged each replica the full assignment, multiplying the per-source
    # egress by the partition count.  The partition is the exact participant
    # count; no coefficient or operator special case.
    exchange_partitions = source_partitions
    ep_scale = tokens * plan.top_k * (parallel.ep - 1) / parallel.ep / exchange_partitions
    dispatch_exchange_bytes, combine_exchange_bytes = ep_scale * dispatch_row_bytes, ep_scale * combine_row_bytes
    collective_meta: _CollectiveFields = (("group_axis", "ep"),
                       ("comm_axis", "ep"),
                       ("moe_dispatch_quantization", quantization),
                       ("comm_group_size", int(parallel.ep)),
                       ("source_assignment_partitions", source_partitions),
                       ("traffic_model", "uniform_peer_payload"), ("routing_basis", routing_basis))
    if mode in {"draft", "draft_prefill"} and isinstance(routing_realization, ExplicitTokenRouting):
        collective_meta += (("routing_realization", project_json(routing_realization.to_dict())), ("top_k", plan.top_k))
    if local_rows and exchange_options["overlap"] > 0.0:
        gate_row_cut = overlap_row_cut(
            _ceil_rows(local_rows), exchange_options["overlap"])
    if parallel.ep > 1 and transport is None and exchange:
        dispatch_deps = (
            tuple({key: None for key in (last, mc2_mask_pad_id)})
            if (mc2_mask_pad_id is not None and not mask_pad_consumed)
            else (last,)
        )
        mask_meta = (
            (("mc2_active_mask_producer", mc2_mask_pad_id),)
            if (mc2_mask_pad_id is not None and not mask_pad_consumed)
            else ()
        )
        if mc2_mask_pad_id is not None and not mask_pad_consumed:
            mask_pad_consumed = True
        quant_meta_map = dict(dispatch_quant_meta)
        received_dtype = (
            (absorbed_routing.quant.output_format.text_or("") if absorbed_routing is not None else "")
            or quant_meta_map.get("payload_dtype")
            or model.activation_dtype
        )
        received_row_bytes = (
            float(dispatch_row_bytes)
            if quant_meta_map
            else float(latent) * dtype_bytes(str(received_dtype))
        )
        plain_ops, last, dispatch_overlap_id, dispatch_source, default_reorder_id = (
            moe_payloads.plain_dispatch(
                prefix=prefix, plan=plan, stage=stage, requests=requests,
                deps=dispatch_deps, mode=mode, tokens=tokens, latent=latent,
                ep=parallel.ep, collective_meta=collective_meta, dispatch_row_bytes=dispatch_row_bytes,
                dispatch_exchange_bytes=dispatch_exchange_bytes, dispatch_quant_meta=dispatch_quant_meta,
                mask_meta=mask_meta, source_traffic=_PeerTraffic(source_traffic) if source_traffic is not None else None,
                exchange_options=exchange_options,
                exchange_factor=exchange_factor, receive_rows=receive_rows, gate_row_cut=gate_row_cut,
                received_dtype=str(received_dtype), received_row_bytes=received_row_bytes,
                needs_reorder=bool(token_partition is not None and token_partition.caller == "alltoall"
                                   and phys_local_experts > 1),
                phys_local_experts=phys_local_experts,
            )
        )
        ops.extend(plain_ops)
    return (packing, last, transport_scale, transport_payload, transport_quantized,
            dispatch_overlap_id, dispatch_source, gate_row_cut, absorbed_routing,
            dispatch_quant_meta, combine_quant_meta, combine_row_bytes,
            combine_exchange_bytes, collective_meta, mask_pad_consumed,
            default_reorder_id)


def _emit_routed_activation(
    *, plan: LayerPlan, runtime: Software | None, layer_quant: QuantSpec, activation_rows: float, expert_width: int, prefix: str,
    act_deps: tuple[str, ...], stage: int, requests: tuple[str, ...], model: ModelSpec, mode: str, gate_segments: Sequence[OpSpec],
    caller: LocalExpertReduce | None, local_rows: float,
) -> tuple[list[OpSpec], OpSpec]:
    """Build routed MoE activation op chain with ABI lowering and segment metadata."""
    gate_in_dtype = (
        _projection_output_format(gate_segments[0], model.activation_dtype)
        if gate_segments else str(model.activation_dtype)
    )
    activation_abi = _activation_abi_lowering(
        plan, runtime, layer_quant, "routed_expert",
        activation_dtype=gate_in_dtype, output_dtype=model.activation_dtype,
    )
    is_eager_situ = plan.ffn_activation == "situ" and (is_raw_eager(runtime) or activation_abi.unfuse_situ)
    if is_eager_situ:
        act_ops = _normalize_situ_eager_chain(
            list(situ_eager_chain(
                plan=plan, rows=activation_rows, width=expert_width,
                op_id=prefix + ".expert_act", deps=act_deps, stage=stage,
                requests=requests, dtype=gate_in_dtype, output_dtype=model.activation_dtype,
                phase=mode,
            )),
            input_dtype=gate_in_dtype,
            output_dtype=model.activation_dtype,
        )
    elif uses_unfused_geglu(plan):
        act_ops = unfused_geglu(
            op_id=prefix + ".expert_act", deps=act_deps, rows=activation_rows, width=expert_width,
            stage=stage, layer=plan.index, requests=requests, dtype=gate_in_dtype, phase=mode,
        )
    elif activation_abi.unfuse_clipped:
        act_ops = list(_clipped_swiglu_eager_chain(
            plan=plan, rows=activation_rows, width=expert_width,
            op_id=prefix + ".expert_act", deps=act_deps, stage=stage,
            requests=requests, dtype=model.activation_dtype, phase=mode,
            recipe="grouped_swiglu",
        ))
    else:
        act_ops = [gated_activation(
            plan=plan, rows=activation_rows, width=expert_width,
            op_id=prefix + ".expert_act", deps=act_deps,
            stage=stage, requests=requests, dtype=model.activation_dtype,
            phase=mode, recipe="grouped_swiglu",
        )]
    act_ops[-1] = _with_activation_abi(act_ops[-1], activation_abi, eager_situ=is_eager_situ)
    if not is_eager_situ and not activation_abi.unfuse_clipped:
        act_ops[-1] = _bind_dequant_situ_quant_outputs(
            act_ops[-1], rows=activation_rows, width=expert_width,
        )
    if gate_segments:
        elided_situ_cast = is_eager_situ and act_ops[0].recipe == "situ_gate_slice"
        consumer_indices = (
            tuple(idx for idx, op in enumerate(act_ops) if op.recipe in _SITU_GATE_SLICE_RECIPES)
            if elided_situ_cast else (0,)
        )
        width_divisor = 2 if elided_situ_cast else 1
        segments = tuple(
            ActivationInputSegment(
                NodeId(op.op_id), op.sharding.ep_alltoall_physical_row_start,
                op.sharding.ep_alltoall_physical_row_stop, op.local_shape[0], op.local_shape[1] // width_divisor,
            ) for op in gate_segments
        )
        accesses = tuple(
            MemoryAccessDeclaration(
                f"moe.act:{op.op_id}", "read",
                float(segment.rows * segment.width * dtype_bytes(_projection_output_format(op, model.activation_dtype))),
                residency=Slot.of("local"),
            ) for op, segment in zip(gate_segments, segments, strict=True)
        )
        for idx in consumer_indices:
            op = act_ops[idx]
            execution = op.execution
            operands = execution.operands.value_or(OperandExecutionDeclaration())
            act_ops[idx] = op.with_execution(replace(
                execution,
                operands=Slot.of(replace(operands, activation_input_segments=segments)),
                memory=replace(execution.memory, memory_accesses=(*execution.memory.memory_accesses, *accesses)),
            ))
    activation = act_ops[-1]
    if caller is not None:
        activation = caller.tag_activation(activation, local_rows)
    act_ops[-1] = activation
    return act_ops, activation


def _run_routed_experts(
    ops: list[OpSpec], last: str, *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str, runtime: Software | None,
    local_rows: float, active: float, expert_width: int, latent: int, local_experts: int, local_ep_rank: int,
    routing_realization: _Realization | None, routing_metadata: StackPairs, routing_valid_tokens: int, balanced: bool, transport: moe_transport_config.Transport | None, transport_scale: str | None,
    transport_payload: str | None, transport_quantized: OpSpec | None, dispatch_quant_meta: _ExchangeConfigPairs, absorbed_routing: OpSpec | None,
    dispatch_overlap_id: str | None, dispatch_source: _ReceivedValueContract | None, gate_row_cut: tuple[int, int] | None, exchange_options: _ExchangeOptions, token_partition: _TokenPartition | None,
    caller: LocalExpertReduce | None, reduce_after_join: bool, exchange: bool = True,
    activation_capacity_rows: int = 0,
) -> tuple[str, str | None, tuple[int, int] | None]:
    if not local_rows:
        return last, None, None
    from mindie_agent.sim.catalog.quant import projection_quant

    layer_quant = projection_quant(model.quant.value, plan)
    gate_weight = layer_quant.matrix_bytes(2 * expert_width, latent, "routed_expert") * active
    down_weight = layer_quant.matrix_bytes(latent, expert_width, "routed_expert") * active
    common: _ProjectionInputs = {
        "stage": stage, "layer": plan.index, "requests": requests, "quant": layer_quant,
        "category": "routed_expert", "phase": mode, "m": _ceil_rows(local_rows),
    }
    expert_input_deps: tuple[str, ...] = (last,)
    quant_producer_id = transport_quantized.op_id if transport_quantized is not None else last
    if transport is not None and parallel.ep > 1:
        if isinstance(transport_payload, _PeerRouteId) and transport_payload.reorder_op_id:
            expert_input_deps = (str(transport_payload),)
        else:
            # Both received quantities are real inputs. The payload already
            # waits for scale completion, but the gate retains the direct edge.
            expert_input_deps = tuple({
                dependency: None for dependency in (
                    transport_scale, transport_payload,
                    transport_quantized.op_id if transport_quantized is not None else None,
                ) if dependency
            })
    gate = gemm_op(
        op_id=prefix + ".expert_up", deps=expert_input_deps, n=2 * expert_width, k=latent,
        family="grouped_gemm", recipe="grouped_gate_up", weight_bytes_override=Slot.of(gate_weight) if gate_weight is not None else EMPTY_SLOT, **common,
    )
    down = gemm_op(
        op_id=prefix + ".expert_down", deps=(prefix + ".expert_act",), n=latent, k=expert_width,
        family="grouped_gemm", recipe="grouped_down", weight_bytes_override=Slot.of(down_weight) if down_weight is not None else EMPTY_SLOT, **common,
    )
    # Probability moments stay fractional; explicit realization counts stay
    # integer. Both paths price active experts without reading empty banks.
    routed_kwargs: _RoutedWorkInputs = {
        "local_rows": local_rows, "active_experts": active, "local_experts": local_experts,
        "local_ep_rank": local_ep_rank, "routing_realization": routing_realization,
        "routing_metadata": routing_metadata, "balanced": balanced,
        "routing_valid_tokens": routing_valid_tokens,
        "assignment_ledger": expert_assignment_ledger(routing_realization),
    }
    gate = routed_expert_work(gate, n=2 * expert_width, k=latent,
                              weights=gate_weight, weight_kind="gate_up", **routed_kwargs)
    down = routed_expert_work(down, n=latent, k=expert_width,
                              weights=down_weight, weight_kind="down", **routed_kwargs)
    if dispatch_quant_meta and transport is None:
        operands = gate.execution.operands.value_or(OperandExecutionDeclaration())
        gate = replace(
            gate,
            ports=replace(gate.ports, activation_producer=Slot.of(NodeId(last))),
            execution=replace(
                gate.execution,
                operands=Slot.of(replace(
                    operands, activation_scale_producer=Slot.of(NodeId(absorbed_routing.op_id))
                    if absorbed_routing is not None else operands.activation_scale_producer,
                )),
            ),
        )
    if transport is not None:
        gate = bind_transport_gate(
            gate, down, transport=transport, latent=latent,
            local_rows=local_rows,
            payload=str(transport_payload) if transport_payload else quant_producer_id,
            scale=transport_scale or quant_producer_id)
    allow_up_split = not bool(runtime is not None and runtime.kernels.get("lowerings"))
    activation_rows = (
        token_partition.activation_tensor_rows
        if token_partition is not None and token_partition.activation_tensor_rows
        else (local_rows if caller is None else caller.activation_rows()))
    gate_ops, gate_last = split_ep_alltoall_up_overlap(
        gate, _overlap_options(exchange_options), dispatch_overlap_id=dispatch_overlap_id,
        allow_split=allow_up_split and not uses_unfused_geglu(plan), active_rows=math.floor(activation_rows),
        source_contract=(
            {"shape": dispatch_source["shape"], "state_version": dispatch_source["state_version"],
             "producer": dispatch_source["producer"], "dtype": dispatch_source["dtype"],
             "output": dispatch_source["output"]}
            if dispatch_source is not None else None
        ),
        row_cut=gate_row_cut, activation_id=prefix + ".expert_act")
    if activation_rows != math.floor(activation_rows) and len(gate_ops) == 1:
        # Overlap thresholds are integer row boundaries. Preserve the
        # fractional probability moment on the unsplit output, when emitted.
        unsplit = gate_ops[0]
        token_work = unsplit.execution.token_work
        if token_work.expected_rows.present and token_work.expected_rows != gate.execution.token_work.expected_rows:
            gate_ops = (unsplit.with_execution(replace(
                unsplit.execution, token_work=replace(token_work, expected_rows=Slot.of(activation_rows)),
            )),)
    gate_segments = tuple(op for op in gate_ops if op.family == "grouped_gemm")
    act_deps = tuple(op.op_id for op in gate_segments) or (gate_last,)
    act_ops, activation = _emit_routed_activation(
        plan=plan, runtime=runtime, layer_quant=layer_quant,
        activation_rows=max(activation_rows, activation_capacity_rows), expert_width=expert_width,
        prefix=prefix, act_deps=act_deps, stage=stage, requests=requests,
        model=model, mode=mode, gate_segments=() if activation_capacity_rows else gate_segments,
        caller=caller, local_rows=local_rows,
    )
    down = _bind_explicit_quantized_consumer(down, activation)
    ops.extend((*gate_ops, *act_ops, down))
    declare_gate_up_fusion_group(
        ops=ops, runtime=runtime, prefix=prefix, activation=activation,
        gate_ops=gate_ops, gate=gate, down=ops[-1],
        local_experts=local_experts, latent=latent,
        expert_width=expert_width, routing_metadata=routing_metadata,
        model=model, abi_registry=resolve_abi_registry())
    down_ops, down_mid_id, last = split_ep_alltoall_down_overlap(
        ops.pop(), _overlap_options(exchange_options), has_combine=(parallel.ep > 1 and exchange))
    down_column_split = (
        (int(down_ops[0].local_shape[1]), int(down_ops[1].local_shape[1]))
        if len(down_ops) == 2 else None
    )
    ops.extend(down_ops)
    if parallel.etp > 1 and not reduce_after_join:
        reduce = comm_op(
            op_id=prefix + ".expert_reduce", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, family="allreduce", phase=mode, recipe="expert_tensor_reduce",
            link_bytes=2 * (parallel.etp - 1) / parallel.etp * local_rows * latent
                       * dtype_bytes(model.activation_dtype),
            shape=(_ceil_rows(local_rows), latent),
            dtype=model.activation_dtype,
            sharding=OpShardingContract(
                group_axis=Slot.of(AxisName("etp")), comm_axis=Slot.of(AxisName("etp")),
                comm_group_size=Slot.of(int(parallel.etp)),
            ),
        )
        ops.append(reduce)
        last = reduce.op_id
        down_mid_id = reduce.op_id
    return last, down_mid_id, down_column_split


def _emit_combine_stages(
    ops: list[OpSpec], combine_stages: tuple[OpSpec, ...], *, last: str, down_mid_id: str | None, dispatch_overlap_id: str | None,
    exchange_options: _ExchangeOptions, down_column_split: tuple[int, int] | None,
) -> str:
    """Append causal 1-stage or 2-stage ep_alltoall combine ops with column overlap."""
    overlap_deps = tuple({dep: None for dep in (down_mid_id, dispatch_overlap_id) if dep})
    if len(combine_stages) == 2:
        intra_c, inter_c = combine_stages
        intra_ops, intra_last = split_ep_alltoall_combine_overlap(
            intra_c, _overlap_options(exchange_options), overlap_deps=overlap_deps,
            main_deps=(last,), dispatch_overlap_id=dispatch_overlap_id,
            column_split=down_column_split)
        ops.extend(intra_ops)
        if len(intra_ops) == 2:
            inter_ops, last = split_ep_alltoall_combine_overlap(
                inter_c, _overlap_options(exchange_options),
                overlap_deps=(intra_ops[0].op_id,),
                main_deps=(intra_last,),
                dispatch_overlap_id=dispatch_overlap_id,
                column_split=down_column_split)
            ops.extend(inter_ops)
            return last
        inter_final = replace(inter_c, deps=(intra_last,))
        ops.append(inter_final)
        return inter_final.op_id
    combine_ops, last = split_ep_alltoall_combine_overlap(
        combine_stages[0], _overlap_options(exchange_options), overlap_deps=overlap_deps,
        main_deps=(last,), dispatch_overlap_id=dispatch_overlap_id,
        column_split=down_column_split)
    ops.extend(combine_ops)
    return last


def _combine_routed_outputs(
    ops: list[OpSpec], packing: OpSpec, last: str, *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str,
    exchange: bool, transport: moe_transport_config.Transport | None, transport_rows: float | None, transport_payload: str | None, latent: int, hidden: int, tokens: int,
    partitions: int, combine_exchange_bytes: float, collective_meta: _CollectiveFields, combine_quant_meta: _ExchangeConfigPairs,
    source_traffic: _SourceTraffic | None, combine_row_bytes: float, exchange_factor: float, exchange_options: _ExchangeOptions,
    down_mid_id: str | None, dispatch_overlap_id: str | None, weights_producer: str | None, weight_dtype: str, weight_bytes: float,
    routing_realization: _Realization | None, local_rows: float, absorbed_routing: OpSpec | None, caller: LocalExpertReduce | None,
    token_partition: _TokenPartition | None, full_tokens: int, receive_rows: int | None = None, down_column_split: tuple[int, int] | None=None,
    default_reorder_id: str | None = None,
) -> tuple[str, int, int]:
    if parallel.ep > 1 and exchange:
        phys_local_experts = _physical_local_experts(plan, parallel)
        if transport is not None:
            assert transport_rows is not None and transport_payload is not None
            unorder = moe_payloads.combine_unorder(
                prefix=prefix, plan=plan, stage=stage, requests=requests,
                deps=last, transport=transport, rows=transport_rows,
                width=latent, ep=parallel.ep, mode=mode,
                payload_dispatch=transport_payload, receive_rows=receive_rows,
                local_experts=phys_local_experts)
            if unorder is not None:
                ops.append(unorder)
                last = unorder.op_id
                down_mid_id = unorder.op_id
            combine = moe_payloads.combine(
                prefix=prefix, plan=plan, stage=stage, requests=requests,
                deps=last, transport=transport, rows=transport_rows, width=latent,
                ep=parallel.ep, partitions=partitions,
                mode=mode, payload_dispatch=transport_payload)
        else:
            if default_reorder_id is not None:
                unorder = moe_payloads.combine_unorder(
                    prefix=prefix, plan=plan, stage=stage, requests=requests,
                    deps=last, transport=None, rows=tokens * plan.top_k,
                    width=latent, ep=parallel.ep, mode=mode,
                    payload_dispatch=None, receive_rows=receive_rows,
                    local_experts=phys_local_experts,
                    reorder_op_id=default_reorder_id,
                    return_dtype=model.activation_dtype)
                if unorder is not None:
                    ops.append(unorder)
                    last = unorder.op_id
                    down_mid_id = unorder.op_id
            combine = moe_payloads.plain_combine(
                prefix=prefix, plan=plan, stage=stage, requests=requests, deps=last, mode=mode, tokens=tokens,
                latent=latent, ep=parallel.ep, collective_meta=collective_meta, combine_row_bytes=combine_row_bytes,
                combine_exchange_bytes=combine_exchange_bytes, combine_quant_meta=combine_quant_meta,
                source_traffic=_PeerTraffic(source_traffic) if source_traffic is not None else None,
                activation_dtype=model.activation_dtype,
            )
        assert combine is not None
        combine_stages = scale_exchange_stages(
            combine, exchange_factor * exchange_options["eplb"],
            exchange_options, ep=parallel.ep, top_k=plan.top_k, is_combine=True,
            num_experts=plan.num_experts)
        last = _emit_combine_stages(
            ops, combine_stages, last=last, down_mid_id=down_mid_id,
            dispatch_overlap_id=dispatch_overlap_id,
            exchange_options=exchange_options, down_column_split=down_column_split,
        )
    unpack_inputs = tuple({key: None for key in (last, packing.op_id) + ((weights_producer,) if weights_producer is not None else ())})
    act_bytes = dtype_bytes(model.activation_dtype)
    inverse_index_bytes = None
    if caller is not None:
        unpack_read, unpack_write, unpack_ops = caller.unpack_work(
            tokens=tokens, latent=latent, local_rows=local_rows,
            weight_bytes=int(weight_bytes), act_bytes=act_bytes)
    else:
        inverse_index_bytes = tokens * plan.top_k * dtype_bytes(INVERSE_INDEX_DTYPE)
        unpack_read, unpack_write, unpack_ops = kernel_moe_token_unpermute_work(
            tokens=tokens,
            top_k=plan.top_k,
            latent=latent,
            local_rows=float(tokens * plan.top_k),
            weight_bytes=int(weight_bytes),
            act_bytes=act_bytes,
            allocated_rows=tokens * plan.top_k,
            include_inverse_index=True,
        )
    unpermute = vector_op(
        op_id=prefix + ".unpack", deps=unpack_inputs, stage=stage, layer=plan.index,
        requests=requests, elements=tokens * latent, ops_per_element=2 * plan.top_k,
        vector_ops_override=Slot.of(unpack_ops) if unpack_ops is not None else EMPTY_SLOT,
        dtype=model.activation_dtype, family="routing", phase=mode, recipe="route_unpack",
        read_bytes_override=Slot.of(unpack_read) if unpack_read is not None else EMPTY_SLOT, write_bytes_override=Slot.of(unpack_write) if unpack_write is not None else EMPTY_SLOT,
        shape=Slot.of((tokens, plan.top_k, latent)),
        ports=OpPortContract(
            payload_producer=Slot.of(NodeId(last)),
            input_rows=Slot.of(int(local_rows)) if routing_realization is not None else EMPTY_SLOT,
        ),
        quant_contract=OpQuantContract(
            topk_ids_dtype=Slot.of(DTypeCode("int32")),
            router_weight_dtype=Slot.of(DTypeCode(weight_dtype)) if weights_producer is not None else EMPTY_SLOT,
        ),
        sharding=OpShardingContract(ep=Slot.of(int(parallel.ep))),
        execution=OpExecutionContract(
            moe=OpMoeContract(
                top_k=Slot.of(plan.top_k),
                routing_basis=Slot.of(op_enums.parse_moe_routing_basis(routing_realization.basis) if routing_realization is not None else "probability_moments"),
            ),
            fusion=OpFusionContract(semantic_effects=("moe_weighted_unpermute",)),
            operands=Slot.of(OperandExecutionDeclaration(
                inverse_index_producer=Slot.of(NodeId(packing.op_id)),
                inverse_index_dtype=Slot.of(INVERSE_INDEX_DTYPE),
                inverse_index_bytes=Slot.of(int(inverse_index_bytes)) if inverse_index_bytes is not None else EMPTY_SLOT,
            )),
        ),
    )
    ops.append(unpermute)
    last = unpermute.op_id
    routed_tokens = tokens
    if token_partition:
        gathered = token_partition.finalize(
            prefix=prefix, source=last, width=latent, stage=stage, layer=plan.index,
            requests=requests, phase=mode, dtype=model.activation_dtype)
        ops.extend(gathered)
        last, tokens = gathered[-1].op_id, full_tokens
    if latent != hidden and tokens:
        if plan.expert_latent_norm_position == "post":
            latent_norm = _latent_norm(
                prefix, last, stage, plan, requests, tokens, latent, model, mode)
            ops.append(latent_norm)
            last = latent_norm.op_id
        from mindie_agent.sim.catalog.quant import projection_quant

        projection = gemm_op(
            op_id=prefix + ".latent_up", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=hidden, k=latent,
            quant=projection_quant(model.quant.value, plan),
            category="latent_moe", phase=mode, family="projection", recipe="latent_projection",
        )
        ops.append(projection)
        last = projection.op_id
    return last, tokens, routed_tokens


def _join_routed_and_shared(
    ops: list[OpSpec], last: str, *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str, runtime: Software | None,
    deps: str, tokens: int, hidden: int, sequence_plan: SequenceParallelPlan | None, overlap_shared: bool, reduce_after_join: bool, caller: LocalExpertReduce | None,
) -> str:
    if plan.num_shared_experts and tokens:
        shared_dp = bool(declared_field(runtime.metadata, "enable_shared_expert_dp").value_or(False)) if runtime is not None else False
        shared_input, shared_tokens, shared_prefix = deps, tokens, []
        if sequence_plan and not shared_dp:
            from .sharding.sequence_parallel import (
                allgather,
                emit_reduce_scatter_pad,
                mmrs_eligible,
                output_trim,
                reduce_scatter,
            )
            gathered = allgather(
                plan=sequence_plan, op_id=prefix + ".shared.sp_gather", deps=(deps,),
                stage=stage, layer=plan.index, requests=requests, phase=mode,
                width=hidden, dtype=model.activation_dtype)
            shared_prefix.append(gathered)
            shared_tokens = (
                sequence_plan.valid_global
                if (sequence_plan.padding == "right_to_tp"
                    and 0 < sequence_plan.valid_global < sequence_plan.tokens_global)
                else sequence_plan.tokens_global
            )
            shared_input = gathered.op_id
            if shared_tokens < sequence_plan.tokens_global:
                trimmed = output_trim(
                    plan=replace(sequence_plan, input_rows=shared_tokens),
                    op_id=prefix + ".shared.sp_trim", deps=(shared_input,),
                    stage=stage, layer=plan.index, requests=requests, phase=mode,
                    width=hidden, dtype=model.activation_dtype,
                )
                shared_prefix.append(trimmed)
                shared_input = trimmed.op_id
        shared, shared_last = dense(
            prefix=prefix + ".shared", plan=replace(
                plan,
                intermediate_size=(plan.shared_intermediate_size
                                   or plan.num_shared_experts * plan.moe_intermediate_size),
                # The shared expert declares its own clamp scalar; an absent
                # shared limit inherits the routed-expert declaration.
                swiglu_limit=(plan.swiglu_shared_limit or plan.swiglu_limit)),
            deps=shared_input, stage=stage, requests=requests, tokens=tokens if shared_dp else shared_tokens, model=model,
            parallel=_shared_dp_parallel(parallel) if shared_dp else parallel, mode=mode, category="shared_expert",
            runtime=runtime, reduce_output=not reduce_after_join and sequence_plan is None,
        )
        shared = shared_prefix + shared
        if sequence_plan and not shared_dp:
            scatter_deps = (shared_last,)
            shared_pad = emit_reduce_scatter_pad(
                plan=sequence_plan, op_id=prefix + ".shared.sp_scatter.pad",
                deps=scatter_deps, stage=stage, layer=plan.index,
                requests=requests, phase=mode, width=hidden,
                dtype=model.activation_dtype, source_rows=shared_tokens,
                target_rows=sequence_plan.tokens_global,
            )
            if shared_pad is not None:
                shared.append(shared_pad)
                scatter_deps = (shared_pad.op_id,)
            scattered = reduce_scatter(
                plan=sequence_plan, op_id=prefix + ".shared.sp_scatter", deps=scatter_deps,
                stage=stage, layer=plan.index, requests=requests, phase=mode,
                width=hidden, dtype=model.activation_dtype)
            down = shared[-1]
            if shared_pad is None and not mmrs_eligible(
                tp=sequence_plan.tp, dtype=model.activation_dtype, has_bias=False,
                k_dim=down.local_shape[-1], enable_mmrs_fusion=True,
            ):
                # Preserve the standalone collective when the fused ABI cannot
                # consume the shared expert's per-rank contraction width.
                scattered = replace(scattered, source_boundary="kernel")
            shared.append(scattered)
            shared_last = scattered.op_id
        if plan.shared_expert_gate:
            from mindie_agent.sim.catalog.quant import projection_quant

            gate = gemm_op(
                op_id=prefix + ".shared_gate", deps=(deps,), stage=stage, layer=plan.index,
                requests=requests, m=tokens, n=1, k=hidden,
                quant=projection_quant(model.quant.value, plan),
                category="router", phase=mode, recipe="shared_gate", family="router")
            applied = vector_op(
                op_id=prefix + ".shared_gate_apply", deps=(shared_last, gate.op_id),
                stage=stage, layer=plan.index, requests=requests, elements=tokens * hidden,
                ops_per_element=2, dtype=model.activation_dtype, family="elementwise",
                phase=mode, recipe="shared_gate_apply")
            shared.extend((gate, applied))
            shared_last = applied.op_id
        if overlap_shared:
            shared = [replace(op, stream="shared_stream") for op in shared]
        ops.extend(shared)
        join = vector_op(
            op_id=prefix + ".join", deps=(last, shared_last), stage=stage, layer=plan.index,
            requests=requests, elements=tokens * hidden, ops_per_element=1,
            dtype=model.activation_dtype, family="elementwise", phase=mode, recipe="expert_add",
            shape=Slot.of((tokens, hidden)),
            read_bytes_override=Slot.of(2 * tokens * hidden * dtype_bytes(model.activation_dtype)),
            write_bytes_override=Slot.of(tokens * hidden * dtype_bytes(model.activation_dtype)),
            ports=OpPortContract(input_tensor_count=Slot.of(2)),
        )
        ops.append(join)
        last = join.op_id
    if reduce_after_join and parallel.tp > 1 and tokens:
        reduction = comm_op(
            op_id=prefix + ".moe_output_reduce", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, family="allreduce", phase=mode, recipe="moe_output_reduce",
            link_bytes=2 * (parallel.tp - 1) / parallel.tp * tokens * hidden
                       * dtype_bytes(model.activation_dtype),
            shape=(tokens, hidden),
            dtype=model.activation_dtype,
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), steps=Slot.of(2 * (parallel.tp - 1))),
        )
        if caller is not None:
            reduction = caller.tag_reduce(reduction)
        ops.append(reduction)
        last = reduction.op_id
    return last


def _native_selection(selected: NativeMoeProtocol) -> _NativeSelection:
    # The leaf accepts the native caller fields shared by both protocols.
    return {
        "kind": selected["kind"],
        "dispatch_quant": selected.get("dispatch_quant", "none"),
        "global_bs": selected.get("global_bs"),
        "enable_group_send": selected.get("enable_group_send"),
        "selection": selected.get("selection", ""),
        "selected_method": selected.get("selected_method", ""),
        "chunk_bytes": selected.get("chunk_bytes"),
        "hop_startup_us": selected.get("hop_startup_us"),
        "receive_capacity_bytes_per_peer": selected.get("receive_capacity_bytes_per_peer"),
        "fused_mc2_level": selected.get("fused_mc2_level"),
    }


def _slot_realization(realization: _Realization | None) -> ExplicitTokenRouting | None:
    if realization is not None and not isinstance(realization, ExplicitTokenRouting):
        # The existing slot binder accesses the exact peer ledger first.
        raise AttributeError(f"'{type(realization).__name__}' object has no attribute 'expert_placement'")
    return realization


def _shared_dp_parallel(parallel: ParallelSpec) -> ParallelSpec:
    return ParallelSpec(
        dp=parallel.dp, tp=1, ep=parallel.ep, pp=parallel.pp, cp=Slot.of(parallel.cp), pcp=parallel.pcp,
        cp_plan=parallel.cp_plan, expert_tp=parallel.expert_tp, expert_dp=parallel.expert_dp,
        pcp_lane_policy=parallel.pcp_lane_policy, rank_table=parallel.rank_table,
        enable_dsa_cp=parallel.enable_dsa_cp, redundant_experts_per_rank=parallel.redundant_experts_per_rank,
        external_dp=parallel.external_dp, linear_sharding=parallel.linear_sharding,
    )


def alltoall(
    *, prefix: str, plan: LayerPlan, deps: str, stage: int, requests: tuple[str, ...],
    tokens: int, model: ModelSpec, parallel: ParallelSpec, mode: str,
    global_tokens: int | None = None, routing: _RoutingPolicy | None = None,
    routing_realization: _RoutingLedger | None = None, overlap_shared: bool = False,
    runtime: Software | None = None, reduce_after_join: bool = False,
    sequence_plan: SequenceParallelPlan | None = None, caller: LocalExpertReduce | None = None,
    sp_tokens: int | None = None, features: _MoeFeatures | FeatureConfig | MoeSelectionFeatures | None = None,
    source_rows_by_replica: Sequence[int] | None = None, destination_rows_by_rank: Sequence[int] | None = None,
    ep_owner: int | None = None, price_owner: int | None = None, tp_lane: int | None = None,
    pre_ffn_residual: str | None = None, **_: StackValue,
) -> _FfnResult:
    """[Cohesive-Pipeline] Emit MoE dispatch, expert compute, and combine operations for AllToAll routing.

    Builds the coupled token-exchange, permutation, grouped-FFN, and overlap-barrier
    stages on one coherent rank topology so communication and compute conserve bytes.
    """
    validate_m10_moe_activation_legality(plan)
    if routing is None:
        routing = RoutingPolicy()
    pre_sp_tokens = tokens
    if sp_tokens is not None:
        tokens = sp_tokens
    exchange = caller is None or caller.exchange
    reduce_after_join = reduce_after_join or (caller is not None and caller.reduce_after_join)
    hidden = model.hidden_size
    parallel_dense = has_parallel_dense_moe(plan) and tokens > 0
    router_plan = (
        replace(plan, router_dtype=model.activation_dtype, router_output_dtype="fp32")
        if parallel_dense else plan
    )
    token_partition = select_token_partition(
        runtime, parallel=parallel, plan=router_plan, model=model, tokens=tokens,
        sequence_plan=sequence_plan, reduce_after_join=reduce_after_join)
    full_tokens = tokens
    latent = plan.expert_latent_size or hidden
    expert_width = math.ceil(plan.moe_intermediate_size / parallel.etp)
    transport = moe_transport_config.select(runtime, layer_scope=plan.scope)
    if transport is not None:
        if (runtime.moe_recipe if runtime is not None else "alltoall") not in {"alltoall", "tp_join_reduce"}:
            raise ModelingError("moe_transport_requires_alltoall_recipe")
        # Reject incompatible expert representations before building any graph.
        moe_transport_config.validate_contract(model, plan, transport)
    overlap_shared, effective_fused_level = _resolve_alltoall_moe_route(
        model, parallel, runtime, overlap_shared=overlap_shared,
    )
    group_tokens = global_tokens if global_tokens is not None else pre_sp_tokens
    if (mode in {"draft", "draft_prefill"} and parallel.ep > 1 and exchange
            and caller is None and token_partition is None and routing_realization is None
            and type(routing) is RoutingPolicy and group_tokens
            and plan.num_experts >= parallel.ep and plan.num_experts % parallel.ep == 0):
        # Realize the draft's uniform routing before sizing dispatch and the
        # expert GEMMs, using one token owner and distinct experts per choice.
        owners = tuple(token % parallel.ep for token in range(group_tokens))
        topk = tuple(tuple((token * plan.top_k + choice) % plan.num_experts
                           for choice in range(plan.top_k)) for token in range(group_tokens))
        placement = tuple((expert % parallel.ep, expert // parallel.ep) for expert in range(plan.num_experts))
        counts, banks, peers, _rank_rows, _source_rows = _explicit_ledger(topk, placement, owners, plan.num_experts, plan.top_k)
        routing_realization = ExplicitTokenRouting(
            plan.scope, plan.index, mode, group_tokens, topk, placement, owners, counts, banks, peers,
            representative_rank=ep_owner or 0,
        )
    (realized, local_rows, active, routing_metadata, partitions,
     local_experts, local_ep_rank, receive_rows, runtime_routing, has_slots,
     balanced, destination_rows, routing_valid_tokens) = _route_expert_rows(
        plan, model, parallel, runtime, routing, routing_realization,
        caller=caller, token_partition=token_partition, sequence_plan=sequence_plan,
        group_tokens=group_tokens, ep_owner=ep_owner, price_owner=price_owner,
    )
    branch_ops: list[OpSpec] = []
    dense_norm = None
    router_input = None
    if parallel_dense:
        residual_input = pre_ffn_residual or deps
        branch_ops, dense_output = dense(
            prefix=prefix + ".shared", plan=replace(plan, intermediate_size=plan.shared_intermediate_size),
            deps=deps, stage=stage, requests=requests, tokens=tokens, model=model,
            parallel=parallel, mode=mode, category="shared_expert", runtime=runtime,
        )
        norm_args: _NormInputs = {
            "stage": stage, "layer": plan.index, "requests": requests, "tokens": tokens,
            "width": hidden, "model": model, "mode": mode,
        }
        dense_norm = norm(name=prefix + ".post_dense_norm", deps=(dense_output,), **norm_args)
        experts_norm = norm(name=prefix + ".pre_experts_norm", deps=(residual_input,), **norm_args)
        router_norm = norm(name=prefix + ".router_norm", deps=(residual_input,), **norm_args)
        router_ops = sandwich_router_input(prefix=prefix, normalized=router_norm)
        branch_ops.extend((dense_norm, experts_norm, *router_ops))
        deps, router_input = experts_norm.op_id, router_ops[-1].op_id
    (ops, packing, last, tokens, weight_dtype, weight_bytes, weights_producer,
     exchange_options, exchange_factor, source_traffic, payload_tokens,
     transport_rows, transport_histogram_gather) = _pack_routed_inputs(
        prefix=prefix, plan=router_plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        deps=deps, tokens=tokens, full_tokens=full_tokens, hidden=hidden, latent=latent,
        transport=transport, token_partition=token_partition, sequence_plan=sequence_plan,
        routing_realization=realized, local_rows=local_rows, partitions=partitions,
        caller=caller, ep_owner=ep_owner,
        tp_lane=tp_lane, router_input=router_input,
    )
    ops = branch_ops + ops
    mc2_mask_pad_id = None
    # Only emit mc2_mask_pad when an EP dispatch/transport consumer will actually receive it.
    if (parallel.ep > 1 and (transport is not None or exchange)
            and sequence_plan is not None and sequence_plan.mc2_active_mask_active):
        from .sharding.sequence_parallel import emit_mc2_mask_pad
        mask_pad = emit_mc2_mask_pad(
            plan=sequence_plan, op_id=prefix + ".mc2_mask_pad", deps=(deps,),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
        )
        if mask_pad is not None:
            ops.append(mask_pad)
            mc2_mask_pad_id = mask_pad.op_id
    selection_tokens = max((int(rows) for rows in source_rows_by_replica or ()), default=int(tokens))
    selection_tokens *= max(1, int(sequence_plan.tp)) if sequence_plan is not None else 1
    selection_features = (
        MoeSelectionFeatures(tuple(JsonField.snapshot(key, project_json(value)) for key, value in features.declarations),
                             features.graph_buckets, features.tp)
        if isinstance(features, FeatureConfig) else features
    )
    selected = select_moe_comm(
        runtime, selection_features, tokens=selection_tokens, top_k=plan.top_k,
        experts=plan.num_experts, ep=parallel.ep, phase=mode,
    )
    if selected is not None and runtime is not None:
        selected = with_effective_moe_protocol(
            selected, runtime=runtime, fused_level=effective_fused_level, tokens=selection_tokens, phase=mode,
        )
    staged_mc2 = (selected is not None and selected["kind"] == ARCH22_PROTOCOL
                  and not selected.get("fused_mc2_level") and not effective_fused_level)
    (packing, last, transport_scale, transport_payload, transport_quantized,
     dispatch_overlap_id, dispatch_source, gate_row_cut, absorbed_routing,
     dispatch_quant_meta, combine_quant_meta, combine_row_bytes,
     combine_exchange_bytes, collective_meta, _mask_pad_consumed,
     default_reorder_id) = _dispatch_routed_inputs(
        ops, packing, last, prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        transport=transport, transport_rows=transport_rows,
        transport_histogram_gather=transport_histogram_gather, latent=latent,
        tokens=tokens, payload_tokens=payload_tokens, partitions=partitions,
        routing_realization=realized, source_traffic=source_traffic,
        exchange=exchange, exchange_options=exchange_options, exchange_factor=exchange_factor,
        local_rows=local_rows, receive_rows=receive_rows,
        mc2_mask_pad_id=mc2_mask_pad_id,
        token_partition=token_partition, native_protocol=selected,
    )
    last, down_mid_id, down_column_split = _run_routed_experts(
        ops, last, prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        local_rows=local_rows, active=active, expert_width=expert_width, latent=latent,
        local_experts=local_experts, local_ep_rank=local_ep_rank,
        routing_realization=realized, routing_metadata=routing_metadata,
        routing_valid_tokens=routing_valid_tokens,
        balanced=balanced, transport=transport, transport_scale=transport_scale,
        transport_payload=transport_payload, transport_quantized=transport_quantized,
        dispatch_quant_meta=dispatch_quant_meta, absorbed_routing=absorbed_routing,
        dispatch_overlap_id=dispatch_overlap_id, dispatch_source=dispatch_source,
        gate_row_cut=gate_row_cut, exchange_options=exchange_options,
        token_partition=token_partition, caller=caller, reduce_after_join=reduce_after_join,
        exchange=exchange,
        activation_capacity_rows=receive_capacity(
            selected.get("global_bs") or 0, math.ceil(tokens / partitions), parallel.ep, plan.num_experts, plan.top_k,
        ) if (selected is not None and staged_mc2 and plan.ffn_activation == "situ"
              and not dispatch_quant_meta and transport is None) else 0,
    )
    last, tokens, routed_tokens = _combine_routed_outputs(
        ops, packing, last, prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, exchange=exchange, transport=transport,
        transport_rows=transport_rows, transport_payload=transport_payload, latent=latent,
        hidden=hidden, tokens=tokens, partitions=partitions,
        combine_exchange_bytes=combine_exchange_bytes, collective_meta=collective_meta,
        combine_quant_meta=combine_quant_meta, source_traffic=source_traffic,
        combine_row_bytes=combine_row_bytes, exchange_factor=exchange_factor,
        exchange_options=exchange_options, down_mid_id=down_mid_id,
        dispatch_overlap_id=dispatch_overlap_id, weights_producer=weights_producer,
        weight_dtype=weight_dtype, weight_bytes=weight_bytes,
        routing_realization=realized, local_rows=local_rows,
        absorbed_routing=absorbed_routing, caller=caller, token_partition=token_partition,
        full_tokens=full_tokens, receive_rows=receive_rows,
        down_column_split=down_column_split,
        default_reorder_id=default_reorder_id,
    )
    last = _join_routed_and_shared(
        ops, last, prefix=prefix, plan=replace(plan, num_shared_experts=0) if parallel_dense else plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        deps=deps, tokens=tokens, hidden=hidden, sequence_plan=sequence_plan,
        overlap_shared=overlap_shared, reduce_after_join=reduce_after_join, caller=caller,
    )
    if (has_slots and runtime is not None and int(plan.num_experts) > 0
            and routed_tokens > 0):
        # Redundant physical copies change residency and active weight reads,
        # never logical assignments or aggregate FLOPs. Bind the exact
        # per-owner slot bytes after routing and before native graph lowering.
        slot_barrier: bool | str = (
            ("rank" if (ep_owner is not None and bool(parallel.ep_spans_dp)) else True)
            if (price_owner is None and realized is None)
            else False
        )
        ops = bind_expert_slots(
            ops, model=model, plan=plan, parallel=parallel, routing=routing,
            runtime_routing=runtime_routing, routing_realization=_slot_realization(realized),
            group_tokens=group_tokens, expert_width=expert_width, latent=latent,
            barrier=slot_barrier)
        ops = _rescale_ep_alltoall_slot_weights(ops)
    if overlap_shared:
        ops = reorder_overlapped_shared(ops, staged_prefix=prefix if staged_mc2 else "")
    if selected is not None and runtime is not None:
        ops = lower_native_moe(
            ops, selected=_native_selection(selected), runtime=runtime, prefix=prefix, tokens=routed_tokens, top_k=plan.top_k,
            width=latent, experts=plan.num_experts, ep=parallel.ep,
            source_partitions=partitions, received_assignments=local_rows,
            dtype=model.activation_dtype, source_routing=source_traffic, valid_tokens=payload_tokens,
            source_rows_by_replica=source_rows_by_replica, destination_rows_by_rank=destination_rows,
        )
        for index, op in enumerate(ops):
            kind = op.execution.lowering.native_kind
            symbol = kind.value.value if kind.present else ""
            is_dispatch = symbol == "MoeDistributeDispatchV3"
            if is_dispatch and not op.ports.output_shape.present:
                # The unquantized call still publishes received expert rows.
                # Its source shape describes the dispatch side of the call.
                output_shape = (_ceil_rows(local_rows), latent)
                ops[index] = op.with_ports(replace(op.ports, output_shape=Slot.of(output_shape)))
    ops, last = _absorb_redundant_mc2_unpack(
        ops, last, prefix=prefix, runtime=runtime, parallel=parallel,
        transport=transport, caller=caller)
    if dense_norm is not None:
        expert_norm = norm(
            name=prefix + ".post_experts_norm", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, tokens=full_tokens, width=hidden, model=model, mode=mode,
        )
        joined = vector_op(
            op_id=prefix + ".join", deps=(dense_norm.op_id, expert_norm.op_id), stage=stage, layer=plan.index,
            requests=requests, elements=full_tokens * hidden, ops_per_element=1, dtype=model.activation_dtype,
            family="add", phase=mode, recipe="expert_add", shape=Slot.of((full_tokens, hidden)),
            read_bytes_override=Slot.of(2 * full_tokens * hidden * dtype_bytes(model.activation_dtype)),
        )
        ops.extend((expert_norm, joined))
        last = joined.op_id
    return ops, last


def _combine_bound_to_mc2(combine: OpSpec) -> bool:
    """True when a combine op is explicitly bound to MoeDistributeCombine."""
    lowering = combine.execution.lowering
    candidates = (
        *(kind.value for kind in lowering.native_kinds),
        lowering.native_kind.value.value if lowering.native_kind.present else "",
        lowering.kernel.value.value if lowering.kernel.present else "",
        combine.kernel_binding.value.kernel_id if combine.kernel_binding.present else "",
    )
    return any("MoeDistributeCombine" in candidate for candidate in candidates)


def _absorb_redundant_mc2_unpack(ops: list[OpSpec], last: str, *, prefix: str, runtime: Software | None, parallel: ParallelSpec, transport: moe_transport_config.Transport | None, caller: LocalExpertReduce | None) -> _FfnResult:
    """Omit trailing route_unpack when MC2 combine returns weighted unpermuted output."""
    if parallel.ep <= 1 or transport is not None:
        return ops, last
    by_id = {op.op_id: op for op in ops}
    combine = by_id.get(prefix + ".combine")
    unpack = by_id.get(prefix + ".unpack")
    if combine is None or unpack is None or unpack.recipe != "route_unpack":
        return ops, last
    entries = runtime.metadata if runtime is not None else ()
    comm_mode = str(declared_field(entries, "moe_comm_mode").value_or("") or "").strip().lower()
    is_mc2_combine = (
        _combine_bound_to_mc2(combine)
        or (
            caller is None
            and (
                (runtime is not None and runtime.moe_recipe == "mc2")
                or comm_mode == "mc2"
            )
        )
    )
    if not is_mc2_combine:
        return ops, last
    pack_id = prefix + ".pack"
    extra_deps = tuple(d for d in unpack.deps if d not in {combine.op_id, pack_id})
    merged_deps = tuple({key: None for key in (*combine.deps, *extra_deps)})
    execution = combine.execution
    fused = replace(
        execution, moe=replace(execution.moe, moe_transport_kind=Slot.of("mc2")),
        fusion=replace(execution.fusion, semantic_effects=(
            "moe_fused_combine", "moe_reverse_transport", "moe_weighted_unpermute",
        )),
    )
    merged_combine = replace(combine, deps=merged_deps, execution=fused)
    rebuilt = []
    for op in ops:
        if op.op_id == unpack.op_id:
            continue
        if op.op_id == combine.op_id:
            rebuilt.append(merged_combine)
            continue
        if unpack.op_id in op.deps:
            rebuilt.append(replace(
                op, deps=tuple(combine.op_id if d == unpack.op_id else d for d in op.deps)))
        else:
            rebuilt.append(op)
    return rebuilt, (combine.op_id if last == unpack.op_id else last)


def _resolve_tp_lane(
    *, tp: int, tp_lane: int | None = None, ep_owner: int | None = None, parallel: ParallelSpec | None = None,
) -> int:
    if tp <= 0:
        return 0
    if tp_lane is not None:
        return int(tp_lane) % tp
    if ep_owner is None:
        return 0
    if parallel is not None and parallel.rank_table.present:
        lanes = {
            int(group[int(ep_owner)]) % tp
            for group in parallel.rank_table.value
            if 0 <= int(ep_owner) < len(group)
        }
        if len(lanes) == 1:
            return next(iter(lanes))
    return int(ep_owner) % tp


def source_issuance(*, routing_realization: _Realization | None, token_partition: _TokenPartition | None, sequence_plan: SequenceParallelPlan | None,
                    plan: LayerPlan, tokens: int, full_tokens: int, ep_owner: int | None = None, tp_lane: int | None = None,
                    parallel: ParallelSpec | None = None) -> tuple[_SourceTraffic | None, int]:
    """Declared source-traffic view and the rows this owner really issues."""
    source_traffic: _SourceTraffic | None = None
    if isinstance(routing_realization, SourceForceEplb) or (
        isinstance(routing_realization, ExplicitTokenRouting)
        and routing_realization.basis == "explicit_token_routing_integer"
    ):
        source_traffic = routing_realization
    elif token_partition and token_partition.allocated_rows != full_tokens:
        source_traffic = token_partition.expected_traffic(plan.top_k)
    if sequence_plan is not None and sum(sequence_plan.valid_per_tp) == 0:
        # This representative owns physical TP/EP participants but no valid
        # source row.  Keep their control/dummy participation; suppress only
        # the payload cell in the ordinary source ledger.
        issued = 0
    elif token_partition is not None:
        # An explicit TP caller owns this slice's actual outgoing rows.
        local_rank = _resolve_tp_lane(
            tp=token_partition.tp, tp_lane=tp_lane,
            ep_owner=ep_owner, parallel=parallel,
        )
        issued = token_partition.valid_per_rank[local_rank]
    elif source_traffic is not None:
        # A source-mask / exact token ledger owns its valid outgoing rows.
        issued = source_traffic.valid_local_tokens
    elif (sequence_plan is not None
          and sequence_plan.padding == "right_to_tp"
          and routing_realization is None
          and sequence_plan.valid_per_tp
          and 0 < sequence_plan.valid_global < sequence_plan.tokens_global):
        local_rank = _resolve_tp_lane(
            tp=sequence_plan.tp, tp_lane=tp_lane,
            ep_owner=ep_owner, parallel=parallel,
        )
        issued = sequence_plan.valid_per_tp[local_rank]
    else:
        # Ordinary balanced and probability plans route the physical graph
        # rows, including full-capture padding.  ``valid_local_tokens`` is a
        # separate logical-valid statistic and must not shrink that plan.
        issued = tokens
    return source_traffic, issued


def reorder_overlapped_shared(ops: list[OpSpec], *, staged_prefix: str = "") -> list[OpSpec]:
    """Place shared work at the routed milestones exposed by staged MC2."""
    shared_ops = [op for op in ops if op.stream == "shared_stream"]
    if not shared_ops:
        return ops
    routed = [op for op in ops if op.stream != "shared_stream"]
    shared_ids = {op.op_id for op in shared_ops}
    shared_ext_deps = {
        dep for op in shared_ops for dep in op.deps if dep not in shared_ids
    }
    first_consumer = next(
        (index for index, op in enumerate(routed)
         if any(dep in shared_ids for dep in op.deps)),
        len(routed),
    )
    last_producer = max(
        (index for index, op in enumerate(routed) if op.op_id in shared_ext_deps),
        default=-1,
    )
    if last_producer >= first_consumer:
        return ops
    dispatch_index = next(
        (index for index, op in enumerate(routed)
         if op.recipe == "expert_dispatch" or op.family == "alltoall"),
        len(routed),
    )
    insert_index = max(last_producer + 1, min(dispatch_index, first_consumer))
    if not staged_prefix:
        return routed[:insert_index] + shared_ops + routed[insert_index:]
    routed_indices = {op.op_id: index for index, op in enumerate(routed)}
    prefix = staged_prefix + "."
    gate = prefix + "shared.gate_up"
    down = prefix + "shared.down"
    milestones = {
        gate: prefix + "router",
        down: prefix + "expert_down",
    }
    ordered: list[OpSpec] = []
    cursor = 0
    for op in shared_ops:
        milestone = milestones.get(op.op_id)
        if not milestone and gate in op.deps:
            milestone = prefix + "expert_act"
        index = routed_indices.get(milestone) if milestone is not None else None
        if milestone is not None and index is not None and index < first_consumer:
            insert_index = max(insert_index, index + 1)
            if milestone not in declared_control_order(op):
                op = replace(op, ports=replace(op.ports, control_edges=Slot.of((
                    *op.ports.control_edges.value_or(()), ControlEdgeRecord(NodeId(milestone)),
                ))))
        ordered.extend(routed[cursor:insert_index])
        ordered.append(op)
        cursor = insert_index
    ordered.extend(routed[cursor:])
    return ordered


def _partition_explicit_token_routing(realization: ExplicitTokenRouting, count: int) -> tuple[ExplicitTokenRouting, ...]:
    """Split an ``ExplicitTokenRouting`` into ``count`` disjoint per-chunk slices.

    Slices each source owner's tokens front-loaded (``n // count + (i < n % count)``)
    so every rank's per-chunk ``valid_local_tokens`` aligns with ``chunked_mc2``'s
    scheduled ``local = tokens // count + (i < tokens % count)`` rows while
    conserving ``expert_rows``, ``rank_expert_rows``, and ``peer_assignments``.
    """
    by_owner: dict[int, list[int]] = {}
    for tok_idx, owner in enumerate(realization.source_owners):
        by_owner.setdefault(int(owner), []).append(tok_idx)
    chunk_indices: list[list[int]] = [[] for _ in range(count)]
    for owner in sorted(by_owner):
        indices = by_owner[owner]
        base, rem = divmod(len(indices), count)
        pos = 0
        for chunk_idx in range(count):
            take = base + int(chunk_idx < rem)
            if take:
                chunk_indices[chunk_idx].extend(indices[pos:pos + take])
                pos += take
    ep = len(realization.peer_assignments)
    num_experts = len(realization.expert_rows)
    bank_widths = tuple(len(row) for row in realization.rank_expert_rows)
    total_tokens = realization.tokens
    has_req_ids = len(realization.request_ids) == total_tokens
    has_qpos = len(realization.query_positions) == total_tokens
    chunks_out = []
    for raw_idxs in chunk_indices:
        idxs = sorted(raw_idxs)
        chunk_topk = tuple(realization.topk_ids[i] for i in idxs)
        chunk_owners = tuple(realization.source_owners[i] for i in idxs)
        expert_rows = [0] * num_experts
        rank_expert_rows = [[0] * width for width in bank_widths]
        peer_assignments = [[0] * ep for _ in range(ep)]
        for src, experts in zip(chunk_owners, chunk_topk, strict=True):
            for expert in experts:
                expert_rows[expert] += 1
                dst, bank = realization.expert_placement[expert]
                rank_expert_rows[dst][bank] += 1
                peer_assignments[src][dst] += 1
        chunks_out.append(replace(
            realization,
            tokens=len(idxs),
            topk_ids=chunk_topk,
            source_owners=chunk_owners,
            expert_rows=tuple(expert_rows),
            rank_expert_rows=tuple(tuple(row) for row in rank_expert_rows),
            peer_assignments=tuple(tuple(row) for row in peer_assignments),
            request_ids=(tuple(realization.request_ids[i] for i in idxs)
                         if has_req_ids else realization.request_ids),
            query_positions=(tuple(realization.query_positions[i] for i in idxs)
                             if has_qpos else realization.query_positions),
        ))
    return tuple(chunks_out)


def _partition_mc2_routing_realization(realization: _RoutingLedger | None, count: int) -> tuple[_RoutingLedger | None, ...]:
    """Partition an explicit routing realization across ``count`` MC2 chunks."""
    if realization is None or count <= 1:
        return (realization,) * count
    if isinstance(realization, ExplicitTokenRouting) and realization.basis == "explicit_token_routing_integer":
        return _partition_explicit_token_routing(realization, count)
    if isinstance(realization, RoutingRealization) and (topk_ids := realization.topk_ids) is not None:
        num_experts = len(realization.expert_rows)
        total = len(topk_ids)
        chunks_out = []
        offset = 0
        for idx in range(count):
            take = total // count + int(idx < total % count)
            part_topk = tuple(topk_ids[offset:offset + take])
            offset += take
            counts = [0] * num_experts
            for experts in part_topk:
                for expert in experts:
                    counts[expert] += 1
            chunks_out.append(replace(
                realization, tokens=len(part_topk),
                expert_rows=tuple(counts), topk_ids=part_topk,
            ))
        return tuple(chunks_out)
    raise ModelingError("mc2_chunking_requires_explicit_token_routing_realization")


def chunked_mc2(*, prefix: str, tokens: int, global_tokens: int | None = None,
                chunks: int = DEFAULT_MC2_CHUNKS, caller: LocalExpertReduce | None = None, **kwargs: Unpack[_MoeContext]) -> _FfnResult:
    """Finite dispatch/compute/combine chunks with separate ordered streams."""
    group = tokens if global_tokens is None else global_tokens
    count = min(chunks, max(1, group))
    realization = kwargs.get("routing_realization")
    has_explicit_source = isinstance(realization, ExplicitTokenRouting) and realization.basis == "explicit_token_routing_integer"
    if global_tokens is not None and not has_explicit_source and (tokens % count or group % count):
        # Dividing the cohort total and then dividing each source are not
        # interchangeable at chunk tails. No source partition was supplied.
        raise ModelingError("mc2_cross_dp_tails_require_per_source_chunk_partitions")
    chunk_realizations = _partition_mc2_routing_realization(realization, count)
    ops, completions = [], []
    for index in range(count):
        local = tokens // count + int(index < tokens % count)
        chunk_realization = chunk_realizations[index]
        global_local = (
            chunk_realization.tokens
            if has_explicit_source and isinstance(chunk_realization, ExplicitTokenRouting)
            else group // count + int(index < group % count)
        )
        chunk_kwargs = kwargs.copy()
        chunk_kwargs["routing_realization"] = chunk_realization
        part, last = alltoall(prefix=f"{prefix}.chunk{index}", tokens=local,
                              global_tokens=global_local, caller=caller, **chunk_kwargs)
        phase = "prepare"
        for op in part:
            if op.recipe == "expert_dispatch":
                phase = "dispatch"
            elif op.family == "grouped_gemm":
                phase = "experts"
            elif op.recipe == "expert_combine":
                phase = "combine"
            elif op.recipe == "route_unpack":
                phase = "finish"
            target_stream = (op.stream if op.stream == "shared_stream"
                             else f"mc2:{phase}")
            ops.append(replace(op, stream=target_stream))
        completions.append(last)
    joined = barrier_op(
        op_id=prefix + ".chunks_complete", deps=tuple(completions),
        stage=kwargs["stage"], layer=kwargs["plan"].index,
        requests=kwargs["requests"], phase=kwargs["mode"], recipe="mc2_join",
        shape=(tokens, kwargs["model"].hidden_size))
    ops.append(joined)
    return ops, joined.op_id


def local_expert_reduce_recipe(
    *, chunks: int = DEFAULT_MC2_CHUNKS, caller: LocalExpertReduce | None = None, **kwargs: Unpack[_MoeInvocation],
) -> _FfnResult:
    def build(**options: Unpack[_LocalReduceOptions]) -> _FfnResult:
        return alltoall(caller=options.get("caller"), **kwargs)

    options: _LocalReduceOptions = {
        "prefix": kwargs["prefix"], "plan": kwargs["plan"], "parallel": kwargs["parallel"],
        "model": kwargs["model"], "tokens": kwargs["tokens"], "deps": kwargs["deps"], "stage": kwargs["stage"],
        "requests": kwargs["requests"], "mode": kwargs["mode"], "runtime": kwargs.get("runtime"),
        "global_tokens": kwargs.get("global_tokens"), "sequence_plan": kwargs.get("sequence_plan"),
        "routing_realization": kwargs.get("routing_realization"), "chunks": chunks, "routing": kwargs.get("routing"),
    }
    return build_local_expert_reduce(build, **options)


MOE_RECIPES = MappingProxyType({"alltoall": alltoall, "mc2": chunked_mc2, "tp_join_reduce": tp_join_reduce,
               "local_expert_reduce": local_expert_reduce_recipe})


def moe(
    *, moe_recipe: str = "alltoall", mc2_chunks: int = DEFAULT_MC2_CHUNKS,
    caller: LocalExpertReduce | None = None, **kwargs: Unpack[_MoeInvocation],
) -> _FfnResult:
    return MOE_RECIPES[moe_recipe](chunks=mc2_chunks, caller=caller, **kwargs)


FFN_BUILDERS = MappingProxyType({"dense": dense, "moe": moe})
