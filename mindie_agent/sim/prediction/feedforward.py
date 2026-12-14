# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense and routed feed-forward SSA programs.

[Role] Describe router, packing, dispatch, expert matrices, combine and shared work
  directly as strongly-typed SSA ``LogicalOpNode`` graphs.
[Invariants] Routing conserves top-k assignments; zero-token experts do not read
  matrices. Expected routing is a declared probability model, not a measured
  efficiency. Expert and tensor parallelism shard different dimensions. All
  ``*_logical`` cores emit pure SSA ``LogicalOpNode`` graphs with zero legacy-op
  construction, zero parallel legacy shapes, zero precomputed scalar budgets, and
  zero ``.recipe`` dispatch or construction.
[Timeouts & Locks] O(experts) arithmetic per layer, no histories or I/O.
[Side-Effect Policy] Constructs immutable operator records only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, Unpack, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry
from mindie_agent.sim.catalog.expert_slots import (
    FUSED_MC2_MEGAMOE_SHARED,
    _normalize_arch_family,
    resolve_moe_route_policy,
)
from mindie_agent.sim.catalog.ops import (
    compute_dtype_for,
    precision_abi_for_gemm,
)
from mindie_agent.sim.catalog.projection_roles import linear_parameter_metadata
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    ResolvedAbiCapability,
    ResourceKey,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import (
    AxisName,
    OpFamilyId,
    ParameterSelectorId,
    SymbolName,
)
from mindie_agent.sim.ir.hub_contracts import MoeTransportBindingContract
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    ExpertAssignmentLedger,
    MemoryAccessDeclaration,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    ActivationInputSegment,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    NormPointwiseSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.frontend import moe_payloads, moe_transport_config
from mindie_agent.sim.prediction.frontend.body_spec import norm_logical
from mindie_agent.sim.prediction.frontend.expert_overlap import (
    overlap_row_cut,
    split_ep_alltoall_combine_overlap_logical,
    split_ep_alltoall_dispatch_overlap_logical,
)
from mindie_agent.sim.prediction.frontend.expert_parallelism import (
    ep_exchange_factor,
    resolve_exchange_options,
    scale_exchange_stages_logical,
)
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.frontend.gated_activation import (
    declare_situ_quant_logical,
    expand_a5_clipped_swiglu_chain_logical,
    gated_activation_logical,
    situ_eager_chain_logical,
    unfused_geglu_logical,
    uses_unfused_geglu,
)
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    LocalBankRouting,
    LocalExpertReduce,
)
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    select as select_local_expert_reduce,
)
from mindie_agent.sim.prediction.frontend.mc2_fullmesh_calls import lower_fullmesh_logical
from mindie_agent.sim.prediction.frontend.mc2_v2_calls import lower_v2_logical, receive_capacity
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.moe_builders import (
    absorb_init_routing_logical,
    build_selection_logical,
    build_transport_histogram_logical,
    build_transport_quantizer_logical,
    cann_native_active,
    dispatch_quantizes_internally,
    eplb_overhead_ops_logical,
    with_effective_moe_protocol,
)
from mindie_agent.sim.prediction.frontend.moe_builders import select_moe_comm as select_moe_comm
from mindie_agent.sim.prediction.frontend.moe_communication import (
    ARCH22_PROTOCOL,
    ARCH35_PROTOCOL,
    FUSED_MC2,
    MoeSelectionFeatures,
    NativeMoeProtocol,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import routed_expert_work_logical
from mindie_agent.sim.prediction.frontend.moe_fusion import try_lower_fused_frame_logical
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import (
    declare_gate_up_fusion_group_logical,
)
from mindie_agent.sim.prediction.frontend.moe_payloads import _PeerRouteId
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    has_parallel_dense_moe,
    resolve_router_dtypes,
    router_gemm_logical,
    sandwich_router_input_logical,
    sandwich_router_selection_logical,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    bind_expert_slots_logical,
    bind_transport_gate_logical,
)
from mindie_agent.sim.prediction.frontend.moe_transport_builders import (
    select_token_partition,
    split_ep_alltoall_down_overlap_logical,
    split_ep_alltoall_up_overlap_logical,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.operators.moe_routing.leaf import RoutingPolicy as _RoutingPolicy
from mindie_agent.sim.prediction.operators.moe_routing.leaf import eplb_slots_active
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.prediction.transforms import activation_quantization_logical
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.prediction.values.typed import rebind_op_precision_logical
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import (
    ModelingError,
    dtype_bytes,
    inclusion_probability,
)
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.json_codec import JsonValue, freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import StackPairs, StackValue

from .sharding.routing import (
    BalancedRouting,
    ExpertCounts,
    ExplicitTokenRouting,
    RoutingRealization,
    SourceForceEplb,
    _explicit_ledger,
    expert_assignment_ledger,
)
from .sharding.sequence_parallel import (
    SequenceParallelPlan,
    allgather_logical,
    emit_mc2_mask_pad_logical,
    emit_reduce_scatter_pad_logical,
    input_shard_logical,
    mmrs_eligible,
    output_trim_logical,
    reduce_scatter_logical,
)

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.expert_overlap import _ReceivedValueContract
    from mindie_agent.sim.prediction.frontend.expert_parallelism import _ExchangeOptions
    from mindie_agent.sim.prediction.frontend.mc2_fullmesh_calls import _FullmeshSelection
    from mindie_agent.sim.prediction.frontend.moe_caller_plan import AllGatherTokenPartition
    from mindie_agent.sim.prediction.frontend.moe_transport_builders import (
        _MaskedSourceTraffic,
        _MoeTokenPartition,
    )
    from mindie_agent.sim.prediction.frontend.moe_transport_config import _ExchangeConfigPairs

    _TokenPartition = _MoeTokenPartition | AllGatherTokenPartition
    _SourceTraffic = ExplicitTokenRouting | SourceForceEplb | _MaskedSourceTraffic

_RoutingLedger = BalancedRouting | ExplicitTokenRouting | RoutingRealization | SourceForceEplb
_Realization = _RoutingLedger | LocalBankRouting
_LogicalFfnResult = tuple[tuple[LogicalOpNode, ...], str]
_CollectiveFields = tuple[tuple[str, JsonValue | tuple[int, ...] | tuple[str, ...] | Mapping[str, int]], ...]

INVERSE_INDEX_DTYPE: DTypeCode = DTypeCode.INT32
DEFAULT_MC2_CHUNKS = 4
_MOE_MULS_ADD_KERNEL = SymbolName("muls_add_kernel")
_CLIPPED_CLAMP_GATE_UP_FACTOR = 2
_PAIR_COUNT = 2
_MATRIX_SHAPE_RANK = 3
_RING_ALLREDUCE_FACTOR = 2
_ROW_CEIL_REL_TOL = 1e-12
_SCALE_MATCH_TOL = 1e-9
_SITU_ABI_PROBE_DEFAULT_WIDTH = 256
_SITU_MX_SYMBOL = "_C_ascend.situ_mx_quant"
_SITU_MX_ACT_DTYPES = frozenset({"fp8_e4m3", "fp8_e5m2", "mxfp8"})
_SITU_MX_SCALE_DTYPES = frozenset({"fp8_e8m0", "e8m0", "ue8m0"})
_FLOAT_LINEAR_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_SITU_DTYPE_ALIASES = MappingProxyType({"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"})
_SITU_UNFUSED_CLIPPED_KERNELS: tuple[str, ...] = (
    "Cast", "Slice", "RealDiv", "Tanh", "Mul", "Slice", "Sigmoid", "Mul",
    "Slice", "RealDiv", "Tanh", "Mul", "Mul", "Cast",
)
_SITU_UNFUSED_PLAIN_KERNELS: tuple[str, ...] = (
    "Cast", "Slice", "RealDiv", "Tanh", "Mul", "Slice", "Sigmoid", "Mul", "Slice", "Mul", "Cast",
)
_SITU_FP32_DTYPES: frozenset[str] = frozenset({"fp32", "float32"})
_FUSED_MC2_MODE_DISPATCH = 1
_FUSED_MC2_ROUTED_MODE = 2
_NON_FUSED_MOE_MODES = frozenset({
    "alltoall", "allgather", "alltoallv", "ep_alltoall", "tp_join_reduce", "local_expert_reduce",
})


def _caller_resource_work(read_bytes: float, write_bytes: float, aiv_ops: float) -> Slot[ResourceWorkTerms]:
    return Slot.of(ResourceWorkTerms(
        aiv_ops=float(aiv_ops),
        hbm_read_bytes=float(read_bytes),
        hbm_write_bytes=float(write_bytes),
        mte2_aiv_bytes=float(read_bytes),
        mte3_bytes=float(write_bytes),
    ))


@dataclass(frozen=True, slots=True)
class _PeerTraffic:
    source: _SourceTraffic

    @property
    def basis(self) -> str:
        return self.source.basis

    def payload_matrix(self, row_bytes: float, *, reverse: bool = False) -> tuple[tuple[float, ...], ...]:
        return self.source.payload_matrix(row_bytes, reverse=reverse)

    def to_dict(self) -> Mapping[str, tuple[int, ...]]:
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
    features: FeatureConfig | MoeSelectionFeatures | None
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


# ---------------------------------------------------------------------------
# Pure SSA LogicalOpNode Primitives (0 legacy ops, 0 4-shape, 0 7-scalar, 0 .recipe)
# ---------------------------------------------------------------------------


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_bridge_phase:{phase}")


_DTYPE_CODE_ALIASES = MappingProxyType({"fp4": DTypeCode.FP4_E2M1, "fp8": DTypeCode.FP8_E4M3, "w4a8": DTypeCode.INT4, "w8a8": DTypeCode.INT8})


def _dtype_code(raw: str) -> DTypeCode:
    return _DTYPE_CODE_ALIASES[raw] if raw in _DTYPE_CODE_ALIASES else parse_dtype_code(canonical_format(raw))


def _logical_bytes(shape: tuple[int, ...], dtype: DTypeCode) -> int:
    return round(math.prod(shape) * dtype_bytes(dtype.value)) if shape else 0


def _dedup_strs(items: Sequence[str]) -> tuple[str, ...]:
    return tuple({item: None for item in items})


def _node_control_order(node: LogicalOpNode) -> tuple[str, ...]:
    edges = tuple(edge.predecessor.value for edge in node.ports.control_edges.value_or(()))
    return _dedup_strs((*node.control_deps, *edges))


def _tag_parameter_node_logical(node: LogicalOpNode, *, scope: str = "body", category: str = "") -> LogicalOpNode:
    lowering, token_work = node.execution.lowering, node.execution.token_work
    if lowering.linear_role.present and token_work.parameter_id.present:
        return node
    if (not category and not node.quant.packed_weight_bytes.value_or(0)
            and node.semantic_kind not in {"embedding", "logits", "lm_head", "engram_gather"}):
        return node
    if not category and node.execution.matrix.present:
        category = domain_id_text(node.execution.matrix.value.quant_category)
    if node.op_id.startswith("draft") or node.role == "draft":
        scope = "draft"
    elif node.op_id.startswith(("vision", "media")) or category in {"vision", "projector"}:
        scope = "vision"
    elif node.op_id.startswith("dit.") or category == "dit":
        scope = "diffusion"
    (_, role), (_, parameter) = linear_parameter_metadata(
        node.op_id, category, layer=node.layer_idx, scope=scope, family=node.semantic_kind,
    )
    return replace(node, execution=replace(
        node.execution,
        lowering=replace(lowering, linear_role=lowering.linear_role if lowering.linear_role.present else Slot.of(OpFamilyId(role))),
        token_work=replace(token_work, parameter_id=token_work.parameter_id if token_work.parameter_id.present else Slot.of(ParameterSelectorId(parameter))),
    ))


def _gemm_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    m: int, n: int, k: int, quant: QuantSpec, category: str, phase: str, family: str = "gemm",
    output_dtype: str = "", execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    weight_bytes_override: Slot[float] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Build one complete strongly-typed SSA GEMM ``LogicalOpNode`` via ``LogicalGraphBuilder``."""
    m, n, k = int(m), int(n), int(k)
    if m < 0 or min(n, k) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{op_id}:{m},{n},{k}")
    act_dt, w_dt, out_dt, _comp_dt, q_contract, base_exec = resolve_quant_matmul_contracts_logical(
        quant, category, m, n, k, output_dtype=output_dtype,
    )
    if weight_bytes_override.present:
        resolved = quant.for_category(category)
        eff_w = 0.0 if not m else float(weight_bytes_override.value)
        unit_total = float(resolved.matrix_bytes(n, k, category))
        scale = eff_w / unit_total if unit_total > 0.0 else 0.0
        payload_b = Slot.of(eff_w * resolved.matrix_payload_bytes(n, k, category) / unit_total) if unit_total > 0.0 else EMPTY_SLOT
        deq_elems = Slot.of(float(n * k) * scale) if q_contract.dequant_weight_elements.present else q_contract.dequant_weight_elements
        epi = (
            Slot.of(replace(q_contract.matrix_epilogue.value, column_scale_bytes=q_contract.matrix_epilogue.value.column_scale_bytes * scale))
            if q_contract.matrix_epilogue.present else q_contract.matrix_epilogue
        )
        q_contract = replace(q_contract, packed_weight_bytes=Slot.of(int(eff_w)), weight_payload_bytes=payload_b, dequant_weight_elements=deq_elems, matrix_epilogue=epi)
    matrix = execution.matrix.value_or(MatrixExecutionDeclaration())
    trans_b = base_exec.matrix.value.b_transposed
    merged_exec = replace(
        execution,
        lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family)), matrix_groups=Slot.of(1), program_kind=Slot.of("matmul")),
        matrix=Slot.of(replace(
            matrix, b_transposed=trans_b,
            matrix_shape=matrix.matrix_shape if matrix.matrix_shape.present else Slot.of((m, n, k)),
            quant_category=matrix.quant_category if matrix.quant_category.present else Slot.of(ResourceKey(category)),
        )),
    )
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x = ssa.input("x", (m, k), act_dt, producer=NodeId(deps[0]) if deps else None)
    ssa.matmul(x, weight_shape=(n, k) if trans_b.value else (k, n), transpose_b=trans_b.value,
               output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), name=op_id)
    (node,) = ssa.emit_logical_nodes()
    node = replace(node, semantic_kind=op_enums.parse_kernel_family(family), data_deps=deps, ports=EMPTY_OP_PORT_CONTRACT, quant=q_contract, execution=merged_exec)
    return _tag_parameter_node_logical(node, category=category)


def _vector_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    phase: str, family: str, dtype: str, shape: tuple[int, ...],
    extra_inputs: Sequence[tuple[str, tuple[int, ...], str]] = (),
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[NormPointwiseSemantics] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Emit one strongly-typed SSA vector ``LogicalOpNode`` via ``LogicalGraphBuilder``."""
    dt = _dtype_code(dtype)
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    named = (
        tuple((PortName(pname), ssa.input(pname, pshape, _dtype_code(pdtype), producer=NodeId(deps[idx]) if idx < len(deps) else None))
              for idx, (pname, pshape, pdtype) in enumerate(extra_inputs))
        if extra_inputs else ((PortName("x"), ssa.input("x", shape, dt, producer=NodeId(deps[0]) if deps else None)),)
    )
    ssa.native_vector(named, family=OpFamilyId(family), output_dtype=Slot.of(dt), semantics=semantics, name=op_id)
    (node,) = ssa.emit_logical_nodes()
    out_specs = (TensorSpec("output", shape, dt, _logical_bytes(shape, dt)),)
    q_contract = replace(
        quant,
        input_format=Slot.of(op_enums.parse_numeric_format(quant.input_format.text_or(dtype))),
        output_format=Slot.of(op_enums.parse_numeric_format(quant.output_format.text_or(dtype))),
    )
    exec_contract = replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family))))
    return replace(node, logical_outputs=out_specs, data_deps=deps, ports=ports, quant=q_contract, sharding=sharding, execution=exec_contract)


def _collective_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    phase: str, axis: MeshAxisName, group_size: int, shape: tuple[int, ...], dtype: str,
    sharding: OpShardingContract,
) -> LogicalOpNode:
    """Emit one strongly-typed SSA allreduce ``LogicalOpNode`` via ``LogicalGraphBuilder``."""
    ssa = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x = ssa.input("x", shape, _dtype_code(dtype), producer=NodeId(deps[0]) if deps else None)
    ssa.collective(x, kind="allreduce", axis=axis, group_size=group_size, name=op_id)
    (node,) = ssa.emit_logical_nodes()
    return replace(node, data_deps=deps, ports=EMPTY_OP_PORT_CONTRACT, sharding=sharding)


def _latent_norm_logical(
    prefix: str, source: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    tokens: int, latent: int, model: ModelSpec, mode: str,
) -> LogicalOpNode:
    dt = _dtype_code(model.activation_dtype)
    ssa = LogicalGraphBuilder(layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests)
    x = ssa.input("x", (tokens, latent), dt, producer=NodeId(source))
    ssa.norm(x, kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=0.0, has_weight=True, has_norm_bias=False, name=prefix + ".latent_norm")
    (node,) = ssa.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(model.activation_dtype))
    return replace(
        node, data_deps=(source,), ports=EMPTY_OP_PORT_CONTRACT, quant=OpQuantContract(input_format=fmt, output_format=fmt),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rmsnorm"))),
            pointwise=OpPointwiseContract(reduction_width=Slot.of(latent), norm_has_weight=Slot.of(True), norm_eps=Slot.of(model.norm_eps)),
        ),
        semantics=Slot.of(NormPointwiseSemantics(
            op_kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=0.0, has_weight=True, has_norm_bias=False,
            residual_order="none", gated_norm_order="none", variance_reduction=EMPTY_SLOT,
            activation=ActivationScalarSpec("none"), cast_spec=EMPTY_SLOT,
        )),
    )


def _cast_split_branch_logical(
    producer: LogicalOpNode, *, suffix: str, src_dtype: str, dst_dtype: str, tokens: int, width: int,
    stage: int, layer: int, requests: tuple[str, ...], phase: str,
) -> LogicalOpNode:
    rows = math.ceil(tokens)
    return _vector_node_logical(
        op_id=producer.op_id + suffix, deps=(producer.op_id,), stage=stage, layer=layer, requests=requests,
        phase=phase, family="cast", dtype=dst_dtype, shape=(rows, width), extra_inputs=(("x", (rows, width), src_dtype),),
        quant=OpQuantContract(source_dtype=Slot.of(DTypeCode(src_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(dst_dtype))),
    )


def _projection_output_format_logical(node: LogicalOpNode, default: str) -> str:
    if node.quant.output_format.present:
        return node.quant.output_format.value
    if node.quant.output_dtype.present:
        return node.quant.output_dtype.value.value
    return node.logical_outputs[0].dtype.value if node.logical_outputs else default


# ---------------------------------------------------------------------------
# Activation ABI, SiTU & Dense FFN Pure SSA Core
# ---------------------------------------------------------------------------


def _resolve_alltoall_moe_route(
    model: ModelSpec, parallel: ParallelSpec, runtime: Software | None, *, overlap_shared: bool,
) -> tuple[bool, int | None]:
    """Resolve effective MoE route & mutex once before shared-expert stream assignment."""
    raw_mso = runtime.multistream_overlap_shared_expert if runtime is not None else overlap_shared
    if runtime is not None and runtime.resolved_moe_comm.present:
        return raw_mso and runtime.resolved_moe_comm.value.enable_fused_mc2 == 0, None
    arch = (
        runtime.stack_context.target_arch or runtime.stack_context.va_profile_hardware_arch
        if runtime is not None else ""
    )
    raw_fused: int | None = None
    if runtime is not None and runtime.spine_contract.present:
        req = runtime.spine_contract.value.requested_options
        if req.stack_extra_config.present and req.stack_extra_config.value.enable_fused_mc2.present:
            raw_fused = req.stack_extra_config.value.enable_fused_mc2.value
        elif req.enable_fused_mc2.present:
            raw_fused = req.enable_fused_mc2.value
    if (raw_fused is None and runtime is not None and runtime.resolved_moe_comm.present
            and runtime.resolved_moe_comm.value.enable_fused_mc2):
        raw_fused = runtime.resolved_moe_comm.value.enable_fused_mc2
    mega_moe_requested = (
        bool(runtime.sharding_overrides.moe_mega_moe_supported.value_or(False))
        or (runtime.resolved_moe_comm.present and runtime.resolved_moe_comm.value.mega_moe_supported)
    ) if runtime is not None else False
    route = resolve_moe_route_policy(
        arch=str(arch or ""), model=model,
        requested_fused_mc2=Slot.of(raw_fused) if raw_fused is not None else EMPTY_SLOT,
        requested_mso=raw_mso, tp=int(parallel.tp or 1),
        enable_shared_expert_dp=bool(runtime.sharding_overrides.enable_shared_expert_dp) if runtime is not None else False,
        strict_level3=(not is_raw_eager(runtime) and raw_fused == FUSED_MC2_MEGAMOE_SHARED),
        mega_moe_requested=mega_moe_requested,
    )
    effective = route["effective_enable_fused_mc2"]
    return bool(route["effective_multistream_overlap_shared_expert"]), (
        effective if isinstance(effective, int) and effective != raw_fused else None
    )


def _runtime_arch_upper(runtime: Software | None) -> str:
    if runtime is None:
        return ""
    label = str(runtime.stack_context.target_arch or runtime.stack_context.va_profile_hardware_arch).strip()
    return (_normalize_arch_family(label) or label).upper()


def validate_m10_moe_activation_legality(plan: LayerPlan) -> None:
    """Enforce hardware-verified M10 MoE ``is_act_and_mul=False`` guard (e.g. ``relu2``)."""
    act = str(plan.ffn_activation or "").strip().lower()
    is_act_and_mul = plan.is_act_and_mul if isinstance(plan, _ActivationMode) else None
    if plan.ffn == "moe" and (act in {"relu2", "relu_squared"} or is_act_and_mul is False):
        raise ModelingError(f"m10_moe_requires_is_act_and_mul:activation={act!r}")


def _is_unquantized_linear(layer_quant: QuantSpec | None, category: str) -> bool:
    """Return True iff both weight and activation formats for ``category`` are unquantized floats."""
    if layer_quant is None:
        return True
    q = layer_quant.for_category(category)
    wf = str(q.format_for(category) or "").strip().lower().replace("-", "_")
    _, act_raw = compute_dtype_for(q, category)
    return wf in _FLOAT_LINEAR_FORMATS and str(act_raw or "").strip().lower().replace("-", "_") in _FLOAT_LINEAR_FORMATS


def _is_swigluoai_plan(plan: LayerPlan) -> bool:
    """True when ``plan`` carries OAI alpha/beta SwiGLU scalars outside plain clipped SwiGLU."""
    return str(plan.ffn_activation or "").strip().lower() == "swigluoai" or float(plan.swiglu_alpha or 1.0) != 1.0 or float(plan.swiglu_beta or 0.0) != 0.0


def _linear_act_dtype(layer_quant: QuantSpec | None, category: str) -> str:
    """Return normalized activation format for ``category``."""
    if layer_quant is None:
        return "bf16"
    _, act_raw = compute_dtype_for(layer_quant.for_category(category), category)
    return str(act_raw or "").strip().lower().replace("-", "_")


def _verify_dequant_situ_quant_abi(
    reg: ProbedAbiRegistry, arch: str, *, width: int = _SITU_ABI_PROBE_DEFAULT_WIDTH,
    input_dtype: str = "bf16", input_quant_mode: str = "",
) -> bool:
    """Verify full input+output ``aclnnDequantSituQuant`` tuple via ``ProbedAbiRegistry.verify``."""
    from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig

    snapshot = reg.get_snapshot(arch)
    even_w = max(_PAIR_COUNT, int(width) if int(width) % _PAIR_COUNT == 0 else int(width) + 1)
    norm_in = input_dtype.strip().lower().replace("-", "_")
    if not norm_in:
        raise ModelingError("situ_abi_input_dtype_required")
    eff_in = _SITU_DTYPE_ALIASES.get(norm_in) or norm_in
    if input_quant_mode == "dense":
        in_qmode, in_scale = "dense", "none"
    else:
        in_qmode = "per_token_int8" if eff_in in {"int8", "int32"} else "dense"
        in_scale = "fp32" if eff_in in {"int8", "int32"} else "none"
    query = AbiQueryKey.create(
        soc_arch=arch, sku_id=snapshot.sku_id, abi_id=cann_symbols.DequantSituQuant,
        graph_motif="dequant_situ_quant", model_scope="target", draft_quant_mode="none", pr_track="shipping",
        operands=(OperandPortSig.create(
            role="x", dtype=eff_in, layout="ND", transposed=False, shape=(1, even_w), quant_mode=in_qmode,
            group_shape=(), scale_dtype=in_scale, scale_shape=(1,) if in_scale != "none" else (),
        ),),
        outputs=(
            OperandPortSig.create(role="y", dtype="int8", layout="ND", transposed=False, shape=(1, even_w // _PAIR_COUNT),
                                  quant_mode="per_token_int8", group_shape=(), scale_dtype="fp32", scale_shape=(1,)),
            OperandPortSig.create(role="y_scale", dtype="fp32", layout="ND", transposed=False, shape=(1,),
                                  quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=()),
        ),
        rank_placement="local", world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="situ", activation_params=(), has_bias=False, has_active_mask=False,
        dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=0, moe_expert_num=0, qk_rope_head_dim=0,
        mla_variant="none", sfa_dcp_active=False, pcp_size=1, kv_cache_dtype="bf16", has_kpool_indexer=False,
        dcp_size=1, is_act_and_mul=True, enabled_stack_passes=frozenset(), stack_or_cann_version=snapshot.stack_or_cann_version,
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
    activation_dtype: str | None = None, output_dtype: str | None = None,
) -> _ActivationAbi:
    """Resolve shipping CANN vs unfused activation lowering strictly via ``ProbedAbiRegistry``."""
    act, arch = str(plan.ffn_activation or "").strip().lower(), _runtime_arch_upper(runtime)
    if not arch:
        return _ActivationAbi()
    reg = resolve_abi_registry()
    if arch not in reg.archs:
        raise ModelingError(f"unsupported_activation_abi_arch:{arch!r}")
    is_unquantized, act_fmt = _is_unquantized_linear(layer_quant, category), _linear_act_dtype(layer_quant, category)
    if act == "situ":
        inter_w = int(plan.moe_intermediate_size or plan.intermediate_size or _SITU_ABI_PROBE_DEFAULT_WIDTH)
        in_dtype = str(activation_dtype or act_fmt).strip().lower()
        if not is_unquantized and act_fmt == "int8" and _verify_dequant_situ_quant_abi(reg, arch, width=inter_w * _PAIR_COUNT, input_dtype=in_dtype):
            return _ActivationAbi(symbol=cann_symbols.DequantSituQuant, kernels=("DequantSituQuant",), output_dtypes=(DTypeCode.INT8, DTypeCode.FP32))
        act_scale_fmt = layer_quant.for_category(category).activation_scale_format.strip().lower()
        can_fuse = not is_unquantized and arch == "A5" and act_fmt in _SITU_MX_ACT_DTYPES and act_scale_fmt in _SITU_MX_SCALE_DTYPES and bool(reg.lookup(_SITU_MX_SYMBOL, arch))
        unfuse_situ = is_unquantized or not can_fuse
        kernels: tuple[str, ...] = ()
        if unfuse_situ:
            kernels = _SITU_UNFUSED_CLIPPED_KERNELS if plan.activation_situ_linear_beta.present else _SITU_UNFUSED_PLAIN_KERNELS
            in_dt = str(activation_dtype or act_fmt or "").strip().lower()
            out_dt = str(output_dtype or activation_dtype or act_fmt or "").strip().lower()
            if in_dt in _SITU_FP32_DTYPES and kernels and kernels[0] == "Cast":
                kernels = kernels[1:]
            if out_dt in _SITU_FP32_DTYPES and kernels and kernels[-1] == "Cast":
                kernels = kernels[:-1]
        return _ActivationAbi(unfuse_situ=unfuse_situ, kernels=kernels)
    is_oai = _is_swigluoai_plan(plan)
    if act == "swigluoai" or (act == "silu" and float(plan.swiglu_limit or 0) > 0.0):
        if (not is_oai or arch == "A3") and reg.is_shipping_available(cann_symbols.ClippedSwiglu, arch, activation=Slot.of("clipped_swiglu")):
            return _ActivationAbi(symbol=cann_symbols.ClippedSwiglu, kernels=("ClippedSwiglu",))
        if is_unquantized or is_oai:
            return _ActivationAbi(unfuse_clipped=True, kernels=("Add", "Mul") if is_oai else ("Sigmoid", "Mul", "Add"))
        return _ActivationAbi(kernels=("ClipByValue", "Sigmoid", "Mul", "Add"))
    return _ActivationAbi()


def _with_activation_abi_logical(node: LogicalOpNode, abi: _ActivationAbi, *, eager_situ: bool = False) -> LogicalOpNode:
    if eager_situ or not (abi.symbol or abi.kernels):
        return node
    execution, lowering = node.execution, node.execution.lowering
    operands = execution.operands.value_or(OperandExecutionDeclaration())
    return replace(node, execution=replace(
        execution,
        lowering=replace(lowering, aclnn_symbol=Slot.of(SymbolName(abi.symbol)) if abi.symbol else lowering.aclnn_symbol,
                         native_kinds=tuple(SymbolName(k) for k in abi.kernels)),
        operands=Slot.of(replace(operands, activation_output_dtypes=Slot.of(abi.output_dtypes) if abi.output_dtypes else EMPTY_SLOT)),
    ))


def _with_activation_role_logical(node: LogicalOpNode, category: str) -> LogicalOpNode:
    return replace(node, execution=replace(
        node.execution,
        moe=replace(node.execution.moe, ffn_role=Slot.of("activation"), ffn_category=Slot.of(op_enums.parse_ffn_category(category))),
    ))


def _bind_dequant_situ_quant_outputs_logical(
    activation: LogicalOpNode, *, rows: float, width: int,
) -> LogicalOpNode:
    """Align native ``aclnnDequantSituQuant`` SSA node to its INT8 payload + FP32 scale outputs."""
    symbol = activation.execution.lowering.aclnn_symbol
    if not symbol.present or symbol.value.value != cann_symbols.DequantSituQuant:
        return activation
    out_dtypes = activation.execution.operands.value_or(OperandExecutionDeclaration()).activation_output_dtypes.value_or(())
    if len(out_dtypes) != _PAIR_COUNT:
        return activation
    payload_dtype, scale_dtype = out_dtypes
    shape_rows, scale_bytes = math.ceil(rows), float(rows * dtype_bytes(scale_dtype.value))
    payload_spec = TensorSpec("payload", (shape_rows, width), payload_dtype, _logical_bytes((shape_rows, width), payload_dtype))
    scale_spec = TensorSpec("activation_scales", (shape_rows, 1), scale_dtype, round(scale_bytes))
    existing_extra = tuple(s for s in activation.logical_outputs[1:] if s.name != "activation_scales")
    return replace(
        activation, logical_outputs=(payload_spec, *existing_extra, scale_spec),
        ports=replace(activation.ports, primary_output=Slot.of(PortName("payload"))),
        quant=replace(
            activation.quant, output_format=Slot.of(op_enums.parse_numeric_format(payload_dtype.value)),
            output_dtype=Slot.of(payload_dtype),
            activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_dtype.value)),
            activation_scale_shape=Slot.of((shape_rows, 1)), activation_scale_bytes=Slot.of(scale_bytes),
        ),
    )


def _shared_situ_int32_ready(
    plan: LayerPlan, category: str, layer_quant: QuantSpec, gate_cat: str,
    *, tokens: int, gate_width: int, runtime: Software | None,
) -> bool:
    """True when A3 INT8 shared ``gate_up`` can feed INT32 directly to ``aclnnDequantSituQuant``."""
    if plan.ffn_activation != "situ" or category != "shared_expert" or tokens <= 0 or gate_width <= 0 or is_raw_eager(runtime):
        return False
    q = layer_quant.for_category(gate_cat)
    if q.format_for(gate_cat) != "int8" or q.activation_format != "int8":
        return False
    arch = _runtime_arch_upper(runtime)
    return bool(arch and _verify_dequant_situ_quant_abi(resolve_abi_registry(), arch, width=gate_width, input_dtype="int32", input_quant_mode="dense"))


def _bind_shared_situ_int32_logical(
    gate: LogicalOpNode, activation: LogicalOpNode, *, layer_quant: QuantSpec, gate_cat: str, source_dtype: str,
) -> tuple[list[LogicalOpNode], LogicalOpNode]:
    """Bind A3 INT8 shared ``gate_up`` INT32 accumulator into native ``aclnnDequantSituQuant`` in SSA."""
    symbol = activation.execution.lowering.aclnn_symbol
    if (not symbol.present or symbol.value.value != cann_symbols.DequantSituQuant
            or gate.quant.output_format.text_or("") != "int32" or gate.ports.activation_producer.present):
        return [gate], activation
    quantized = activation_quantization_logical((gate,), source_dtype)
    if len(quantized) != _PAIR_COUNT:
        return [gate], activation
    quant_node, q_gate = quantized
    gate_width = node_matrix_shape(q_gate)[1]
    scale_dtype = q_gate.quant.weight_scale_format.text_or("fp32")
    scale_bytes = float(gate_width) * dtype_bytes(scale_dtype)
    matrix = replace(q_gate.execution.matrix.value_or(MatrixExecutionDeclaration()),
                     matrix_output_contract=Slot.of(op_enums.parse_matrix_output_contract("int32_quant_matmul_without_epilogue")))
    new_gate = replace(
        q_gate,
        quant=replace(q_gate.quant, output_format=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT32),
                      matrix_epilogue=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT,
                      activation_scale_format=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT),
        ports=replace(q_gate.ports, input_bindings=Slot.of(tuple(b for b in q_gate.ports.input_bindings.value_or(()) if b.port.value != "activation_scales"))),
        execution=replace(q_gate.execution, matrix=Slot.of(matrix), operands=Slot.of(replace(
            q_gate.execution.operands.value_or(OperandExecutionDeclaration()),
            activation_scale_producer=EMPTY_SLOT, activation_scale_in_mte2=EMPTY_SLOT,
        ))),
    )
    resolved = layer_quant.for_category(gate_cat)
    comp, act = compute_dtype_for(resolved, gate_cat)
    base_abi = precision_abi_for_gemm(resolved, gate_cat, activation_dtype=act, output_dtype="int32", compute_dtype=comp, prequant_dtype=resolved.native_format or "")
    new_gate = rebind_op_precision_logical(new_gate, replace(
        base_abi, output_dtype="int32", weight_scale_dtype="", weight_scale_bytes=0,
        act_group_size=0, act_scale_dtype="", act_scale_pack="", activation_quant_mode="none",
    ))
    new_gate = replace(new_gate, quant=replace(
        new_gate.quant, weight_scale_format=Slot.of(op_enums.parse_scale_format(scale_dtype)),
        weight_scale_bytes=Slot.of(scale_bytes), weight_scale_shape=Slot.of((gate_width,)),
    ))
    return [quant_node, new_gate], replace(activation, quant=replace(activation.quant, input_format=Slot.of(DTypeCode.INT32)))


def _bind_explicit_quantized_consumer_logical(consumer: LogicalOpNode, activation: LogicalOpNode) -> LogicalOpNode:
    """Mark a quantized matrix SSA consumer as already fed by native ``aclnnDequantSituQuant``."""
    act_quant, cons_quant = activation.quant, consumer.quant
    symbol = activation.execution.lowering.aclnn_symbol
    if (not symbol.present or symbol.value.value != cann_symbols.DequantSituQuant or consumer.ports.activation_producer.present
            or not cons_quant.activation_format.present or cons_quant.activation_format.value.value != act_quant.output_format.text_or()):
        return consumer
    act_scale_fmt = act_quant.activation_scale_format.text_or().strip().lower()
    if not act_scale_fmt:
        raise ModelingError(f"situ_activation_scale_dtype_required:{activation.op_id}")
    if cons_quant.activation_scale_format.text_or(act_scale_fmt).strip().lower() != act_scale_fmt:
        return consumer
    mat_sh = node_matrix_shape(consumer)
    cons_group, cols = cons_quant.activation_group_size.value_or(0), (mat_sh[-1] if mat_sh else 0)
    if 0 < cons_group < cols:
        return consumer
    act_sh, cons_sh = act_quant.activation_scale_shape.value_or(()), cons_quant.activation_scale_shape.value_or(())
    if act_sh and cons_sh and math.prod(cons_sh) != math.prod(act_sh):
        return consumer
    act_b, cons_b = act_quant.activation_scale_bytes, cons_quant.activation_scale_bytes
    if act_b.present and cons_b.present and not math.isclose(cons_b.value, act_b.value, rel_tol=_SCALE_MATCH_TOL, abs_tol=_SCALE_MATCH_TOL):
        return consumer
    updated = replace(consumer, ports=replace(consumer.ports, activation_producer=Slot.of(NodeId(activation.op_id))))
    existing = [{"op": r.producer.value, "output": r.port.value, "source_op": r.producer.value}
                for r in updated.ports.input_bindings.value_or(()) if r.producer.value != activation.op_id]
    return set_input_ports_logical(updated, tuple(existing + [
        {"op": activation.op_id, "output": "payload", "source_op": activation.op_id},
        {"op": activation.op_id, "output": "activation_scales", "source_op": activation.op_id},
    ]))


def _normalize_situ_eager_chain_logical(act_nodes: list[LogicalOpNode], *, output_dtype: str) -> list[LogicalOpNode]:
    """Bind canonical CANN ``aclnn*`` symbols and cast formats on eager SiTU SSA nodes."""
    normalized: list[LogicalOpNode] = []
    for node in act_nodes:
        execution, lowering = node.execution, node.execution.lowering
        if lowering.native_call.present and lowering.native_call.value.abi_id.present:
            lowering = replace(lowering, aclnn_symbol=Slot.of(SymbolName(lowering.native_call.value.abi_id.value)))
        sem = node.semantics.value if node.semantics.present else None
        is_out_cast = (isinstance(sem, VectorSemantics) and len(sem.terms) == 1
                       and sem.terms[0].conversion.present and sem.terms[0].conversion.value.dst_dtype != DTypeCode.FP32)
        normalized.append(replace(
            node,
            execution=replace(execution, lowering=lowering, fusion=replace(execution.fusion, activation_fusion_mode=Slot.of("unfused_situ_eager_chain"))),
            quant=replace(node.quant, input_format=Slot.of(DTypeCode.FP32),
                          output_format=Slot.of(op_enums.parse_numeric_format(output_dtype) if is_out_cast else DTypeCode.FP32)),
        ))
    return normalized


_SITU_QUANT_SOURCE = MappingProxyType({
    "base_revision": "175ef4d49c2072f9233619636f0309f4f88b4e2c",
    "source_state": "added_in_index",
    "path": "csrc/moe/situ_mx_quant/op_host/situ_mx_quant_def.cpp",
    "lines": (20, 64),
    "sha256": "c4c9e30dd13cf759fc036b188360cb022e167ac209eeb5f86a020256e7d07367",
})


def _declare_situ_quant_group_logical(
    nodes: list[LogicalOpNode], *, key: str, activation: LogicalOpNode, consumer: LogicalOpNode,
    runtime: Software | None, rows: float, width: int,
) -> list[LogicalOpNode]:
    updated, params = declare_situ_quant_logical(
        nodes, key=key, activation=activation, consumer=consumer, runtime=runtime,
    )
    if params is None:
        return nodes
    result = list(updated)
    quant = consumer.quant
    declare_group(
        result, key=key, role="situ_quant", family="situ",
        members=(activation.op_id,), entries=(activation.op_id,), anchor=activation.op_id,
        block="ffn", scope_role="body",
        view=freeze_json(project_json({
            "rows": rows, "width": width, "input_dtype": node_primary_dtype(activation).value,
            "output_dtype": quant.activation_format.value.value,
            "scale_dtype": quant.activation_scale_format.value,
            "scale_shape": quant.activation_scale_shape.value_or(()),
            "beta": params.beta,
            "linear_beta": params.linear_beta.value if params.linear_beta.present else JsonNull.NULL,
            "activate_left": True, "axis": -1,
        })),
        implementation=freeze_json(project_json({
            "native_kind": "SituMxQuant", "selection": None,
            "conditions": {"scalar_activation_and_quantization_modes_not_observed": True},
        })),
        source=freeze_json(project_json(_SITU_QUANT_SOURCE)),
        coverage=freeze_json(project_json({
            "kind": "complete_subgraph",
            "limitations": ["native_scalar_parameters_and_quantization_layout_not_observed"],
        })),
    )
    return result


def _clipped_swiglu_eager_chain_logical(
    *, plan: LayerPlan, rows: float, width: int, op_id: str, deps: tuple[str, ...], stage: int,
    requests: tuple[str, ...], dtype: str, phase: str,
) -> tuple[LogicalOpNode, ...]:
    """Emit materialized unfused ``clipped_swiglu`` / ``swigluoai`` eager chain in SSA."""
    if _is_swigluoai_plan(plan):
        act = gated_activation_logical(
            plan=plan, rows=rows, width=width, op_id=op_id, deps=deps, stage=stage,
            requests=requests, dtype=dtype, phase=phase,
        )
        expanded = expand_a5_clipped_swiglu_chain_logical((_with_activation_role_logical(act, "dense"),))
        if len(expanded) > 1:
            if len(deps) > 1:
                expanded = tuple(replace(s, data_deps=deps) if s.data_deps == (deps[0],) else s for s in expanded)
            t = expanded[-1]
            t = replace(t, execution=replace(t.execution, pointwise=replace(t.execution.pointwise, activation=Slot.of("swigluoai")), moe=act.execution.moe))
            return (*expanded[:-1], t)
        return (act,)
    clamp = _vector_node_logical(
        op_id=op_id + ".clamp_gate_up", deps=deps, stage=stage, layer=plan.index, requests=requests, phase=phase,
        family="elementwise", dtype=dtype, shape=(int(rows), int(width) * _CLIPPED_CLAMP_GATE_UP_FACTOR),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kinds=(SymbolName("ClipByValue"),)),
                                      pointwise=OpPointwiseContract(clipped_swiglu_stage=Slot.of("clamp_gate_up"))),
    )
    act = gated_activation_logical(
        plan=plan, rows=rows, width=width, op_id=op_id, deps=(clamp.op_id,), stage=stage,
        requests=requests, dtype=dtype, phase=phase,
    )
    return (clamp, act)


def _dense_projection_quant_signature(layer_quant: QuantSpec, category: str) -> tuple[str | int | float | bool | tuple[int, ...], ...]:
    r = layer_quant.for_category(category)
    return (
        r.format_for(category), r.source_format_for(category), r.activation_format, r.weight_block, r.expert_block,
        r.scale_format, r.scale_bytes, r.activation_group_size, r.activation_scale_format, r.activation_scale_pack,
        r.output_format, r.runtime_weight_scale_format, r.runtime_weight_scale_bytes,
        r.runtime_activation_scale_format, r.runtime_int8_weight_metadata, r.int8_weight_metadata, r.weight_symmetric,
    )


def _resolve_dense_ffn_categories(layer_quant: QuantSpec | None, category: str) -> tuple[str, str, str, bool]:
    """Resolve ``(gate_cat, up_cat, down_cat, split_gate_up)`` preserving flat parent when uniform."""
    if category not in {"dense_mlp", "shared_expert"} or layer_quant is None:
        return category, category, category, False
    gate_cat, up_cat, down_cat = f"{category}.gate", f"{category}.up", f"{category}.down"
    parent_sig = _dense_projection_quant_signature(layer_quant, category)
    gate_sig, up_sig, down_sig = (_dense_projection_quant_signature(layer_quant, c) for c in (gate_cat, up_cat, down_cat))
    if gate_sig == up_sig == down_sig == parent_sig:
        return category, category, category, False
    return gate_cat, up_cat, down_cat, gate_sig != up_sig


def dense_logical(
    *, prefix: str, plan: LayerPlan, deps: str, stage: int, requests: tuple[str, ...], tokens: int,
    model: ModelSpec, parallel: ParallelSpec, mode: str, category: str = "dense_mlp",
    runtime: Software | None = None, reduce_output: bool = True, **_: Unpack[_DenseContext],
) -> _LogicalFfnResult:
    """Emit a dense or shared-expert FFN natively as pure SSA ``LogicalOpNode``s."""
    moe_transport_config.select(runtime)
    layer_quant = projection_quant(model.quant.value, plan)
    width = math.ceil(plan.intermediate_size / parallel.tp)
    gate_cat, up_cat, down_cat, split_gate_up = _resolve_dense_ffn_categories(layer_quant, category)
    ffn_cat = Slot.of(op_enums.parse_ffn_category(category))
    gate_exec = OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("gate_up"), ffn_category=ffn_cat))
    if split_gate_up:
        gate_proj = _gemm_node_logical(op_id=prefix + ".gate", deps=(deps,), stage=stage, layer=plan.index, requests=requests,
                                       m=tokens, n=width, k=model.hidden_size, quant=layer_quant, category=gate_cat, phase=mode, family="gate_up_projection", execution=gate_exec)
        up_proj = _gemm_node_logical(op_id=prefix + ".up", deps=(deps,), stage=stage, layer=plan.index, requests=requests,
                                     m=tokens, n=width, k=model.hidden_size, quant=layer_quant, category=up_cat, phase=mode, family="gate_up_projection", execution=gate_exec)
        gate_nodes: list[LogicalOpNode] = [gate_proj, up_proj]
        gate_out = _projection_output_format_logical(gate_proj, model.activation_dtype)
        up_out = _projection_output_format_logical(up_proj, model.activation_dtype)
        gate_dep_id, up_dep_id = gate_proj.op_id, up_proj.op_id
        if gate_out != up_out:
            gate_in_dtype = model.activation_dtype
            if gate_out != gate_in_dtype:
                gate_cast = _cast_split_branch_logical(gate_proj, suffix=".cast", src_dtype=gate_out, dst_dtype=gate_in_dtype, tokens=tokens, width=width, stage=stage, layer=plan.index, requests=requests, phase=mode)
                gate_nodes.append(gate_cast)
                gate_dep_id = gate_cast.op_id
            if up_out != gate_in_dtype:
                up_cast = _cast_split_branch_logical(up_proj, suffix=".cast", src_dtype=up_out, dst_dtype=gate_in_dtype, tokens=tokens, width=width, stage=stage, layer=plan.index, requests=requests, phase=mode)
                gate_nodes.append(up_cast)
                up_dep_id = up_cast.op_id
        else:
            gate_in_dtype = gate_out
        act_deps: tuple[str, ...] = (gate_dep_id, up_dep_id)
    else:
        int32_ready = _shared_situ_int32_ready(plan, category, layer_quant, gate_cat, tokens=tokens, gate_width=_PAIR_COUNT * width, runtime=runtime)
        gate = _gemm_node_logical(
            op_id=prefix + ".gate_up", deps=(deps,), stage=stage, layer=plan.index, requests=requests,
            m=tokens, n=_PAIR_COUNT * width, k=model.hidden_size, quant=layer_quant, category=gate_cat,
            phase=mode, family="gate_up_projection", output_dtype="int32" if int32_ready else "", execution=gate_exec,
        )
        gate_nodes, act_deps, gate_in_dtype = [gate], (gate.op_id,), _projection_output_format_logical(gate, model.activation_dtype)
        if gate_in_dtype not in {model.activation_dtype, "int32"}:
            gate_cast = _cast_split_branch_logical(gate, suffix=".output_cast", src_dtype=gate_in_dtype, dst_dtype=model.activation_dtype, tokens=tokens, width=_PAIR_COUNT * width, stage=stage, layer=plan.index, requests=requests, phase=mode)
            gate_nodes, act_deps, gate_in_dtype = [gate, gate_cast], (gate_cast.op_id,), model.activation_dtype
    act_id = prefix + (".situ" if plan.ffn_activation == "situ" else ".swiglu")
    activation_abi = _activation_abi_lowering(plan, runtime, layer_quant, down_cat, activation_dtype=gate_in_dtype, output_dtype=model.activation_dtype)
    if plan.ffn_activation == "situ" and (is_raw_eager(runtime) or activation_abi.unfuse_situ):
        act_nodes = _normalize_situ_eager_chain_logical(
            list(situ_eager_chain_logical(
                plan=plan, rows=tokens, width=width, op_id=act_id, deps=act_deps, stage=stage,
                requests=requests, dtype=gate_in_dtype, output_dtype=model.activation_dtype, phase=mode,
            )),
            output_dtype=model.activation_dtype,
        )
        act_nodes[-1] = _with_activation_role_logical(act_nodes[-1], category)
        activation = act_nodes[-1]
    elif uses_unfused_geglu(plan):
        act_nodes = list(unfused_geglu_logical(
            op_id=act_id, deps=act_deps, rows=tokens, width=width, stage=stage, layer=plan.index,
            requests=requests, dtype=gate_in_dtype, phase=mode, split_projection=split_gate_up,
            activation=plan.ffn_activation,
        ))
        act_nodes[-1] = _with_activation_role_logical(act_nodes[-1], category)
        activation = act_nodes[-1]
    elif activation_abi.unfuse_clipped:
        act_nodes = list(_clipped_swiglu_eager_chain_logical(
            plan=plan, rows=tokens, width=width, op_id=act_id, deps=act_deps, stage=stage,
            requests=requests, dtype=model.activation_dtype, phase=mode,
        ))
        act_nodes[-1] = _with_activation_role_logical(act_nodes[-1], category)
        activation = act_nodes[-1]
    else:
        activation = gated_activation_logical(
            plan=plan, rows=tokens, width=width, op_id=act_id, deps=act_deps, stage=stage,
            requests=requests, dtype=model.activation_dtype, phase=mode,
        )
        if dtype_bytes(gate_in_dtype) != dtype_bytes(model.activation_dtype):
            in_dt, in_sh = _dtype_code(gate_in_dtype), (tokens, _PAIR_COUNT * width)
            activation = replace(activation, logical_inputs=(TensorSpec("x", in_sh, in_dt, _logical_bytes(in_sh, in_dt)),))
        activation = _with_activation_abi_logical(_with_activation_role_logical(activation, category), activation_abi)
        activation = _bind_dequant_situ_quant_outputs_logical(activation, rows=tokens, width=width)
        if not split_gate_up and len(gate_nodes) == 1:
            gate_nodes, activation = _bind_shared_situ_int32_logical(gate_nodes[0], activation, layer_quant=layer_quant, gate_cat=gate_cat, source_dtype=model.activation_dtype)
        act_nodes = [activation]
    down = _gemm_node_logical(
        op_id=prefix + ".down", deps=(activation.op_id,), stage=stage, layer=plan.index, requests=requests,
        m=tokens, n=model.hidden_size, k=width, quant=layer_quant, category=down_cat, phase=mode, family="down_projection",
        execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("down"), ffn_category=ffn_cat)),
    )
    down = _bind_explicit_quantized_consumer_logical(down, activation)
    nodes: list[LogicalOpNode] = [*gate_nodes, *act_nodes, down]
    last = down.op_id
    nodes = _declare_situ_quant_group_logical(
        nodes, key=prefix + ".situ_quant", activation=activation, consumer=down,
        runtime=runtime, rows=tokens, width=width,
    )
    if parallel.tp > 1 and reduce_output:
        reduction = _collective_node_logical(
            op_id=prefix + ".tp", deps=(last,), stage=stage, layer=plan.index, requests=requests, phase=mode,
            axis="tp", group_size=parallel.tp, shape=(tokens, model.hidden_size), dtype=model.activation_dtype,
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")),
                                        comm_group_size=Slot.of(parallel.tp), steps=Slot.of(_RING_ALLREDUCE_FACTOR * (parallel.tp - 1))),
        )
        nodes.append(reduction)
        last = reduction.op_id
    return tuple(nodes), last


# ---------------------------------------------------------------------------
# MoE Routing, Transport, Expert Compute, Combine & Shared Join SSA Core
# ---------------------------------------------------------------------------


def _zero_expert_count(plan: LayerPlan, model: ModelSpec) -> int:
    """Number of zero/identity MoE slots competing in routing (e.g. LongCat)."""
    return max(0, int(plan.zero_expert_num or model.zero_expert_num or 0))


def _ceil_rows(value: float) -> int:
    """Integer row ceiling tolerating relative floating-point noise above an integer."""
    if value <= 0.0:
        return 0
    return max(1, int(math.ceil(value - _ROW_CEIL_REL_TOL * max(1.0, abs(value)))))


def _route_expert_rows(
    plan: LayerPlan, model: ModelSpec, parallel: ParallelSpec, runtime: Software | None,
    routing: _RoutingPolicy, routing_realization: _RoutingLedger | None, *,
    caller: LocalExpertReduce | None, token_partition: _TokenPartition | None,
    sequence_plan: SequenceParallelPlan | None, group_tokens: int,
    ep_owner: int | None, price_owner: int | None,
) -> tuple[_Realization | None, float, float, StackPairs, int, int, int, int, dict[str, JsonValue], bool, bool, tuple[int, ...] | None, int]:
    local_experts = max(1, (int(plan.num_experts) + int(parallel.ep) - 1) // int(parallel.ep))
    zero_experts = _zero_expert_count(plan, model)
    routing_group_tokens = (
        sequence_plan.valid_cohort_tokens
        if (routing_realization is None and sequence_plan is not None and sequence_plan.padding == "right_to_tp"
            and 0 < sequence_plan.valid_cohort_tokens < group_tokens)
        else group_tokens
    )
    partitions = (
        sequence_plan.source_partitions if sequence_plan else
        routing_realization.source_partitions if isinstance(routing_realization, (BalancedRouting, ExplicitTokenRouting, SourceForceEplb))
        else min(parallel.tp, parallel.ep)
    )
    realized: _Realization | None
    routing_metadata: StackPairs
    if caller is not None:
        projected = caller.prepare(routing, model, plan, parallel, routing_group_tokens, routing_realization, runtime=runtime)
        realized, local_rows, active = projected.routing_realization, projected.local_rows, projected.active
        routing_metadata = tuple((k, project_json(v)) for k, v in projected.routing_metadata)
        partitions = 1
    else:
        if token_partition:
            partitions = 1
            if isinstance(routing_realization, (BalancedRouting, SourceForceEplb)):
                routing_realization = replace(routing_realization, source_partitions=1)
            elif routing_realization is not None:
                raise TypeError(f"{type(routing_realization).__name__} has no source_partitions field")
        realized = routing_realization
        if routing_realization is None and type(routing) is RoutingPolicy:
            local_rows, active = routing.local(model, plan, parallel, routing_group_tokens, owner=price_owner, runtime=runtime, zero_experts=zero_experts)
        elif routing_realization is None:
            local_rows, active = routing.local(model, plan, parallel, routing_group_tokens)
            if zero_experts > 0 and int(plan.num_experts) > 0:
                total_experts = int(plan.num_experts) + zero_experts
                local_rows = float(local_rows) * (float(plan.num_experts) / float(total_experts))
                p_real = min(1.0, float(plan.top_k) / float(total_experts)) if int(plan.top_k) > 0 else 0.0
                active = float(local_experts) * inclusion_probability(float(routing_group_tokens), p_real)
        else:
            local_rows, active = routing_realization.rows, routing_realization.active
        routing_metadata = (
            (("routing_basis", "probability_moments"), ("expected_rows", local_rows), ("expected_active_experts", active))
            if routing_realization is None else
            (("routing_basis", routing_realization.basis), ("routing_realization", project_json(routing_realization.to_dict())))
        )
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
    local_ep_rank = realized.representative_rank if isinstance(realized, (BalancedRouting, ExplicitTokenRouting, SourceForceEplb, LocalBankRouting)) else 0
    if realized is None and ep_owner is not None:
        local_ep_rank = int(ep_owner) % max(1, int(parallel.ep))
    destination_rows = (
        tuple(int(v) for v in realized.rank_assignment_rows)
        if isinstance(realized, (BalancedRouting, ExplicitTokenRouting, SourceForceEplb, LocalBankRouting)) else None
    )
    receive_rows = _ceil_rows(local_rows) if destination_rows is None else (destination_rows[local_ep_rank] if 0 <= local_ep_rank < len(destination_rows) else 0)
    runtime_routing = dict(runtime.routing) if runtime is not None else {}
    has_slots = (
        int(parallel.redundant_experts_per_rank or 0) > 0 or "expert_slot_map" in runtime_routing
        or (int(plan.num_experts) > 0 and int(parallel.ep) > 0 and int(plan.num_experts) % int(parallel.ep) != 0)
    )
    balanced = realized is not None and realized.basis in {"forced_balanced_integer_counts", "source_force_eplb_masked_integer_counts"}
    return (
        realized, local_rows, active, routing_metadata, partitions, local_experts, local_ep_rank,
        receive_rows, runtime_routing, has_slots, balanced, destination_rows, int(routing_group_tokens),
    )


def _router_selection_logical(
    selection_args: _SelectionInputs, *, sandwich: bool, weight_dtype: str,
    runtime: Software | None, vocab_size: int,
) -> tuple[list[LogicalOpNode], LogicalOpNode, str | None, str | None]:
    if sandwich:
        sel_nodes, select_node, ids_prod, weights_prod = sandwich_router_selection_logical(**selection_args)
        return list(sel_nodes), select_node, ids_prod, weights_prod
    selection = build_selection_logical(
        **selection_args, weight_dtype=weight_dtype, runtime=runtime, vocab_size=vocab_size,
    )
    if selection.select is None:
        raise ModelingError("moe_selection_operator_required")
    return list(selection.nodes), selection.select, selection.ids_producer, selection.weights_producer


def _with_partition_port_shapes(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    return tuple(
        replace(n, ports=replace(
            n.ports,
            input_shape=n.ports.input_shape if n.ports.input_shape.present or not n.logical_inputs else Slot.of(n.logical_inputs[0].shape),
            output_shape=n.ports.output_shape if n.ports.output_shape.present or not n.logical_outputs else Slot.of(n.logical_outputs[0].shape),
            source_layout=(
                n.ports.tensor_inputs[0].layout
                if n.semantic_kind == "tensor_view" and not n.ports.source_layout.present
                and n.ports.tensor_inputs and n.ports.tensor_inputs[0].layout.present
                else n.ports.source_layout
            ),
        ))
        for n in nodes
    )


def _pack_routed_inputs_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], model: ModelSpec,
    parallel: ParallelSpec, mode: str, runtime: Software | None, deps: str, tokens: int,
    full_tokens: int, hidden: int, latent: int, transport: moe_transport_config.Transport | None,
    token_partition: _TokenPartition | None, sequence_plan: SequenceParallelPlan | None,
    routing_realization: _Realization | None, local_rows: float, partitions: int,
    caller: LocalExpertReduce | None, ep_owner: int | None = None, tp_lane: int | None = None,
    router_input: str | None = None, post_router_sp: bool = False,
) -> tuple[list[LogicalOpNode], LogicalOpNode, str, int, str, float, str | None, _ExchangeOptions, float, _SourceTraffic | None, int, float | None, str | None]:
    zero_experts = _zero_expert_count(plan, model)
    router_plan = replace(plan, num_experts=int(plan.num_experts) + zero_experts) if zero_experts > 0 else plan
    r_prefix_nodes, r_node, weight_dtype, weight_bytes = router_gemm_logical(
        prefix=prefix, plan=router_plan, deps=router_input or deps, stage=stage, requests=requests,
        tokens=tokens, model=model, hidden=hidden, mode=mode,
    )
    router_prefix = list(r_prefix_nodes)
    router = _tag_parameter_node_logical(r_node)
    latent_source, latent_nodes = deps, list[LogicalOpNode]()
    if latent != hidden and tokens:
        projection = _gemm_node_logical(
            op_id=prefix + ".latent_down", deps=(deps,), stage=stage, layer=plan.index, requests=requests,
            m=tokens, n=latent, k=hidden, quant=projection_quant(model.quant.value, plan),
            category="latent_moe", phase=mode, family="projection",
        )
        latent_nodes.append(projection)
        latent_source = projection.op_id
        if plan.expert_latent_norm_position == "pre":
            latent_norm = _latent_norm_logical(prefix, latent_source, stage, plan, requests, tokens, latent, model, mode)
            latent_nodes.append(latent_norm)
            latent_source = latent_norm.op_id
    routed_input, logits_input = latent_source, router.op_id
    logits_dtype = weight_dtype
    partition_views: tuple[LogicalOpNode, ...] = ()
    if token_partition:
        partition_views = _with_partition_port_shapes(token_partition.prepare_logical(
            prefix=prefix, input_id=latent_source, logits_id=router.op_id, width=latent,
            experts=router_plan.num_experts, stage=stage, layer=plan.index, requests=requests,
            phase=mode, dtype=model.activation_dtype, logits_dtype=weight_dtype,
        ))
        if caller is not None:
            # EP gathers payload, logits and optionally scales, in that order.
            prepared = {node.op_id: node for node in partition_views}
            inputs, logits = prepared[prefix + ".moe_hidden_gather"], prepared[prefix + ".moe_logits_gather"]
        else:
            inputs, logits = partition_views[-_PAIR_COUNT:]
        routed_input, logits_input = inputs.op_id, logits.op_id
        tokens = token_partition.local_rows
        last_dt = node_primary_dtype(logits).value
        if last_dt:
            logits_dtype = last_dt
    elif post_router_sp and sequence_plan is not None:
        unpadded_plan = replace(sequence_plan, input_rows=sequence_plan.tokens_global)
        partition_views = (
            input_shard_logical(
                plan=unpadded_plan, op_id=prefix + ".moe_sp_input_view", deps=(latent_source,),
                stage=stage, layer=plan.index, requests=requests, phase=mode, width=latent,
                dtype=model.activation_dtype, clone_aligned=False,
            ),
            input_shard_logical(
                plan=unpadded_plan, op_id=prefix + ".moe_sp_logits_view", deps=(router.op_id,),
                stage=stage, layer=plan.index, requests=requests, phase=mode, width=router_plan.num_experts,
                dtype=weight_dtype, clone_aligned=False,
            ),
        )
        routed_input, logits_input, tokens = partition_views[0].op_id, partition_views[1].op_id, sequence_plan.tokens_local
    selection_args: _SelectionInputs = {"prefix": prefix, "plan": router_plan, "logits_input": logits_input, "stage": stage, "requests": requests, "tokens": tokens, "mode": mode}
    selection_nodes, select, ids_producer, weights_producer = _router_selection_logical(
        selection_args, sandwich=(router_input is not None), weight_dtype=logits_dtype,
        runtime=runtime, vocab_size=model.vocab_size,
    )
    sq = select.quant
    weight_dtype = sq.router_weight_dtype.value.value if sq.router_weight_dtype.present else sq.output_format.text_or(logits_dtype)
    weight_bytes = dtype_bytes(weight_dtype)
    partition_nodes = [*latent_nodes, *partition_views] if partition_views else []
    nodes: list[LogicalOpNode] = [*router_prefix, router, *partition_nodes, *selection_nodes] if tokens else []
    if not tokens:
        ids_producer, weights_producer = select.op_id, None
    if ids_producer is None:
        raise ModelingError("moe_selection_ids_producer_required")
    exchange_options = resolve_exchange_options(runtime, transport, layer_scope=plan.scope)
    exchange_factor = ep_exchange_factor(
        options=exchange_options, ep=parallel.ep, top_k=plan.top_k, tokens=tokens, hidden=latent,
        dtype_bytes_val=(transport.element_bytes(latent) if transport is not None else dtype_bytes(model.activation_dtype)),
        num_experts=plan.num_experts,
    )
    source_traffic, payload_tokens = source_issuance(
        routing_realization=routing_realization, token_partition=token_partition, sequence_plan=sequence_plan,
        plan=plan, tokens=tokens, full_tokens=full_tokens, ep_owner=ep_owner, tp_lane=tp_lane, parallel=parallel,
    )
    transport_rows, transport_histogram_gather = None, None
    if transport is not None:
        transport_rows = moe_transport_config.transport_source_rows(payload_tokens, plan.top_k, partitions)
        hist_nodes, transport_histogram_gather = build_transport_histogram_logical(
            prefix=prefix, plan=plan, stage=stage, requests=requests, rows=transport_rows, ep=parallel.ep,
            deps=deps, ids_producer=ids_producer if tokens else None, realization=routing_realization, mode=mode, transport=transport,
        )
        nodes.extend(hist_nodes)
    if not partition_views:
        nodes.extend(latent_nodes)
    source = routed_input
    pack_deps = _dedup_strs((source, select.op_id, ids_producer)) if tokens else (deps,)
    if transport_histogram_gather is not None:
        pack_deps = _dedup_strs((*pack_deps, transport_histogram_gather))
    pack_work: Slot[ResourceWorkTerms] = EMPTY_SLOT
    if caller is not None:
        p_read, p_write, p_vops = caller.pack_work(
            rows=tokens, latent=latent, local_rows=local_rows,
            weight_bytes=int(weight_bytes), act_bytes=dtype_bytes(model.activation_dtype),
        )
        pack_work = _caller_resource_work(
            p_read, p_write, float(p_vops) if p_vops is not None else float(max(0, payload_tokens * plan.top_k)),
        )
    ids_node = next((n for n in nodes if n.op_id == ids_producer), None)
    ids_port = (
        "ids" if ids_node is not None and any(
            spec.name == "ids" or spec.name.endswith(".ids") for spec in ids_node.logical_outputs
        ) else "output"
    )
    packing = _vector_node_logical(
        op_id=prefix + ".pack", deps=pack_deps, stage=stage, layer=plan.index, requests=requests, phase=mode,
        family="routing", dtype=model.activation_dtype,
        shape=(_ceil_rows(local_rows), latent) if caller is not None else (tokens, plan.top_k),
        extra_inputs=(("payload", (payload_tokens, latent), model.activation_dtype), ("topk_ids", (payload_tokens, plan.top_k), "int32")),
        ports=OpPortContract(topk_ids_producer=Slot.of(NodeId(ids_producer)), payload_producer=Slot.of(NodeId(source))),
        quant=OpQuantContract(topk_ids_dtype=Slot.of(DTypeCode("int32")), packed_layout=Slot.of("expert_grouped")),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(resource_work=pack_work),
            moe=OpMoeContract(
                ffn_role=Slot.of("route_pack"), num_experts=Slot.of(plan.num_experts), top_k=Slot.of(plan.top_k),
                assignment_ledger=expert_assignment_ledger(routing_realization),
                routing_basis=Slot.of(
                    op_enums.parse_moe_routing_basis(routing_realization.basis)
                    if routing_realization is not None else "probability_moments",
                ),
            ),
        ),
    )
    if tokens:
        packing = replace(packing, input_producers=((0, source, "output"), (1, ids_producer, ids_port)))
    nodes.append(packing)
    return (
        nodes, packing, packing.op_id, tokens, weight_dtype, weight_bytes, weights_producer,
        exchange_options, exchange_factor, source_traffic, payload_tokens, transport_rows, transport_histogram_gather,
    )


def _physical_local_experts(plan: LayerPlan, parallel: ParallelSpec) -> int:
    return math.ceil(int(plan.num_experts) / max(1, int(parallel.ep))) + int(parallel.redundant_experts_per_rank or 0)


def _rescale_ep_alltoall_slot_weights_logical(nodes: list[LogicalOpNode]) -> list[LogicalOpNode]:
    """Preserve EP row/column weight split scaling after expert-slot binding in pure SSA."""
    updated: list[LogicalOpNode] = []
    for node in nodes:
        scale, moe_c = node.sharding.ep_alltoall_weight_scale.value_or(1.0), node.execution.moe
        bound = moe_c.routed_weight_read_bytes.value_or(0.0)
        if scale >= 1.0 or bound <= 0.0:
            updated.append(node)
            continue
        packed = node.quant.packed_weight_bytes
        updated.append(replace(
            node, quant=replace(node.quant, packed_weight_bytes=Slot.of(int(packed.value * scale)) if packed.present else packed),
            execution=replace(node.execution, moe=replace(moe_c, routed_weight_read_bytes=Slot.of(bound * scale))),
        ))
    return updated


def _attach_mc2_mask_logical(node: LogicalOpNode, mask_id: str) -> LogicalOpNode:
    return replace(
        node, data_deps=_dedup_strs((*node.data_deps, mask_id)),
        execution=replace(node.execution, moe=replace(node.execution.moe, mc2_active_mask_producer=Slot.of(NodeId(mask_id)))),
    )


def _dispatch_explicit_transport_logical(
    nodes: list[LogicalOpNode], packing: LogicalOpNode, *, prefix: str, plan: LayerPlan,
    stage: int, requests: tuple[str, ...], parallel: ParallelSpec, mode: str,
    transport: moe_transport_config.Transport, transport_rows: float,
    transport_histogram_gather: str | None, latent: int, partitions: int,
    exchange_options: _ExchangeOptions, exchange_factor: float, receive_rows: int,
    phys_local_experts: int, mc2_mask_pad_id: str | None,
) -> tuple[LogicalOpNode, str, str | None, str | None, LogicalOpNode | None, str | None, bool]:
    """Lower explicit moe_transport quantize, scale/payload dispatch, and reorder in SSA."""
    mask_pad_consumed, dispatch_overlap_id = False, None
    transport_quantized = build_transport_quantizer_logical(
        prefix=prefix, plan=plan, stage=stage, requests=requests,
        pack=packing, transport=transport, rows=transport_rows, width=latent, partitions=partitions, mode=mode,
    )
    if transport_quantized is not None:
        nodes.append(transport_quantized)
    else:
        packing = replace(packing, ports=replace(packing.ports, output_shape=Slot.of((_ceil_rows(transport_rows), latent))))
        nodes[next((i for i in range(len(nodes) - 1, -1, -1) if nodes[i].op_id == packing.op_id), len(nodes) - 1)] = packing
    transport_input = transport_quantized if transport_quantized is not None else packing
    ex_nodes, transport_scale, transport_payload = moe_payloads.dispatch_logical(
        prefix=prefix, plan=plan, stage=stage, requests=requests,
        quantized=transport_input,
        transport=transport, rows=transport_rows, width=latent, ep=parallel.ep, partitions=partitions,
        mode=mode, hist_gather=transport_histogram_gather, receive_rows=receive_rows, local_experts=phys_local_experts,
    )
    for exchange_node in ex_nodes:
        if mc2_mask_pad_id is not None and not mask_pad_consumed:
            exchange_node, mask_pad_consumed = _attach_mc2_mask_logical(exchange_node, mc2_mask_pad_id), True
        role = exchange_node.execution.moe.ffn_role.text_or("")
        if role in {"expert_scale_dispatch", "expert_quantized_dispatch"}:
            stages = scale_exchange_stages_logical(
                exchange_node,
                exchange_factor * exchange_options["eplb"], exchange_options, ep=parallel.ep, top_k=plan.top_k, num_experts=plan.num_experts,
            )
            if role == "expert_scale_dispatch":
                nodes.extend(stages)
            else:
                nodes.extend(stages[:-1])
                final_stage = stages[-1]
                cut = overlap_row_cut(node_primary_shape(final_stage)[0], exchange_options["overlap"])
                opts = _overlap_options(exchange_options)
                split_nodes, dispatch_overlap_id = split_ep_alltoall_dispatch_overlap_logical(final_stage, opts, row_cut=cut)
                nodes.extend(split_nodes)
        else:
            if role == "receive_reorder" and dispatch_overlap_id is not None:
                exchange_node = replace(exchange_node, data_deps=_dedup_strs((*exchange_node.data_deps, dispatch_overlap_id)))
            nodes.append(exchange_node)
    if mc2_mask_pad_id is not None and not mask_pad_consumed:
        if transport_quantized is not None:
            transport_quantized = _attach_mc2_mask_logical(transport_quantized, mc2_mask_pad_id)
            nodes[-1] = transport_quantized
        else:
            packing = _attach_mc2_mask_logical(packing, mc2_mask_pad_id)
            nodes[next((i for i in range(len(nodes) - 1, -1, -1) if nodes[i].op_id == packing.op_id), len(nodes) - 1)] = packing
        mask_pad_consumed = True
    last = str(transport_payload) if transport_payload is not None else transport_input.op_id
    return packing, last, transport_scale, transport_payload, transport_quantized, dispatch_overlap_id, mask_pad_consumed


def bind_moe_transport_logical(node: LogicalOpNode, runtime: Software, abi: ResolvedAbiCapability) -> MoeTransportBindingContract:
    """Bind the emitted routed transport SSA node to its admitted ABI."""
    policy = runtime.sharding_overrides.moe_dispatch_quantization or "none"
    if policy not in {"none", "routed_expert"}:
        raise ModelingError(f"moe_transport_quant_policy_invalid:{policy}")
    binding = MoeTransportBindingContract("none" if policy == "none" else "routed_expert", abi)
    if (mode := node.quant.comm_quant_mode).present and mode.value != str(binding.comm_quant_mode):
        raise ModelingError(f"moe_transport_quant_mode_mismatch:{node.op_id}:{mode.value}:{binding.comm_quant_mode}")
    return binding


def _dispatch_routed_inputs_logical(
    nodes: list[LogicalOpNode], packing: LogicalOpNode, last: str, *, prefix: str, plan: LayerPlan,
    stage: int, requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str,
    runtime: Software | None, transport: moe_transport_config.Transport | None,
    transport_rows: float | None, transport_histogram_gather: str | None, latent: int,
    tokens: int, payload_tokens: int, partitions: int, routing_realization: _Realization | None,
    source_traffic: _SourceTraffic | None, exchange: bool, exchange_options: _ExchangeOptions,
    exchange_factor: float, local_rows: float, receive_rows: int, mc2_mask_pad_id: str | None = None,
    token_partition: _TokenPartition | None = None, native_protocol: NativeMoeProtocol | None = None,
) -> tuple[LogicalOpNode, str, str | None, str | None, LogicalOpNode | None, str | None, _ReceivedValueContract | None, tuple[int, int] | None, LogicalOpNode | None, _ExchangeConfigPairs, _ExchangeConfigPairs, float, float, _CollectiveFields, bool, str | None]:
    transport_scale = transport_payload = transport_quantized = None
    quantization = (runtime.sharding_overrides.moe_dispatch_quantization if runtime is not None else "") or "none"
    if quantization not in {"none", "routed_expert"}:
        raise ModelingError(f"unknown_moe_dispatch_quantization:{quantization}")
    dispatch_overlap_id = dispatch_source = gate_row_cut = default_reorder_id = None
    mask_pad_consumed, phys_local_experts = False, _physical_local_experts(plan, parallel)
    if transport is not None:
        assert transport_rows is not None
        packing, last, transport_scale, transport_payload, transport_quantized, dispatch_overlap_id, mask_pad_consumed = _dispatch_explicit_transport_logical(
            nodes, packing, prefix=prefix, plan=plan, stage=stage, requests=requests, parallel=parallel, mode=mode,
            transport=transport, transport_rows=transport_rows, transport_histogram_gather=transport_histogram_gather,
            latent=latent, partitions=partitions, exchange_options=exchange_options, exchange_factor=exchange_factor,
            receive_rows=receive_rows, phys_local_experts=phys_local_experts, mc2_mask_pad_id=mc2_mask_pad_id,
        )
    source_partitions = partitions
    routing_basis = routing_realization.basis if routing_realization is not None else "probability_moments"
    dispatch_row_bytes, combine_row_bytes, dispatch_quant_meta, combine_quant_meta, pack_quant = moe_transport_config.default_exchange_contract_logical(
        model, runtime, plan, transport, latent, ep=parallel.ep, prefix=prefix, stage=stage, requests=requests,
        pack=packing, tokens=payload_tokens, partitions=partitions, mode=mode,
    )
    absorbed_routing: LogicalOpNode | None = None
    if pack_quant is not None:
        if cann_native_active(runtime):
            absorbed_pack, retired = absorb_init_routing_logical(
                pack=packing,
                quantizer=pack_quant,
                ep=parallel.ep, dispatch_owns_quant=dispatch_quantizes_internally(runtime), runtime=runtime,
                all2all_backend="alltoall" if native_protocol is None and exchange else None,
            )
        else:
            absorbed_pack, retired = packing, None
        if retired is not None:
            assert absorbed_pack is not None
            pack_idx = next((i for i in range(len(nodes) - 1, -1, -1) if nodes[i].op_id == packing.op_id), len(nodes) - 1)
            packing = absorbed_pack
            nodes[pack_idx] = packing
            last, absorbed_routing = packing.op_id, packing
        else:
            nodes.append(pack_quant)
            last = pack_quant.op_id
    ep_scale = tokens * plan.top_k * (parallel.ep - 1) / parallel.ep / source_partitions
    dispatch_exchange_bytes, combine_exchange_bytes = ep_scale * dispatch_row_bytes, ep_scale * combine_row_bytes
    collective_meta: _CollectiveFields = (
        ("group_axis", "ep"), ("comm_axis", "ep"), ("moe_dispatch_quantization", quantization),
        ("comm_group_size", int(parallel.ep)), ("source_assignment_partitions", source_partitions),
        ("traffic_model", "uniform_peer_payload"), ("routing_basis", routing_basis),
    )
    if mode in {"draft", "draft_prefill"} and isinstance(routing_realization, ExplicitTokenRouting):
        collective_meta += (("routing_realization", project_json(routing_realization.to_dict())), ("top_k", plan.top_k))
    if local_rows and exchange_options["overlap"] > 0.0:
        gate_row_cut = overlap_row_cut(_ceil_rows(local_rows), exchange_options["overlap"])
    if parallel.ep > 1 and transport is None and exchange:
        use_mask = mc2_mask_pad_id is not None and not mask_pad_consumed
        dispatch_deps = _dedup_strs((last, mc2_mask_pad_id)) if use_mask and mc2_mask_pad_id is not None else (last,)
        mask_meta = (("mc2_active_mask_producer", mc2_mask_pad_id),) if use_mask and mc2_mask_pad_id is not None else ()
        if use_mask:
            mask_pad_consumed = True
        quant_meta_map = dict(dispatch_quant_meta)
        received_dtype = ((absorbed_routing.quant.output_format.text_or("") if absorbed_routing is not None else "")
                          or quant_meta_map.get("payload_dtype") or model.activation_dtype)
        received_row_bytes = float(dispatch_row_bytes) if quant_meta_map else float(latent) * dtype_bytes(str(received_dtype))
        p_nodes, last, dispatch_overlap_id, dispatch_source, default_reorder_id = moe_payloads.plain_dispatch_logical(
            prefix=prefix, plan=plan, stage=stage, requests=requests, deps=dispatch_deps, mode=mode, tokens=tokens,
            latent=latent, ep=parallel.ep, collective_meta=collective_meta, dispatch_row_bytes=dispatch_row_bytes,
            dispatch_exchange_bytes=dispatch_exchange_bytes, dispatch_quant_meta=dispatch_quant_meta, mask_meta=mask_meta,
            source_traffic=_PeerTraffic(source_traffic) if source_traffic is not None else None,
            exchange_options=exchange_options, exchange_factor=exchange_factor, receive_rows=receive_rows,
            gate_row_cut=gate_row_cut, received_dtype=str(received_dtype), received_row_bytes=received_row_bytes,
            needs_reorder=bool(token_partition is not None and token_partition.caller == "alltoall" and phys_local_experts > 1),
            phys_local_experts=phys_local_experts,
        )
        nodes.extend(p_nodes)
    return (
        packing, last, transport_scale, transport_payload, transport_quantized, dispatch_overlap_id, dispatch_source,
        gate_row_cut, absorbed_routing, dispatch_quant_meta, combine_quant_meta, combine_row_bytes,
        combine_exchange_bytes, collective_meta, mask_pad_consumed, default_reorder_id,
    )


def _producer_physical_rows_logical(producer: LogicalOpNode) -> int:
    """Return producer's physical row domain ``Mact = producer.shape[0]`` from its tensor geometry."""
    if producer.ports.output_layout.present:
        layout = producer.ports.output_layout.value
        if layout.storage_shape.present and layout.storage_shape.value:
            return int(layout.storage_shape.value[0])
        if layout.shape.present and layout.shape.value:
            return int(layout.shape.value[0])
    matrix = producer.execution.matrix
    if matrix.present and matrix.value.matrix_output_capacity_shape.present and matrix.value.matrix_output_capacity_shape.value:
        return int(matrix.value.matrix_output_capacity_shape.value[0])
    if producer.logical_outputs and producer.logical_outputs[0].shape:
        return int(producer.logical_outputs[0].shape[0])
    return 0


def _publish_producer_capacity_shape_logical(producer: LogicalOpNode, physical_rows: int) -> LogicalOpNode:
    """Expose a grouped gate/up producer's physical backing rows without altering active GMM work."""
    if physical_rows <= 0 or not producer.logical_outputs:
        return producer
    prim = producer.logical_outputs[0]
    if len(prim.shape) < _PAIR_COUNT:
        return producer
    cols = prim.shape[-1]
    target_shape = (physical_rows, cols)
    out_bytes = round(physical_rows * cols * dtype_bytes(prim.dtype.value))
    new_prim = replace(prim, shape=target_shape, logical_bytes=out_bytes)
    layout = TensorLayoutDeclaration(shape=Slot.of(target_shape), storage_shape=Slot.of(target_shape))
    matrix = producer.execution.matrix.value_or(MatrixExecutionDeclaration())
    mat_shape = matrix.matrix_shape.value if matrix.matrix_shape.present else ()
    active_m = mat_shape[0] if mat_shape else prim.shape[0]
    k_dim = mat_shape[2] if len(mat_shape) >= _MATRIX_SHAPE_RANK else (
        producer.logical_inputs[0].shape[-1] if producer.logical_inputs and producer.logical_inputs[0].shape else 0
    )
    if physical_rows > active_m:
        matrix = replace(
            matrix,
            matrix_capacity_rows=Slot.of(physical_rows),
            matrix_input_capacity_shape=(
                Slot.of((physical_rows, k_dim)) if k_dim > 0 else matrix.matrix_input_capacity_shape
            ),
            matrix_output_capacity_shape=Slot.of(target_shape),
        )
    return replace(
        producer,
        logical_outputs=(new_prim, *producer.logical_outputs[1:]),
        ports=replace(producer.ports, output_layout=Slot.of(layout)),
        execution=replace(producer.execution, matrix=Slot.of(matrix)),
    )


def _unfused_activation_capacity_rows(
    *, selected: NativeMoeProtocol | None, staged_mc2: bool, plan: LayerPlan,
    dispatch_quant_meta: _ExchangeConfigPairs, transport: moe_transport_config.Transport | None,
    tokens: int, partitions: int, ep: int, local_rows: float,
) -> int:
    """Return physical dispatch receive capacity ``Mact`` when MC2 retains padded rows without compaction."""
    if selected is None or transport is not None:
        return 0
    global_bs = 0
    if "global_bs" in selected:
        raw_global_bs = selected["global_bs"]
        if isinstance(raw_global_bs, int):
            global_bs = raw_global_bs
    if uses_unfused_geglu(plan):
        if selected["kind"] not in {ARCH22_PROTOCOL, ARCH35_PROTOCOL}:
            return 0
        capacity = receive_capacity(
            global_bs, math.ceil(tokens / partitions), ep, plan.num_experts, plan.top_k,
        )
        return max(_ceil_rows(local_rows), capacity)
    if staged_mc2 and plan.ffn_activation == "situ" and not dispatch_quant_meta:
        return receive_capacity(
            global_bs, math.ceil(tokens / partitions), ep, plan.num_experts, plan.top_k,
        )
    return 0


def _sync_unfused_activation_to_producer_logical(
    nodes: list[LogicalOpNode], *, prefix: str, plan: LayerPlan, model: ModelSpec,
    stage: int, requests: tuple[str, ...], mode: str, expert_width: int,
) -> list[LogicalOpNode]:
    """Align unfused GeGLU ops to the lowered ``expert_up`` producer's physical row count ``Mact``."""
    if not uses_unfused_geglu(plan):
        return nodes
    by_id = {node.op_id: node for node in nodes}
    gate = by_id.get(prefix + ".expert_up")
    gelu = by_id.get(prefix + ".expert_act.gelu")
    act = by_id.get(prefix + ".expert_act")
    if gate is None or gelu is None or act is None:
        return nodes
    physical_rows = _producer_physical_rows_logical(gate)
    if physical_rows <= 0:
        return nodes
    updated_gate = _publish_producer_capacity_shape_logical(gate, physical_rows)
    gelu_rows = node_primary_shape(gelu)[0] if node_primary_shape(gelu) else 0
    act_rows = node_primary_shape(act)[0] if node_primary_shape(act) else 0
    if gelu_rows != physical_rows or act_rows != physical_rows:
        gate_dtype = _projection_output_format_logical(updated_gate, model.activation_dtype)
        rebuilt_gelu, rebuilt_act = unfused_geglu_logical(
            op_id=prefix + ".expert_act", deps=(updated_gate.op_id,), rows=physical_rows, width=expert_width,
            stage=stage, layer=plan.index, requests=requests, dtype=gate_dtype, phase=mode,
            split_projection=False, activation=plan.ffn_activation,
        )
        act_shape = (physical_rows, expert_width)
        act_layout = (
            Slot.of(TensorLayoutDeclaration(shape=Slot.of(act_shape), storage_shape=Slot.of(act_shape)))
            if act.ports.output_layout.present else EMPTY_SLOT
        )
        updated_gelu = replace(
            rebuilt_gelu,
            execution=replace(
                rebuilt_gelu.execution,
                lowering=replace(
                    rebuilt_gelu.execution.lowering,
                    structure_subgraph_memberships=gelu.execution.lowering.structure_subgraph_memberships,
                ),
            ),
        )
        updated_act = replace(
            rebuilt_act,
            ports=replace(rebuilt_act.ports, output_layout=act_layout),
            execution=replace(
                rebuilt_act.execution,
                moe=act.execution.moe,
                matrix=act.execution.matrix,
                lowering=replace(
                    rebuilt_act.execution.lowering,
                    structure_subgraph_memberships=act.execution.lowering.structure_subgraph_memberships,
                ),
            ),
        )
    else:
        updated_gelu = gelu
        updated_act = act
        if act.ports.output_layout.present:
            act_shape = (physical_rows, expert_width)
            updated_act = replace(
                act,
                ports=replace(
                    act.ports,
                    output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(act_shape), storage_shape=Slot.of(act_shape))),
                ),
            )
    replacements: dict[str, LogicalOpNode] = {
        gate.op_id: updated_gate,
        gelu.op_id: updated_gelu,
        act.op_id: updated_act,
    }
    down = by_id.get(prefix + ".expert_down")
    if down is not None and act.op_id in down.data_deps:
        replacements[down.op_id] = _publish_producer_capacity_shape_logical(down, physical_rows)
    updated: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id in replacements:
            updated.append(replacements[node.op_id])
        else:
            updated.append(node)
    return updated


def _emit_routed_activation_logical(
    *, plan: LayerPlan, runtime: Software | None, layer_quant: QuantSpec, activation_rows: float,
    expert_width: int, prefix: str, act_deps: tuple[str, ...], stage: int, requests: tuple[str, ...],
    model: ModelSpec, mode: str, gate_segments: Sequence[LogicalOpNode],
    caller: LocalExpertReduce | None, local_rows: float, attach_segments: bool = True,
) -> tuple[list[LogicalOpNode], LogicalOpNode]:
    """Build routed MoE activation SSA node chain with ABI lowering and segment metadata."""
    gate_in_dtype = _projection_output_format_logical(gate_segments[0], model.activation_dtype) if gate_segments else str(model.activation_dtype)
    activation_abi = _activation_abi_lowering(plan, runtime, layer_quant, "routed_expert", activation_dtype=gate_in_dtype, output_dtype=model.activation_dtype)
    is_eager_situ = plan.ffn_activation == "situ" and (is_raw_eager(runtime) or activation_abi.unfuse_situ)
    if is_eager_situ:
        act_nodes = _normalize_situ_eager_chain_logical(
            list(situ_eager_chain_logical(
                plan=plan, rows=activation_rows, width=expert_width, op_id=prefix + ".expert_act", deps=act_deps,
                stage=stage, requests=requests, dtype=gate_in_dtype, output_dtype=model.activation_dtype, phase=mode,
            )),
            output_dtype=model.activation_dtype,
        )
    elif uses_unfused_geglu(plan):
        act_nodes = list(unfused_geglu_logical(
            op_id=prefix + ".expert_act", deps=act_deps, rows=activation_rows, width=expert_width, stage=stage,
            layer=plan.index, requests=requests, dtype=gate_in_dtype, phase=mode, split_projection=False,
            activation=plan.ffn_activation,
        ))
    elif activation_abi.unfuse_clipped:
        act_nodes = list(_clipped_swiglu_eager_chain_logical(
            plan=plan, rows=activation_rows, width=expert_width, op_id=prefix + ".expert_act", deps=act_deps,
            stage=stage, requests=requests, dtype=model.activation_dtype, phase=mode,
        ))
    else:
        act_nodes = [gated_activation_logical(
            plan=plan, rows=activation_rows, width=expert_width, op_id=prefix + ".expert_act", deps=act_deps,
            stage=stage, requests=requests, dtype=model.activation_dtype, phase=mode,
        )]
    act_nodes[-1] = _with_activation_abi_logical(act_nodes[-1], activation_abi, eager_situ=is_eager_situ or (activation_abi.unfuse_clipped and _is_swigluoai_plan(plan)))
    if not is_eager_situ and not activation_abi.unfuse_clipped:
        act_nodes[-1] = _bind_dequant_situ_quant_outputs_logical(act_nodes[-1], rows=activation_rows, width=expert_width)
    if gate_segments and attach_segments:
        segments = tuple(ActivationInputSegment(NodeId(s.op_id), s.sharding.ep_alltoall_physical_row_start, s.sharding.ep_alltoall_physical_row_stop, node_matrix_shape(s)[0], node_matrix_shape(s)[1]) for s in gate_segments)
        accesses = tuple(MemoryAccessDeclaration(f"moe.act:{s.op_id}", "read", float(seg.rows * seg.width * dtype_bytes(_projection_output_format_logical(s, model.activation_dtype))), residency=Slot.of("local")) for s, seg in zip(gate_segments, segments, strict=True))
        first = act_nodes[0]
        operands = first.execution.operands.value_or(OperandExecutionDeclaration())
        act_nodes[0] = replace(first, execution=replace(
            first.execution, operands=Slot.of(replace(operands, activation_input_segments=segments)),
            memory=replace(first.execution.memory, memory_accesses=(*first.execution.memory.memory_accesses, *accesses)),
        ))
    activation = act_nodes[-1]
    if caller is not None:
        tag_rows = activation_rows if uses_unfused_geglu(plan) else local_rows
        activation = caller.tag_activation_logical(activation, tag_rows)
    act_nodes[-1] = activation
    return act_nodes, activation


def _run_routed_experts_logical(
    nodes: list[LogicalOpNode], last: str, *, prefix: str, plan: LayerPlan, stage: int,
    requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str,
    runtime: Software | None, local_rows: float, active: float, expert_width: int, latent: int,
    local_experts: int, local_ep_rank: int, routing_realization: _Realization | None,
    routing_metadata: StackPairs, routing_valid_tokens: int,
    transport: moe_transport_config.Transport | None, transport_scale: str | None,
    transport_payload: str | None, transport_quantized: LogicalOpNode | None,
    dispatch_quant_meta: _ExchangeConfigPairs, absorbed_routing: LogicalOpNode | None,
    dispatch_overlap_id: str | None, dispatch_source: _ReceivedValueContract | None,
    gate_row_cut: tuple[int, int] | None, exchange_options: _ExchangeOptions,
    token_partition: _TokenPartition | None, caller: LocalExpertReduce | None,
    reduce_after_join: bool, exchange: bool = True, activation_capacity_rows: int = 0,
) -> tuple[str, str | None, tuple[int, int] | None]:
    if not local_rows:
        return last, None, None
    layer_quant = projection_quant(model.quant.value, plan)
    gate_weight = layer_quant.matrix_bytes(_PAIR_COUNT * expert_width, latent, "routed_expert") * active
    down_weight = layer_quant.matrix_bytes(latent, expert_width, "routed_expert") * active
    common: _ProjectionInputs = {"stage": stage, "layer": plan.index, "requests": requests, "quant": layer_quant, "category": "routed_expert", "phase": mode, "m": _ceil_rows(local_rows)}
    expert_input_deps: tuple[str, ...] = (last,)
    quant_producer_id = transport_quantized.op_id if transport_quantized is not None else last
    if transport is not None and parallel.ep > 1:
        if isinstance(transport_payload, _PeerRouteId) and transport_payload.reorder_op_id:
            expert_input_deps = (str(transport_payload),)
        else:
            expert_input_deps = _dedup_strs(tuple(d for d in (transport_scale, transport_payload, transport_quantized.op_id if transport_quantized is not None else None) if d))
    gate = _gemm_node_logical(op_id=prefix + ".expert_up", deps=expert_input_deps, n=_PAIR_COUNT * expert_width, k=latent, family="grouped_gemm", weight_bytes_override=Slot.of(gate_weight), **common)
    down = _gemm_node_logical(op_id=prefix + ".expert_down", deps=(prefix + ".expert_act",), n=latent, k=expert_width, family="grouped_gemm", weight_bytes_override=Slot.of(down_weight), **common)
    routed_kwargs: _RoutedWorkInputs = {
        "local_rows": local_rows, "active_experts": active, "local_experts": local_experts, "local_ep_rank": local_ep_rank,
        "routing_realization": routing_realization, "routing_metadata": routing_metadata,
        "routing_valid_tokens": routing_valid_tokens, "assignment_ledger": expert_assignment_ledger(routing_realization),
    }
    gate = routed_expert_work_logical(gate, n=_PAIR_COUNT * expert_width, k=latent, weights=gate_weight, weight_kind="gate_up", **routed_kwargs)
    down = routed_expert_work_logical(down, n=latent, k=expert_width, weights=down_weight, weight_kind="down", **routed_kwargs)
    if dispatch_quant_meta and transport is None:
        operands = gate.execution.operands.value_or(OperandExecutionDeclaration())
        gate = replace(
            gate, ports=replace(gate.ports, activation_producer=Slot.of(NodeId(last))),
            execution=replace(gate.execution, operands=Slot.of(replace(
                operands, activation_scale_producer=Slot.of(NodeId(absorbed_routing.op_id)) if absorbed_routing is not None else operands.activation_scale_producer,
            ))),
        )
    if transport is not None:
        gate = bind_transport_gate_logical(
            gate, down,
            transport=transport, latent=latent, local_rows=local_rows,
            payload=str(transport_payload) if transport_payload else quant_producer_id,
            scale=transport_scale or quant_producer_id,
            gate_abi_input_dtype=gate.quant.input_format.text_or(""),
            down_abi_output_dtype=down.quant.output_format.text_or(""),
        )
    allow_up_split = not bool(runtime is not None and runtime.kernels.get("lowerings"))
    activation_rows = (
        token_partition.activation_tensor_rows if token_partition is not None and token_partition.activation_tensor_rows
        else (local_rows if caller is None else caller.activation_rows())
    )
    gate_nodes, gate_last = split_ep_alltoall_up_overlap_logical(
        gate, _overlap_options(exchange_options), dispatch_overlap_id=dispatch_overlap_id,
        allow_split=allow_up_split and not uses_unfused_geglu(plan), active_rows=math.floor(activation_rows),
        source_contract=({"shape": dispatch_source["shape"], "state_version": dispatch_source["state_version"], "producer": dispatch_source["producer"], "dtype": dispatch_source["dtype"], "output": dispatch_source["output"]} if dispatch_source is not None else None),
        row_cut=gate_row_cut, activation_id=prefix + ".expert_act",
    )
    if activation_rows != math.floor(activation_rows) and len(gate_nodes) == 1:
        unsplit = gate_nodes[0]
        tw = unsplit.execution.token_work
        if tw.expected_rows.present and tw.expected_rows != gate.execution.token_work.expected_rows:
            gate_nodes = (replace(unsplit, execution=replace(unsplit.execution, token_work=replace(tw, expected_rows=Slot.of(activation_rows)))),)
    gate_segments = tuple(n for n in gate_nodes if n.semantic_kind == "grouped_gemm")
    effective_activation_rows = max(activation_rows, activation_capacity_rows)
    padded_unfused_geglu = (
        uses_unfused_geglu(plan)
        and len(gate_segments) == 1
        and _ceil_rows(effective_activation_rows) > _ceil_rows(local_rows)
    )
    if padded_unfused_geglu:
        act_physical_rows = _ceil_rows(effective_activation_rows)
        gate_nodes = (_publish_producer_capacity_shape_logical(gate_segments[0], act_physical_rows),)
        gate_segments = gate_nodes
        down = _publish_producer_capacity_shape_logical(down, act_physical_rows)
    act_nodes, activation = _emit_routed_activation_logical(
        plan=plan, runtime=runtime, layer_quant=layer_quant, activation_rows=effective_activation_rows,
        expert_width=expert_width, prefix=prefix, act_deps=tuple(n.op_id for n in gate_segments) or (gate_last,),
        stage=stage, requests=requests, model=model, mode=mode,
        gate_segments=gate_segments, caller=caller, local_rows=local_rows,
        attach_segments=not (activation_capacity_rows or padded_unfused_geglu),
    )
    down = _bind_explicit_quantized_consumer_logical(down, activation)
    nodes.extend((*gate_nodes, *act_nodes, down))
    updated_nodes, _declared, _canonicalize = declare_gate_up_fusion_group_logical(
        nodes=nodes, runtime=runtime, prefix=prefix, activation=activation, gate_nodes=gate_nodes, gate=gate,
        down=nodes[-1], local_experts=local_experts, latent=latent, expert_width=expert_width,
        routing_metadata=routing_metadata, model=model, abi_registry=resolve_abi_registry(),
    )
    nodes[:] = list(updated_nodes)
    down_tail = nodes.pop()
    down_nodes, down_mid_id, last = split_ep_alltoall_down_overlap_logical(
        down_tail, _overlap_options(exchange_options), has_combine=(parallel.ep > 1 and exchange),
    )
    down_column_split = (int(node_matrix_shape(down_nodes[0])[1]), int(node_matrix_shape(down_nodes[1])[1])) if len(down_nodes) == _PAIR_COUNT else None
    nodes.extend(down_nodes)
    if parallel.etp > 1 and not reduce_after_join:
        reduce = _collective_node_logical(
            op_id=prefix + ".expert_reduce", deps=(last,), stage=stage, layer=plan.index, requests=requests, phase=mode,
            axis="expert_tp", group_size=int(parallel.etp), shape=(_ceil_rows(local_rows), latent), dtype=model.activation_dtype,
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("etp")), comm_axis=Slot.of(AxisName("etp")), comm_group_size=Slot.of(int(parallel.etp))),
        )
        nodes.append(reduce)
        last = down_mid_id = reduce.op_id
    return last, down_mid_id, down_column_split


def _emit_combine_stages_logical(
    nodes: list[LogicalOpNode], combine_stages: tuple[LogicalOpNode, ...], *, last: str,
    down_mid_id: str | None, dispatch_overlap_id: str | None, exchange_options: _ExchangeOptions,
    down_column_split: tuple[int, int] | None,
) -> str:
    """Append causal 1-stage or 2-stage ep_alltoall combine SSA nodes with column overlap."""
    overlap_deps = _dedup_strs(tuple(d for d in (down_mid_id, dispatch_overlap_id) if d))
    opts = _overlap_options(exchange_options)
    if len(combine_stages) == _PAIR_COUNT:
        intra_c, inter_c = combine_stages
        intra_nodes, intra_last = split_ep_alltoall_combine_overlap_logical(intra_c, opts, overlap_deps=overlap_deps, main_deps=(last,), dispatch_overlap_id=dispatch_overlap_id, column_split=down_column_split)
        nodes.extend(intra_nodes)
        if len(intra_nodes) == _PAIR_COUNT:
            inter_nodes, last = split_ep_alltoall_combine_overlap_logical(inter_c, opts, overlap_deps=(intra_nodes[0].op_id,), main_deps=(intra_last,), dispatch_overlap_id=dispatch_overlap_id, column_split=down_column_split)
            nodes.extend(inter_nodes)
            return last
        inter_final = replace(inter_c, data_deps=(intra_last,))
        nodes.append(inter_final)
        return inter_final.op_id
    combine_nodes, last = split_ep_alltoall_combine_overlap_logical(combine_stages[0], opts, overlap_deps=overlap_deps, main_deps=(last,), dispatch_overlap_id=dispatch_overlap_id, column_split=down_column_split)
    nodes.extend(combine_nodes)
    return last


def _combine_routed_outputs_logical(
    nodes: list[LogicalOpNode], packing: LogicalOpNode, last: str, *, prefix: str, plan: LayerPlan,
    stage: int, requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str,
    exchange: bool, transport: moe_transport_config.Transport | None, transport_rows: float | None,
    transport_payload: str | None, latent: int, hidden: int, tokens: int, partitions: int,
    combine_exchange_bytes: float, collective_meta: _CollectiveFields,
    combine_quant_meta: _ExchangeConfigPairs, source_traffic: _SourceTraffic | None,
    combine_row_bytes: float, exchange_factor: float, exchange_options: _ExchangeOptions,
    down_mid_id: str | None, dispatch_overlap_id: str | None, weights_producer: str | None,
    weight_dtype: str, weight_bytes: float, routing_realization: _Realization | None,
    local_rows: float, caller: LocalExpertReduce | None, token_partition: _TokenPartition | None,
    full_tokens: int, receive_rows: int | None = None,
    down_column_split: tuple[int, int] | None = None, default_reorder_id: str | None = None,
) -> tuple[str, int, int]:
    if parallel.ep > 1 and exchange:
        phys_local_experts = _physical_local_experts(plan, parallel)
        if transport is not None:
            assert transport_rows is not None and transport_payload is not None
            unorder = moe_payloads.combine_unorder_logical(
                prefix=prefix, plan=plan, stage=stage, requests=requests, deps=last, transport=transport,
                rows=transport_rows, width=latent, ep=parallel.ep, mode=mode,
                payload_dispatch=transport_payload, receive_rows=receive_rows, local_experts=phys_local_experts,
            )
            if unorder is not None:
                nodes.append(unorder)
                last = down_mid_id = unorder.op_id
            c_node = moe_payloads.combine_logical(
                prefix=prefix, plan=plan, stage=stage, requests=requests, deps=last, transport=transport,
                rows=transport_rows, width=latent, ep=parallel.ep, partitions=partitions, mode=mode,
                payload_dispatch=transport_payload,
            )
        else:
            if default_reorder_id is not None:
                unorder = moe_payloads.combine_unorder_logical(
                    prefix=prefix, plan=plan, stage=stage, requests=requests, deps=last, transport=None,
                    rows=tokens * plan.top_k, width=latent, ep=parallel.ep, mode=mode, payload_dispatch=None,
                    receive_rows=receive_rows, local_experts=phys_local_experts,
                    reorder_op_id=default_reorder_id, return_dtype=model.activation_dtype,
                )
                if unorder is not None:
                    nodes.append(unorder)
                    last = down_mid_id = unorder.op_id
            c_node = moe_payloads.plain_combine_logical(
                prefix=prefix, plan=plan, stage=stage, requests=requests, deps=last, mode=mode, tokens=tokens, latent=latent,
                ep=parallel.ep, collective_meta=collective_meta, combine_row_bytes=combine_row_bytes,
                combine_quant_meta=combine_quant_meta,
                source_traffic=_PeerTraffic(source_traffic) if source_traffic is not None else None, activation_dtype=model.activation_dtype,
            )
        assert c_node is not None
        combine_stages = scale_exchange_stages_logical(
            c_node, exchange_factor * exchange_options["eplb"], exchange_options, ep=parallel.ep,
            top_k=plan.top_k, is_combine=True, num_experts=plan.num_experts,
            uniform_exchange_bytes=combine_exchange_bytes if transport is None else None,
        )
        last = _emit_combine_stages_logical(
            nodes, combine_stages, last=last, down_mid_id=down_mid_id, dispatch_overlap_id=dispatch_overlap_id,
            exchange_options=exchange_options, down_column_split=down_column_split,
        )
    unpack_inputs = _dedup_strs((last, packing.op_id) + ((weights_producer,) if weights_producer is not None else ()))
    inverse_index_bytes = None if caller is not None else tokens * plan.top_k * dtype_bytes(INVERSE_INDEX_DTYPE)
    unpack_work: Slot[ResourceWorkTerms] = EMPTY_SLOT
    if caller is not None:
        u_read, u_write, u_vops = caller.unpack_work(
            tokens=tokens, latent=latent, local_rows=local_rows,
            weight_bytes=int(weight_bytes), act_bytes=dtype_bytes(model.activation_dtype),
        )
        unpack_work = _caller_resource_work(u_read, u_write, u_vops)
    unpermute = _vector_node_logical(
        op_id=prefix + ".unpack", deps=unpack_inputs, stage=stage, layer=plan.index, requests=requests, phase=mode,
        family="routing", dtype=model.activation_dtype, shape=(tokens, latent),
        extra_inputs=(("payload", (tokens, plan.top_k, latent), model.activation_dtype), ("weights", (tokens, plan.top_k), weight_dtype)),
        ports=OpPortContract(payload_producer=Slot.of(NodeId(last)), input_rows=Slot.of(int(local_rows)) if routing_realization is not None else EMPTY_SLOT),
        quant=OpQuantContract(topk_ids_dtype=Slot.of(DTypeCode("int32")), router_weight_dtype=Slot.of(DTypeCode(weight_dtype)) if weights_producer is not None else EMPTY_SLOT),
        sharding=OpShardingContract(ep=Slot.of(int(parallel.ep))),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(resource_work=unpack_work),
            moe=OpMoeContract(ffn_role=Slot.of("route_unpack"), top_k=Slot.of(plan.top_k),
                              routing_basis=Slot.of(op_enums.parse_moe_routing_basis(routing_realization.basis) if routing_realization is not None else "probability_moments")),
            fusion=OpFusionContract(semantic_effects=("moe_weighted_unpermute",)),
            operands=Slot.of(OperandExecutionDeclaration(
                inverse_index_producer=Slot.of(NodeId(packing.op_id)), inverse_index_dtype=Slot.of(INVERSE_INDEX_DTYPE),
                inverse_index_bytes=Slot.of(int(inverse_index_bytes)) if inverse_index_bytes is not None else EMPTY_SLOT,
            )),
        ),
    )
    nodes.append(unpermute)
    last, routed_tokens = unpermute.op_id, tokens
    if token_partition:
        gathered = _with_partition_port_shapes(token_partition.finalize_logical(
            prefix=prefix, source=last, width=latent, stage=stage, layer=plan.index,
            requests=requests, phase=mode, dtype=model.activation_dtype,
        ))
        nodes.extend(gathered)
        last, tokens = gathered[-1].op_id, full_tokens
    if latent != hidden and tokens:
        if plan.expert_latent_norm_position == "post":
            latent_norm = _latent_norm_logical(prefix, last, stage, plan, requests, tokens, latent, model, mode)
            nodes.append(latent_norm)
            last = latent_norm.op_id
        projection = _gemm_node_logical(
            op_id=prefix + ".latent_up", deps=(last,), stage=stage, layer=plan.index, requests=requests,
            m=tokens, n=hidden, k=latent, quant=projection_quant(model.quant.value, plan),
            category="latent_moe", phase=mode, family="projection",
        )
        nodes.append(projection)
        last = projection.op_id
    return last, tokens, routed_tokens


def _uses_moe_muls_add(plan: LayerPlan, runtime: Software | None) -> bool:
    """Upstream MulsAddPass fuses ``routed * routed_scaling_factor + shared`` on compiled MoE joins."""
    if (runtime is None or not runtime.enable_torch_compile or is_raw_eager(runtime) or plan.shared_expert_gate
            or plan.hyper_connections or plan.hc_lowrank > 0 or plan.hc_final_collapse != "learned"
            or float(plan.routed_scaling_factor) == 1.0):
        return False
    return runtime.execution_overrides.fuse_muls_add.value_or(True)


def _join_routed_and_shared_logical(
    nodes: list[LogicalOpNode], last: str, *, prefix: str, plan: LayerPlan, stage: int,
    requests: tuple[str, ...], model: ModelSpec, parallel: ParallelSpec, mode: str,
    runtime: Software | None, deps: str, tokens: int, hidden: int,
    sequence_plan: SequenceParallelPlan | None, overlap_shared: bool, reduce_after_join: bool,
    caller: LocalExpertReduce | None,
) -> str:
    if plan.num_shared_experts and tokens:
        shared_dp = bool(runtime.sharding_overrides.enable_shared_expert_dp) if runtime is not None else False
        shared_input, shared_tokens, shared_prefix = deps, tokens, list[LogicalOpNode]()
        if sequence_plan and not shared_dp:
            gathered = allgather_logical(plan=sequence_plan, op_id=prefix + ".shared.sp_gather", deps=(deps,), stage=stage, layer=plan.index, requests=requests, phase=mode, width=hidden, dtype=model.activation_dtype)
            shared_prefix.append(gathered)
            shared_tokens = (
                sequence_plan.valid_global
                if (sequence_plan.padding == "right_to_tp" and 0 < sequence_plan.valid_global < sequence_plan.tokens_global)
                else sequence_plan.tokens_global
            )
            shared_input = gathered.op_id
            if shared_tokens < sequence_plan.tokens_global:
                trimmed = output_trim_logical(plan=replace(sequence_plan, input_rows=shared_tokens), op_id=prefix + ".shared.sp_trim", deps=(shared_input,), stage=stage, layer=plan.index, requests=requests, phase=mode, width=hidden, dtype=model.activation_dtype)
                shared_prefix.append(trimmed)
                shared_input = trimmed.op_id
        shared_tuple, shared_last = dense_logical(
            prefix=prefix + ".shared",
            plan=replace(plan, intermediate_size=(plan.shared_intermediate_size or plan.num_shared_experts * plan.moe_intermediate_size), swiglu_limit=(plan.swiglu_shared_limit or plan.swiglu_limit)),
            deps=shared_input, stage=stage, requests=requests, tokens=tokens if shared_dp else shared_tokens,
            model=model, parallel=_shared_dp_parallel(parallel) if shared_dp else parallel, mode=mode,
            category="shared_expert", runtime=runtime, reduce_output=not reduce_after_join and sequence_plan is None,
        )
        shared = [*shared_prefix, *shared_tuple]
        down = shared[-1]
        if plan.shared_expert_gate:
            rows = tokens if shared_dp else shared_tokens
            gate = _gemm_node_logical(op_id=prefix + ".shared_gate", deps=(shared_input,), stage=stage, layer=plan.index, requests=requests, m=rows, n=1, k=hidden, quant=projection_quant(model.quant.value, plan), category="router", phase=mode, family="router")
            gate_sigmoid = _vector_node_logical(
                op_id=prefix + ".shared_gate_sigmoid", deps=(gate.op_id,), stage=stage, layer=plan.index, requests=requests,
                phase=mode, family="sigmoid", dtype=model.activation_dtype, shape=(rows, 1),
                execution=OpExecutionContract(lowering=OpLoweringContract(aclnn_symbol=Slot.of(SymbolName(cann_symbols.Sigmoid)), native_kinds=(SymbolName("Sigmoid"),))),
            )
            applied = _vector_node_logical(
                op_id=prefix + ".shared_gate_apply", deps=(shared_last, gate_sigmoid.op_id), stage=stage, layer=plan.index,
                requests=requests, phase=mode, family="elementwise", dtype=model.activation_dtype, shape=(rows, hidden),
                ports=OpPortContract(input_tensor_count=Slot.of(_PAIR_COUNT)),
                execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("shared_gate"))),
            )
            shared.extend((gate, gate_sigmoid, applied))
            shared_last = applied.op_id
        if sequence_plan and not shared_dp:
            scatter_deps = (shared_last,)
            shared_pad = emit_reduce_scatter_pad_logical(plan=sequence_plan, op_id=prefix + ".shared.sp_scatter.pad", deps=scatter_deps, stage=stage, layer=plan.index, requests=requests, phase=mode, width=hidden, dtype=model.activation_dtype, source_rows=shared_tokens, target_rows=sequence_plan.tokens_global)
            if shared_pad is not None:
                shared.append(shared_pad)
                scatter_deps = (shared_pad.op_id,)
            scattered = reduce_scatter_logical(plan=sequence_plan, op_id=prefix + ".shared.sp_scatter", deps=scatter_deps, stage=stage, layer=plan.index, requests=requests, phase=mode, width=hidden, dtype=model.activation_dtype)
            if shared_pad is None and not mmrs_eligible(tp=sequence_plan.tp, dtype=model.activation_dtype, has_bias=False, k_dim=node_matrix_shape(down)[-1], enable_mmrs_fusion=True):
                scattered = replace(scattered, source_boundary="kernel")
            shared.append(scattered)
            shared_last = scattered.op_id
        if overlap_shared:
            shared = [replace(node, stream="shared_stream") for node in shared]
        nodes.extend(shared)
        join_lowering = OpLoweringContract(native_kind=Slot.of(_MOE_MULS_ADD_KERNEL), native_kinds=(_MOE_MULS_ADD_KERNEL,)) if _uses_moe_muls_add(plan, runtime) else OpLoweringContract()
        join = _vector_node_logical(
            op_id=prefix + ".join", deps=(last, shared_last), stage=stage, layer=plan.index, requests=requests, phase=mode,
            family="elementwise", dtype=model.activation_dtype, shape=(tokens, hidden),
            ports=OpPortContract(input_tensor_count=Slot.of(_PAIR_COUNT)),
            execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("shared_join")), lowering=join_lowering),
        )
        nodes.append(join)
        last = join.op_id
    if reduce_after_join and parallel.tp > 1 and tokens:
        reduction = _collective_node_logical(
            op_id=prefix + ".moe_output_reduce", deps=(last,), stage=stage, layer=plan.index, requests=requests, phase=mode,
            axis="tp", group_size=parallel.tp, shape=(tokens, hidden), dtype=model.activation_dtype,
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")),
                                        comm_group_size=Slot.of(parallel.tp), steps=Slot.of(_RING_ALLREDUCE_FACTOR * (parallel.tp - 1))),
        )
        if caller is not None:
            reduction = caller.tag_reduce_logical(reduction)
        nodes.append(reduction)
        last = reduction.op_id
    return last


def _fullmesh_selection(selected: NativeMoeProtocol) -> _FullmeshSelection:
    raw_dq = selected.get("dispatch_quant")
    raw_sel = selected.get("selection")
    return {
        "dispatch_quant": raw_dq if raw_dq is not None else "none",
        "global_bs": selected.get("global_bs"),
        "enable_group_send": selected.get("enable_group_send"),
        "selection": raw_sel if raw_sel is not None else "",
        "chunk_bytes": selected.get("chunk_bytes"),
        "hop_startup_us": selected.get("hop_startup_us"),
        "receive_capacity_bytes_per_peer": selected.get("receive_capacity_bytes_per_peer"),
    }


def _resolved_fused_mc2_level(
    selected: NativeMoeProtocol, runtime: Software, *, tokens: int, top_k: int, received_assignments: float,
) -> int | None:
    if selected.get("selected_method") == FUSED_MC2:
        raw_lvl = selected.get("fused_mc2_level")
        return raw_lvl if isinstance(raw_lvl, int) else _FUSED_MC2_MODE_DISPATCH
    if (selected.get("selected_method") or selected.get("fused_mc2_level") is not None
            or received_assignments < tokens * top_k):
        return None
    mode = runtime.sharding_overrides.moe_comm_mode.strip().lower()
    if mode in _NON_FUSED_MOE_MODES:
        return None
    if runtime.resolved_moe_comm.present and runtime.resolved_moe_comm.value.enable_fused_mc2 >= _FUSED_MC2_ROUTED_MODE:
        return int(runtime.resolved_moe_comm.value.enable_fused_mc2)
    return None


def _lower_native_moe_logical(
    nodes: Sequence[LogicalOpNode], *, selected: NativeMoeProtocol, runtime: Software, prefix: str,
    tokens: int, top_k: int, width: int, experts: int, ep: int, source_partitions: int,
    received_assignments: float, dtype: str, source_routing: _SourceTraffic | None,
    valid_tokens: float | None, source_rows_by_replica: Sequence[int] | None,
    destination_rows_by_rank: Sequence[int] | None,
) -> tuple[LogicalOpNode, ...]:
    """Lower selected fused MC2, V2, or fullmesh native MoE calls purely on SSA nodes."""
    arch22 = selected["kind"] == ARCH22_PROTOCOL
    fused_level = _resolved_fused_mc2_level(
        selected, runtime, tokens=tokens, top_k=top_k, received_assignments=received_assignments,
    )
    if fused_level is not None and received_assignments and not runtime.parallel.redundant_experts_per_rank:
        by_id = {node.op_id: node for node in nodes}
        pack, dispatch, combine, unpack = (
            by_id.get(prefix + ".pack"), by_id.get(prefix + ".dispatch"),
            by_id.get(prefix + ".combine"), by_id.get(prefix + ".unpack"),
        )
        if pack is not None and dispatch is not None and combine is not None and unpack is not None:
            fused = try_lower_fused_frame_logical(
                nodes, by_id, {"fused_mc2_level": fused_level}, runtime, prefix, tokens, width, top_k,
                received_assignments, ep, dtype, pack, dispatch, combine, unpack, by_id.get(prefix + ".pack.quantize"),
                allow_int8_arch22=arch22, experts=experts,
            )
            if fused is not None:
                return fused
    if arch22:
        global_bs = selected.get("global_bs") or 0
        if not isinstance(global_bs, int):
            raise ModelingError("arch22_v2_global_bs_requires_int")
        return lower_v2_logical(
            nodes, selected={"global_bs": global_bs}, runtime=runtime, prefix=prefix, tokens=tokens, top_k=top_k,
            width=width, experts=experts, ep=ep, source_partitions=source_partitions,
            received_assignments=received_assignments, dtype=dtype, source_routing=source_routing,
            valid_tokens=valid_tokens,
        )
    return lower_fullmesh_logical(
        nodes, selected=_fullmesh_selection(selected), runtime=runtime, prefix=prefix, tokens=tokens, top_k=top_k,
        width=width, experts=experts, ep=ep, source_partitions=source_partitions,
        received_assignments=received_assignments, dtype=dtype, source_routing=source_routing,
        valid_tokens=valid_tokens, source_rows_by_replica=source_rows_by_replica,
        destination_rows_by_rank=destination_rows_by_rank,
    )


def _slot_realization(realization: _Realization | None) -> ExplicitTokenRouting | None:
    if realization is not None and not isinstance(realization, ExplicitTokenRouting):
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


def alltoall_logical(
    *, prefix: str, plan: LayerPlan, deps: str, stage: int, requests: tuple[str, ...],
    tokens: int, model: ModelSpec, parallel: ParallelSpec, mode: str,
    global_tokens: int | None = None, routing: _RoutingPolicy | None = None,
    routing_realization: _RoutingLedger | None = None, overlap_shared: bool = False,
    runtime: Software | None = None, reduce_after_join: bool = False,
    sequence_plan: SequenceParallelPlan | None = None, caller: LocalExpertReduce | None = None,
    sp_tokens: int | None = None, features: FeatureConfig | MoeSelectionFeatures | None = None,
    source_rows_by_replica: Sequence[int] | None = None, destination_rows_by_rank: Sequence[int] | None = None,
    ep_owner: int | None = None, price_owner: int | None = None, tp_lane: int | None = None,
    pre_ffn_residual: str | None = None, **_: StackValue,
) -> _LogicalFfnResult:
    """[Cohesive-Pipeline] Emit MoE dispatch, expert compute, and combine as pure SSA ``LogicalOpNode``s."""
    validate_m10_moe_activation_legality(plan)
    routing = RoutingPolicy() if routing is None else routing
    pre_sp_tokens, tokens = tokens, (sp_tokens if sp_tokens is not None else tokens)
    exchange = caller is None or caller.exchange
    reduce_after_join = reduce_after_join or (caller is not None and caller.reduce_after_join)
    hidden, parallel_dense = model.hidden_size, has_parallel_dense_moe(plan) and tokens > 0
    if parallel_dense:
        router_plan = replace(plan, router_dtype=model.activation_dtype, router_output_dtype="fp32")
    else:
        eff_router_in, eff_router_out = resolve_router_dtypes(plan, model)
        router_plan = replace(plan, router_dtype=eff_router_in, router_output_dtype=eff_router_out)
    token_partition = select_token_partition(runtime, parallel=parallel, plan=router_plan, model=model, tokens=tokens, sequence_plan=sequence_plan, reduce_after_join=reduce_after_join)
    full_tokens, latent = tokens, (plan.expert_latent_size or hidden)
    expert_width = math.ceil(plan.moe_intermediate_size / parallel.etp)
    transport = moe_transport_config.select(runtime, layer_scope=plan.scope)
    if transport is not None:
        if (runtime.moe_recipe if runtime is not None else "alltoall") not in {"alltoall", "tp_join_reduce"}:
            raise ModelingError("moe_transport_requires_alltoall_recipe")
        moe_transport_config.validate_contract(model, plan, transport)
    overlap_shared, effective_fused_level = _resolve_alltoall_moe_route(model, parallel, runtime, overlap_shared=overlap_shared)
    group_tokens = global_tokens if global_tokens is not None else pre_sp_tokens
    if (mode in {"draft", "draft_prefill"} and parallel.ep > 1 and exchange and caller is None and token_partition is None
            and routing_realization is None and type(routing) is RoutingPolicy and group_tokens
            and plan.num_experts >= parallel.ep and plan.num_experts % parallel.ep == 0):
        owners = tuple(t % parallel.ep for t in range(group_tokens))
        topk = tuple(tuple((t * plan.top_k + c) % plan.num_experts for c in range(plan.top_k)) for t in range(group_tokens))
        placement = tuple((e % parallel.ep, e // parallel.ep) for e in range(plan.num_experts))
        counts, banks, peers, _rr, _sr = _explicit_ledger(topk, placement, owners, plan.num_experts, plan.top_k)
        routing_realization = ExplicitTokenRouting(plan.scope, plan.index, mode, group_tokens, topk, placement, owners, counts, banks, peers, representative_rank=ep_owner or 0)
    (realized, local_rows, active, routing_metadata, partitions, local_experts, local_ep_rank, receive_rows,
     runtime_routing, has_slots, _balanced, destination_rows, routing_valid_tokens) = _route_expert_rows(
        plan, model, parallel, runtime, routing, routing_realization, caller=caller, token_partition=token_partition,
        sequence_plan=sequence_plan, group_tokens=group_tokens, ep_owner=ep_owner, price_owner=price_owner,
    )
    branch_nodes: list[LogicalOpNode] = []
    dense_norm: LogicalOpNode | None = None
    router_input: str | None = None
    orig_deps = deps
    moe_only_sp = sequence_plan is not None and not sequence_plan.stage_entry_active and token_partition is None and caller is None and tokens > 0
    pre_router_sp = moe_only_sp and not plan.num_shared_experts and not parallel_dense and not router_plan.router_dtype
    if parallel_dense:
        residual_input = pre_ffn_residual or deps
        dense_tuple, dense_output = dense_logical(
            prefix=prefix + ".shared", plan=replace(plan, intermediate_size=plan.shared_intermediate_size),
            deps=deps, stage=stage, requests=requests, tokens=tokens, model=model, parallel=parallel,
            mode=mode, category="shared_expert", runtime=runtime,
        )
        branch_nodes = list(dense_tuple)
        norm_args: _NormInputs = {"stage": stage, "layer": plan.index, "requests": requests, "tokens": tokens, "width": hidden, "model": model, "mode": mode}
        dense_norm = norm_logical(name=prefix + ".post_dense_norm", deps=(dense_output,), **norm_args)
        experts_norm = norm_logical(name=prefix + ".pre_experts_norm", deps=(residual_input,), **norm_args)
        router_norm_node = norm_logical(name=prefix + ".router_norm", deps=(residual_input,), **norm_args)
        router_nodes = sandwich_router_input_logical(prefix=prefix, normalized=router_norm_node)
        branch_nodes.extend((dense_norm, experts_norm, *router_nodes))
        deps, router_input = experts_norm.op_id, router_nodes[-1].op_id
    elif pre_router_sp:
        assert sequence_plan is not None
        sp_shard = input_shard_logical(
            plan=sequence_plan, op_id=prefix + ".moe_sp_shard", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, phase=mode, width=hidden, dtype=model.activation_dtype, clone_aligned=False,
        )
        branch_nodes.append(sp_shard)
        deps, tokens = sp_shard.op_id, sequence_plan.tokens_local
    (nodes, packing, last, tokens, weight_dtype, weight_bytes, weights_producer, exchange_options, exchange_factor,
     source_traffic, payload_tokens, transport_rows, transport_histogram_gather) = _pack_routed_inputs_logical(
        prefix=prefix, plan=router_plan, stage=stage, requests=requests, model=model, parallel=parallel, mode=mode,
        runtime=runtime, deps=deps, tokens=tokens, full_tokens=full_tokens, hidden=hidden, latent=latent,
        transport=transport, token_partition=token_partition, sequence_plan=sequence_plan, routing_realization=realized,
        local_rows=local_rows, partitions=partitions, caller=caller, ep_owner=ep_owner, tp_lane=tp_lane,
        router_input=router_input, post_router_sp=(moe_only_sp and not pre_router_sp),
    )
    nodes = branch_nodes + nodes
    mc2_mask_pad_id = None
    if parallel.ep > 1 and (transport is not None or exchange) and sequence_plan is not None and sequence_plan.mc2_active_mask_active:
        mask_pad = emit_mc2_mask_pad_logical(plan=sequence_plan, op_id=prefix + ".mc2_mask_pad", deps=(orig_deps,), stage=stage, layer=plan.index, requests=requests, phase=mode)
        if mask_pad is not None:
            nodes.append(mask_pad)
            mc2_mask_pad_id = mask_pad.op_id
    selection_tokens = max((int(r) for r in source_rows_by_replica or ()), default=int(tokens)) * (max(1, int(sequence_plan.tp)) if sequence_plan is not None else 1)
    selection_features = (
        MoeSelectionFeatures(tuple(JsonField.snapshot(k, project_json(v)) for k, v in features.declarations), features.graph_buckets, features.tp)
        if isinstance(features, FeatureConfig) else features
    )
    selected = select_moe_comm(runtime, selection_features, tokens=selection_tokens, top_k=plan.top_k, experts=plan.num_experts, ep=parallel.ep, phase=mode)
    if selected is not None and runtime is not None:
        selected = with_effective_moe_protocol(selected, runtime=runtime, fused_level=effective_fused_level, tokens=selection_tokens, phase=mode)
    staged_mc2 = selected is not None and selected["kind"] == ARCH22_PROTOCOL and not selected.get("fused_mc2_level") and not effective_fused_level
    (packing, last, transport_scale, transport_payload, transport_quantized, dispatch_overlap_id, dispatch_source,
     gate_row_cut, absorbed_routing, dispatch_quant_meta, combine_quant_meta, combine_row_bytes,
     combine_exchange_bytes, collective_meta, _mask_pad_consumed, default_reorder_id) = _dispatch_routed_inputs_logical(
        nodes, packing, last, prefix=prefix, plan=plan, stage=stage, requests=requests, model=model, parallel=parallel,
        mode=mode, runtime=runtime, transport=transport, transport_rows=transport_rows,
        transport_histogram_gather=transport_histogram_gather, latent=latent, tokens=tokens, payload_tokens=payload_tokens,
        partitions=partitions, routing_realization=realized, source_traffic=source_traffic, exchange=exchange,
        exchange_options=exchange_options, exchange_factor=exchange_factor, local_rows=local_rows, receive_rows=receive_rows,
        mc2_mask_pad_id=mc2_mask_pad_id, token_partition=token_partition, native_protocol=selected,
    )
    cap_rows = _unfused_activation_capacity_rows(
        selected=selected, staged_mc2=staged_mc2, plan=plan, dispatch_quant_meta=dispatch_quant_meta,
        transport=transport, tokens=tokens, partitions=partitions, ep=parallel.ep, local_rows=local_rows,
    )
    last, down_mid_id, down_column_split = _run_routed_experts_logical(
        nodes, last, prefix=prefix, plan=plan, stage=stage, requests=requests, model=model, parallel=parallel, mode=mode,
        runtime=runtime, local_rows=local_rows, active=active, expert_width=expert_width, latent=latent,
        local_experts=local_experts, local_ep_rank=local_ep_rank, routing_realization=realized,
        routing_metadata=routing_metadata, routing_valid_tokens=routing_valid_tokens,
        transport=transport, transport_scale=transport_scale, transport_payload=transport_payload,
        transport_quantized=transport_quantized, dispatch_quant_meta=dispatch_quant_meta, absorbed_routing=absorbed_routing,
        dispatch_overlap_id=dispatch_overlap_id, dispatch_source=dispatch_source, gate_row_cut=gate_row_cut,
        exchange_options=exchange_options, token_partition=token_partition, caller=caller,
        reduce_after_join=reduce_after_join, exchange=exchange, activation_capacity_rows=cap_rows,
    )
    last, tokens, routed_tokens = _combine_routed_outputs_logical(
        nodes, packing, last, prefix=prefix, plan=plan, stage=stage, requests=requests, model=model, parallel=parallel,
        mode=mode, exchange=exchange, transport=transport, transport_rows=transport_rows, transport_payload=transport_payload,
        latent=latent, hidden=hidden, tokens=tokens, partitions=partitions, combine_exchange_bytes=combine_exchange_bytes,
        collective_meta=collective_meta, combine_quant_meta=combine_quant_meta, source_traffic=source_traffic,
        combine_row_bytes=combine_row_bytes, exchange_factor=exchange_factor, exchange_options=exchange_options,
        down_mid_id=down_mid_id, dispatch_overlap_id=dispatch_overlap_id, weights_producer=weights_producer,
        weight_dtype=weight_dtype, weight_bytes=weight_bytes, routing_realization=realized, local_rows=local_rows,
        caller=caller, token_partition=token_partition, full_tokens=full_tokens, receive_rows=receive_rows,
        down_column_split=down_column_split, default_reorder_id=default_reorder_id,
    )
    if moe_only_sp:
        assert sequence_plan is not None
        sp_gather = allgather_logical(
            plan=sequence_plan, op_id=prefix + ".moe_sp_gather", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, phase=mode, width=hidden, dtype=model.activation_dtype,
        )
        sp_gathered: tuple[LogicalOpNode, ...] = (
            (sp_gather,) if pre_sp_tokens >= sequence_plan.tokens_global else (
                sp_gather,
                output_trim_logical(
                    plan=replace(sequence_plan, input_rows=pre_sp_tokens), op_id=prefix + ".moe_sp_trim",
                    deps=(sp_gather.op_id,), stage=stage, layer=plan.index, requests=requests,
                    phase=mode, width=hidden, dtype=model.activation_dtype,
                ),
            )
        )
        nodes.extend(sp_gathered)
        last, tokens = sp_gathered[-1].op_id, pre_sp_tokens
    last = _join_routed_and_shared_logical(
        nodes, last, prefix=prefix, plan=replace(plan, num_shared_experts=0) if parallel_dense else plan,
        stage=stage, requests=requests, model=model, parallel=parallel, mode=mode, runtime=runtime,
        deps=orig_deps, tokens=tokens, hidden=hidden,
        sequence_plan=(sequence_plan if (sequence_plan and sequence_plan.stage_entry_active) else None),
        overlap_shared=overlap_shared, reduce_after_join=reduce_after_join, caller=caller,
    )
    if has_slots and runtime is not None and int(plan.num_experts) > 0 and routed_tokens > 0:
        slot_barrier: bool | str = ("rank" if (ep_owner is not None and bool(parallel.ep_spans_dp)) else True) if (price_owner is None and realized is None) else False
        nodes = list(bind_expert_slots_logical(
            nodes,
            model=model, plan=plan, parallel=parallel, routing=routing, runtime_routing=runtime_routing,
            routing_realization=_slot_realization(realized), group_tokens=group_tokens, expert_width=expert_width,
            latent=latent, barrier=slot_barrier,
        ))
        nodes = _rescale_ep_alltoall_slot_weights_logical(nodes)
    if overlap_shared:
        nodes = list(reorder_overlapped_shared_logical(nodes, staged_prefix=prefix if staged_mc2 else ""))
    if selected is not None and runtime is not None:
        nodes = list(_lower_native_moe_logical(
            nodes,
            selected=selected, runtime=runtime, prefix=prefix, tokens=routed_tokens, top_k=plan.top_k,
            width=latent, experts=plan.num_experts, ep=parallel.ep, source_partitions=partitions,
            received_assignments=local_rows, dtype=model.activation_dtype, source_routing=source_traffic,
            valid_tokens=payload_tokens, source_rows_by_replica=source_rows_by_replica, destination_rows_by_rank=destination_rows,
        ))
        for index, node in enumerate(nodes):
            kind = node.execution.lowering.native_kind
            if kind.present and kind.value.value == "MoeDistributeDispatchV3" and not node.ports.output_shape.present:
                nodes[index] = replace(node, ports=replace(node.ports, output_shape=Slot.of((_ceil_rows(local_rows), latent))))
        nodes = _sync_unfused_activation_to_producer_logical(
            nodes, prefix=prefix, plan=plan, model=model, stage=stage, requests=requests, mode=mode,
            expert_width=expert_width,
        )
    nodes, last = _absorb_redundant_mc2_unpack_logical(nodes, last, prefix=prefix, runtime=runtime, parallel=parallel, transport=transport, caller=caller)
    if dense_norm is not None:
        expert_norm = norm_logical(
            name=prefix + ".post_experts_norm", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, tokens=full_tokens, width=hidden, model=model, mode=mode,
        )
        joined = _vector_node_logical(
            op_id=prefix + ".join", deps=(dense_norm.op_id, expert_norm.op_id), stage=stage, layer=plan.index,
            requests=requests, phase=mode, family="add", dtype=model.activation_dtype, shape=(full_tokens, hidden),
            execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("shared_join"))),
        )
        nodes.extend((expert_norm, joined))
        last = joined.op_id
    return tuple(nodes), last


def _combine_bound_to_mc2_logical(combine: LogicalOpNode) -> bool:
    """True when a combine SSA node is explicitly bound to MoeDistributeCombine."""
    low = combine.execution.lowering
    cands = (*(k.value for k in low.native_kinds), low.native_kind.value.value if low.native_kind.present else "", low.kernel.value.value if low.kernel.present else "")
    return any("MoeDistributeCombine" in c for c in cands)


def _absorb_redundant_mc2_unpack_logical(
    nodes: list[LogicalOpNode], last: str, *, prefix: str, runtime: Software | None,
    parallel: ParallelSpec, transport: moe_transport_config.Transport | None, caller: LocalExpertReduce | None,
) -> tuple[list[LogicalOpNode], str]:
    """Omit trailing route_unpack when MC2 combine returns weighted unpermuted output in SSA."""
    if parallel.ep <= 1 or transport is not None:
        return nodes, last
    by_id = {n.op_id: n for n in nodes}
    combine, unpack = by_id.get(prefix + ".combine"), by_id.get(prefix + ".unpack")
    if combine is None or unpack is None or unpack.execution.moe.ffn_role != Slot.of("route_unpack"):
        return nodes, last
    comm_mode = runtime.sharding_overrides.moe_comm_mode.strip().lower() if runtime is not None else ""
    if not (_combine_bound_to_mc2_logical(combine) or (caller is None and ((runtime is not None and runtime.moe_recipe == "mc2") or comm_mode == "mc2"))):
        return nodes, last
    pack_id = prefix + ".pack"
    merged_deps = _dedup_strs((*combine.data_deps, *(d for d in unpack.data_deps if d not in {combine.op_id, pack_id})))
    fused = replace(
        combine.execution, moe=replace(combine.execution.moe, moe_transport_kind=Slot.of("mc2")),
        fusion=replace(combine.execution.fusion, semantic_effects=("moe_fused_combine", "moe_reverse_transport", "moe_weighted_unpermute")),
    )
    merged_combine = replace(combine, data_deps=merged_deps, execution=fused)
    rebuilt: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id == unpack.op_id:
            continue
        if node.op_id == combine.op_id:
            rebuilt.append(merged_combine)
        elif unpack.op_id in node.data_deps:
            rebuilt.append(replace(node, data_deps=tuple(combine.op_id if d == unpack.op_id else d for d in node.data_deps)))
        else:
            rebuilt.append(node)
    return rebuilt, (combine.op_id if last == unpack.op_id else last)


def _resolve_tp_lane(*, tp: int, tp_lane: int | None = None, ep_owner: int | None = None, parallel: ParallelSpec | None = None) -> int:
    if tp <= 0:
        return 0
    if tp_lane is not None:
        return int(tp_lane) % tp
    if ep_owner is None:
        return 0
    if parallel is not None and parallel.rank_table.present:
        lanes = {int(g[int(ep_owner)]) % tp for g in parallel.rank_table.value if 0 <= int(ep_owner) < len(g)}
        if len(lanes) == 1:
            return next(iter(lanes))
    return int(ep_owner) % tp


def source_issuance(
    *, routing_realization: _Realization | None, token_partition: _TokenPartition | None,
    sequence_plan: SequenceParallelPlan | None, plan: LayerPlan, tokens: int, full_tokens: int,
    ep_owner: int | None = None, tp_lane: int | None = None, parallel: ParallelSpec | None = None,
) -> tuple[_SourceTraffic | None, int]:
    """Declared source-traffic view and the rows this owner really issues."""
    source_traffic: _SourceTraffic | None = None
    if isinstance(routing_realization, SourceForceEplb) or (isinstance(routing_realization, ExplicitTokenRouting) and routing_realization.basis == "explicit_token_routing_integer"):
        source_traffic = routing_realization
    elif token_partition and token_partition.allocated_rows != full_tokens:
        source_traffic = token_partition.expected_traffic(plan.top_k)
    if sequence_plan is not None and sum(sequence_plan.valid_per_tp) == 0:
        issued = 0
    elif token_partition is not None:
        issued = token_partition.valid_per_rank[_resolve_tp_lane(tp=token_partition.tp, tp_lane=tp_lane, ep_owner=ep_owner, parallel=parallel)]
    elif source_traffic is not None:
        issued = source_traffic.valid_local_tokens
    elif (sequence_plan is not None and sequence_plan.padding == "right_to_tp" and routing_realization is None
          and sequence_plan.valid_per_tp and 0 < sequence_plan.valid_global < sequence_plan.tokens_global):
        issued = sequence_plan.valid_per_tp[_resolve_tp_lane(tp=sequence_plan.tp, tp_lane=tp_lane, ep_owner=ep_owner, parallel=parallel)]
    else:
        issued = tokens
    return source_traffic, issued


def reorder_overlapped_shared_logical(nodes: Sequence[LogicalOpNode], *, staged_prefix: str = "") -> tuple[LogicalOpNode, ...]:
    """Place shared SSA nodes at the routed milestones exposed by staged MC2."""
    node_list = list(nodes)
    shared_nodes = [n for n in node_list if n.stream == "shared_stream"]
    if not shared_nodes:
        return tuple(node_list)
    routed = [n for n in node_list if n.stream != "shared_stream"]
    shared_ids = {n.op_id for n in shared_nodes}
    shared_ext_deps = {d for n in shared_nodes for d in n.data_deps if d not in shared_ids}
    first_consumer = next((i for i, n in enumerate(routed) if any(d in shared_ids for d in n.data_deps)), len(routed))
    last_producer = max((i for i, n in enumerate(routed) if n.op_id in shared_ext_deps), default=-1)
    if last_producer >= first_consumer:
        return tuple(node_list)
    dispatch_index = next((i for i, n in enumerate(routed) if n.execution.moe.ffn_role == Slot.of("expert_dispatch") or n.semantic_kind == "alltoall"), len(routed))
    insert_index = max(last_producer + 1, min(dispatch_index, first_consumer))
    if not staged_prefix:
        return tuple(routed[:insert_index] + shared_nodes + routed[insert_index:])
    routed_indices = {n.op_id: i for i, n in enumerate(routed)}
    prefix = staged_prefix + "."
    gate, down = prefix + "shared.gate_up", prefix + "shared.down"
    milestones = {gate: prefix + "router", down: prefix + "expert_down"}
    ordered: list[LogicalOpNode] = []
    cursor = 0
    for node in shared_nodes:
        milestone = milestones.get(node.op_id) or (prefix + "expert_act" if gate in node.data_deps else None)
        index = routed_indices.get(milestone) if milestone is not None else None
        if milestone is not None and index is not None and index < first_consumer:
            insert_index = max(insert_index, index + 1)
            if milestone not in _node_control_order(node):
                node = replace(
                    node, control_deps=_dedup_strs((*node.control_deps, milestone)),
                    ports=replace(node.ports, control_edges=Slot.of((*node.ports.control_edges.value_or(()), ControlEdgeRecord(NodeId(milestone))))),
                )
        ordered.extend(routed[cursor:insert_index])
        ordered.append(node)
        cursor = insert_index
    ordered.extend(routed[cursor:])
    return tuple(ordered)


def _partition_explicit_token_routing(realization: ExplicitTokenRouting, count: int) -> tuple[ExplicitTokenRouting, ...]:
    """Split an ``ExplicitTokenRouting`` into ``count`` disjoint per-chunk slices."""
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
    ep, num_experts = len(realization.peer_assignments), len(realization.expert_rows)
    bank_widths = tuple(len(row) for row in realization.rank_expert_rows)
    has_req_ids, has_qpos = len(realization.request_ids) == realization.tokens, len(realization.query_positions) == realization.tokens
    chunks_out = []
    for raw_idxs in chunk_indices:
        idxs = sorted(raw_idxs)
        chunk_topk = tuple(realization.topk_ids[i] for i in idxs)
        chunk_owners = tuple(realization.source_owners[i] for i in idxs)
        expert_rows = [0] * num_experts
        rank_expert_rows = [[0] * w for w in bank_widths]
        peer_assignments = [[0] * ep for _ in range(ep)]
        for src, experts in zip(chunk_owners, chunk_topk, strict=True):
            for expert in experts:
                expert_rows[expert] += 1
                dst, bank = realization.expert_placement[expert]
                rank_expert_rows[dst][bank] += 1
                peer_assignments[src][dst] += 1
        chunks_out.append(replace(
            realization, tokens=len(idxs), topk_ids=chunk_topk, source_owners=chunk_owners,
            expert_rows=tuple(expert_rows), rank_expert_rows=tuple(tuple(r) for r in rank_expert_rows),
            peer_assignments=tuple(tuple(r) for r in peer_assignments),
            request_ids=(tuple(realization.request_ids[i] for i in idxs) if has_req_ids else realization.request_ids),
            query_positions=(tuple(realization.query_positions[i] for i in idxs) if has_qpos else realization.query_positions),
        ))
    return tuple(chunks_out)


def _partition_mc2_routing_realization(realization: _RoutingLedger | None, count: int) -> tuple[_RoutingLedger | None, ...]:
    """Partition an explicit routing realization across ``count`` MC2 chunks."""
    if realization is None or count <= 1:
        return (realization,) * count
    if isinstance(realization, ExplicitTokenRouting) and realization.basis == "explicit_token_routing_integer":
        return _partition_explicit_token_routing(realization, count)
    if isinstance(realization, RoutingRealization) and (topk_ids := realization.topk_ids) is not None:
        num_experts, total, chunks_out, offset = len(realization.expert_rows), len(topk_ids), [], 0
        for idx in range(count):
            take = total // count + int(idx < total % count)
            part_topk = tuple(topk_ids[offset:offset + take])
            offset += take
            counts = [0] * num_experts
            for experts in part_topk:
                for expert in experts:
                    counts[expert] += 1
            chunks_out.append(replace(realization, tokens=len(part_topk), expert_rows=tuple(counts), topk_ids=part_topk))
        return tuple(chunks_out)
    raise ModelingError("mc2_chunking_requires_explicit_token_routing_realization")


def tp_join_reduce_logical(
    *, chunks: int = DEFAULT_MC2_CHUNKS, caller: LocalExpertReduce | None = None,
    **kwargs: Unpack[_MoeInvocation],
) -> _LogicalFfnResult:
    """Reduce TP-sharded expert and shared outputs together after linear combine in pure SSA."""
    del chunks
    plan, parallel, model = kwargs["plan"], kwargs["parallel"], kwargs["model"]
    if parallel.ep != 1 or parallel.dp != 1 or parallel.cp != 1 or parallel.pcp < 1 or parallel.pp < 1:
        raise ModelingError("tp_join_reduce_requires_tp_only_non_sequence_parallel")
    if plan.expert_latent_size not in (0, None, model.hidden_size):
        raise ModelingError("tp_join_reduce_cannot_defer_across_routed_output_transform")
    if "reduce_after_join" in kwargs:
        raise TypeError("alltoall() got multiple values for keyword argument 'reduce_after_join'")
    kwargs["reduce_after_join"] = True
    return alltoall_logical(caller=caller, **kwargs)


def chunked_mc2_logical(
    *, prefix: str, tokens: int, global_tokens: int | None = None, chunks: int = DEFAULT_MC2_CHUNKS,
    caller: LocalExpertReduce | None = None, **kwargs: Unpack[_MoeContext],
) -> _LogicalFfnResult:
    """Emit finite dispatch/compute/combine chunks with ordered streams natively in SSA."""
    group = tokens if global_tokens is None else global_tokens
    count = min(chunks, max(1, group))
    realization = kwargs.get("routing_realization")
    has_explicit_source = isinstance(realization, ExplicitTokenRouting) and realization.basis == "explicit_token_routing_integer"
    if global_tokens is not None and not has_explicit_source and (tokens % count or group % count):
        raise ModelingError("mc2_cross_dp_tails_require_per_source_chunk_partitions")
    chunk_realizations = _partition_mc2_routing_realization(realization, count)
    nodes: list[LogicalOpNode] = []
    completions: list[str] = []
    for index in range(count):
        local = tokens // count + int(index < tokens % count)
        chunk_realization = chunk_realizations[index]
        global_local = (
            chunk_realization.tokens if has_explicit_source and isinstance(chunk_realization, ExplicitTokenRouting)
            else group // count + int(index < group % count)
        )
        chunk_kwargs = kwargs.copy()
        chunk_kwargs["routing_realization"] = chunk_realization
        part, last = alltoall_logical(prefix=f"{prefix}.chunk{index}", tokens=local, global_tokens=global_local, caller=caller, **chunk_kwargs)
        phase = "prepare"
        for node in part:
            role = node.execution.moe.ffn_role.text_or("")
            if role == "expert_dispatch":
                phase = "dispatch"
            elif node.semantic_kind == "grouped_gemm":
                phase = "experts"
            elif role == "expert_combine":
                phase = "combine"
            elif role == "route_unpack":
                phase = "finish"
            nodes.append(replace(node, stream=node.stream if node.stream == "shared_stream" else f"mc2:{phase}"))
        completions.append(last)
    joined = LogicalOpNode(
        op_id=prefix + ".chunks_complete", semantic_kind="barrier", layer_idx=kwargs["plan"].index,
        role=_logical_role(kwargs["mode"]), logical_inputs=(),
        logical_outputs=(TensorSpec("output", (tokens, kwargs["model"].hidden_size), DTypeCode.BF16, 0),),
        data_deps=tuple(completions), control_deps=(), quant_role="barrier",
        stage=kwargs["stage"], requests=kwargs["requests"],
    )
    nodes.append(joined)
    return tuple(nodes), joined.op_id


def local_expert_reduce_recipe_logical(
    *, chunks: int = DEFAULT_MC2_CHUNKS, caller: LocalExpertReduce | None = None,
    **kwargs: Unpack[_MoeInvocation],
) -> _LogicalFfnResult:
    """Lower local-expert-reduce MoE recipe natively onto SSA ``LogicalOpNode``s."""
    del chunks, caller
    realization = kwargs.get("routing_realization")
    if realization is not None and not isinstance(realization, _RoutingLedger):
        raise ModelingError("local_expert_reduce_requires_declared_integer_ledger")
    policy: LocalExpertReduce = select_local_expert_reduce(
        kwargs.get("runtime"), kwargs["plan"], kwargs["parallel"], kwargs["model"], kwargs["tokens"],
        global_tokens=kwargs.get("global_tokens"), sequence_plan=kwargs.get("sequence_plan"),
        routing_realization=realization,
    )
    nodes, last = alltoall_logical(caller=policy, **kwargs)
    if policy.slot_plan is None or not policy.allocated_rows:
        return nodes, last
    packing_id = kwargs["prefix"] + ".pack"
    for index, packing in enumerate(nodes):
        if packing.op_id != packing_id:
            continue
        remap, record = eplb_overhead_ops_logical(
            packing, assignments=policy.allocated_rows, local_slots=policy.local_bank,
            slot_count=sum(map(len, policy.slot_plan.expert_ids_by_rank)),
        )
        dependencies = _dedup_strs((*packing.data_deps, remap.op_id))
        updated_pack = replace(
            packing, data_deps=dependencies,
            ports=replace(packing.ports, topk_ids_producer=Slot.of(NodeId(remap.op_id))),
        )
        return (*nodes[:index], remap, updated_pack, record, *nodes[index + 1:]), last
    raise ModelingError("eplb_local_expert_reduce_missing_pack")


def moe_logical(
    *, moe_recipe: str = "alltoall", mc2_chunks: int = DEFAULT_MC2_CHUNKS,
    caller: LocalExpertReduce | None = None, **kwargs: Unpack[_MoeInvocation],
) -> _LogicalFfnResult:
    """Dispatch an MoE recipe natively onto pure SSA ``LogicalOpNode`` builders."""
    match moe_recipe:
        case "alltoall":
            return alltoall_logical(caller=caller, **kwargs)
        case "mc2":
            return chunked_mc2_logical(chunks=mc2_chunks, caller=caller, **kwargs)
        case "tp_join_reduce":
            return tp_join_reduce_logical(chunks=mc2_chunks, caller=caller, **kwargs)
        case "local_expert_reduce":
            return local_expert_reduce_recipe_logical(chunks=mc2_chunks, caller=caller, **kwargs)
        case _:
            raise KeyError(moe_recipe)


MOE_RECIPES = MappingProxyType({
    "alltoall": alltoall_logical,
    "mc2": chunked_mc2_logical,
    "tp_join_reduce": tp_join_reduce_logical,
    "local_expert_reduce": local_expert_reduce_recipe_logical,
})

FFN_BUILDERS = MappingProxyType({"dense": dense_logical, "moe": moe_logical})
