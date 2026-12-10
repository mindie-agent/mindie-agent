# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile frontend graph occurrences into hub IR.

[Role] Project logical values and scheduling edges into executable kernel plans.
[Invariants] Preserve graph lineage and validate kernel ABI signatures.
[Timeouts & Locks] No blocking operations or locks in lowering.
[Side-Effect Policy] Read graph and ABI inputs and construct new IR records.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate
from math import ceil, isfinite, prod, sqrt
from types import MappingProxyType
from typing import Literal, Protocol, TypeGuard, TypeVar

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE_BF16,
    DISPATCH_FFN_COMBINE_BF16_KERNEL,
)
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.cache_format import C8_MLA_SCALE_DTYPE, C8_MLA_SCALE_GROUP
from mindie_agent.sim.catalog.draft import draft_quant
from mindie_agent.sim.catalog.draft_spec import optional_draft_spec
from mindie_agent.sim.catalog.obligation_deriver import (
    bind_implicit_weight_scale_declaration,
    derive_subgraph_demand_ledger,
)
from mindie_agent.sim.catalog.ops import gemm_op
from mindie_agent.sim.catalog.quant import apply_layer_quant_override
from mindie_agent.sim.catalog.subgraph_obligations import (
    freeze_pre_contraction_demand,
    project_frozen_subgraph_demand,
    source_output_address_runs,
)
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.hub.abi_resolver import (
    _OFFLOAD_EXCHANGE,
    _OFFLOAD_GATHER,
    _OFFLOAD_SPARSE_KV,
    _OFFLOAD_SPARSE_MOE,
    _RECURRENT_ABIS,
    _SWAP_BLOCKS,
    DCCI_AFTER_KERNEL_END,
    NEG_ABI_ID,
    SUPERKERNEL_FAMILY,
    SourceLogicalAbi,
    SuperKernelAbiBinding,
    _binding_for,
    _release,
    grouped_swiglu_abi,
    resolve_abi_registry,
    superkernel_capability_gap,
    superkernel_dcci_floor,
)
from mindie_agent.sim.hub.graph_rewrite import (
    CAST_ABSORBING_ABIS,
    HC_RECIPES,
    QKV_AFFINE_ABIS,
    AffineRankRewrite,
    affine_leaf_spec,
    affine_parent_id,
    affine_transfer_demands,
    bind_affine_transfer,
    bind_mc2_call,
    contraction_features,
    executable_edges,
    has_affine_ports,
    hc_physical_inputs,
    hc_query_ports,
    materialize_affine_op,
    native_hc_iterations,
    prepare_affine_ports,
    rewrite_hyper_connections,
    seal_affine_inputs,
    text_gated_admitted,
    validate_affine_contraction,
)
from mindie_agent.sim.hub.graph_rewrite import (
    bound_operand as _bound_operand,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import (
    AbsorbedByFusedKernelWitness,
    AffineTransfer,
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    ExplicitCapabilityGap,
    LegalizationVerdict,
    MaterializeGlueOpWitness,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    CacheDtypeBinding,
    CanonicalValueEncoder,
    DTypeCode,
    HcclOpExpansionMode,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    RuntimeEnvSemantics,
    ValidatedDomainId,
    domain_id_text,
    parse_dtype_code,
    parse_optional_dtype_code,
)
from mindie_agent.sim.ir.conservation import (
    NodeId,
    PortName,
    PublishedExitObligation,
    VerifiedLogicalProgram,
)
from mindie_agent.sim.ir.domain_types import (
    AxisName,
    DTypeFlops,
    HostDmaRateEntry,
    KernelId,
    ResourceKey,
    SymbolName,
)
from mindie_agent.sim.ir.feature_plan import (
    AbiPinBinding,
    DiffusionFeatureConfig,
    ResolvedFeaturePlan,
    StepPhase,
)
from mindie_agent.sim.ir.hub_contracts import (
    AbiCapabilityResolver,
    CannAbiSnapshot,
    LayerQuantBinding,
    StackBindingPolicy,
    canonical_sha256,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CacheTransferContract,
    RoutingRealizationContract,
    ScalePlane,
    ScalePlaneKind,
    SpeculativeStepContract,
    StorageFormat,
    StreamDomain,
    StreamEventHandle,
    StreamOverlapContract,
    StreamWaitHandle,
    TensorPortContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import (
    GENERIC_ELEMENTWISE_FAMILIES,
    ROTARY_COEFFICIENT_PORTS,
    ROTARY_PARTIAL_ABI,
    ROTARY_PRECOMPUTE_ABI,
    VECTOR_NORM_VARIANTS,
    AicpuCommKernelSpec,
    AttentionKernelSpec,
    AttnResParams,
    CacheCommitKernelSpec,
    CausalConvParams,
    CollectiveKernelSpec,
    ContextParallelParams,
    DiffusionBlockParams,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    DiffusionSparseAttnParams,
    EngramGateParams,
    GdnParams,
    GroupedMatrixParams,
    HyperConnKernelSpec,
    KdaParams,
    LeafKernelSpec,
    MatrixKernelSpec,
    MhcParams,
    MlaParams,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    MxQuantEpilogueParams,
    PagedAttentionParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
    RotaryParams,
    SparseIndexerKernelSpec,
    SpecializedVectorAbi,
    TextGatedResidualParams,
    VectorNormKernelSpec,
    VectorNormVariant,
    mx_quant_terms,
    resolve_vector_norm_variant,
    vector_cast,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalNodeKey,
    LogicalOpNode,
    LogicalRole,
    ParallelTopology,
    TensorSpec,
    call_exit_id,
    logical_boundary_sha256,
)
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    FusedExpertTransportGeometry,
    PeerTraffic,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    MoeTransportGeometry,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import parse_execution_phase, parse_kernel_family
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
    MatrixTilingDeclaration,
    Mc2MatrixDeclaration,
    Mc2RoutingDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
    TritonLaunchDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    AttentionSemantics,
    AuxiliaryModelSemantics,
    CastConversionSpec,
    CollectiveSemantics,
    ContextParallelSemantics,
    EmbeddingSemantics,
    ExpertLogitWeightLaw,
    GroupedTopkScoreSelector,
    HashTableIdSelector,
    LinearSemantics,
    LogicalRegionTransfer,
    MemoryPoolTier,
    MoeRoutingSemantics,
    MoeSelector,
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    PackedSubregionSpec,
    QuantPlaneSpec,
    RecurrentSemantics,
    RecurrentStatePlaneSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RotaryPositionalSemantics,
    RoundingMode,
    SaturationMode,
    SparseIndexerSemantics,
    SpeculationSamplingSemantics,
    TopkScoreSelector,
    TransferOffloadSemantics,
    TransferPlaneKind,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.physical_plan import (
    FUSED_MOE_IMPLEMENTATIONS,
    FloatingTransposePrecision,
    HcclCommGroup,
    OutputAddressRunBinding,
    PersistentBufferSpec,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    ReplayBurstPenalty,
    ReplayPhysicsRecord,
    ReplayPrefixIdentity,
    ReplayRequestView,
    ReplayScopeSpec,
    ReplaySsmBoundary,
    ReplayStars,
    SealedCapacityState,
    SealedDiePhysics,
    SealedExecutionEnvelope,
    SealedPlacementPhysics,
    SealedPrimitiveSupply,
    SealedRegionProgram,
    SealedRunnerSchedule,
    SealedRunnerTransfers,
    SemanticRegion,
    StructuralAliasWitness,
    abi_cube_work,
    abi_rotary_work,
    executable_port_bindings,
    parse_physical_storage_format,
    vector_semantic_work,
)
from mindie_agent.sim.ir.subgraph_conservation import (
    CUBE_WORK_KINDS,
    PrecisionTransition,
    SemanticWorkItem,
    SubgraphDemandEntry,
    SubgraphDemandLedger,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.collectives.ports import (
    host_dma_resources_for_dies,
    host_transfer_demand,
)
from mindie_agent.sim.prediction.execution.capture_barriers import capture_eligibility
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.feedforward import bind_moe_transport
from mindie_agent.sim.prediction.frontend import gdn_call_builders
from mindie_agent.sim.prediction.frontend.gated_activation import situ_vector_semantics
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import grouped_swiglu_candidate
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import grouped_situ_abi_query
from mindie_agent.sim.prediction.frontend.moe_router_builders import MX32_SCALE_GROUP
from mindie_agent.sim.prediction.frontend.native_norm_builders import rms_terms
from mindie_agent.sim.prediction.frontend.quant_indexer_builders import bind_indexer_v2_operands
from mindie_agent.sim.prediction.frontend.shared_expert_builders import (
    shared_gate_inputs,
    shared_swiglu_inputs,
    swiglu_boundary,
)
from mindie_agent.sim.prediction.frontend.sparse_offload_builders import KV_COPY_MIN_ENTRIES
from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution
from mindie_agent.sim.prediction.operators.attention.leaf import qfa_query_scale
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    resolve_aicpu_kernel_expansion,
)
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import (
    DEQUANT_SWIGLU_IMPLEMENTATIONS,
    GROUPED_SITU_IMPLEMENTATION,
    GROUPED_SWIGLU_IMPLEMENTATIONS,
)
from mindie_agent.sim.prediction.operators.mc2.leaf import (
    Mc2ProtocolDeclaration,
    native_mc2_quant_mode,
    native_peer_bytes,
)
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import _layer_rotary_dim
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS,
)
from mindie_agent.sim.prediction.operators.rotary.common import (
    ROTARY_MUL_ABI,
    combined_rotary_shape,
)
from mindie_agent.sim.prediction.operators.triton import (
    ALL_TRITON_IMPLEMENTATION_IDS,
    VECTOR_TRITON_KERNELS,
)
from mindie_agent.sim.prediction.operators.triton.profiles import (
    TritonLaunchGeometry,
    triton_program_for_op,
)
from mindie_agent.sim.prediction.program.implementation_audit import input_ports
from mindie_agent.sim.prediction.rewrite import RewrittenStep
from mindie_agent.sim.prediction.runtime.host_submission import (
    RunnerTransfers,
    requires_pre_replay_sync,
    submission_policy_for,
)
from mindie_agent.sim.prediction.spine import _extract_prepared_semantic_regions
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.values.rewrite import add_input_ports
from mindie_agent.sim.prediction.values.typed import (
    LoweringValue,
    index_selection_value,
    produced_values,
    typed_value,
)
from mindie_agent.sim.prediction.values.uses import consumer_index, producer_input_values
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.abi import (
    OPERAND_LAYOUTS,
    AbiQueryKey,
    OperandLayout,
    OperandPortSig,
    resolve_l1_backend_kind,
)
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import datapath_for_devices
from mindie_agent.sim.schema.device_input import MemoryAccessSpec, StarsSpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_wire import encode_json, literal_names
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, QuantSpec
from mindie_agent.sim.schema.operators import (
    OpSpec,
    TensorPrecisionABI,
    control_dependency_names,
    declared_control_order,
    input_port_entries,
    operator_choice,
)
from mindie_agent.sim.schema.stack import ManifestBinding
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.schema.workload import RecoverSsmBoundary, RequestView

_Edges = tuple[tuple[str, ...], tuple[str, ...]]
_Values = tuple[LoweringValue, ...]
_AbiPorts = tuple[OperandPortSig, ...]
_RankOpsById = Mapping[str, OpSpec]
_ValuesById = Mapping[str, _Values]


class PlanAbiResolver(AbiCapabilityResolver, Protocol):
    def resolve_abi(
        self, *, logical_op: LogicalOpNode, hw: ResolvedHardwareEnv, cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy, quant_binding: LayerQuantBinding, requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT, abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability: ...


def _ordered_edges(op: OpSpec, by_id: _RankOpsById) -> _Edges:
    controls = control_dependency_names(op, by_id)
    if op.execution.attention.cache_kind.text_or("") == "index_store":
        controls |= frozenset(
            dep for dep in op.deps if dep in by_id
            and by_id[dep].execution.attention.cache_kind.text_or("") == "index_scale_store"
        )
    data_aliases = {}
    if op.phase == "draft" and (op.family in {"rmsnorm", "add_rmsnorm"} or op.recipe == "residual_add"):
        for dep in op.deps:
            if (scatter := by_id.get(dep)) is not None and scatter.recipe == "draft_d2t_scatter":
                # Decoding the next EAGLE step waits for the vocabulary remap.
                # The recurrent feature is the selected hidden row feeding logits.
                source = scatter
                while len(source.deps) == 1:
                    parent = by_id.get(source.deps[0])
                    if parent is None:
                        break
                    if source.family == "logits":
                        data_aliases[dep] = parent.op_id
                        controls |= {dep}
                        break
                    source = parent
    # These unary KDA stages append stream waits after the source operand.
    if op.recipe in {"linear_beta_sigmoid", "linear_beta_cast",
                     "kda_decay_contiguous", "kda_beta_contiguous"}:
        explicit = {port["op"] for port in input_ports(op) if port.get("output")}
        controls |= frozenset(op.deps[1:]) - explicit
    if op.family == "rmsnorm" and op.op_id.endswith(".post_experts_norm"):
        # The sandwich norm reads the joined expert payload and waits for the branch norms.
        prefix = op.op_id.removesuffix(".post_experts_norm")
        explicit = {dep for dep, _ in input_port_entries(op.ports)}
        branch_norms = {f"{prefix}.pre_experts_norm", f"{prefix}.router_norm"}
        controls |= branch_norms.intersection(op.deps) - explicit
    order = (*op.deps, *declared_control_order(op.ports))
    data = (data_aliases.get(dep, dep) for dep in op.deps if dep not in controls or dep in data_aliases)
    return tuple(dict.fromkeys(data, True)), tuple(dict.fromkeys((dep for dep in order if dep in controls), True))


_AGMM_KINDS = frozenset({"all_gather_matmul", "mc2_all_gather_matmul"})
_MC2_MATRIX_KINDS = _AGMM_KINDS | {"matmul_reduce_scatter", "mc2_matmul_reduce_scatter"}
_DRAFT_CONTEXT_ROPE_RECIPES = frozenset({"draft_context_k_rope", "draft_context_kv_rope"})


_EMPTY_KERNEL_DECLARATIONS = KernelExecutionDeclarations()


def _produced(op: OpSpec, by_id: _RankOpsById) -> _Values:
    kernels = op.execution.kernels.value_or(_EMPTY_KERNEL_DECLARATIONS)
    topk = op.execution.attention.sel_topk.value_or(kernels.sel_topk.value_or(0))
    if kernels.indexer_kind.text_or("") == "qsa_lightning_indexer_v2" and topk:
        # Scoring describes dot-product geometry. The fused operator publishes indices.
        rows = round(op.mte3_bytes / (topk * dtype_bytes("int32")))
        op = replace(
            op, ports=replace(op.ports, output_shape=Slot.of((rows, topk))),
            quant=replace(op.quant, output_format=Slot.of("int32")),
        )
    if (op.recipe in {"quant_lightning_indexer", "index_quant_sparse_lightning"} and kernels.sparse_indexer.present
            and kernels.sparse_indexer.value.fused_topk and op.quant.selection_output_dtype == Slot.of(DTypeCode.INT32)
            and not op.ports.tensor_outputs):
        call = kernels.sparse_indexer.value
        op = replace(
            op, ports=replace(op.ports, output_shape=Slot.of((call.query_tokens, call.topk_items))),
            quant=replace(op.quant, output_format=Slot.of("int32")),
        )
    if op.family in _AGMM_KINDS and len(op.local_shape) == 3:
        # The absorbed gather declares its intermediate buffer, while the GEMM produces M x N.
        op = op.with_ports(replace(op.ports, output_shape=Slot.of((op.local_shape[0], op.local_shape[1]))))
    # Older allreduce emitters put wire volume in the shape field.
    if (op.family == "allreduce" and len(op.local_shape) == 1 and op.local_shape[0] == op.link_bytes
            and len(op.deps) == 1 and (source := by_id.get(op.deps[0])) is not None
            and source.family != "allreduce" and (values := produced_values(source))):
        shape = tuple(values[0]["logical_shape"])
        op = replace(op, local_shape=shape)
    if op.recipe in {"route_pack", "moe_init_routing_v3", "moe_init_routing"}:
        producer = op.ports.payload_producer
        source = by_id.get(producer.value.value) if producer.present else None
        if source is not None and (payload := produced_values(source)) and payload[0]["logical_shape"]:
            pointwise = op.execution.pointwise
            width = pointwise.hidden_size.value_or(payload[0]["logical_shape"][-1])
            op = op.with_execution(replace(op.execution, pointwise=replace(pointwise, hidden_size=Slot.of(width))))
    if op.recipe == "output_inverse_rotary" and len(op.deps) == 1 and not op.ports.native_tensor_view.present:
        source = by_id.get(op.deps[0])
        if source is not None and (values := produced_values(source)):
            op = op.with_ports(replace(op.ports, output_shape=Slot.of(tuple(values[0]["logical_shape"]))))
    if op.execution.recurrent.state_contract.text_or() == "state_publish" or not (op.dtype or op.mte3_bytes):
        return ()
    return produced_values(op)


def _tensors(values: _Values) -> tuple[TensorSpec, ...]:
    return tuple(TensorSpec(
        value["value_id"], tuple(value["logical_shape"]), parse_dtype_code(value["dtype"]), ceil(value["bytes"]),
    ) for value in values)


def _vision_input(name: str, dtype: str, shape: tuple[int, ...], *,
                  source: Slot[LoweringValue] = EMPTY_SLOT, layout: Slot[TensorLayout] = EMPTY_SLOT) -> LoweringValue:
    return {
        **typed_value(producer=source.value["producer"] if source.present else "", dtype=dtype, shape=shape,
                      output=source.value["output"] if source.present else name, role="input",
                      source="vision_operand", layout=layout.value if layout.present else None),
        "consumer_field": name,
    }


def _inputs(op: OpSpec, data_deps: tuple[str, ...], values: _ValuesById, by_id: _RankOpsById) -> _Values:
    op = replace(op, deps=data_deps)
    if op.recipe == "catalog_vision_pos_embed":
        rows, width = op.local_shape
        return (
            _vision_input("self", op.dtype, (op.execution.token_work.pos_embed_tokens.value_or(0), width)),
            _vision_input("indices", "int32", (rows,)),
        )
    if slice_shape := op.ports.vision_slice_shape.value_or(()):
        source, = (values[dep][0] for dep in data_deps)
        layout = TensorLayout.contiguous(source["logical_shape"])
        if op.recipe == "catalog_vision_qkv_slice":
            row, column = op.ports.vision_slice_start.value_or(())
            batch, length, heads, dim = slice_shape
            layout = layout.narrow(0, row, batch * length).narrow(1, column, heads * dim)
            view_layout = layout.reshape_view(slice_shape)
            if not view_layout.found:
                raise ModelingError(f"vision_qkv_slice_layout_invalid:{op.op_id}")
            layout = view_layout.value
        else:
            layout = layout.narrow(-1, 0, slice_shape[-1])
        return (_vision_input("src", source["dtype"], slice_shape, source=Slot.of(source), layout=Slot.of(layout)),)
    if width := _kernels(op).vision_bias_width.value_or(0):
        activation, = producer_input_values(op, values, op.dtype)
        return activation, _vision_input("bias", op.dtype, (width,))
    sparse_metadata = any(binding.port.value == "metadata" for binding in op.ports.input_bindings.value_or(()))
    if _kernels(op).paired_float_sfa.value_or(False) or _sparse_mla_prefill(op) or sparse_metadata:
        inputs = producer_input_values(op, values, op.dtype)
        bound: list[LoweringValue] = []
        for value in inputs:
            source_op = by_id.get(value["producer"])
            if (_abi_dtype(value["dtype"]) == "int32" and source_op is not None
                    and (source_op.family in {"indexer", "sparse_indexer", "topk"}
                         or source_op.recipe in {"index_topk", "sparse_index_remap", "candidate_merge"})):
                value = value.copy()
                value["consumer_field"] = "sparse_indices"
            elif sparse_metadata and source_op is not None and source_op.family in {"cache_store", "kv_cache_write"}:
                value = value.copy()
                value["consumer_field"] = "ori_kv"
            bound.append(value)
        return tuple(bound)
    if op.recipe == "candidate_blocks":
        selection, = data_deps
        value = index_selection_value(by_id[selection], values[selection][0])
        return producer_input_values(op, {selection: (value,)}, op.dtype)
    if op.recipe == "index_quant_sparse_lightning" and data_deps:
        query_id = data_deps[0]
        op = add_input_ports(op, (
            {"op": query_id, "output": "payload"},
            {"op": query_id, "output": "index_scales"},
        ))
    if (op.family == "cast" and len(data_deps) == 1 and data_deps[0] in values
            and not (op.ports.source_output.present or input_ports(op))):
        source_dtype = op.quant.input_dtype.text_or(op.quant.input_format.text_or(""))
        matched = tuple(str(value["output"]) for value in values[data_deps[0]]
                        if source_dtype and _abi_dtype(value["dtype"]) == _abi_dtype(source_dtype)
                        and tuple(value["logical_shape"]) == op.local_shape)
        if len(matched) == 1:
            op = replace(op, ports=replace(op.ports, source_output=Slot.of(PortName(matched[0]))))
    if op.recipe == "draft_features":
        # Readiness edges can carry token IDs or individual feature slices.
        # The projection reads the assembled feature matrix declared by the GEMM.
        dtype = op.precision_abi.value.input_dtype if op.precision_abi.present else op.quant.input_format.text_or("")
        return producer_input_values(replace(op, deps=()), values, dtype)
    routing_fields: tuple[tuple[str, tuple[str, ...], str], ...] = ()
    if op.recipe in {"route_pack", "moe_init_routing_v3", "moe_init_routing", "router_weight_gather"}:
        role = "indices" if op.recipe == "router_weight_gather" else "expert_idx"
        routing_fields = ((_text(op.ports.topk_ids_producer), ("ids", "expert_idx", "topk_ids"), role),)
    elif op.recipe == "route_unpack":
        routing_fields = (
            (_text(_operands(op).inverse_index_producer), ("inverse_indices", "expanded_row_idx"), "inverse_indices"),
            (next((dep for dep in data_deps if any(value["output"] == "weights" for value in values.get(dep, ()))), ""),
             ("weights",), "weights"),
        )
    if routing_fields:
        explicit = {port["op"] for port in input_ports(op) if port.get("output")}
        ports, roles = [], {}
        for producer, outputs, role in routing_fields:
            if producer not in data_deps:
                continue
            produced = values.get(producer, ())
            selected = next((value for value in produced if value["output"] in outputs), None)
            if selected is None and role in {"indices", "expert_idx"} and produced:
                selected = produced[0] if _abi_dtype(produced[0]["dtype"]) == "int32" else None
            if selected is not None:
                if producer not in explicit:
                    ports.append({"op": producer, "output": str(selected["output"])})
                roles[producer, selected["output"]] = role
        if op.recipe == "route_pack" and _text(op.ports.payload_producer) in data_deps and roles:
            bound_ids = {_text(op.ports.payload_producer), *explicit, *(producer for producer, _ in roles)}
            op = replace(op, deps=tuple(dep for dep in data_deps if dep in bound_ids))
        inputs = producer_input_values(add_input_ports(op, ports), values, op.dtype)
        bound = []
        for value in inputs:
            if bound_role := roles.get((value["producer"], value["output"])):
                value = value.copy()
                value["consumer_field"] = bound_role
            bound.append(value)
        return tuple(bound)
    if op.family == "add_rmsnorm":
        explicit = {port["op"] for port in input_ports(op) if port.get("output")}
        dtype = _abi_dtype(op.dtype)
        residuals = []
        for dep in data_deps:
            produced = values.get(dep, ())
            if (dep not in explicit and produced and produced[0]["output"] == "payload"
                    and _abi_dtype(produced[0]["dtype"]) != dtype
                    and any(value["output"] == "residual" and _abi_dtype(value["dtype"]) == dtype
                            for value in produced)):
                residuals.append({"op": dep, "output": "residual"})
        op = add_input_ports(op, residuals)
    inputs = producer_input_values(op, values, op.dtype)
    if op.recipe == "moe_receive_reorder":
        ids, = op.ports.tensor_inputs
        return (*inputs, _bound_operand(ids.port.value, ids.dtype.value.value, ids.shape.value))
    if op.recipe == "qsa_fia_mask_prep":
        compact, = inputs
        shape = op.ports.compact_indices_shape.value_or(())
        compact = compact.copy()
        compact["logical_shape"] = shape
        compact["bytes"] = prod(shape) * dtype_bytes(compact["dtype"])
        visible = typed_value(producer="", dtype="int32", shape=(op.local_shape[0],),
                              output="visible_lens", role="input", source="qsa_fia_caller")
        return (compact, visible)
    if op.recipe == "qsa_fia_mask_scatter":
        destination, *updates = inputs
        destination = destination.copy()
        destination["logical_shape"] = destination["storage_shape"]
        destination["bytes"] = destination["storage_bytes"]
        return (destination, *updates)
    if op.recipe == "qsa_fia_mask_copy":
        source, = inputs
        layout = TensorLayout.contiguous(tuple(source["storage_shape"])).narrow(-1, 0, op.local_shape[-1])
        return (typed_value(producer=source["producer"], dtype=source["dtype"], layout=layout,
                            shape=op.local_shape, output=source["output"], role="input", source=op.recipe),)
    if op.recipe == "vision_output_projection" and _operands(op).activation_concat_axis.present:
        # Equal-width attention groups occupy consecutive slices of the Wo input.
        activation, *parameters = inputs
        rows, _, width = op.local_shape
        shape = (rows, width)
        activation = activation.copy()
        activation["logical_shape"] = shape
        activation["storage_shape"] = shape
        return (activation, *parameters)
    return inputs


_EMPTY_KERNELS = KernelExecutionDeclarations()
_EMPTY_OPERANDS = OperandExecutionDeclaration()
_EMPTY_MATRIX = MatrixExecutionDeclaration()
_EMPTY_TRANSPORT = TransportExecutionDeclaration()
_EMPTY_COLLECTIVE = CollectiveExecutionDeclaration()
_EMPTY_VIEW = AttentionTensorView()
_EMPTY_INDEX = AttentionIndexGeometry()
_EMPTY_MOE_GEOMETRY = MoeTransportGeometry()
_EMPTY_FUSED_EXPERT_GEOMETRY = FusedExpertTransportGeometry()


_PCP_RESTORE_RECIPES = frozenset({
    "pcp_restore_idx",
    "pcp_hidden_restore",
    "pcp_query_restore",
    "pcp_kv_restore",
    "pcp_compressed_kv_restore",
    "pcp_keypool_hidden_restore",
    "kda_pcp_restore",
    "kda_pcp_scatter",
})


def _kernels(op: OpSpec) -> KernelExecutionDeclarations:
    return op.execution.kernels.value_or(_EMPTY_KERNELS)


def _operands(op: OpSpec) -> OperandExecutionDeclaration:
    return op.execution.operands.value_or(_EMPTY_OPERANDS)


def _matrix_execution(op: OpSpec) -> MatrixExecutionDeclaration:
    return op.execution.matrix.value_or(_EMPTY_MATRIX)


def _transport(op: OpSpec) -> TransportExecutionDeclaration:
    return op.execution.transport.value_or(_EMPTY_TRANSPORT)


def _collective(op: OpSpec) -> CollectiveExecutionDeclaration:
    return _transport(op).collective.value_or(_EMPTY_COLLECTIVE)


def _axis(op: OpSpec) -> str:
    axis = op.sharding.group_axis if op.sharding.group_axis.present else op.sharding.comm_axis
    return axis.value.value if axis.present else ""


def _text(slot: Slot[str | DTypeCode | AxisName | SymbolName | PortName | NodeId], default: str = "") -> str:
    if not slot.present:
        return default
    value = slot.value
    return value if isinstance(value, str) else value.value


def _native_view_kind(op: OpSpec) -> str:
    native = op.execution.lowering.native_implementation
    if native.present and (native.value.implementation.value_or("") == "TransposeBatchMatMul"
                           or "TransposeBatchMatMul" in native.value.native_kinds):
        return "transpose_batchmatmul"
    return op.ports.native_tensor_view.value.port.value if op.ports.native_tensor_view.present else ""


def _attention_geometry(op: OpSpec) -> Slot[AttentionKernelSpec]:
    contract = op.execution.attention.attention_contract
    return Slot.of(contract.value.geometry) if contract.present else EMPTY_SLOT


def _collective_reduction(
    op: OpSpec, collective: str,
) -> Literal["none", "sum", "max", "min", "prod", "avg"]:
    if collective not in {"allreduce", "reduce_scatter"}:
        return "none"
    protocol = _collective(op).protocol
    reduction = protocol.value.reduction_op_kind if protocol.present else "auto"
    if reduction == "none":
        raise ModelingError("collective_requires_reduction_op")
    return op.sharding.reduce_op.value_or("sum") if reduction == "auto" else reduction


def _logical_attributes(op: OpSpec, cache: CacheDtypeBinding) -> LogicalOpAttributes:
    """[Cohesive-Pipeline] Project a declared operator onto the logical ABI and execution domains."""
    attention = op.execution.attention
    lowering = op.execution.lowering
    moe = op.execution.moe
    pointwise = op.execution.pointwise
    quant = op.quant
    sharding = op.sharding
    kernels = _kernels(op)
    recurrent = op.execution.recurrent
    capture = op.capture.value if op.capture.present else None
    geometry = _attention_geometry(op)
    megamoe = moe.megamoe_geometry.value_or(_EMPTY_FUSED_EXPERT_GEOMETRY)
    semantics = op.semantics.value if op.semantics.present else None
    num_tokens = op.execution.token_work.tokens
    local_heads = sharding.local_heads
    head_dim = attention.head_dim
    if op.family == "attention" and len(op.local_shape) == 4:
        rows, _, heads, width = op.local_shape
        num_tokens, local_heads, head_dim = Slot.of(rows), Slot.of(heads), Slot.of(width)
    elif op.family == "attention" and not local_heads.present:
        if attention.heads.present:
            local_heads = attention.heads
        elif geometry.present and geometry.value.num_q_heads > 0:
            local_heads = Slot.of(geometry.value.num_q_heads)
    group_axis = sharding.group_axis if sharding.group_axis.present else sharding.comm_axis
    norm_offset = pointwise.norm_weight_offset
    if (not norm_offset.present and op.family == "rmsnorm"
            and pointwise.hc_mult.value_or(0) and pointwise.hidden_size.value_or(0)):
        norm_offset = Slot.of(1.0)
    plane_count = attention.kv_plane_count
    if attention.cache_kind.text_or("") in {"index_store", "index_scale_store"} and not plane_count.present:
        plane_count = Slot.of(1)
    if (op.recipe == "kv_store" and not op.ports.kv_ports
            and not attention.direct_cache_write.value_or(False) and op.dtype == "bf16"):
        plane_count = Slot.of(1)
    lengths = kernels.sequence_lengths
    sequence_count = Slot.of(len(lengths.value)) if kernels.packed_gdn_decode_inputs.value_or(False) and lengths.present else EMPTY_SLOT
    native_kind = lowering.native_kind
    view_kind = _native_view_kind(op)
    variant = geometry.value.variant if geometry.present else ""
    native_rows = capture.graph_physical_query_rows if capture is not None else EMPTY_SLOT
    prolog = geometry.value.prolog if geometry.present else EMPTY_SLOT
    recurrent_kernel = kernels.recurrent.value if kernels.recurrent.present else None
    transport = _transport(op)
    dispatch = transport.moe_dispatch.value if transport.moe_dispatch.present else None
    stage = transport.mc2_phase.value.kind if transport.mc2_phase.present else EMPTY_SLOT
    selection = attention.indexed_attention_geometry.value if attention.indexed_attention_geometry.present else None
    speculation = op.execution.speculation
    native_call = lowering.native_call.value if lowering.native_call.present else None
    launch_block = lowering.kernel_block_size if lowering.kernel_block_size.present else (
        native_call.block_size if native_call is not None else EMPTY_SLOT
    )
    mode_value = quant.comm_quant_mode.value_or("")
    comm_quant_mode = Slot.of(int(mode_value)) if mode_value.isdecimal() else native_mc2_quant_mode(transport.mc2_phase)
    dispatch_mode = quant.dispatch_quant_mode.value_or("")
    dispatch_quant_mode = Slot.of(int(dispatch_mode)) if dispatch_mode.isdecimal() else EMPTY_SLOT
    normalize: NormPointwiseSemantics | None = None
    sampling: SpeculationSamplingSemantics | None = None
    transpose_a: Slot[bool] = EMPTY_SLOT
    transpose_b: Slot[bool] = EMPTY_SLOT
    match semantics:
        case NormPointwiseSemantics() as normalize:
            pass
        case SpeculationSamplingSemantics() as sampling:
            pass
        case LinearSemantics(transpose_a=left, transpose_b=right):
            transpose_a, transpose_b = Slot.of(left), Slot.of(right)
    linear = op.precision_abi.value if op.precision_abi.present else None
    causal_conv = (
        recurrent_kernel.causal_conv.value
        if recurrent_kernel is not None and recurrent_kernel.causal_conv.present
        else None
    )
    conv_state_rows = (
        recurrent.state_rows if recurrent.state_rows.present
        else Slot.of(causal_conv.state_rows) if causal_conv is not None and causal_conv.state_rows > 0
        else EMPTY_SLOT
    )
    conv_history_slots = (
        recurrent.state_history_slots if recurrent.state_history_slots.present
        else Slot.of(causal_conv.state_history_slots) if causal_conv is not None and causal_conv.state_history_slots > 0
        else EMPTY_SLOT
    )
    conv_kernel_width = (
        recurrent.kernel_width if recurrent.kernel_width.present
        else Slot.of(causal_conv.kernel_width) if causal_conv is not None and causal_conv.kernel_width > 0
        else EMPTY_SLOT
    )
    abi = SourceLogicalAbi(
        rope_dim=attention.rotary_dim, rotary_dim=attention.rotary_dim,
        key_dim=recurrent.dk, value_dim=recurrent.dv,
        local_k_heads=kernels.key_heads, local_v_heads=attention.heads,
        state_rows=conv_state_rows, state_history_slots=conv_history_slots,
        kernel_width=conv_kernel_width,
        noncausal=attention.noncausal, norm_has_weight=pointwise.norm_has_weight,
        packed_elements=quant.packed_elements, pcp_peer_rows=sharding.pcp_peer_rows,
        correction_bias_elements=moe.correction_bias_elements,
        recurrent_attention_kind=recurrent.recurrent_attention_kind, moe_transport_kind=moe.moe_transport_kind,
        valid_store_rows=attention.valid_store_rows, region_csa=attention.region_csa,
        norm_parameter_dtype=Slot.of(quant.norm_parameter_dtype.value.value) if quant.norm_parameter_dtype.present else EMPTY_SLOT,
        graph_active_query_rows=(
            capture.graph_active_query_rows if capture is not None and capture.graph_active_query_rows.present
            else attention.query_rows
        ),
        graph_captured=capture.graph_captured if capture is not None else EMPTY_SLOT,
        native_tensor_view_kind=Slot.of(op_enums.parse_attention_view_kind(view_kind)) if view_kind else EMPTY_SLOT,
        is_mla=Slot.of(
            geometry.value.mla.present
            or variant in {"mla_prefill", "mla_decode", "paged_mla", "flash_mla", "dsa_sparse_mla", "mqsmla_v41"}
        )
        if variant else EMPTY_SLOT,
        mrv2=Slot.of(True) if variant == "flash_mla" else EMPTY_SLOT,
        native_norm_kind=Slot.of(SymbolName(native_kind.value.value)) if normalize is not None and native_kind.present else EMPTY_SLOT,
        catlass_grouped_gemm=Slot.of(True) if _matrix_execution(op).catlass_problem.present else EMPTY_SLOT,
        fuse_swiglu_quant=Slot.of("swiglu" in op.execution.fusion.fused_members and "quantize" in op.execution.fusion.fused_members)
        if op.execution.fusion.fused_members else EMPTY_SLOT,
        windowed=Slot.of(geometry.value.window_size > 0) if geometry.present else EMPTY_SLOT,
        max_query_tokens=Slot.of(max((q for q, _ in geometry.value.sequences), default=geometry.value.query_tokens)) if geometry.present else EMPTY_SLOT,
        local_gqa_ratio=Slot.of(geometry.value.num_q_heads // geometry.value.num_kv_heads)
        if geometry.present and geometry.value.num_kv_heads else EMPTY_SLOT,
        kv_heads=Slot.of(geometry.value.num_kv_heads) if geometry.present else EMPTY_SLOT,
        kv_lora_rank=attention.kv_lora_rank if attention.kv_lora_rank.present
        else Slot.of(prolog.value.kv_lora_rank) if prolog.present else EMPTY_SLOT,
        page_size=attention.page_size if attention.page_size.present else
        Slot.of(geometry.value.paged.value.page_size) if geometry.present and geometry.value.paged.present else EMPTY_SLOT,
        pcp=sharding.pcp, dcp=sharding.dcp_degree, sp=sharding.sp,
        vision_bias_width=kernels.vision_bias_width, paired_float_sfa=kernels.paired_float_sfa,
        native_quantize_and_scatter=attention.direct_cache_write,
        pcp_restore_idx=Slot.of(True) if op.recipe in _PCP_RESTORE_RECIPES else EMPTY_SLOT,
        candidate_scores_dtype=kernels.score_dtype,
        dcp_int8_indexer_ports=Slot.of(True) if native_kind == Slot.of(SymbolName("VllmAscendQuantLightningIndexerV2"))
        or (native_kind == Slot.of(SymbolName(cann_symbols.QuantLightningIndexerV2)) and any(binding.port.value == "index_scales"
            for binding in op.ports.input_bindings.value_or(()))) else EMPTY_SLOT,
        norm_has_bias=pointwise.norm_has_bias, reduction_width=pointwise.reduction_width,
        active_requests=kernels.native_requests, token_aligned_rows=op.execution.token_work.token_aligned_rows,
        metadata_batch=lowering.metadata_batch, semantic_family=lowering.semantic_family, swiglu_boundary=swiglu_boundary(op),
        kernel=(
            Slot.of(lowering.kernel.value.value) if lowering.kernel.present
            else Slot.of(native_call.native_kinds[0]) if native_call is not None and len(native_call.native_kinds) == 1
            else EMPTY_SLOT
        ),
        output_format=quant.output_format, activation_group_size=quant.activation_group_size,
        linear_method=Slot.of(linear.linear_method) if linear is not None else quant.linear_method,
        graph_physical_query_rows=native_rows,
        value_head_dim=attention.value_head_dim, scale_count=quant.scale_count,
        moe_comm_method=moe.moe_comm_mode,
        state_dtype=Slot.of(_text(quant.state_dtype)) if quant.state_dtype.present else
        Slot.of(recurrent_kernel.state_dtype) if recurrent_kernel is not None else EMPTY_SLOT,
        comm_stage=Slot.of(op_enums.parse_comm_stage(dispatch.stage)) if dispatch is not None else stage,
        dispatch_with_quant=Slot.of(dispatch.comm_quant_mode > 0) if dispatch is not None else EMPTY_SLOT,
        lora=Slot.of(dispatch.has_lora) if dispatch is not None else EMPTY_SLOT,
        mc2_comm_alg=Slot.of(dispatch.mc2_comm_alg) if dispatch is not None else EMPTY_SLOT,
    )
    channels = geometry.value.channel_quantization if geometry.present else EMPTY_SLOT
    return LogicalOpAttributes(
        abi=Slot.of(abi), activation_kind=pointwise.activation,
        block_size=launch_block, cache_kind=attention.cache_kind, causal=Slot.of(geometry.value.causal) if geometry.present else EMPTY_SLOT,
        comm_dtype=quant.comm_dtype, comm_quant_mode=comm_quant_mode,
        destination_stage=sharding.destination_stage, dispatch_quant_mode=dispatch_quant_mode,
        enable_fused_mc2=moe.fused_mc2_level if moe.fused_mc2_level.present else megamoe.base.effective_enable_fused_mc2,
        ep=sharding.ep if sharding.ep.present else megamoe.base.world_size, fa_quant_mode=Slot.of(op_enums.parse_fa_quant_mode(cache.fa_quant_mode)),
        group_axis=group_axis, has_bias=pointwise.bias, head_dim=head_dim, hidden_size=pointwise.hidden_size,
        hc_mult=pointwise.hc_mult, has_active_mask=megamoe.base.use_active_mask,
        kv_dtype=quant.kv_cache_dtype if quant.kv_cache_dtype.present else Slot.of(cache.main_kv_dtype),
        kv_plane_count=plane_count, kv_pointwise_kind=op.kv_pointwise_kind,
        linear_role=lowering.linear_role, local_q_heads=local_heads, materialization_reason=op.ports.materialization_reason,
        projection_role=lowering.linear_role if group_axis == Slot.of(AxisName("local_tp")) else EMPTY_SLOT,
        megamoe_geometry_eligible=Slot.of(True) if moe.megamoe_geometry.present else EMPTY_SLOT,
        native_kind=Slot.of(SymbolName(native_kind.value.value)) if native_kind.present else EMPTY_SLOT,
        norm_caller_weight_offset=Slot.of(normalize.gamma_offset) if normalize is not None else EMPTY_SLOT,
        norm_weight_dtype=quant.norm_weight_dtype,
        norm_gamma_runtime_format=Slot.of(op_enums.parse_numeric_format(_text(quant.norm_parameter_dtype))) if quant.norm_parameter_dtype.present else EMPTY_SLOT,
        norm_weight_offset=norm_offset, num_experts=moe.num_experts, num_tokens=num_tokens,
        prefill_kv_handoff_dtype=cache.prefill_kv_handoff_dtype
        if op.family == "cache_store" and cache.prefill_kv_handoff_dtype.present else EMPTY_SLOT,
        program_kind=lowering.program_kind, qk_rope_head_dim=attention.rotary_dim,
        sequence_count=sequence_count, source_recipe=Slot.of(op.recipe) if op.recipe else EMPTY_SLOT,
        vocab_size=op.execution.token_work.vocab_size,
        sample_probabilistic=Slot.of(sampling.consumes_rng) if sampling is not None else EMPTY_SLOT,
        k=speculation.draft_proposal_tokens if speculation.draft_proposal_tokens.present else
        Slot.of(sampling.num_speculative_tokens) if sampling is not None else EMPTY_SLOT,
        max_n=speculation.prompt_lookup_max,
        history_tokens=attention.context_rows,
        selection_index_read_bytes=attention.selection_index_read_bytes,
        sfa_dcp_active=selection.sharded_indexer if selection is not None else EMPTY_SLOT,
        has_kpool_indexer=Slot.of(True) if (
            attention.pool_key_indexer.present
            or (attention.packed_cache.present
                and attention.packed_cache.value.region in {"index_pool", "index_pool_scale"})
        ) else EMPTY_SLOT,
        source_views=op.ports.source_views,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        reduction_kind=Slot.of(_collective_reduction(op, _semantic_kind(op)))
        if _semantic_kind(op) in {"allreduce", "reduce_scatter"} else op.sharding.reduce_op,
        draft_quant_mode=Slot.of(op_enums.parse_linear_quant_method(linear.linear_method)) if op.phase.startswith("draft") and linear is not None else EMPTY_SLOT,
        is_act_and_mul=Slot.of(True) if _matrix_execution(op).mx_quant.present
        and _matrix_execution(op).mx_quant.value.epilogue_activation in {"swiglu", "geglu", "situ"} else EMPTY_SLOT,
        speculative_role=op.speculative_role, top_k=moe.top_k, weight_dtype=quant.weight_dtype,
        channel_quantization_sha256=Slot.of(canonical_sha256(tuple(plane.to_dict() for plane in channels.value)))
        if channels.present else EMPTY_SLOT,
    )


def _caller_output_port(op: OpSpec) -> str:
    if op.ports.published_call_output.present:
        return op.ports.published_call_output.value.value
    if (op.family == "tensor_copy" and op.ports.materialization_reason.text_or("") == "caller_owned_output"
            and op.execution.operands.present):
        target = op.execution.operands.value.target_output
        if target.present and target.value.value.startswith("caller:"):
            return target.value.value.removeprefix("caller:")
    return ""


def declared_call_outputs(
    entries: Iterable[tuple[int, tuple[OpSpec, ...]]],
) -> Iterator[PublishedExitObligation]:
    for replica, ops in entries:
        by_id = {op.op_id: op for op in ops}
        for op in ops:
            if port := _caller_output_port(op):
                values = _produced(op, by_id)
                if values:
                    yield PublishedExitObligation(
                        NodeId(call_exit_id((replica, op.op_id))), PortName(port),
                        DTypeCode(values[0]["dtype"]), tuple(values[0]["logical_shape"]),
                    )


_ROUTER_TOPK_RECIPES = frozenset({"router_group_score_top2", "router_group_topk", "router_expert_topk"})


def _semantic_kind(op: OpSpec) -> str:
    family = op.execution.fusion.fusion_role.text_or(op.family)
    if (op.semantics.present and isinstance(vector := op.semantics.value, VectorSemantics)
            and len(vector.terms) == 1 and (vector.situ.present or vector.terms[0].operation == "slice")):
        planned = op.execution.lowering.semantic_family
        if planned.present:
            return planned.value.value
    if op.execution.recurrent.state_contract.text_or() == "state_publish" and op.execution.recurrent.recurrent_attention_kind.text_or() == "gdn":
        return "ssm_state_commit"
    if op.execution.moe.megamoe_geometry.present:
        return "megamoe"
    if op.recipe == "recover_ssm_commit":
        return "recover_ssm"
    attention = _attention_geometry(op)
    if ((attention.present and attention.value.prolog.present)
            or family == "mla_prolog_composite" or op.recipe == "draft_context_mla_prolog_v3"):
        return "mla_prolog"
    native = _text(op.execution.lowering.native_kind)
    if (family == "topk" and op.recipe not in _ROUTER_TOPK_RECIPES
            and (op.recipe.startswith(("moe_gating", "router_")) or "moegating" in native.lower())):
        if native == cann_symbols.MoeGatingTopKHash:
            return "moe_gating_topk_hash"
        return "moe_gating_topk"
    if native == "InplacePartialRotaryMul":
        return "inplace_partial_rotary_mul"
    if family == "attention" and (
        op.execution.lowering.program_kind.text_or("") in {
            "indexed_attention", "latent_attention", "dense_latent_attention_generic",
        }
        or _kernels(op).mla_attention_mode.present
        or (attention.present and attention.value.mla.present)
    ):
        return "mla"
    return "mul" if family == "multiply" else family


def logical_nodes(
    ops: Iterable[OpSpec], phase: StepPhase, cache: CacheDtypeBinding, *,
    model: ModelSpec | None = None, speculative_tokens: int = 0, bind_iteration_joins: bool = False,
) -> Iterator[LogicalOpNode]:
    by_id = {op.op_id: op for op in ops}
    values = {op.op_id: _produced(op, by_id) for op in ops}
    layers = {layer.index: layer for layer in model.layer_plans} if model is not None else {}
    attention_rows: dict[str, int] = {}
    for op in ops:
        op_phase = op.phase
        role: LogicalRole = phase
        if op_phase in ("draft", "draft_prefill"):
            role = "draft"
        elif op_phase in ("prefill", "decode", "mixed", "verify"):
            role = operator_choice(op_phase, ("prefill", "decode", "mixed", "verify"))
        data, controls = _ordered_edges(op, by_id)
        kind = _semantic_kind(op)
        layer = layers.get(op.layer)
        layer_attention = layer.attention if layer is not None else None
        if (_axis(op) == "dcp" or (kind == "mla" and op.sharding.dcp_degree.value_or(1) > 1)
                or kind in {"dcp_attention", "dcp_logsumexp_attention_update"}):
            kind = "dcp"
        elif kind == "attention":
            kind = layer_attention if layer_attention in {"gqa", "mla"} else "gqa"
        elif kind in {"recurrent_vector", "recurrent_scan", "linear_attention"} and layer_attention in {"kda", "gdn"}:
            kind = layer_attention
        inputs = _inputs(op, data, values, by_id)
        outputs = _tensors(values[op.op_id])
        published_port = _caller_output_port(op)
        if op.recipe == "draft_context_query_ready" and published_port == "draft_ready":
            # Context-only draft prefill publishes completion of the cache
            # stores. The barrier has no physical output buffer.
            outputs = (TensorSpec("draft_ready", (0,), DTypeCode.BOOL, 0),)
        join_rows: Slot[int] = EMPTY_SLOT
        if bind_iteration_joins:
            if op.family == "attention":
                attention_rows[op.op_id] = op.local_shape[0]
            if op.family == "output_projection" and len(op.deps) > 1 and all(dep in attention_rows for dep in op.deps):
                rows = sum(attention_rows[dep] for dep in op.deps)
                if rows == op.local_shape[0]:
                    join_rows = Slot.of(rows)
        attributes = _logical_attributes(op, cache)
        yield LogicalOpNode(
            op.op_id, parse_kernel_family(kind), op.layer, role, _tensors(inputs), outputs,
            data, controls,
            op.execution.lowering.structure_role.value
            if op.execution.lowering.structure_role.present
            else parse_kernel_family(op.family),
            semantics=_algebraic_semantics(
                op, cache, layer if not op.phase.startswith("draft") else None,
                model.vocab_size if model else 0, speculative_tokens,
            ),
            input_producers=tuple((index, value["producer"], value["value_id"])
                                  for index, value in enumerate(inputs) if value["producer"] in by_id),
            is_component_exit=op.ports.component_exit.value_or(False),
            published_call_output_port=Slot.of(published_port) if published_port else EMPTY_SLOT,
            logical_attrs=replace(attributes, iteration_attention_join_rows=join_rows),
        )


def _same_rank_operator(left: OpSpec, right: OpSpec) -> bool:
    if left is right:
        return True
    return (
        left.op_id == right.op_id and left.family == right.family and left.phase == right.phase
        and left.stage == right.stage and left.layer == right.layer and left.semantic_shape == right.semantic_shape
        and left.local_shape == right.local_shape and left.padded_shape == right.padded_shape
        and left.launch_shape == right.launch_shape and _same_rank_value(left.flops, right.flops)
        and _same_rank_value(left.hbm_bytes, right.hbm_bytes) and _same_rank_value(left.mte2_bytes, right.mte2_bytes)
        and _same_rank_value(left.mte3_bytes, right.mte3_bytes) and _same_rank_value(left.vector_ops, right.vector_ops)
        and _same_rank_value(left.link_bytes, right.link_bytes) and left.link_scope == right.link_scope
        and left.deps == right.deps and left.recipe == right.recipe and left.coverage == right.coverage
        and left.notes == right.notes and left.dtype == right.dtype and left.layout == right.layout
        and left.returns == right.returns and left.stream == right.stream and left.matrix_flops == right.matrix_flops
        and left.source_boundary == right.source_boundary and left.port_precision_reqs == right.port_precision_reqs
        and left.precision_abi == right.precision_abi and left.kernel_binding == right.kernel_binding
        and left.kv_pointwise_kind == right.kv_pointwise_kind and left.speculative_role == right.speculative_role
        and left.semantics == right.semantics and left.capture == right.capture
        and left.ports == right.ports and left.quant == right.quant
        and left.sharding == right.sharding and left.execution == right.execution
    )


def logical_rank_nodes(
    entries: Iterable[tuple[int, tuple[OpSpec, ...]]], phase: StepPhase, cache: CacheDtypeBinding, *,
    model: ModelSpec, speculative_tokens: int, bind_iteration_joins: bool = False,
) -> Iterator[tuple[int, tuple[LogicalOpNode, ...]]]:
    """Share logical tensors and edges across equivalent replica declarations."""
    templates: dict[int, tuple[tuple[OpSpec, ...], tuple[LogicalOpNode, ...]]] = {}
    for replica, ops in entries:
        template = templates.get(len(ops))
        if template is not None:
            source, nodes = template
            if all(_same_rank_operator(old, new) and _same_rank_value(old.owner_schedule, new.owner_schedule)
                   for old, new in zip(source, ops, strict=True)):
                yield replica, nodes
                continue
        nodes = tuple(logical_nodes(ops, phase, cache, model=model, speculative_tokens=speculative_tokens,
                                    bind_iteration_joins=bind_iteration_joins))
        templates.setdefault(len(ops), (ops, nodes))
        yield replica, nodes


def _layouts(values: _Values) -> tuple[PhysicalTensorLayout, ...]:
    return tuple(PhysicalTensorLayout(
        value["value_id"], tuple(value["logical_shape"]), tuple(value["storage_shape"]),
        parse_physical_storage_format(
            value["layout_name"] if "layout_name" in value and value["layout_name"] else value["layout_kind"]
        ),
        parse_dtype_code(value["dtype"]),
        ceil(value["bytes"]), ceil(value["storage_bytes"]),
        ceil(value["storage_bytes"]) if value["role"] == "scale" else 0,
    ) for value in values)


_STORAGE_FORMATS = frozenset(literal_names(StorageFormat))
_COMPUTE_PRECISIONS = frozenset(literal_names(ComputePrecision))
_COLLECTIVES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv",
})
_COLLECTIVE_FAMILY_ALIASES = MappingProxyType({"engram_broadcast": "broadcast", "tp_allreduce": "allreduce"})
_VECTOR_FAMILY_ALIASES = MappingProxyType({
    "engram_ids": "elementwise", "engram_gather": "index_select",
    "engram_rh2d": "tensor_copy",
    "engram_apply": "activation",
    "transpose": "tensor_materialization",
})
_MOE_ROUTING_FAMILIES = frozenset({
    "routing", "moe_routing", "moe_gating_topk", "moe_gating_topk_hash",
    "moe_init_routing", "moe_group_list", "moe_unpermute_finalize",
})
_STANDALONE_ABI_DISPATCH_FAMILIES = _MOE_ROUTING_FAMILIES | {
    "attention_metadata", "reduce", "triangular_solve", "indexer_quant_cache", "gated_rmsnorm", "norm_gate", "rotary",
    "index_pool", *_COLLECTIVE_FAMILY_ALIASES,
}
_CONVOLUTIONS = frozenset({
    "causal_conv", "causal_conv1d", "causal_conv1d_fn", "causal_conv1d_update", "short_convolution", "conv1d",
})
_RECURRENT_FAMILIES = _CONVOLUTIONS | {
    "gdn", "linear_attention", "gdn_state", "gdn_output", "gdn_prepare", "kda", "recover_ssm",
    "recurrent", "recurrent_scan", "recurrent_local", "recurrent_output", "recurrent_vector",
}
_CACHE_VARIANTS = MappingProxyType({
    "cache_store": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_store": ("scatter_pa_kv_cache", "gqa_kv"),
    "scatter_pa_kv_cache": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_cache_write": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_compress": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_compress_epilog": ("scatter_pa_kv_cache", "gqa_kv"),
    "token_commit": ("scatter_pa_kv_cache", "gqa_kv"),
    "conv_state_copy": ("conv_state_commit", "conv_state"),
    "indexer_slot_manage": ("index_cache_writer", "index_k"),
    "indexer_quant_cache": ("index_cache_writer", "index_k"),
    "kv_offload_d2h": ("sparse_kv_offload", "gqa_kv"),
    "kv_offload_h2d": ("sparse_kv_offload", "gqa_kv"),
    "kv_offload_exchange": ("sparse_kv_offload", "gqa_kv"),
    "cache_transfer": ("pd_kv_handoff_cast", "gqa_kv"),
})
_TRIANGULAR_SOLVE_ABIS = frozenset({
    "merge_16x16_to_64x64_inverse_kernel_kda", "merge_16x16_to_64x64_inverse_kernel", cann_symbols.TriangularSolve,
})
_INDEX_CACHE_DEFAULT_PAGE_SIZE = 128
_OFFLOAD_DIRECTIONS: Mapping[str, Literal["d2h", "h2d"]] = MappingProxyType({
    "kv_offload_d2h": "d2h",
    "kv_offload_h2d": "h2d",
    "kv_offload_exchange": "d2h",
})


def _is_storage_format(value: str) -> TypeGuard[StorageFormat]:
    return value in _STORAGE_FORMATS


def _is_operand_layout(value: str) -> TypeGuard[OperandLayout]:
    return value in OPERAND_LAYOUTS


def _is_compute_precision(value: str) -> TypeGuard[ComputePrecision]:
    return value in _COMPUTE_PRECISIONS


def _matrix_precision(value: str) -> ComputePrecision:
    precision = canonical_format(value.lower())
    if not _is_compute_precision(precision):
        raise ModelingError(f"matrix_compute_dtype_unknown:{precision}")
    return precision


def _storage_format(name: str) -> StorageFormat:
    normalized = name.upper()
    if normalized.startswith("FRACTAL_NZ"):
        return "NZ"
    return normalized if _is_storage_format(normalized) else "ND"


_SCALE_OUTPUTS = frozenset({"activation_scales", "scale", "index_scales", "pertoken_scale", "per_token_scale", "mx_scale"})
_MX_SCALE_DEFAULT_GROUP = 32
_MX_SCALE_PACK = 2
_MATRIX_KINDS = frozenset({
    "gemm", "matrix", "matmul", "grouped_gemm", "grouped_moe", "mx_quant_matrix",
})


def _is_matrix(kind: str, op: OpSpec) -> bool:
    return (op.execution.lowering.program_kind.text_or("") == "matmul" or kind in _MATRIX_KINDS | _MC2_MATRIX_KINDS
            or kind.endswith("_projection"))


def _abi_dtype(dtype: str) -> str:
    dtype = canonical_format(dtype.lower())
    return {
        "fp8_e4m3": "fp8_e4m3fn", "mxfp8": "fp8_e4m3fn",
        "mxfp8_e4m3": "fp8_e4m3fn", "mxfp4": "fp4_e2m1", "fp4": "fp4_e2m1",
        "e8m0": "fp8_e8m0",
    }.get(dtype, dtype)


def _scale_kind(dtype: str, quant: str, scale: Slot[LoweringValue]) -> ScalePlaneKind:
    if not scale.present:
        return "none"
    if _abi_dtype(scale.value["dtype"]) == "fp8_e8m0":
        return "e8m0_block1x32"
    if "group" in quant:
        return "per_group_fp16"
    if "channel" in quant:
        return "per_channel_fp32"
    if "turboquant" in dtype or "turboquant" in quant:
        return "per_head_fp32"
    return "per_token_fp32"


def _ports(values: _Values, *, inputs: bool=False) -> Iterator[TensorPortContract]:
    scales = {
        value["producer"]: value for value in values
        if value["output"] in _SCALE_OUTPUTS
    }
    for value, layout in zip(values, _layouts(values), strict=True):
        producer = value["producer"]
        name = str(value["output"])
        quant = value.get("quant", "")
        live = bool(layout.logical_shape) and min(layout.logical_shape) > 0
        scale = scales.get(producer) if (
            live and producer and name not in _SCALE_OUTPUTS
            and (quant or _abi_dtype(layout.dtype) in {"int8", "fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1"})
        ) else None
        plane = _scale_kind(layout.dtype, quant, Slot.of(scale) if scale is not None else EMPTY_SLOT)
        group = 0
        scale_port = ""
        if scale is not None:
            scale_port = str((scale.get("consumer_field") if inputs else None) or scale["output"])
        if plane == "e8m0_block1x32" and scale is not None:
            scale_elements = prod(scale["logical_shape"])
            extent, remainder = divmod(prod(layout.logical_shape), scale_elements) if scale_elements else (0, 0)
            group = extent if extent >= _MX_SCALE_DEFAULT_GROUP and not remainder else _MX_SCALE_DEFAULT_GROUP
        elif scale is not None and len(scale["logical_shape"]) == 2 and layout.logical_shape:
            groups = scale["logical_shape"][-1]
            if groups > 0 and layout.logical_shape[-1] % groups == 0:
                group = layout.logical_shape[-1] // groups
        yield TensorPortContract(
            str(value.get("consumer_field", name)) if inputs else name,
            _storage_format(layout.storage_format), layout.dtype, layout.logical_shape,
            layout.physical_shape, layout.payload_bytes, layout.physical_bytes,
            scales=ScalePlane(
                plane, parse_optional_dtype_code(scale["dtype"]) if scale else "", "",
                tuple(scale["storage_shape"]) if scale else (),
                ceil(scale["storage_bytes"]) if scale else layout.scale_bytes if live else 0,
                group,
                scale_port,
            ),
            producer_op_id=producer if inputs else "",
            producer_port_name=name if inputs else "",
            quant_already_materialized=bool(quant and value["materialized"]),
        )


def _matrix_transposes(op: OpSpec) -> tuple[bool, bool]:
    semantics = op.semantics.value if op.semantics.present else None
    if isinstance(semantics, LinearSemantics):
        return semantics.transpose_a, semantics.transpose_b
    return _operands(op).is_a_trans.value_or(False), _matrix_execution(op).b_transposed.value_or(True)


def _optional_scale_dtype(raw: str) -> DTypeCode | Literal[""]:
    return "" if raw == "none" else parse_optional_dtype_code(raw)


def _matrix_spec(op: OpSpec, dtype: str, routing: Slot[RoutingRealizationContract], family: str) -> MatrixKernelSpec:
    m, n, k = (*op.local_shape, 0, 0, 0)[:3]
    if swiglu_boundary(op).text_or() == "shared_dequant":
        n *= 2
    matrix = _matrix_execution(op)
    precision = op.precision_abi.value if op.precision_abi.present else None
    quant = op.quant
    act = canonical_format((precision.input_dtype if precision else quant.input_format.text_or("")) or dtype)
    weight = canonical_format((precision.weight_dtype if precision else _text(quant.weight_dtype)) or quant.weight_format.text_or(dtype))
    compute = (precision.compute_dtype if precision else _text(quant.compute_dtype)) or dtype
    act_scale = (precision.act_scale_dtype if precision else quant.activation_scale_format.text_or("")) or ""
    weight_scale = precision.weight_scale_dtype if precision else quant.weight_scale_format.text_or("")
    epilogue = matrix.mx_quant
    if not epilogue.present:
        act_mx = act.startswith("mxfp") or act_scale in {"e8m0", "ue8m0", "fp8_e8m0"}
        weight_mx = weight.startswith("mxfp") or weight_scale in {"e8m0", "ue8m0", "fp8_e8m0"}
        if act_mx or weight_mx:
            weight_scale_code = _optional_scale_dtype(weight_scale)
            epilogue = Slot.of(MxQuantEpilogueParams(
                act_mx_scaled=act_mx, weight_mx_scaled=weight_mx,
                weight_scale_dtype=weight_scale_code if weight_scale_code else (
                    DTypeCode.FP8_E8M0 if weight_mx else ""
                ),
                weight_scale_group_size=(precision.weight_block[-1] if precision and precision.weight_block else 32)
                if weight_mx else 0,
                activation_scale_group_size=quant.activation_group_size.value_or(32 if act_mx else 0),
            ))
    padded_m = op.padded_shape[0] if op.padded_shape else m
    routing_rows = routing.value.per_expert_token_counts if routing.present else ()
    group_rows = (op.execution.lowering.matrix_group_rows or op.sharding.group_rows
                  or matrix.expert_rows.value_or(()) or matrix.rows_by_expert.value_or(()) or routing_rows)
    group = matrix.grouped.value if matrix.grouped.present else None
    if group is not None:
        group_rows = group.group_rows or group_rows
    if routing.present and group_rows != routing_rows:
        routing = EMPTY_SLOT
    if group is not None:
        group = replace(group, routing=routing, group_rows=group_rows)
    elif group_rows or family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"} or matrix.group_list_values.present:
        algebra = op.semantics.value if op.semantics.present else None
        encoding = algebra.group_list_encoding if isinstance(algebra, LinearSemantics) else "cumsum"
        if encoding == "count":
            default_list = group_rows
        elif encoding == "key_value":
            default_list = tuple(value for expert, count in enumerate(group_rows) if count for value in (expert, count))
        else:
            default_list = tuple(accumulate(group_rows)) if encoding == "cumsum" else ()
        group_list = matrix.group_list_values.value_or(default_list)
        if not group_rows and group_list:
            if encoding == "key_value":
                counts = dict(zip(group_list[::2], group_list[1::2], strict=True))
                banks = op.execution.lowering.matrix_weight_bank_groups.value_or(max(counts) + 1)
                group_rows = tuple(counts.get(bank, 0) for bank in range(banks))
            elif encoding == "count":
                group_rows = group_list
            else:
                group_rows = tuple(end - start for start, end in zip((0, *group_list[:-1]), group_list, strict=True))
        group = GroupedMatrixParams(
            routing=routing, group_rows=group_rows, allocated_rows=matrix.matrix_capacity_rows.value_or(padded_m),
            routing_valid_tokens=op.execution.moe.routing_valid_tokens.value_or(
                routing.value.valid_tokens if routing.present else 0,
            ),
            group_list_type=encoding if group_list else "none", group_list=group_list,
        )
    if group_rows:
        m = sum(group_rows)
    variant = matrix.variant
    if not variant.present:
        if family == "dequant_swiglu_quant":
            variant = Slot.of("dequant_swiglu_quant")
        elif group is not None:
            variant = Slot.of("dual_batch_moe" if group.dual_batch_overlap else
                              "grouped_swiglu_quant" if epilogue.present and epilogue.value.epilogue_activation == "swiglu"
                              else "grouped_gemm")
        else:
            variant = Slot.of("mxfp4_gemm" if weight == "mxfp4" else "mxfp8_gemm" if weight == "mxfp8" else "dense_gemm")
    tiling = matrix.tiling.value_or(MatrixTilingDeclaration())
    tile_m, tile_n, tile_k = tiling.tile_shape.value_or((0, 0, 0))
    transpose_a, transpose_b = _matrix_transposes(op)
    return MatrixKernelSpec(
        variant=variant.value, m=m, n=n, k=k, padded_m=padded_m,
        dtype_a=parse_dtype_code(act), dtype_b=parse_dtype_code(weight),
        compute_dtype=parse_dtype_code(compute),
        output_dtype=parse_dtype_code((precision.output_dtype if precision else quant.output_format.text_or("")) or dtype),
        layout_a=_storage_format(_operands(op).semantic_layout.value_or("ND")),
        layout_b=_storage_format((precision.weight_layout if precision else op.ports.layout_b.text_or(""))
                                 or quant.weight_layout.value_or("NZ")),
        transpose_a=transpose_a, transpose_b=transpose_b,
        has_bias=op.execution.pointwise.bias.value_or(False), is_hf32=compute == "hf32",
        l2_weight_cache_disable=tiling.l2_weight_cache_disable.value_or(False),
        split_k=tiling.split_k.value_or(1), tile_m=tiling.tile_m.value_or(tile_m),
        tile_n=tiling.tile_n.value_or(tile_n), tile_k=tiling.tile_k.value_or(tile_k),
        grouped=Slot.of(group) if group is not None else EMPTY_SLOT, mx_quant=epilogue,
        activation_scale_format=_optional_scale_dtype(act_scale),
        activation_scale_pack=matrix.activation_scale_pack.text_or(precision.act_scale_pack if precision else ""),
        weight_scale_format=_optional_scale_dtype(quant.weight_scale_format.text_or(weight_scale)),
        weight_scale_pack=matrix.weight_scale_pack.text_or(""),
    )


def _sparse_mla_prefill(op: OpSpec) -> bool:
    if _kernels(op).pcp_sparse_prefill.value_or(False):
        return True
    geometry = _attention_geometry(op)
    return (op.phase == "prefill" and op.family == "attention" and geometry.present
            and geometry.value.variant == "dsa_sparse_mla" and geometry.value.kv_dtype in {"bf16", "fp16"}
            and op.execution.attention.compress_ratio.value_or(1) == 1 and not geometry.value.window_size)


def _attention_sequences(op: OpSpec, parallel: ParallelTopology) -> tuple[tuple[int, int], ...]:
    attention = op.execution.attention
    if attention.indexed_attention_geometry.present:
        q_lens = _kernels(op).q_lens.value_or(())
        if q_lens and attention.kv_lens:
            return tuple(zip(q_lens, attention.kv_lens, strict=True))
        if parallel.pcp > 1:
            return ()
        indexed = attention.indexed_attention_geometry.value
        if attention.context_rows.present and len(attention.sequences) == 1:
            return ((attention.sequences[0].query, attention.context_rows.value),)
        shapes = _request_shapes(op)
        if not shapes and attention.sequences and op.recipe == "latent_attention0":
            shapes = tuple((item.query, item.context - item.query) for item in attention.sequences)
        if not shapes and attention.sequences and op.recipe == "latent_attention_batch":
            shapes = tuple((item.query, item.context) for item in attention.sequences)
        if not shapes and indexed.context_rows.present:
            shapes = ((indexed.query_rows.value_or(0), indexed.context_rows.value),)
        dcp = indexed.context_partitions.value_or(parallel.dcp)
        if dcp == 1:
            return tuple((query, query + history) for query, history in shapes)
        return tuple(
            (query, query + (history + dcp - 1) // dcp if query > 0 else 0)
            for query, history in shapes
        )
    sequences = attention.sequences
    if not sequences and attention.attention_traffic_plan.present:
        sequences = attention.attention_traffic_plan.value.sequences
    if not sequences and attention.latent_attention_schedule.present:
        sequences = attention.latent_attention_schedule.value.sequences
    if sequences:
        return tuple((item.query, item.context) for item in sequences)
    q_lens = _kernels(op).q_lens.value_or(())
    if q_lens and attention.kv_lens:
        return tuple(zip(q_lens, attention.kv_lens, strict=True))
    if parallel.pcp > 1 and op.phase == "prefill":
        return ()
    return tuple((query, query + (history + parallel.dcp - 1) // parallel.dcp if query else 0)
                 for query, history in _request_shapes(op))


def _attention_spec(
    op: OpSpec, cache: CacheDtypeBinding, parallel: ParallelTopology,
    speculative: Slot[SpeculativeStepContract], family: str, layer: Slot[LayerPlan], implementation: str,
) -> AttentionKernelSpec:
    contract = _attention_geometry(op)
    if contract.present:
        return replace(contract.value, speculative=speculative)
    attention = op.execution.attention
    rows, kv, heads, width = (*op.local_shape, 0, 0, 0, 0)[:4]
    phase = "draft" if op.phase.startswith("draft") else op.phase
    if phase not in ("prefill", "decode", "mixed", "draft", "verify"):
        phase = "decode"
    declared_layer = layer.value if layer.present else None
    indexed = attention.indexed_attention_geometry.value_or(_EMPTY_INDEX)
    semantics = op.semantics.value if op.semantics.present else None
    algebra = semantics if isinstance(semantics, AttentionSemantics) else None
    current_chunk = op.recipe == "dcp_mtp_current_attention"
    latent = attention.kv_lora_rank.value_or(declared_layer.kv_lora_rank if declared_layer is not None else 0)
    is_mla = not current_chunk and (
        family in {"mla", "mla_prolog", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv"} or bool(latent)
    )
    variant = {"mla_prolog": "mla_prolog", "paged_mla": "paged_mla", "flash_mla": "flash_mla",
               "mqsmla": "mqsmla_v41", "dsa_sparse_mla": "dsa_sparse_mla", "sharedkv": "sharedkv"}.get(family)
    if implementation in {"mla_prefill", "mla_decode"}:
        variant = implementation
    if variant is None:
        variant = "paged_mla" if attention.indexed_attention_geometry.present else (
            f"mla_{'prefill' if phase == 'prefill' else 'decode'}" if is_mla else
            {"prefill": "gqa_prefill", "mixed": "gqa_mixed_dual_fia"}.get(phase, "gqa_decode"))
    sequences = _attention_sequences(op, parallel)
    heads = attention.heads.value_or(indexed.logical_heads.value_or(heads))
    width = attention.head_dim.value_or(indexed.head_dim.value_or(width))
    kv_heads = attention.kv_heads.value_or(
        op.ports.kv_ports[0].heads if op.ports.kv_ports else (1 if is_mla else heads))
    value_width = attention.v_head_dim.value_or(attention.value_head_dim.value_or(
        op.local_shape[4] if (is_mla or current_chunk) and len(op.local_shape) > 4 else width))
    window = algebra.sliding_window.value_or(0) if algebra is not None else (declared_layer.window if declared_layer else 0)
    if (is_mla and phase == "decode" and window and attention.compress_ratio.value_or(1) > 1
            and len(sequences) == 1 and sequences[0][0] == 1 and attention.context_rows.present):
        sequences = ((1, attention.context_rows.value),)
        window = 0
    return_lse = current_chunk or bool(_kernels(op).lse_write_bytes.value_or(0.0))
    cp: Slot[ContextParallelParams] = EMPTY_SLOT
    if not current_chunk and (parallel.pcp > 1 or parallel.dcp > 1):
        cp = Slot.of(ContextParallelParams(
            parallel.pcp, parallel.dcp, cp_mode="hybrid_pcp_dcp" if parallel.pcp > 1 and parallel.dcp > 1 else
            "pcp_ring" if parallel.pcp > 1 else "dcp_gather",
            pcp_rank_q_lens=tuple(q for q, _ in sequences) if parallel.pcp > 1 else (),
            pcp_rank_kv_lens=tuple(length for _, length in sequences) if parallel.pcp > 1 else (),
            dcp_local_kv_heads=kv_heads if parallel.dcp > 1 else 0,
        ))
    view = attention.attention_tensor_view.value_or(_EMPTY_VIEW)
    cache_layout = "TND" if current_chunk else attention.kv_layout.value_or(view.kv_layout.value_or(cache.kv_layout))
    fia_paged = (
        view.kind.text_or("") == "paged_gqa"
        and cache.fa_quant_mode != "mxfp8_qfa"
    )
    paged: Slot[PagedAttentionParams] = EMPTY_SLOT
    if (variant in {"paged_mla", "flash_mla", "mqsmla_v41", "dsa_sparse_mla"}
            or view.block_table.present or fia_paged
            or (view.kind.text_or("") == "indexed_latent" and cache.fa_quant_mode != "mxfp8_qfa")):
        page_size = attention.page_size.value_or(attention.kv_block_size.value_or(cache.kv_block_size_tokens))
        page_counts = tuple(ceil(length / page_size) for _, length in sequences) if fia_paged else ()
        paged = Slot.of(PagedAttentionParams(
            page_size=page_size, page_counts=page_counts,
            block_table_cols=attention.block_table_columns.value_or(max(page_counts, default=0)), selected_tokens=indexed.top_k
            if indexed.top_k.present else Slot.of(kv) if not sequences else EMPTY_SLOT,
            is_mqsmla_packed=variant == "mqsmla_v41", ori_bank_tokens=window,
            cmp_ratio=attention.compress_ratio.value_or(1),
        ))
    mla: Slot[MlaParams] = EMPTY_SLOT
    if is_mla:
        unabsorbed = attention.unabsorbed_mla_prefill.value_or(False)
        mla = Slot.of(MlaParams(
            latent or value_width, q_lora_rank=declared_layer.q_lora_rank if declared_layer else 0,
            qk_nope_head_dim=declared_layer.qk_nope_head_dim if declared_layer else 128,
            qk_rope_head_dim=attention.rotary_dim.value_or(declared_layer.qk_rope_head_dim if declared_layer else 64),
            v_head_dim=value_width, absorbed=not unabsorbed, chunked_history_load=unabsorbed, lse_merge_enabled=return_lse,
        ))
    return AttentionKernelSpec(
        variant=operator_choice(variant, ('gqa_prefill', 'gqa_decode', 'gqa_mixed_dual_fia', 'gqa_c8_nz_gather', 'gqa_mxfp8_qfa',
                                        'mla_prefill', 'mla_decode', 'paged_mla', 'flash_mla', 'mqsmla_v41', 'dsa_sparse_mla',
                                        'sharedkv', 'mla_prolog')),
        phase=operator_choice(phase, ('prefill', 'decode', 'mixed', 'draft', 'verify')),
        batch_size=len(sequences) or attention.attention_batch.value_or(len(op.requests) or 1),
        query_tokens=sum(q for q, _ in sequences) if sequences else attention.query_rows.value_or(rows),
        num_q_heads=heads, num_kv_heads=kv_heads, head_dim=width, v_head_dim=value_width, sequences=sequences,
        causal=algebra.mask_kind != "none" if algebra is not None else not attention.noncausal.value_or(False),
        window_size=window, return_lse=return_lse, kv_layout=_storage_format(cache_layout),
        kv_dtype=parse_dtype_code(op.dtype if current_chunk else _text(op.quant.kv_cache_dtype, cache.main_kv_dtype.value)),
        query_dtype=parse_dtype_code(_text(op.quant.query_dtype, op.dtype)),
        output_dtype=parse_dtype_code(op.quant.output_format.text_or(_text(op.quant.output_dtype, op.dtype))),
        fa_quant_mode="none" if current_chunk else cache.fa_quant_mode, speculative=speculative, cp=cp, mla=mla, paged=paged,
    )


def _speculative_link(
    op: OpSpec, graph: LogicalModelGraph, family: str, feature_plan: Slot[ResolvedFeaturePlan],
) -> Slot[SpeculativeStepContract]:
    spec = graph.speculative
    if not spec.num_speculative_tokens:
        return EMPTY_SLOT
    if op.speculative_role.present:
        role = op.speculative_role.value
    elif family in {"token_commit", "recover_ssm", "conv_state_copy"} or op.recipe == "recover_ssm_commit":
        role = "cache_commit"
    elif family in {"sampling", "acceptance"}:
        role = "rejection_sample"
    elif op.phase.startswith("draft"):
        role = "draft_step"
    elif op.phase in {"decode", "verify"}:
        role = "target_verify"
    else:
        return EMPTY_SLOT
    return Slot.of(SpeculativeStepContract(
        spec.method, role, spec.num_speculative_tokens, spec.verify_width,
        spec.accepted_tokens_expected, spec.verify_width,
        spec.verify_width - spec.accepted_tokens_expected,
        mrv2_aligned_ssm_copy=spec.mrv2_aligned_ssm_copy,
        recover_ssm_enabled=(family == "recover_ssm" or op.execution.recurrent.recover_ssm.value_or(False) or (
            feature_plan.present and (feature_plan.value.speculative.recover_ssm_enabled
            or "fused_recover_ssm" in feature_plan.value.enabled_feature_ids))),
    ))


def _routing_link(
    op: OpSpec, parallel: ParallelTopology, speculative: Slot[SpeculativeStepContract], *,
    grouped_matrix: bool = False,
) -> Slot[RoutingRealizationContract]:
    routing = op.execution.moe.routing_realization
    if routing.present:
        if speculative.present:
            return Slot.of(replace(routing.value, speculative=speculative, verify_width=speculative.value.verify_width))
        return routing
    ledger_slot = op.execution.moe.assignment_ledger
    if not grouped_matrix or not ledger_slot.present:
        return EMPTY_SLOT
    ledger = ledger_slot.value
    global_rows = ledger.global_expert_rows
    ep = parallel.ep
    if not global_rows or len(global_rows) % ep:
        return EMPTY_SLOT
    if ledger.rank_expert_rows:
        banks = ledger.rank_expert_rows
    elif ledger.expert_placement == "contiguous_ep":
        per_rank = len(global_rows) // ep
        banks = tuple(global_rows[rank * per_rank : (rank + 1) * per_rank] for rank in range(ep))
    else:
        banks = tuple(global_rows[rank::ep] for rank in range(ep))
    owner = op.execution.moe.peer_rank.value_or(0)
    local_rows = ledger.local_expert_rows or tuple(banks[owner])
    rank_rows = tuple(sum(bank) for bank in banks)
    max_tokens = max(rank_rows)
    global_tokens = sum(rank_rows)
    mean = global_tokens / ep
    tokens = ledger.global_tokens
    top_k = op.execution.moe.top_k.value_or(global_tokens // tokens if tokens else 1)
    is_draft = op.phase.startswith("draft")
    policy: Literal["balanced", "source_force_eplb", "skewed"] = "balanced"
    if ledger.basis == "source_force_eplb_masked_integer_counts":
        policy = "source_force_eplb"
    elif ledger.basis != "forced_balanced_integer_counts" and max_tokens - min(rank_rows) > 1:
        policy = "skewed"
    return Slot.of(RoutingRealizationContract(
        contract_id=f"{op.stage}:{op.layer}:{op.phase}:{ledger.basis}:{owner}",
        routing_policy=policy,
        ep_world_size=ep, num_logical_experts=len(global_rows), num_physical_experts=len(global_rows),
        redundant_slots=0, top_k=top_k, global_routed_tokens=global_tokens,
        local_input_tokens=tokens, local_received_tokens=sum(local_rows),
        per_expert_token_counts=local_rows,
        active_experts_per_rank=sum(count > 0 for count in local_rows),
        mean_rank_received_tokens=mean, max_rank_received_tokens=max_tokens,
        straggler_skew_ratio=max_tokens / mean if mean else 1.0,
        straggler_rank_token_counts=tuple(banks[rank_rows.index(max_tokens)]),
        dispatch_capacity_rows=0, drop_pad_mode="dropless",
        routing_sp_enabled=False, token_shards=1, is_draft_layer=is_draft,
        verify_width=speculative.value.verify_width if speculative.present else 1,
        speculative=speculative, valid_tokens=tokens,
    ))


def _cache_transfer(
    op: OpSpec, spec: CacheCommitKernelSpec, topology: Topology, replica: int,
    comm_group: Slot[HcclCommGroup],
) -> CacheCommitKernelSpec:
    src_stage = op.sharding.source_stage
    dst_stage = op.sharding.destination_stage
    if not src_stage.present or not dst_stage.present or not comm_group.present:
        return spec
    size = round(op.link_bytes)
    cache_dtype = parse_dtype_code(spec.cache_dtype)
    return replace(spec, transfer=Slot.of(CacheTransferContract(
        op.op_id, spec.state_plane, "peer_rdma", cache_dtype, cache_dtype,
        spec.cache_layout, spec.cache_layout,
        tuple(topology.ranks(replica, src_stage.value)), tuple(topology.ranks(replica, dst_stage.value)),
        ((0, size),), size, 0, size, comm_group.value.transport, is_blocking_ttft=False,
    )))


def _host_cache_transfer(
    op: OpSpec, spec: CacheCommitKernelSpec, group: HcclCommGroup, direction: Literal["d2h", "h2d"],
) -> CacheCommitKernelSpec:
    declaration = op.execution.memory.memfabric_call
    if declaration.present and declaration.value.direction.value_or(direction) != direction:
        raise ModelingError(f"cache_offload_direction_mismatch:{op.op_id}")
    size = round(declaration.value.payload_bytes.value_or(op.mte3_bytes) if declaration.present else op.mte3_bytes)
    cache_dtype = parse_dtype_code(spec.cache_dtype)
    return replace(spec, transfer=Slot.of(CacheTransferContract(
        op.op_id, spec.state_plane, "hbm_to_host" if direction == "d2h" else "host_to_hbm",
        cache_dtype, cache_dtype, spec.cache_layout, spec.cache_layout,
        group.ranks if direction == "d2h" else (), group.ranks if direction == "h2d" else (),
        ((0, size),), size, 0, size, group.transport,
    )))


def _recurrent_spec(
    op: OpSpec, graph: LogicalModelGraph, runtime: Slot[Software],
    requests: tuple[RequestView, ...], family: str, rows: int, width: int, dtype: str,
    speculative: Slot[SpeculativeStepContract], binding: ResolvedAbiCapability,
) -> RecurrentKernelSpec:
    kernels = _kernels(op)
    if kernels.recurrent.present:
        return replace(kernels.recurrent.value, speculative=speculative)
    recurrent = op.execution.recurrent
    cache = graph.checkpoint_quant.cache_state_abi
    convolution = family in _CONVOLUTIONS
    operation = recurrent.operation.text_or(_text(op.execution.lowering.native_kind, op.recipe or family))
    prefill = op.phase in {"prefill", "draft_prefill"} or "prefill" in operation.lower()
    views = tuple(view for view in requests if not op.requests or view.request_id in op.requests)
    lengths = (kernels.lengths.value_or(()) or kernels.sequence_lengths.value_or(())
               or op.execution.attention.sequence_tokens or tuple(view.q_len for view in views) or (rows,))
    cache_indices = tuple(Slot.of(index) if index >= 0 else EMPTY_SLOT for index in recurrent.state_slots)
    if not cache_indices and len(views) == len(lengths):
        cache_indices = tuple(view.state_slot for view in views)
    initial = ((recurrent.has_initial_state.value,) * len(lengths) if recurrent.has_initial_state.present else
               tuple(bool(view.context or view.state_version) for view in views) if len(views) == len(lengths) else ())
    dtype_state_raw = cache.mamba_conv_state_dtype if convolution else cache.mamba_ssm_state_dtype
    dtype_state = (
        op.quant.state_dtype.value if op.quant.state_dtype.present
        else dtype_state_raw if isinstance(dtype_state_raw, DTypeCode)
        else parse_dtype_code(dtype) if convolution else DTypeCode.FP32
    )
    base = RecurrentKernelSpec(
        lengths=lengths, dtype=parse_dtype_code(dtype), state_dtype=dtype_state,
        speculative=speculative, cache_indices=cache_indices, has_initial_state=initial,
    )
    if convolution:
        kernel_width = recurrent.kernel_width.value_or(1)
        history = recurrent.history_shape.value_or(())
        return replace(
            base, variant="causal_conv_prefill" if prefill else "causal_conv_update",
            causal_conv=Slot.of(CausalConvParams(
                width, kernel_width, "varlen" if prefill else "incremental",
                has_bias=op.execution.pointwise.bias.value_or(False),
                activation=operator_choice(op.execution.pointwise.activation.value_or("none"), ("none", "silu", "swish")),
                state_history_slots=recurrent.state_history_slots.value_or(history[-2] if history else max(0, kernel_width - 1)),
                state_rows=recurrent.state_rows.value_or(history[0] if len(history) == 3 else 0),
                pad_slot_id=op.execution.attention.pad_slot_id.value_or(-1), seq_lengths=lengths,
            )),
        )
    heads = op.execution.attention.heads.value_or(1)
    keys = kernels.key_heads.value_or(heads)
    dk, dv = recurrent.dk.value_or(width), recurrent.dv.value_or(width)
    chunk = recurrent.chunk.value_or(32 if "chunk32" in operation else 64)
    kda = family == "kda" or recurrent.recurrent_attention_kind.text_or("") == "kda" or "kda" in binding.aclnn_symbol.lower()
    gdn = GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, bt=chunk,
                    checkpoint_workspace_enabled=cache.gdn_prefill_checkpoint_enabled)
    kda_params = KdaParams(heads, keys, dk, dv, chunk, wy_cube_verify=recurrent.wy_cube_speculative_verify.value_or(False))
    if family == "recover_ssm" or recurrent.recover_ssm.value_or(False):
        verify = op.phase == "verify" or "verify" in operation.lower()
        return replace(
            base, variant="recover_ssm_verify" if verify else "recover_ssm_commit",
            gdn=EMPTY_SLOT if kda else Slot.of(gdn), kda=Slot.of(kda_params) if kda else EMPTY_SLOT,
            recover_ssm=Slot.of(RecoverSsmParams(
                runtime.value.max_num_seqs if runtime.present else len(lengths), 0,
                round(recurrent.state_write_bytes.value_or(0.0) / max(sum(lengths), 1)),
                parse_dtype_code(dtype), DTypeCode.FP32,
                False, recurrent.async_recover_ssm_commit.value_or(False),
                "mrv2_aligned" if graph.speculative.mrv2_aligned_ssm_copy else "none",
            )),
        )
    if kda:
        variant = ("kda_prepare" if "prepare" in operation else "kda_state_gather_scatter"
                   if "gather" in operation or "scatter" in operation else "kda_chunk_prefill" if prefill else "kda_recurrent_decode")
        return replace(base, variant=operator_choice(variant, ("kda_prepare", "kda_state_gather_scatter", "kda_chunk_prefill", "kda_recurrent_decode")),
                       kda=Slot.of(kda_params))
    return replace(base, variant=("gdn_prefill_chunk32" if chunk == 32 else "gdn_prefill_chunk64")
                   if prefill else "gdn_decode", gdn=Slot.of(gdn))


def _sparse_indexer_spec(op: OpSpec, dtype: str, width: int, rows: int, cache: CacheDtypeBinding) -> SparseIndexerKernelSpec:
    kernels = _kernels(op)
    if kernels.sparse_indexer.present:
        return kernels.sparse_indexer.value
    attention = op.execution.attention
    indexed = attention.scorer_geometry.value_or(_EMPTY_INDEX)
    spans = tuple((query, query + history) for query, history in _request_shapes(op))
    if not spans:
        spans = tuple((sequence.query, sequence.query + sequence.context) for sequence in attention.sequences)
    if op.recipe == "cann_pool_key_indexer":
        physical_rows = attention.physical_query_rows.value
        padding = physical_rows - sum(query for query, _ in spans)
        if padding:
            spans = (*spans, (padding, 0))
    query = indexed.query_rows.value_or(sum(q for q, _ in spans) if spans else rows)
    heads = indexed.logical_heads.value_or(attention.heads.value_or(op.local_shape[-2] if len(op.local_shape) == 3 else 1))
    dim = indexed.index_width.value_or(indexed.head_dim.value_or(width))
    compression = attention.compress_ratio.value_or(1)
    scanned = max((length // compression for _, length in spans), default=indexed.context_rows.value_or(0))
    partitions = attention.index_context_partitions.value_or(indexed.context_partitions.value_or(1))
    page = attention.page_size.value_or(indexed.key_block_size.value_or(cache.kv_block_size_tokens))
    if partitions > 1:
        if query == 1 and op.flops and heads and dim:
            scanned = round(op.flops / (2 * heads * dim))
        elif op.phase == "decode" and compression == 1:
            chunks, tail = divmod(scanned, partitions * page)
            scanned = chunks * page + min(page, tail)
    fused = (op.recipe == "cann_pool_key_indexer"
             or attention.lightning_indexer_work.present or attention.quant_indexer_work.present
             or "index_topk" in op.execution.fusion.fused_members)
    return SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk" if fused else "lightning_indexer_score",
        batch_size=len(spans) or len(op.requests) or 1, query_tokens=query, scanned_rows=scanned,
        index_heads=heads, index_dim=dim, page_size=page, manager_block_size=attention.manager_block_size.value_or(page),
        topk_items=attention.sel_topk.value_or(indexed.top_k.value_or(2048)), fused_topk=fused,
        causal=not attention.noncausal.value_or(False), compress_ratio=compression, request_spans=spans,
        query_dtype=parse_dtype_code(_text(op.quant.query_dtype, dtype)),
        cache_dtype=parse_dtype_code(_text(op.quant.kv_cache_dtype, "int8")),
        head_weight_dtype=parse_dtype_code(_text(op.quant.weight_dtype, dtype)),
        output_dtype=parse_dtype_code(_text(op.quant.selection_output_dtype, "int32")),
        layout_query=_storage_format(op.ports.layout_query.value_or("TND")),
        layout_key=_storage_format(op.ports.layout_key.value_or("PA_BSND")),
        sparse_mode=attention.sparse_mode, invalid_sentinel=attention.invalid_sentinel.value_or(-1),
    )


def _moe_routing_spec(
    op: OpSpec, family: str, routing: Slot[RoutingRealizationContract],
    dtype: str, output_dtype: str, rows: int, width: int,
) -> MoeRoutingKernelSpec:
    declared = _kernels(op).routing
    if declared.present:
        return replace(declared.value, routing=routing)
    moe = op.execution.moe
    geometry = moe.moe_init_routing.value_or(_EMPTY_MOE_GEOMETRY)
    symbol = _text(op.execution.lowering.native_kind, op.recipe).lower()
    variant = {
        "moe_group_list": "moe_group_list", "moe_unpermute_finalize": "moe_unpermute_finalize",
        "moe_gating_topk_hash": "moe_gating_topk_hash",
    }.get(family, "moe_gating_topk")
    if "initrouting" in symbol or family == "moe_init_routing":
        variant = "moe_init_routing_v3" if "v3" in symbol else "moe_init_routing_v2"
    elif "unpermute" in symbol or op.recipe == "route_unpack":
        variant = "moe_unpermute_finalize"
    elif "softmax" in symbol:
        variant = "moe_gating_softmax_qwen"
    norm = moe.score_function.text_or("softmax")
    if moe.noaux_tc.value_or(False):
        norm = "noaux_tc"
    elif norm == "hash":
        norm = "sqrtsoftplus"
    experts = moe.num_experts.value_or(routing.value.num_logical_experts if routing.present else 0)
    groups = op.sharding.group_count.value_or(moe.groups.value_or(1)) or 1
    if groups < 1 or (experts and (groups > experts or experts % groups)):
        groups = 1
    return MoeRoutingKernelSpec(
        variant=operator_choice(variant, ('moe_gating_topk', 'moe_gating_topk_hash', 'moe_gating_softmax_qwen',
                                         'moe_init_routing_v2', 'moe_init_routing_v3', 'moe_group_list', 'moe_unpermute_finalize')),
        routing=routing, tokens=geometry.logical_rows.value_or(op.execution.token_work.tokens.value_or(rows)),
        hidden_size=geometry.width.value_or(op.execution.pointwise.hidden_size.value_or(
            (experts or width) if family.startswith("moe_gating") else width)),
        num_experts=experts, top_k=geometry.top_k.value_or(moe.top_k.value_or(routing.value.top_k if routing.present else 1)),
        group_count=groups, group_topk=max(1, min(groups, moe.group_topk.value_or(1))),
        norm_type=operator_choice(norm, ('softmax', 'sigmoid', 'noaux_tc', 'sqrtsoftplus')),
        has_correction_bias=moe.correction_bias_elements.value_or(0) > 0,
        dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        renormalize=moe.renorm.value_or(False),
        routed_scaling_factor=moe.routed_scaling_factor.value_or(1.0),
        selection_mode="hash" if moe.selection_mode.text_or("") in {"hash", "hash_table", "tid2eid"} else "score",
    )


_MAX_EXPLICIT_UNIFORM_ROUTES = 256


def _uniform_moe_routing(
    op: OpSpec, dtype: str, rows: int, width: int, layer: Slot[LayerPlan],
    parallel: ParallelTopology, speculative: Slot[SpeculativeStepContract],
) -> Slot[RoutingRealizationContract]:
    traffic = op.sharding.peer_traffic
    peers = parallel.ep
    if (not layer.present or peers <= 1 or not traffic.present or traffic.value.model.value_or("directed") != "uniform_peers"
            or op.recipe not in {"expert_dispatch", "expert_combine"}):
        return EMPTY_SLOT
    source_bytes = traffic.value.source_bytes
    top_k = layer.value.top_k
    if (len(source_bytes) != peers or not top_k or not width
            or layer.value.num_experts < peers or layer.value.num_experts % peers):
        return EMPTY_SLOT
    if len(set(source_bytes)) == 1:
        source_rows = (rows,) * peers
    else:
        remote_bytes_per_token = width * dtype_bytes(dtype) * top_k * (peers - 1) / peers
        source_rows = tuple(round(size / remote_bytes_per_token) * top_k for size in source_bytes)

    # Uniform exchange declares assignment volumes. Rotate destinations to
    # distribute integer remainders while retaining stable send/receive slots.
    receive_slots = [0] * peers
    routes: list[TokenRouteWitness] = []
    total = sum(source_rows)
    for source, assignments in enumerate(source_rows):
        base, remainder = divmod(assignments, peers)
        for offset in range(peers):
            receive_slots[(source + offset) % peers] += base + (offset < remainder)
    if total <= _MAX_EXPLICIT_UNIFORM_ROUTES:
        slots = [0] * peers
        for source, assignments in enumerate(source_rows):
            for slot in range(assignments):
                destination = (source + slot) % peers
                token, choice = divmod(slot, top_k)
                routes.append(TokenRouteWitness(source, token, choice, destination, slots[destination], len(routes)))
                slots[destination] += 1
    experts = layer.value.num_experts
    experts_per_rank = experts // peers

    def bank(count: int) -> tuple[int, ...]:
        per_expert, remainder = divmod(count, experts_per_rank)
        return tuple(per_expert + (expert < remainder) for expert in range(experts_per_rank))

    local_tokens = receive_slots[0]
    max_tokens = max(receive_slots)
    mean = total / peers
    return Slot.of(RoutingRealizationContract(
        contract_id=f"{op.stage}:{op.layer}:{op.phase}:uniform_peer_payload:0",
        routing_policy="skewed" if max_tokens - min(receive_slots) > 1 else "balanced",
        ep_world_size=peers, num_logical_experts=experts, num_physical_experts=experts, redundant_slots=0,
        top_k=top_k, global_routed_tokens=total, local_input_tokens=source_rows[0] // top_k,
        local_received_tokens=local_tokens, per_expert_token_counts=bank(local_tokens),
        active_experts_per_rank=min(local_tokens, experts_per_rank),
        mean_rank_received_tokens=mean, max_rank_received_tokens=max_tokens,
        straggler_skew_ratio=max_tokens / mean if mean else 1.0, straggler_rank_token_counts=bank(max_tokens),
        is_draft_layer=op.phase.startswith("draft"),
        verify_width=speculative.value.verify_width if speculative.present else 1, speculative=speculative,
        ordered_routes=tuple(routes), valid_tokens=total // top_k, uniform_source_assignments=source_rows,
    ))


def _peer_payload_matrix(traffic: PeerTraffic) -> tuple[tuple[float, ...], ...]:
    matrix = tuple(row.payload_bytes for row in traffic.rows)
    if traffic.model.value_or("directed") == "uniform_peers":
        size = len(traffic.source_bytes)
        if size > 1:
            matrix = tuple(tuple(0.0 if i == j else total / (size - 1) for j in range(size))
                           for i, total in enumerate(traffic.source_bytes))
    if traffic.direction == "transpose" and matrix:
        return tuple(tuple(row[column] for row in matrix) for column in range(len(matrix[0])))
    return matrix


def _moe_dispatch_spec(
    op: OpSpec, binding: ResolvedAbiCapability, family: str,
    routing: Slot[RoutingRealizationContract], dtype: str, output_dtype: str, rows: int, width: int,
    layer: Slot[LayerPlan],
) -> MoeDispatchKernelSpec:
    transport = _transport(op)
    if transport.moe_dispatch.present:
        return replace(transport.moe_dispatch.value, routing=routing, comm_quant_mode=binding.comm_quant_mode.value_or(0))
    moe = op.execution.moe
    geometry = moe.megamoe_geometry.value_or(_EMPTY_FUSED_EXPERT_GEOMETRY)
    native = _text(op.execution.lowering.native_kind, op.recipe).lower()
    kind = moe.moe_transport_kind.text_or("")
    phase = transport.mc2_phase.value_or(Mc2RoutingDeclaration())
    stage: str = phase.kind.value_or("combine" if "combine" in native or ".combine" in op.op_id else "dispatch")
    variant = {"alltoall": "moe_alltoall", "alltoallv": "moe_alltoallv",
               "allgather": "moe_allgather_dispatch", "reduce_scatter": "moe_reducescatter_combine"}.get(family)
    if "ep_alltoall" in kind or "ep_alltoall" in native:
        variant = "moe_ep_alltoall_normal" if "normal" in kind or transport.high_throughput.value_or(False) else "moe_ep_alltoall_low_latency"
    if family == "megamoe":
        variant = "dispatch_ffn_combine" if binding.fused_mc2_mode == 1 else "megamoe_fused"
        stage = "fused_dispatch_ffn_combine"
    if variant is None:
        variant = "mc2_combine" if stage == "combine" else "mc2_dispatch"
    peer_bytes: tuple[tuple[float, ...], ...] = ()
    combine_peer_bytes: tuple[tuple[float, ...], ...] = ()
    fused = moe.megamoe_geometry
    if phase.kind.present and kind.startswith("arch35_fullmesh"):
        raw_dispatch_quant = phase.dispatch_quant.value_or("none")
        dispatch_quant = "per_token" if raw_dispatch_quant in {"per_token_int8", "per_token_fp8"} else raw_dispatch_quant
        peer_bytes = native_peer_bytes(Mc2ProtocolDeclaration(
            kind=phase.kind.value, width=phase.width.value_or(0), dtype=phase.dtype.text_or(dtype),
            source_assignments=phase.source_assignments.value_or(0.0), received_assignments=phase.received_assignments.value_or(0.0),
            experts=phase.experts.value_or(0), ep=phase.ep.value_or(0), source_tokens=phase.source_tokens,
            top_k=phase.top_k, global_bs=phase.global_bs.value_or(0), enable_group_send=phase.enable_group_send.value_or(False),
            payload_dtype=phase.payload_dtype, dispatch_quant=dispatch_quant,
            is_scaling_down=phase.is_scaling_down.value_or(False), shared_expert_ranks=phase.shared_expert_ranks.value_or(0),
            has_smooth_scale=phase.has_smooth_scale.value_or(False), uniform_payload_bytes=phase.uniform_payload_bytes,
            route_matrix=phase.route_matrix, route_matrix_bytes=phase.route_matrix_bytes,
            route_reverse=phase.route_reverse.value_or(False),
        ))
    elif phase.kind.present and phase.route_matrix_bytes:
        peer_bytes = phase.route_matrix_bytes
    elif fused.present and not moe.routing_realization.present:
        dispatch_traffic = fused.value.dispatch_traffic
        combine_traffic = fused.value.combine_traffic
        if dispatch_traffic.present:
            peer_bytes = _peer_payload_matrix(dispatch_traffic.value)
        if combine_traffic.present:
            combine_peer_bytes = _peer_payload_matrix(combine_traffic.value)
    config = transport.mc2_contract.value_or(Mc2MatrixDeclaration())
    compute = _text(op.quant.compute_dtype, op.quant.compute_format.text_or("")) if family == "megamoe" else ""
    compute = {"fp8_e4m3": "mxfp8", "fp4_e2m1": "mxfp4"}.get(compute, compute)
    scale_shape = op.quant.activation_scale_shape.value_or(())
    scale_format = op.quant.activation_scale_format
    return MoeDispatchKernelSpec(
        variant=operator_choice(variant, ('mc2_dispatch', 'mc2_combine', 'megamoe_fused', 'dispatch_ffn_combine', 'moe_alltoallv', 'moe_alltoall',
            'moe_ep_alltoall_low_latency', 'moe_ep_alltoall_normal', 'moe_allgather_dispatch', 'moe_reducescatter_combine')),
        stage=operator_choice(stage, ('dispatch', 'combine', 'fused_dispatch_ffn_combine')),
        routing=routing, tokens=phase.source_tokens.value_or(geometry.base.logical_rows.value_or(
            op.execution.token_work.tokens.value_or(rows))),
        hidden_size=phase.width.value_or(geometry.base.width.value_or(op.execution.pointwise.hidden_size.value_or(width))),
        intermediate_size=fused.value.intermediate if fused.present else layer.value.moe_intermediate_size if layer.present else 0,
        dtype=parse_dtype_code(dtype),
        dispatch_dtype=parse_dtype_code(
            _text(op.quant.dispatch_dtype) or phase.payload_dtype.text_or("")
            or (op.quant.input_format.text_or("") if family == "megamoe" and binding.fused_mc2_mode == 1 else compute)
            or (dtype if stage == "combine" else output_dtype)
        ),
        combine_dtype=parse_dtype_code(
            _text(op.quant.combine_dtype) or _text(op.quant.comm_dtype) or (output_dtype if stage == "combine" else dtype)
        ),
        comm_quant_mode=binding.comm_quant_mode.value_or(0),
        fused_mc2_mode=moe.fused_mc2_level.value_or(geometry.base.effective_enable_fused_mc2.value_or(binding.fused_mc2_mode)),
        mc2_comm_alg=operator_choice(binding.mc2_comm_alg, ("default", "fullmesh_v2", "hierarchy")), internal_chunks=config.internal_chunks.value_or(1),
        independent_buffers=config.independent_buffers.value_or(False), enable_group_send=phase.enable_group_send.value_or(False),
        activation_scale_bytes=round(op.quant.activation_scale_bytes.value_or(0.0)),
        activation_scale_bytes_per_row=Slot.of(round(prod(scale_shape[1:]) * dtype_bytes(scale_format.value)))
        if scale_shape and scale_format.present else EMPTY_SLOT,
        weight_scale_bytes=round(op.quant.weight_scale_bytes.value_or(0.0)),
        has_shared_expert_overlap=moe.multistream_overlap_shared_expert.value_or(False),
        is_sp_enabled=op.sharding.sp.value_or(False), is_draft_model=op.phase.startswith("draft"),
        top_k=phase.top_k.value_or(geometry.base.top_k.value_or(moe.top_k.value_or(layer.value.top_k if layer.present else 1))),
        native_peer_bytes=peer_bytes,
        native_combine_peer_bytes=combine_peer_bytes,
        dispatch_link_bytes=fused.value.dispatch_link_bytes if fused.present else 0.0,
        combine_link_bytes=fused.value.combine_link_bytes if fused.present else 0.0,
    )


def _collective_spec(op: OpSpec, family: str, axis: str, dtype: str,
                     group: Slot[HcclCommGroup], runtime_env: Slot[RuntimeEnvSemantics], *,
                     inputs: _Values=(), outputs: _Values=(),
                     values: _ValuesById=MappingProxyType({})) -> CollectiveKernelSpec:
    declaration = _collective(op)
    sharding = op.sharding
    protocol = declaration.protocol
    collective = (sharding.collective.value if sharding.collective.present else
                  declaration.collective_op.value if declaration.collective_op.present else
                  protocol.value.collective if protocol.present else family if family in _COLLECTIVES else "direct_peer")
    algorithm: str = protocol.value.algorithm if protocol.present else "auto"
    if runtime_env.present:
        algorithm = next((name for key, name in reversed(runtime_env.value.hccl_algo_overrides)
                          if key == collective), algorithm)
    algorithm = {"direct_mesh": "direct", "full_mesh": "fullmesh", "recursive_halving_doubling": "hd"}.get(algorithm, algorithm)
    base = protocol.value if protocol.present else CollectiveKernelSpec()
    matrix = base.payload_matrix_bytes
    traffic = sharding.peer_traffic
    if not matrix and collective == "alltoallv" and traffic.present:
        matrix = _peer_payload_matrix(traffic.value)
    payload = base.payload_bytes if protocol.present else op.link_bytes
    if group.present and len(outputs) == 1 and not protocol.present:
        if collective in {"allreduce", "broadcast"}:
            payload = outputs[0]["bytes"]
        elif collective == "reduce_scatter":
            payload = outputs[0]["bytes"] * len(group.value.ranks)
    if not protocol.present:
        if collective == "alltoall":
            count = len(group.value.ranks) if group.present else 1
            full_buffer = (outputs or inputs)[0]["bytes"] if outputs or inputs else payload
            if count > 1:
                # Peer traffic includes packed sidebands that the logical tensors can omit.
                full_buffer = max(full_buffer, inputs[0]["bytes"] if inputs else 0,
                                  round(payload * count / (count - 1)))
            payload = op.execution.memory.api_bytes_per_rank.value_or(full_buffer)
        elif collective in {"allgather", "reduce_scatter"}:
            payload = op.execution.memory.api_bytes_per_rank.value_or(payload)
    alias = base.in_place_alias_witness
    if len(inputs) == len(outputs) == 1:
        source, target = inputs[0], outputs[0]
        producer = source["producer"]
        candidates = values.get(producer, ())
        named_alias = target.get("alias_of", "")
        matches = tuple(value for value in candidates if named_alias == value["value_id"]
                        or (len(candidates) == 1 and named_alias == producer))
        source_layout = source.get("layout")
        alias = alias or bool(
            len(matches) == 1 and matches[0]["output"] == source["output"]
            and source["dtype"] == target["dtype"] and source["storage_bytes"] == target["storage_bytes"]
            and source_layout is not None and source_layout == target.get("layout")
        )
    reduction = _collective_reduction(op, collective)
    if base.ready_time_skew_ns and (not group.present or len(group.value.ranks) < 2):
        raise ModelingError("collective_ready_skew_requires_multiple_group_ranks")
    return replace(
        base, collective=operator_choice(collective, ('allreduce', 'allgather', 'reduce_scatter', 'alltoall',
                                                      'alltoallv', 'broadcast', 'send', 'recv', 'direct_peer')),
        comm_axis=operator_choice(axis or _axis(op) or (base.comm_axis if protocol.present else "pp" if family == "pp_p2p" else "tp"),
                                  ('tp', 'etp', 'local_tp', 'sp', 'dp', 'ep', 'cp', 'pcp', 'dcp', 'dcp_tp',
                                   'dcp_dp', 'dcp_a2a', 'dcp_pcp', 'pp', 'ulysses', 'cfg', 'pd')),
        algorithm=operator_choice(algorithm, ('auto', 'ring', 'hd', 'fullmesh', 'hierarchy', 'nbtree', 'direct')),
        payload_bytes=round(payload),
        dtype=parse_dtype_code(_text(op.quant.comm_dtype, base.dtype if protocol.present else dtype)),
        remote_signal_enabled=base.remote_signal_enabled or family == 'hccl_signal', payload_matrix_bytes=matrix,
        send_counts=declaration.send_split_sizes.value_or(base.send_counts),
        recv_counts=declaration.recv_split_sizes.value_or(base.recv_counts),
        in_place_alias_witness=alias, reduction_op_kind=reduction,
        ready_time_skew_ns=base.ready_time_skew_ns,
    )


_HYPER_VARIANTS = MappingProxyType({
    "hc_pre": "mhc_fused_native", "hc_pre_mix": "mhc_pre_mix", "hc_gate_mix": "mhc_pre_mix", "hc_post": "mhc_post_mix",
    "hc_post_mix": "mhc_post_mix",
    "mhc_post_collapse": "mhc_post_mix", "hc_pre_sinkhorn": "mhc_sinkhorn", "hc_sinkhorn": "mhc_sinkhorn",
    "attn_res_fwd": "attn_res_prefix", "attn_res_prefix": "attn_res_prefix",
    "engram_gate": "engram_gate", "text_gated_residual": "text_gated_residual",
    "mhc_pre_mix": "mhc_pre_mix", "mhc_post_mix": "mhc_post_mix", "mhc_sinkhorn": "mhc_sinkhorn",
    "hc_post_fused": "mhc_post_mix", "hc_combine": "mhc_post_mix", "hc_final_collapse_mix": "mhc_post_mix",
})
def _hyper_conn_spec(op: OpSpec, family: str, dtype: str, rows: int, width: int) -> HyperConnKernelSpec:
    kernels = _kernels(op)
    if kernels.hyper_connection.present:
        return kernels.hyper_connection.value
    pointwise = op.execution.pointwise
    variant = _HYPER_VARIANTS.get(op.recipe, _HYPER_VARIANTS.get(family, 'mhc_fused_native'))
    tokens = op.execution.token_work.tokens.value_or(op.local_shape[0] if op.local_shape else rows)
    width = pointwise.hidden_size.value_or(width)
    branches = pointwise.hc_mult.value_or(op.local_shape[-2] if len(op.local_shape) == 3 else 1)
    base = HyperConnKernelSpec(
        variant=operator_choice(variant, ("mhc_pre_mix", "mhc_post_mix", "mhc_sinkhorn", "mhc_fused_native",
                                          "text_gated_residual", "attn_res_prefix", "engram_gate")),
        tokens=tokens, hidden_size=width, dtype=parse_dtype_code(dtype),
    )
    if variant == "attn_res_prefix":
        return replace(base, attn_res=Slot.of(AttnResParams(0, 0, tokens)))
    if variant == "engram_gate":
        active = sum(kernels.active_mask.value) if kernels.active_mask.present else tokens
        return replace(base, engram_gate=Slot.of(EngramGateParams(active, width, branches)))
    if variant == "text_gated_residual":
        return replace(base, text_gated=Slot.of(TextGatedResidualParams(branches, width * branches, 0)))
    return replace(base, mhc=Slot.of(MhcParams(branches, has_collapse=op.recipe == 'mhc_post_collapse')))


_DIFFUSION_SPARSE = frozenset({"block_sparse", "eagle_bsa", "rainfusion_attention", "ada_bsa", "eagle_qbsa"})
_DIFFUSION_FAMILIES = _DIFFUSION_SPARSE | {
    "diffusion", "norm_rope_concat", "adalayernorm", "laurel", "eagle_ffn", "quant_four_over_six_a5",
}
def _diffusion_spec(op: OpSpec, family: str, dtype: str, output_dtype: str, rows: int, width: int,
                    features: Slot[DiffusionFeatureConfig]) -> DiffusionKernelSpec:
    kernels = _kernels(op)
    if kernels.diffusion.present:
        return replace(kernels.diffusion.value, features=features)
    variant = op.recipe if family == "diffusion" else family
    feature = features.value if features.present else None
    block_q, block_k = kernels.block_shape.value_or((0, 0))
    sparse_step = op.phase == "denoise_step" and kernels.sparse_keep_blocks.present and bool(block_q)
    if sparse_step:
        method = feature.sparse_attention_op if feature else "block_sparse"
        variant = "rainfusion_attention" if method == "rainfusion" else method
    if variant not in _DIFFUSION_FAMILIES or variant == "diffusion":
        variant = "eagle_bsa"
    base = DiffusionKernelSpec(
        variant=operator_choice(variant, ("block_sparse", "rainfusion_attention", "ada_bsa", "eagle_bsa", "eagle_qbsa",
                                          "norm_rope_concat", "adalayernorm", "laurel", "eagle_ffn", "quant_four_over_six_a5")),
        dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype), features=features,
        cfg_branches=feature.cfg_branches if feature else 1, ulysses_degree=feature.ulysses_degree if feature else 1,
        ring_degree=feature.ring_degree if feature else 1,
    )
    if variant in _DIFFUSION_SPARSE:
        layout = _storage_format(_operands(op).semantic_layout.value_or("BNSD"))
        shape = kernels.q_shape.value_or(op.local_shape)
        if sparse_step:
            seq, kv_seq, heads, width = op.local_shape
            batch = op.execution.attention.attention_batch.value_or(1)
        elif len(shape) == 4:
            batch, heads, seq, width = shape if layout == "BNSD" else (shape[0], shape[2], shape[1], shape[3])
            kv_shape = kernels.kv_shape.value_or(())
            kv_seq = kv_shape[2 if layout == "BNSD" else 1] if len(kv_shape) == 4 else (kv_shape[0] if kv_shape else seq)
        else:
            seq, heads = (*shape, 1, 1)[:2]
            batch, kv_seq = 1, seq
        keep = kernels.sparse_keep_blocks.value_or(0)
        return replace(base, sparse_attn=Slot.of(DiffusionSparseAttnParams(
            batch, heads, width, seq, kv_seq, block_q, block_k,
            1 - keep * block_k / kv_seq if sparse_step and kv_seq else 0.0,
            (seq // block_q) * keep if sparse_step else 0,
            (seq // block_q) * (kv_seq // block_k) if sparse_step and block_k else 0,
            layout, parse_dtype_code(_text(op.quant.query_dtype, dtype)),
            parse_dtype_code(_text(op.quant.kv_cache_dtype, dtype)),
            any('lse' in name for name in op.returns), False,
        )))
    if variant == "norm_rope_concat":
        shape = kernels.q_shape.value_or(op.local_shape)
        batch, seq, heads, dim = shape if len(shape) == 4 else (1, rows, 1, width)
        encoder = kernels.encoder_q_shape.value_or(())
        return replace(base, norm_rope=Slot.of(DiffusionNormRopeParams(
            batch, heads, dim, seq, encoder[1] if len(encoder) > 1 else 0,
        )))
    return replace(base, block=Slot.of(DiffusionBlockParams(
        op.execution.token_work.tokens.value_or(rows), op.execution.pointwise.hidden_size.value_or(width), 0,
        activation=operator_choice(op.execution.pointwise.activation.value_or("gelu"), ('none', 'gelu', 'silu', 'swiglu')),
        quant_block_size=op.quant.group_size.value_or(0), packed_weight_bytes=op.quant.packed_weight_bytes.value_or(0),
    )))


def _rotary_params(
    op: OpSpec, family: str, heads: int, width: int, *, coefficient_dtype: str | DTypeCode = DTypeCode.FP32,
) -> RotaryParams:
    attention = op.execution.attention
    if attention.rope_parameters.present:
        return attention.rope_parameters.value
    rotary_dim = attention.rotary_dim.value_or(width)
    semantics = op.semantics.value if op.semantics.present else None
    positional = semantics if isinstance(semantics, RotaryPositionalSemantics) else None
    return RotaryParams(
        rotary_dim, rotary_dim, attention.heads.value_or(heads), attention.head_dim.value_or(width),
        parse_dtype_code(coefficient_dtype),
        family == 'inplace_partial_rotary_mul' or 'inplace_partial' in op.recipe,
        interleaved=positional is not None and positional.rope_variant == "interleaved_1d",
        coefficient_sections=positional.section_dims if positional and positional.rope_variant == "mrope_3d" else (),
    )


# Algebraic projection of the producer contracts. Physical costing continues
# to use the executable ABI, including its selected tiling and placement.
_SEMANTIC_DTYPES = MappingProxyType({
    **{dtype.value: dtype for dtype in DTypeCode},
    "fp8": DTypeCode.FP8_E4M3, "fp8_e4m3fn": DTypeCode.FP8_E4M3, "fp4": DTypeCode.FP4_E2M1,
    "e8m0": DTypeCode.FP8_E8M0, "ue8m0": DTypeCode.FP8_E8M0,
    "mx_fp4": DTypeCode.MXFP4, "mx_fp8": DTypeCode.MXFP8,
    "packed_int64_fp32": DTypeCode.INT64,
})
_MLA_FAMILIES = frozenset({"mla", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv"})
_INDEXER_FAMILIES = frozenset({"sparse_indexer", "indexer", "lightning_indexer", "pooled_indexer"})
_ROUTING_FAMILIES = frozenset({
    "routing", "moe_routing", "moe_gating_topk", "moe_gating_topk_hash", "moe_init_routing",
    "moe_group_list", "moe_unpermute_finalize", "mc2", "mc2_protocol", "moe_transport",
})
_OTHER_COLLECTIVES = frozenset({
    "collective", "collectives", "pp_p2p", "hccl_boundary", "hccl_local", "hccl_signal", *_COLLECTIVE_FAMILY_ALIASES,
})
_MESH_AXES = frozenset(literal_names(MeshAxisName))


def _semantic_dtype(value: str, default: DTypeCode = DTypeCode.BF16) -> DTypeCode:
    if not value.strip() or value in {"none", "auto"}:
        return default
    normalized = canonical_format(value.lower())
    return _SEMANTIC_DTYPES.get(normalized, default)


def _reduction(
    dtype: DTypeCode = DTypeCode.FP32, *,
    order: ReductionOrderKind = ReductionOrderKind.PAIRWISE_TREE,
) -> ReductionTreeSpec:
    return ReductionTreeSpec((-1,), order, 1, dtype, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)


def _quant_plane(
    dtype: DTypeCode, scale: str = "", *, group_size: int = 0, layout: str = "",
    granularity: str = "", zero_point: str = "",
) -> QuantPlaneSpec:
    scale_dtype = Slot.of(_semantic_dtype(scale, DTypeCode.FP32)) if scale and scale != "none" else EMPTY_SLOT
    scheme: Literal["unquantized", "per_tensor", "per_channel", "per_token", "per_group", "mx_block"]
    if dtype in {DTypeCode.MXFP4, DTypeCode.MXFP8}:
        scheme = "mx_block"
    elif group_size:
        scheme = "per_group"
    elif granularity in {"per_token", "per_row"}:
        scheme = "per_token"
    elif granularity == "per_channel":
        scheme = "per_channel"
    else:
        scheme = "per_tensor" if scale_dtype.present else "unquantized"
    storage_format: Literal["nd", "nz", "fractal_z", "nc1hwc0", "packed_int4x2"] = "nd"
    if dtype == DTypeCode.INT4:
        storage_format = "packed_int4x2"
    elif layout in {"NZ", "FRACTAL_NZ"}:
        storage_format = "nz"
    elif layout in {"FRACTAL_Z", "FRACTAL_ZN"}:
        storage_format = "fractal_z"
    elif layout == "NC1HWC0":
        storage_format = "nc1hwc0"
    return QuantPlaneSpec(
        scheme, dtype, scale_dtype, Slot.of(_semantic_dtype(zero_point)) if zero_point else EMPTY_SLOT,
        Slot.of(-1) if group_size else EMPTY_SLOT, group_size=Slot.of(group_size) if group_size else EMPTY_SLOT,
        storage_format=storage_format,
    )


def _linear_algebra(op: OpSpec, family: str) -> LinearSemantics:
    quant = op.quant
    abi = op.precision_abi.value if op.precision_abi.present else None
    dtype = _semantic_dtype(op.dtype)
    accum = _semantic_dtype(abi.accum_dtype, DTypeCode.FP32) if abi else quant.accum_dtype.value_or(DTypeCode.FP32)
    act = _semantic_dtype(abi.input_dtype if abi else quant.input_format.text_or(""), quant.input_dtype.value_or(dtype))
    weight = _semantic_dtype(
        abi.weight_dtype if abi else quant.weight_format.text_or(""), quant.weight_dtype.value_or(dtype),
    )
    output = _semantic_dtype(
        abi.output_dtype if abi else quant.output_format.text_or(""), quant.output_dtype.value_or(dtype),
    )
    matrix = _matrix_execution(op)
    grouped = (matrix.grouped.present or matrix.group_list_values.present
               or bool(op.sharding.group_rows or op.execution.lowering.matrix_group_rows)
               or family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"})
    trans_a, trans_b = _matrix_transposes(op)
    bias = op.execution.pointwise.bias.value_or(False)
    act_plane = _quant_plane(
        act, abi.act_scale_dtype if abi else quant.activation_scale_format.text_or(""),
        group_size=(abi.act_group_size if abi else 0) or quant.activation_group_size.value_or(0),
        granularity="per_token" if (abi.activation_quant_mode if abi else quant.activation_quant_mode.value_or("none"))
        == "dynamic_per_token" else "",
    )
    weight_plane = _quant_plane(
        weight, abi.weight_scale_dtype if abi else quant.weight_scale_format.text_or(""),
        group_size=(abi.weight_block[-1] if abi and abi.weight_block else quant.group_size.value_or(0)),
        layout=abi.weight_layout if abi else op.ports.layout_b.value_or(quant.weight_layout.value_or("ND")),
        granularity=quant.scale_granularity.text_or(""), zero_point=abi.weight_offset_dtype if abi else "",
    )
    return LinearSemantics(
        transpose_a=trans_a, transpose_b=trans_b, has_bias=bias, accum_dtype=accum, reduction=_reduction(accum),
        epilogue_order=(
            *(("bias",) if bias else ()),
            *(("scale",) if act_plane.scale_dtype.present or weight_plane.scale_dtype.present else ()),
            *(("activation",) if family == "dequant_swiglu_quant"
              or (matrix.mx_quant.present and matrix.mx_quant.value.epilogue_activation == "swiglu") else ()),
            *(("cast",) if abi and abi.explicit_cast_on_exit else ()),
        ),
        group_mode="grouped" if grouped else "batched" if family == "batch_matmul" else "none",
        group_list_encoding=matrix.grouped.value.group_list_type if matrix.grouped.present else "cumsum" if grouped else "none",
        act_quant=act_plane, weight_quant=weight_plane,
        bias_quant=Slot.of(_quant_plane(accum)) if bias else EMPTY_SLOT, output_quant=_quant_plane(output),
        packed_subregions=_packed_subregions(op),
    )


def _packed_subregions(op: OpSpec) -> tuple[PackedSubregionSpec, ...]:
    roles: tuple[Literal["q", "k", "v", "gate", "up", "q_nope", "q_pe", "kv_latent", "k_pe", "z", "b", "a"], ...] = (
        "q", "k", "v", "gate", "up", "q_nope", "q_pe", "kv_latent", "k_pe", "z", "b", "a",
    )
    stride = max((part.columns.stop for part in op.ports.packed_projection_slices), default=0)
    if op.recipe == "linear_qkvbfg_a" and len(op.local_shape) == 3:
        stride = op.local_shape[1]
    return tuple(
        PackedSubregionSpec(
            operator_choice(role, roles), -1, 1, stride, part.columns.start, part.columns.stop - part.columns.start,
        )
        for part in op.ports.packed_projection_slices
        if (role := part.port.value) in roles and 0 <= part.columns.start < part.columns.stop
    )


def _attention_algebra(
    op: OpSpec, family: str, cache: CacheDtypeBinding, layer: LayerPlan | None,
) -> AttentionSemantics:
    attention = op.execution.attention
    declared = _attention_geometry(op)
    geometry = declared.value if declared.present else None
    mla = geometry.mla.value if geometry and geometry.mla.present else None
    latent = mla.kv_lora_rank if mla else attention.kv_lora_rank.value_or(layer.kv_lora_rank if layer else 0)
    is_mla = bool(mla or latent or family in _MLA_FAMILIES)
    _, _, heads, width = (*op.local_shape, 0, 0, 0, 0)[:4]
    heads = geometry.num_q_heads if geometry else attention.heads.value_or(op.sharding.local_heads.value_or(heads))
    width = geometry.head_dim if geometry else attention.head_dim.value_or(width)
    kv_heads = geometry.num_kv_heads if geometry else attention.kv_heads.value_or(
        op.ports.kv_ports[0].heads if op.ports.kv_ports else (1 if is_mla else heads),
    )
    rope = mla.qk_rope_head_dim if mla else attention.rotary_dim.value_or(layer.qk_rope_head_dim if layer else 0)
    nope = mla.qk_nope_head_dim if mla else ((layer.qk_nope_head_dim or max(0, width - rope)) if layer else max(0, width - rope))
    if not is_mla:
        nope = max(0, width - rope)
    q_rank = mla.q_lora_rank if mla else (layer.q_lora_rank if layer else 0)
    window = geometry.window_size if geometry else (layer.window if layer else 0)
    causal = geometry.causal if geometry else not attention.noncausal.value_or(
        op.recipe == "catalog_vision_attention" or (layer.noncausal_attention if layer else False),
    )
    paged = geometry.paged.value if geometry and geometry.paged.present else None
    view = attention.attention_tensor_view
    layout = geometry.kv_layout if geometry else attention.kv_layout.value_or(
        view.value.kv_layout.value_or(cache.kv_layout) if view.present else cache.kv_layout,
    )
    cache_dtype = _semantic_dtype(geometry.kv_dtype if geometry else cache.main_kv_dtype)
    cache_dtype = op.quant.kv_cache_dtype.value_or(cache_dtype)
    representation = attention.cache_format
    k_plane = _quant_plane(
        representation.value.dtype if representation.present else cache_dtype,
        representation.value.scale_dtype.text_or("") if representation.present else "",
        group_size=representation.value.group_size.value_or(0) if representation.present else 0,
        layout=layout,
    )
    v_plane = k_plane
    for port in op.ports.kv_ports:
        if port.port.value in {"key", "k"}:
            k_plane = replace(k_plane, storage_dtype=port.dtype)
        elif port.port.value in {"value", "v"}:
            v_plane = replace(v_plane, storage_dtype=port.dtype)
    parallel = geometry.cp.value if geometry and geometry.cp.present else None
    pcp = parallel.pcp_degree if parallel else op.sharding.pcp.value_or(1)
    dcp = parallel.dcp_degree if parallel else op.sharding.dcp_degree.value_or(1)
    zigzag = parallel.dual_chunk_load_balanced if parallel else False
    cp = Slot.of(ContextParallelSemantics(
        pcp, dcp, "ring_zigzag" if zigzag else "kv_head_striped" if dcp > 1 else "contiguous_prefix",
        _reduction(order=ReductionOrderKind.CROSS_RANK_RING if pcp > 1 else ReductionOrderKind.CROSS_RANK_TREE),
        "diagonal_two_chunk" if zigzag else "varlen_prefix" if causal else "none",
    )) if max(pcp, dcp) > 1 else EMPTY_SLOT
    sparse = attention.indexed_attention_geometry.present or (
        geometry is not None and geometry.variant in {"dsa_sparse_mla", "mqsmla_v41", "sharedkv"}
    )
    absorbed = mla.absorbed if mla else not attention.unabsorbed_mla_prefill.value_or(op.phase.endswith("prefill"))
    owner = layer.kv_owner_layer_id if layer and layer.kv_owner_layer_id >= 0 else op.layer
    return AttentionSemantics(
        "mha_gqa" if not is_mla else "sparse_dsa_mla" if sparse else "mla_absorbed_decode"
        if absorbed and not op.phase.endswith("prefill") else "mla_lora_q" if q_rank else "mla_direct_q",
        heads, kv_heads, nope, rope,
        geometry.v_head_dim if geometry else attention.v_head_dim.value_or(
            attention.value_head_dim.value_or(layer.v_head_dim or width if layer else width),
        ),
        Slot.of(latent) if latent else EMPTY_SLOT, attention.softmax_scale.value_or(1 / sqrt(max(1, nope + rope))),
        _reduction(), "none" if not causal else "sliding_window" if window else "causal",
        Slot.of(window) if window else EMPTY_SLOT, paged.has_sinks if paged else False,
        "paged_slot_index" if paged or layout.startswith("PA_") or (view.present and view.value.block_table.present)
        else "contiguous_offset",
        k_plane, v_plane, owner, cp,
    )


def _recurrent_algebra(op: OpSpec, family: str, cache: CacheDtypeBinding, layer: LayerPlan | None) -> RecurrentSemantics:
    recurrent = op.execution.recurrent
    declared = _kernels(op).recurrent
    geometry = declared.value if declared.present else None
    gdn = geometry.gdn.value if geometry and geometry.gdn.present else None
    kda = geometry.kda.value if geometry and geometry.kda.present else None
    conv = geometry.causal_conv.value if geometry and geometry.causal_conv.present else None
    convolution = conv is not None or family in _CONVOLUTIONS
    mechanism = recurrent.recurrent_attention_kind.text_or(layer.attention if layer else family)
    prefill = op.phase.endswith("prefill")
    heads = op.execution.attention.heads.value_or(op.sharding.local_heads.value_or(layer.linear_heads if layer else 0))
    key_heads = _kernels(op).key_heads.value_or(heads)
    q, k, v = (gdn.hq, gdn.hk, gdn.hv) if gdn else (kda.heads, kda.key_heads, kda.heads) if kda else (key_heads, key_heads, heads)
    dk = gdn.dk if gdn else kda.dk if kda else recurrent.dk.value_or(layer.linear_key_head_dim if layer else 0)
    dv = gdn.dv if gdn else kda.dv if kda else recurrent.dv.value_or(layer.linear_head_dim if layer else 0)
    is_kda = bool(kda) or mechanism == "kda"
    is_mamba = mechanism in {"mamba", "ssm"}
    state_dtype = op.quant.state_dtype.value_or(_semantic_dtype(
        geometry.state_dtype if geometry else cache.mamba_ssm_state_dtype, DTypeCode.FP32,
    ))
    state = Slot.of(RecurrentStatePlaneSpec(
        "kda_recurrent_ssm" if is_kda else "mamba_ssm" if is_mamba else "gdn_recurrent_ssm",
        (v, dv, dk) if recurrent.state_layout.value_or("V,K") == "V,K" else (v, dk, dv),
        state_dtype, op.layer,
    )) if not convolution and v and dk and dv else EMPTY_SLOT
    kernel_width = conv.kernel_width if conv else recurrent.kernel_width.value_or(layer.conv_kernel if layer else 0)
    history = recurrent.history_shape.value_or(())
    conv_width = conv.channels if conv else op.local_shape[-1] if op.local_shape else 0
    history_shape = history[-2:] if len(history) >= 2 else (max(0, kernel_width - 1), conv_width)
    conv_state = Slot.of(RecurrentStatePlaneSpec(
        "short_conv_window", history_shape, _semantic_dtype(layer.conv_state_dtype if layer else cache.mamba_conv_state_dtype),
        op.layer,
    )) if convolution and kernel_width else EMPTY_SLOT
    return RecurrentSemantics(
        "short_conv_only" if convolution else "kda_chunk" if is_kda else "mamba2_ssd" if is_mamba
        else "gdn_chunk_delta" if prefill else "gdn_recurrent_step",
        q, k, v, dk, dv, Slot.of(kernel_width) if kernel_width else EMPTY_SLOT,
        recurrent.wy_cube_speculative_verify.value_or(False) or (prefill and gdn is not None),
        state, conv_state,
    )


def _moe_algebra(op: OpSpec, family: str, layer: LayerPlan | None) -> MoeRoutingSemantics:
    moe = op.execution.moe
    realization = moe.routing_realization.value if moe.routing_realization.present else None
    spec = _kernels(op).routing
    route = spec.value if spec.present else None
    experts = moe.num_experts.value_or(realization.num_logical_experts if realization else (
        route.num_experts if route else layer.num_experts if layer else 0
    ))
    top_k = moe.top_k.value_or(realization.top_k if realization else route.top_k if route else layer.top_k if layer else 1)
    score = moe.score_function.text_or(layer.router_mode if layer else "softmax")
    score_fn: Literal["softmax", "sigmoid", "identity"] = (
        "sigmoid" if score == "sigmoid" else "identity" if score in {"linear", "identity"} else "softmax"
    )
    groups = moe.groups.value_or(route.group_count if route else 1)
    correction = moe.correction_bias_elements.value_or(0) > 0 or (route is not None and route.has_correction_bias)
    selector: MoeSelector
    if moe.selection_mode.text_or("") in {"hash", "hash_table", "tid2eid"} or (
        family == "moe_gating_topk_hash" and moe.score_function.text_or("") != "sqrtsoftplus"
    ):
        selector = HashTableIdSelector(hash_modulus=experts, top_k=top_k)
    elif groups > 1 and score_fn != "identity":
        selector = GroupedTopkScoreSelector(
            score_fn=score_fn, num_expert_groups=groups, topk_group=moe.group_topk.value_or(route.group_topk if route else 1),
            use_correction_bias=correction, top_k=top_k,
        )
    else:
        selector = TopkScoreSelector(score_fn=score_fn, use_correction_bias=correction, top_k=top_k)
    renorm = moe.renorm.value_or(route.renormalize if route else bool(layer and layer.router_norm_topk))
    phase: Literal["gate_select", "permute_pack", "dispatch_comm", "combine_comm", "unpermute_unpack"] = "gate_select"
    if family in {"moe_unpermute_finalize"} or op.recipe == "route_unpack":
        phase = "unpermute_unpack"
    elif family in {"moe_init_routing", "moe_group_list"} or op.recipe == "route_pack":
        phase = "permute_pack"
    elif family in {"mc2", "mc2_protocol", "moe_transport", "alltoall", "alltoallv", "allgather", "reduce_scatter"}:
        phase = "combine_comm" if "combine" in op.recipe else "dispatch_comm"
    return MoeRoutingSemantics(
        phase, experts, realization.num_physical_experts if realization else experts,
        _transport(op).representative_expert_ids.value_or(()), selector,
        ExpertLogitWeightLaw(
            score_fn="sqrtsoftplus" if score in {"hash", "sqrtsoftplus"} else score_fn,
            renormalize_selected=renorm, denom_mode="plain_sum" if renorm else "none",
            routed_scaling_factor=moe.routed_scaling_factor.value_or(route.routed_scaling_factor if route else 1.0),
        ),
        zero_expert_count=moe.zero_experts.value_or(0),
    )


def _mesh_axis(value: str) -> TypeGuard[MeshAxisName]:
    return value in _MESH_AXES


def _collective_algebra(op: OpSpec, family: str, group: Slot[HcclCommGroup]) -> CollectiveSemantics:
    declaration = _collective(op)
    protocol = declaration.protocol.value if declaration.protocol.present else None
    kind = op.sharding.collective.text_or(declaration.collective_op.text_or(
        protocol.collective if protocol else _COLLECTIVE_FAMILY_ALIASES.get(family) or family,
    ))
    peer = op.sharding.peer_traffic
    matrix = protocol.payload_matrix_bytes if protocol else ()
    if not matrix and peer.present and kind == "alltoallv":
        matrix = tuple(row.payload_bytes for row in peer.value.rows)
        if peer.value.direction == "transpose" and matrix:
            matrix = tuple(tuple(row[column] for row in matrix) for column in range(len(matrix[0])))
    axis = _axis(op) or ("pp" if family == "pp_p2p" else "world")
    return CollectiveSemantics(
        operator_choice(kind if kind in _COLLECTIVES else "direct_peer",
                        ("allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer")),
        axis if _mesh_axis(axis) else "custom_subgroup",
        group.value.ranks if group.present else op.sharding.group_ranks or declaration.explicit_group_ranks.value_or(
            tuple(range(op.sharding.comm_group_size.value_or(op.sharding.steps.value + 1 if op.sharding.steps.present else 0))),
        ),
        Slot.of(_reduction(
            op.quant.accum_dtype.value_or(op.quant.comm_dtype.value_or(_semantic_dtype(op.dtype))),
            order=ReductionOrderKind.CROSS_RANK_RING if not protocol or protocol.algorithm in {"auto", "ring"}
            else ReductionOrderKind.CROSS_RANK_TREE,
        )) if kind in {"allreduce", "reduce_scatter"} else EMPTY_SLOT,
        tuple(tuple(round(size) for size in row) for row in matrix),
    )


def _pointwise_algebra(op: OpSpec, family: str) -> NormPointwiseSemantics:
    pointwise = op.execution.pointwise
    kind: Literal["rmsnorm", "add_rmsnorm", "add_rmsnorm_bias", "layernorm", "gated_rmsnorm", "pointwise", "cast"]
    if family in {"add_rmsnorm", "add_rmsnorm_quant", "rmsnorm_quant"}:
        kind = "add_rmsnorm_bias" if pointwise.norm_has_bias.value_or(False) else "add_rmsnorm"
    elif family in {"cast", "rmsnorm", "layernorm"}:
        kind = operator_choice(family, ("cast", "rmsnorm", "layernorm"))
    else:
        kind = "gated_rmsnorm" if family in {"gated_rmsnorm", "norm_gate"} else "pointwise"
    norm = kind not in {"pointwise", "cast"}
    activation = pointwise.activation.text_or(family)
    if activation == "swish":
        activation = "silu"
    act_kinds: tuple[Literal["none", "silu", "swiglu", "geglu", "gelu_tanh", "clipped_swiglu", "sigmoid", "softplus"], ...] = (
        "none", "silu", "swiglu", "geglu", "gelu_tanh", "clipped_swiglu", "sigmoid", "softplus",
    )
    dtype = _semantic_dtype(op.dtype)
    return NormPointwiseSemantics(
        kind, pointwise.norm_eps, pointwise.norm_weight_offset.value_or(0.0),
        pointwise.norm_has_weight.value_or(norm), pointwise.norm_has_bias.value_or(False),
        "pre_add_emit_both" if kind in {"add_rmsnorm", "add_rmsnorm_bias"} else "none",
        "norm_before_gate" if kind == "gated_rmsnorm" else "none",
        Slot.of(_reduction(op.quant.accum_dtype.value_or(DTypeCode.FP32))) if norm else EMPTY_SLOT,
        ActivationScalarSpec(operator_choice(activation, act_kinds) if activation in act_kinds else "none"),
        Slot.of(CastConversionSpec(
            op.quant.input_dtype.value_or(_semantic_dtype(op.quant.input_format.text_or(""), dtype)),
            op.quant.output_dtype.value_or(_semantic_dtype(op.quant.output_format.text_or(""), dtype)),
            RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
        )) if kind == "cast" else EMPTY_SLOT,
    )


def _bound_vector(
    op: OpSpec, abi: ResolvedAbiCapability, inputs: tuple[TensorPortContract, ...],
    outputs: tuple[TensorPortContract, ...], values: _Values, norm_eps: float,
) -> Slot[VectorSemantics]:
    declaration = op.semantics.value if op.semantics.present else None
    if isinstance(declaration, VectorSemantics):
        if abi.abi_id == "GroupedMatmulSituQuant":
            return Slot.of(declaration)
        named_inputs = {port.port_name: port for port in inputs}
        named_outputs = {port.port_name: port for _, port in declaration.outputs}
        named_outputs.update((port.port_name, port) for port in outputs)
        return Slot.of(replace(
            declaration,
            inputs=tuple((name, named_inputs[port.port_name] if port.port_name in named_inputs
                          else inputs[index] if len(inputs) == len(declaration.inputs) else port)
                         for index, (name, port) in enumerate(declaration.inputs)),
            outputs=tuple((name, named_outputs[port.port_name]) for name, port in declaration.outputs),
        ))
    symbol = abi.aclnn_symbol.removeprefix(cann_symbols.CANN_ENTRY_PREFIX)
    if "AttnResFwd" in abi.device_kernel_expansion or abi.aclnn_symbol == "_C_ascend.attn_res_fwd":
        geometry = _kernels(op).hyper_connection
        if geometry.present and geometry.value.attn_res.present:
            return Slot.of(_attn_res_vector(op, geometry.value.attn_res.value, inputs, outputs, norm_eps))
    if "PadV3" in abi.device_kernel_expansion:
        device = "PadV3"
    else:
        device = abi.device_kernel_expansion[-1] if abi.device_kernel_expansion else symbol
    device = device.removeprefix(cann_symbols.CANN_ENTRY_PREFIX)
    if not outputs or len(outputs) != 1:
        return EMPTY_SLOT
    output, = outputs
    shape = output.logical_shape
    dtype = _semantic_dtype(output.dtype)
    refs = tuple((f"input_{index}", port) for index, port in enumerate(inputs))
    operands = tuple(name for name, _ in refs)
    terms: tuple[VectorTermBinding, ...]
    if device in {"Cast", "CastV2"} and len(refs) == 1:
        arithmetic_dtype = op.quant.input_dtype.value_or(_semantic_dtype(op.quant.input_format.text_or(op.dtype)))
        terms = (vector_cast("result", operands[0], shape, _semantic_dtype(inputs[0].dtype), dtype,
                             arithmetic_dtype=Slot.of(arithmetic_dtype)),)
    elif device == "LogicalNot" and len(refs) == 1:
        terms = (VectorTermBinding("result", "unary", "not", operands, shape, DTypeCode.BOOL),)
    elif device == "LogicalAnd" and len(refs) == 2:
        terms = (VectorTermBinding("result", "binary", "and", operands, shape, DTypeCode.BOOL),)
    elif device in {"Fill", "InplaceFillScalar", "InplaceZero", "MemSet"}:
        scalar = _matrix_execution(op).group_list_values
        fill_value = scalar.value[0] if scalar.present else 0
        refs = ()
        terms = (VectorTermBinding("result", "fill", "constant", (fill_value,), shape, dtype),)
    elif device == "BroadcastTo" and len(refs) == 1:
        if not values[0]["materialized"]:
            return Slot.of(VectorSemantics((), (), ()))
        terms = (VectorTermBinding("result", "broadcast", "expand", operands, shape, dtype),)
    elif (device in {"MaskedFill", "InplaceMaskedFillScalar"} and len(refs) in {2, 3}
          and sum(port.dtype == "bool" for _, port in refs) == 1):
        refs = tuple((name, port) for name, port in refs if port.port_name != "fill_value")
        mask = next(name for name, port in refs if port.dtype == "bool")
        payload = next(name for name, port in refs if port.dtype != "bool")
        terms = (
            VectorTermBinding("predicate", "broadcast", "expand", (mask,), shape, DTypeCode.BOOL),
            VectorTermBinding("result", "select", "where", ("predicate", 0, payload), shape, dtype),
        )
    elif device == "PadV3" and len(refs) == 1 and len(inputs[0].logical_shape) == len(shape):
        source = op.ports.input_shape.value_or(inputs[0].logical_shape)
        layout = op.ports.target_layout
        destination = layout.value.storage_shape.value_or(output.physical_shape) if layout.present else output.physical_shape
        extra = prod(destination) - prod(source)
        if extra < 0 or any(left > right for left, right in zip(source, destination, strict=True)):
            raise ModelingError(f"vector_pad_source_outside_output:{op.op_id}")
        output = replace(output, physical_shape=destination, physical_bytes=ceil(prod(destination) * dtype_bytes(dtype)))
        size = ceil(prod(source) * dtype_bytes(dtype))
        refs = ((operands[0], replace(inputs[0], logical_shape=source, payload_bytes=size, physical_bytes=size)),)
        item_bits = round(8 * dtype_bytes(dtype))
        placement = Slot.of(BitAffineIndexMap(
            source, 0, BitAffineIndexMap.dense_strides(destination, item_bits), item_bits,
        )) if 0 not in source else EMPTY_SLOT
        terms = (
            VectorTermBinding("padding", "fill", "constant", (0,), (extra,), dtype),
            VectorTermBinding("result", "indexed_move", "pad", (operands[0], "padding"), source, dtype,
                              result_shape=Slot.of(destination), destination_index=placement),
        )
    elif (device in {"TensorMove", "ViewCopy", "InplaceCopy", "Slice"} and len(refs) == 1
          and inputs[0].logical_shape == shape and not op.vector_ops):
        terms = (VectorTermBinding("result", "indexed_move", "copy", operands, shape, dtype),)
    else:
        return EMPTY_SLOT
    return Slot.of(VectorSemantics(tuple((PortName(name), port) for name, port in refs),
                                   terms, ((PortName("result"), output),)))


def _affine_vector_semantics(
    transfer: AffineTransfer, inputs: tuple[TensorPortContract, ...], outputs: tuple[TensorPortContract, ...],
) -> VectorSemantics:
    source, destination = transfer.source, transfer.destination
    source_dtype, output_dtype = _semantic_dtype(source.dtype), _semantic_dtype(destination.dtype)
    if transfer.kind == "Cast":
        term = vector_cast("result", "src", destination.shape, source_dtype, output_dtype)
    else:
        term = VectorTermBinding("result", "indexed_move", "copy", ("src",), source.shape, source_dtype,
                                 result_dtype=Slot.of(output_dtype), result_shape=Slot.of(destination.shape))
    term = replace(
        term,
        source_index=Slot.of(BitAffineIndexMap(source.shape, source.offset_bits, source.strides_bits, source.elem_bits))
        if 0 not in source.shape else EMPTY_SLOT,
        destination_index=Slot.of(BitAffineIndexMap(
            destination.shape, destination.offset_bits, destination.strides_bits, destination.elem_bits,
        )) if 0 not in destination.shape else EMPTY_SLOT,
    )
    return VectorSemantics(((PortName("src"), inputs[0]),), (term,), ((PortName("result"), outputs[0]),))


def _attn_res_vector(
    op: OpSpec, geometry: AttnResParams, inputs: tuple[TensorPortContract, ...],
    outputs: tuple[TensorPortContract, ...], norm_eps: float,
) -> VectorSemantics:
    rows, width = op.local_shape[0], op.local_shape[1]
    row = (rows, width)
    fp32 = DTypeCode.FP32
    dtype = _semantic_dtype(op.dtype)
    source = {port.port_name: port for port in inputs}
    for operand in op.ports.tensor_inputs:
        name = operand.port.value
        if name not in source and operand.shape.present and operand.dtype.present:
            shape = operand.shape.value
            size = ceil(prod(shape) * dtype_bytes(operand.dtype.value))
            source[name] = TensorPortContract(
                name, "ND", operand.dtype.value, shape, shape, size, size,
                producer_op_id=operand.producer.value.value if operand.producer.present else "",
                producer_port_name=operand.producer_port.value.value if operand.producer_port.present else "output",
            )
    prefix = "prefix_sum"
    terms: list[VectorTermBinding] = []
    if geometry.fuse_add:
        terms.extend((
            vector_cast("prefix32", prefix, row, dtype, fp32),
            vector_cast("addend32", "addend", row, dtype, fp32),
            VectorTermBinding("updated_prefix", "binary", "add", ("prefix32", "addend32"), row, fp32),
            vector_cast("raw_prefix", "updated_prefix", row, fp32, dtype),
        ))
        prefix = "raw_prefix"
    result = prefix
    if geometry.valid_history:
        bank_shape = (rows, geometry.valid_history, width)
        history = (rows, geometry.valid_history + 1, width)
        scores = (rows, geometry.valid_history + 1)
        bytes_used = ceil(prod(bank_shape) * dtype_bytes(dtype))
        bank = source["block_residual"]
        source["block_residual"] = replace(bank, logical_shape=bank_shape, physical_shape=bank_shape,
                                            payload_bytes=bytes_used, physical_bytes=bytes_used)
        terms.extend((
            VectorTermBinding("history", "indexed_move", "scatter", ("block_residual", prefix), history, dtype),
            vector_cast("history32", "history", history, dtype, fp32),
            vector_cast("norm_weight32", "norm_weight", (width,), dtype, fp32),
            vector_cast("proj_weight32", "proj_weight", (1, width), dtype, fp32),
            *rms_terms("score_norm", "history32", "norm_weight32", history, norm_eps),
            VectorTermBinding("project", "binary", "mul", ("score_norm", "proj_weight32"), history, fp32),
            VectorTermBinding("scores", "reduce", "sum", ("project",), history, fp32, reduction=Slot.of(_reduction())),
            VectorTermBinding("max_score", "reduce", "max", ("scores",), scores, fp32, reduction=Slot.of(_reduction())),
            VectorTermBinding("shift", "binary", "sub", ("scores", "max_score"), scores, fp32),
            VectorTermBinding("exp_scores", "unary", "exp", ("shift",), scores, fp32),
            VectorTermBinding("sum_scores", "reduce", "sum", ("exp_scores",), scores, fp32, reduction=Slot.of(_reduction())),
            VectorTermBinding("weights", "binary", "div", ("exp_scores", "sum_scores"), scores, fp32),
            VectorTermBinding("weighted", "binary", "mul", ("history32", "weights"), history, fp32),
            VectorTermBinding("mixed", "reduce", "sum", ("weighted",), history, fp32,
                              reduction=Slot.of(replace(_reduction(), axes=(-2,)))),
            vector_cast("mixed_narrow", "mixed", row, fp32, dtype),
        ))
        result = "mixed_narrow"
    hidden = result
    if geometry.output_norm:
        terms.extend((
            vector_cast("norm_x", result, row, dtype, fp32),
            vector_cast("output_gamma", "output_norm_weight", (width,), dtype, fp32),
            *rms_terms("output_norm", "norm_x", "output_gamma", row, norm_eps),
            vector_cast("hidden", "output_norm", row, fp32, dtype),
        ))
        hidden = "hidden"
    sources = {operand for term in terms for operand in term.operands if isinstance(operand, str)}
    sources.add("prefix_sum")
    results = {"prefix_out": prefix, "hidden_states": hidden, "materialized": result, "block_residual": prefix}
    updates = {item.port.value: item for item in op.ports.tensor_outputs}
    if not geometry.fuse_add:
        results.pop("prefix_out")
    if not geometry.output_norm and result == prefix:
        results["hidden_states"] = prefix
    return VectorSemantics(
        tuple((PortName(name), port) for name, port in source.items() if name in sources), tuple(terms),
        tuple((PortName(results[port.port_name]), port) for port in outputs if port.port_name in results
              and not (port.port_name in updates and updates[port.port_name].producer_port.present)),
        independent_rows=rows,
    )


def _algebraic_semantics(
    op: OpSpec, cache: CacheDtypeBinding, layer: LayerPlan | None, vocab_size: int, speculative_tokens: int, *,
    comm_group: Slot[HcclCommGroup] = EMPTY_SLOT,
) -> Slot[OpAlgebraicSemantics]:
    """Project typed producer declarations without changing executable lowering."""
    if op.semantics.present:
        return op.semantics
    family = _semantic_kind(op)
    token_work = op.execution.token_work
    attention = op.execution.attention
    if family in _MLA_FAMILIES or family in {"attention", "gqa", "compressed_attention"} or op.recipe == "catalog_vision_attention":
        return Slot.of(_attention_algebra(op, family, cache, layer))
    if family in _INDEXER_FAMILIES:
        geometry = _sparse_indexer_spec(op, op.dtype, op.local_shape[-1] if op.local_shape else 0,
                                       prod(op.local_shape[:-1]), cache)
        owner = layer.index_k_owner_layer_id if layer and layer.index_k_owner_layer_id >= 0 else op.layer
        return Slot.of(SparseIndexerSemantics(
            "quant_lightning_int8" if attention.quant_indexer_work.present or (
                _semantic_dtype(geometry.query_dtype) == DTypeCode.INT8
            ) else "lightning_fp16", geometry.index_heads, geometry.index_dim, geometry.topk_items,
            geometry.manager_block_size, owner, _reduction(),
        ))
    if family in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"}:
        width = op.local_shape[-1] if op.local_shape else 0
        rotary = _rotary_params(op, family, 1, layer.qk_rope_head_dim or width if layer else width)
        return Slot.of(RotaryPositionalSemantics(
            "interleaved_1d" if rotary.interleaved else "neox_1d", rotary.rotary_dim, (rotary.rotary_dim,),
            "cached_cos_sin_index",
        ))
    if family in _RECURRENT_FAMILIES:
        return Slot.of(_recurrent_algebra(op, family, cache, layer))
    if family in _ROUTING_FAMILIES or (
        _axis(op) == "ep" and family in _COLLECTIVES
        and (op.execution.moe.routing_realization.present or op.execution.moe.moe_transport_kind.present)
    ):
        return Slot.of(_moe_algebra(op, family, layer))
    if family in _COLLECTIVES | _OTHER_COLLECTIVES:
        return Slot.of(_collective_algebra(op, family, comm_group))
    if family in {"cache_transfer", "kv_offload_d2h", "kv_offload_h2d", "kv_offload_exchange"}:
        transfer = op.execution.memory.memfabric_call
        payload = round(op.link_bytes if family == "cache_transfer" else (
            transfer.value.payload_bytes.value_or(op.mte3_bytes) if transfer.present else op.mte3_bytes
        ))
        if payload > 0:
            host, device = MemoryPoolTier.HOST_DRAM, MemoryPoolTier.HBM
            src, dst = (device, device) if family == "cache_transfer" else (host, device) if family == "kv_offload_h2d" else (device, host)
            return Slot.of(TransferOffloadSemantics(logical_transfer=LogicalRegionTransfer(
                TransferPlaneKind.KV_CACHE, src, dst, payload, 0, 0,
            )))
        return EMPTY_SLOT
    if family in {"sampling", "acceptance"}:
        speculation = op.execution.speculation
        proposals = speculation.draft_proposal_tokens.value_or(speculative_tokens)
        draft = op.speculative_role.value_or("none") == "draft_step" or op.phase.startswith("draft")
        if draft or proposals:
            rng = speculation.consumes_rng.value_or(False)
            return Slot.of(SpeculationSamplingSemantics(
                "draft_propose" if draft else "rejection_resample" if family == "acceptance" else "target_verify",
                rng, "none" if draft else "target_sample" if rng else "target_greedy", proposals,
            ))
    if family in {"embedding", "logits"}:
        vocab = token_work.vocab_size.value_or(op.execution.speculation.draft_vocab_size.value_or(vocab_size))
        padded = token_work.vocab_padded_size.value_or(vocab)
        return Slot.of(EmbeddingSemantics(0, vocab, max(0, padded - vocab), is_output_head=family == "logits"))
    if family == "engram_gather" and token_work.table_id.present:
        return Slot.of(AuxiliaryModelSemantics("engram_lookup"))
    if family == "vision_patch_embed" and token_work.patch_embed_kind.present:
        return Slot.of(AuxiliaryModelSemantics("vit_patch_conv"))
    if family == "vision_projector":
        return Slot.of(AuxiliaryModelSemantics("vit_merger"))
    if family in {"gemm", "router", "batch_matmul", "dequant_swiglu_quant"} or _is_matrix(family, op):
        return Slot.of(_linear_algebra(op, family))
    if family in VECTOR_NORM_VARIANTS or family in GENERIC_ELEMENTWISE_FAMILIES or family in {
        "activation", "elementwise", "vector", "gated_rmsnorm", "norm_gate", "sigmoid", "softmax",
    }:
        return Slot.of(_pointwise_algebra(op, family))
    return EMPTY_SLOT


def _kernel_spec(
    op: OpSpec, graph: LogicalModelGraph,
    binding: ResolvedAbiCapability, outputs: tuple[LoweringValue, ...],
    case: Slot[Case] = EMPTY_SLOT, requests: tuple[RequestView, ...] = (), *,
    feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    comm_group: Slot[HcclCommGroup] = EMPTY_SLOT, runtime_env: Slot[RuntimeEnvSemantics] = EMPTY_SLOT,
    layer: Slot[LayerPlan] = EMPTY_SLOT, inputs: _Values = (),
    rotary_coefficient_dtype: str = "fp32",
    values: _ValuesById = MappingProxyType({}),
    vector: Slot[VectorSemantics] = EMPTY_SLOT,
) -> LeafKernelSpec:
    """[Cohesive-Pipeline] Select and bind the kernel-specific physical geometry."""
    family = "sparse_index_remap" if op.recipe == "sparse_index_remap" else _semantic_kind(op)
    if (family == "megamoe"
            and binding.implementation_id.removeprefix(cann_symbols.CANN_ENTRY_PREFIX) not in FUSED_MOE_IMPLEMENTATIONS):
        raise ModelingError(f"megamoe_compute_abi_required:{op.op_id}:{binding.implementation_id}")
    if (swiglu_boundary(op).text_or() == "grouped_epilogue"
            and binding.implementation_id not in GROUPED_SWIGLU_IMPLEMENTATIONS | {GROUPED_SITU_IMPLEMENTATION}):
        raise ModelingError(f"grouped_swiglu_epilogue_abi_required:{op.op_id}:{binding.implementation_id}")
    if op.recipe == "router_weight_gather":
        family = "gather_d"
    elif op.recipe in {"router_group_score_top2", "router_group_topk", "router_expert_topk"}:
        family = "topk"
    cache = graph.checkpoint_quant.cache_state_abi
    spec = _speculative_link(op, graph, family, feature_plan)
    routing = _routing_link(
        op, graph.parallel, spec,
        grouped_matrix=family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"},
    )
    if family == "megamoe" and not routing.present:
        routing = next(
            (realized for member in op.contraction_members
             if (realized := _routing_link(member, graph.parallel, spec, grouped_matrix=True)).present),
            EMPTY_SLOT,
        )
    if family == "megamoe" and not routing.present:
        geometry = op.execution.moe.megamoe_geometry.value
        counts = op.sharding.group_rows
        peers = geometry.base.world_size.value
        tokens, top_k = geometry.base.logical_rows.value, geometry.base.top_k.value
        if not counts:
            counts = next(
                (expert_rows for member in op.contraction_members if member.recipe == "grouped_gate_up"
                 and (expert_rows := member.execution.lowering.matrix_group_rows or member.sharding.group_rows)),
                (),
            )
        if not counts and layer.present:
            banks = layer.value.num_experts // peers
            per_bank, extra_banks = divmod(round(geometry.routed_rows), banks)
            counts = tuple(per_bank + (index < extra_banks) for index in range(banks))
        received = sum(counts)
        mean = tokens * top_k
        maximum = max(mean, received)
        # Probability routing already prices the fused frame on a representative
        # rank. Reuse its rounded expert counts and declared peer traffic.
        routing = Slot.of(RoutingRealizationContract(
            contract_id=f"{op.op_id}:probability_moments",
            routing_policy="balanced" if maximum == mean else "skewed",
            ep_world_size=peers, num_logical_experts=len(counts) * peers,
            num_physical_experts=len(counts) * peers, redundant_slots=0, top_k=top_k,
            global_routed_tokens=mean * peers, local_input_tokens=tokens, local_received_tokens=received,
            per_expert_token_counts=counts, active_experts_per_rank=sum(count > 0 for count in counts),
            mean_rank_received_tokens=mean, max_rank_received_tokens=maximum,
            straggler_skew_ratio=maximum / mean if mean else 1.0,
            straggler_rank_token_counts=counts if received == maximum else (),
            valid_tokens=tokens * peers, is_draft_layer=op.phase.startswith("draft"),
            verify_width=spec.value.verify_width if spec.present else 1, speculative=spec,
        ))
    dtype = op.dtype or _text(op.quant.comm_dtype) or (outputs[0]["dtype"] if outputs else "")
    if not dtype:
        raise ModelingError(f"kernel_tensor_dtype_required:{op.op_id}")
    width = op.local_shape[-1] if op.local_shape else 0
    rows = prod(op.local_shape[:-1]) if op.local_shape else 0
    output_dtype = outputs[0]["dtype"] if outputs else op.quant.output_format.text_or(dtype)
    if vector.present and not _kernels(op).hyper_connection.present and not _is_matrix(family, op):
        return VectorNormKernelSpec(
            variant="ssa", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype), vector_terms=vector,
        )
    diffusion = feature_plan.value.diffusion if feature_plan.present else EMPTY_SLOT
    implementation = binding.implementation_id
    if family in {"attention_metadata", "reduce"}:
        return _metadata_or_reduction_spec(op, family, binding, inputs, outputs)
    declarations = _kernels(op)
    if declarations.compression_pool.present:
        pool = declarations.compression_pool.value
        if family == "index_pool" and outputs and len(outputs[0]["logical_shape"]) == 2:
            output_rows, columns = outputs[0]["logical_shape"]
            pool = replace(pool, completed_rows=output_rows, width=columns)
        return VectorNormKernelSpec(
            variant="index_pool" if family == "index_pool" else "elementwise_generic",
            rows=pool.completed_rows, width=pool.width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
            compression_pool=Slot.of(pool),
        )
    if declarations.candidate_merge.present:
        merge = declarations.candidate_merge.value
        candidate_input = next((value["logical_shape"] for value in inputs
                                if len(value["logical_shape"]) == 4), ())
        if candidate_input:
            peers, tile_rows, top_k, _ = candidate_input
            merge = replace(merge, peers=peers, tile_rows=tile_rows, top_k=top_k)
        if binding.aclnn_symbol == "_merge_candidates":
            merge = replace(merge, route="presorted_merge")
        elif binding.aclnn_symbol == "_unpack_candidates":
            merge = replace(merge, route="full_sort",
                            sort_casts=any(kind.value == "Cast" for kind in op.execution.lowering.native_kinds))
        return VectorNormKernelSpec(
            variant="topk_sort", rows=merge.tile_rows, width=merge.top_k,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
            candidate_merge=Slot.of(merge),
        )
    if implementation in _VECTOR_TRITON_IDS:
        return VectorNormKernelSpec(
            variant="triton", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
            speculative=spec,
        )
    if op.recipe in {"moe_receive_reorder", "moe_combine_unorder"}:
        return VectorNormKernelSpec(
            variant="elementwise_generic", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if implementation in DEQUANT_SWIGLU_IMPLEMENTATIONS:
        return _matrix_spec(op, dtype, routing, "dequant_swiglu_quant")
    if implementation in GROUPED_SWIGLU_IMPLEMENTATIONS or implementation == GROUPED_SITU_IMPLEMENTATION:
        return _matrix_spec(op, dtype, routing, "grouped_moe")
    if implementation in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS:
        family = "dsa_sparse_mla"
    elif implementation == "ScatterPaCache" and family not in _CACHE_VARIANTS:
        family = "cache_store"
    if op.recipe == "catalog_vision_attention":
        tokens, _, heads, head_dim = op.local_shape
        sequences = tuple((length, length) for length in op.execution.attention.attention_seq_lens)
        return AttentionKernelSpec(
            variant="gqa_prefill", phase="prefill", batch_size=len(sequences),
            query_tokens=tokens, num_q_heads=heads, num_kv_heads=heads,
            head_dim=head_dim, v_head_dim=head_dim, sequences=sequences,
            causal=False, kv_layout="ND", kv_dtype=parse_dtype_code(dtype),
            query_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if family == "megamoe":
        return _moe_dispatch_spec(op, binding, family, routing, dtype, output_dtype, rows, width, layer)
    if family in _MC2_MATRIX_KINDS:
        m, n, k = op.local_shape
        contract = _transport(op).mc2_contract.value_or(Mc2MatrixDeclaration())
        gather = family in _AGMM_KINDS
        return MoeDispatchKernelSpec(
            variant="mc2_all_gather_matmul" if gather else "mc2_matmul_reduce_scatter",
            stage="mc2_gemm", tokens=contract.tokens_local.value_or(m) if gather else m,
            hidden_size=k if gather else n, dtype=parse_dtype_code(dtype),
            dispatch_dtype=parse_dtype_code(op.quant.input_format.text_or(dtype)),
            combine_dtype=parse_dtype_code(output_dtype),
            internal_chunks=contract.internal_chunks.value_or(1),
            independent_buffers=contract.independent_buffers.value_or(False),
        )
    if op.execution.lowering.program_kind.text_or("") == "matmul" or family in {"matrix", "grouped_gemm", "grouped_moe",
                                                            "mx_quant_matrix", "dequant_swiglu_quant"}:
        return _matrix_spec(op, dtype, routing, family)
    if family in {"native_fusion", "mla", "mla_prolog"} and (
        "mla_prolog" in binding.implementation_id or "mlaprolog" in binding.aclnn_symbol.lower()
    ):
        family = "mla_prolog"
    if (binding.aclnn_symbol in {"RmsNormRopeConcatFused", cann_symbols.NormRopeConcat}
            or binding.abi_id == "RmsNormRopeConcatFused" or implementation == "mindie_sd_norm_rope_concat"):
        return _diffusion_spec(op, "norm_rope_concat", dtype, output_dtype, rows, width, diffusion)
    if family in _DIFFUSION_FAMILIES or (op.phase == "denoise_step" and _kernels(op).sparse_keep_blocks.present):
        return _diffusion_spec(op, family, dtype, output_dtype, rows, width, diffusion)
    if family in {"attention", "qf", "mla", "mla_prolog", "paged_mla", "sharedkv", "flash_mla", "mqsmla", "dsa_sparse_mla"}:
        if binding.implementation_id == PCP_SPARSE_PREFILL and not _kernels(op).pcp_sparse_prefill.value_or(False):
            family = "dsa_sparse_mla"
        return _attention_spec(op, cache, graph.parallel, spec, family, layer, binding.implementation_id)
    if family in _CACHE_VARIANTS:
        variant, plane = _CACHE_VARIANTS[family]
        cache_dtype = (cache.prefill_kv_handoff_dtype.value if cache.prefill_kv_handoff_dtype.present else None) if graph.role == "pd_prefill" else None
        if (family == "indexer_quant_cache" or op.execution.attention.packed_cache.present
                and op.execution.attention.kv_plane_count == Slot.of(1)
                or binding.aclnn_symbol == "_write_mxfp4_indexer_cache_kernel"):
            return _index_quant_cache_spec(op, binding, inputs, outputs, spec)
        if implementation == "ScatterPaCache":
            dtype = op.quant.input_format.text_or(dtype)
            output_dtype = _text(op.quant.kv_cache_dtype, output_dtype)
            shape = next((tuple(value["logical_shape"]) for value in inputs
                          if value.get("consumer_field", value["output"]) in {"x", "key", "updates"}), op.local_shape)
            rows = _kernels(op).write_rows.value_or(shape[0] if len(shape) > 1 else int(bool(shape)))
            cache_size_dtype = "fp8_e4m3" if output_dtype == "fp8_e4m3fn" else output_dtype
            declared_row_bytes = op.execution.memory.cache_row_bytes
            row_shape = shape[1:] if len(shape) > 1 else shape
            row_bytes = (round(declared_row_bytes.value) if declared_row_bytes.present else
                         ceil(prod(row_shape) * dtype_bytes(cache_size_dtype)) if shape else 0)
        else:
            row_bytes = round(op.mte3_bytes / rows) if rows else 0
        representation = op.execution.attention.cache_format
        group_size, conversion_width = 0, 0
        native_quantization = op.execution.attention.direct_cache_write.value_or(False)
        if representation.present and representation.value.dtype.value != dtype:
            group_size = representation.value.group_size.value_or(0)
            conversion_width = width if native_quantization else width - representation.value.suffix_elements.value_or(0)
        return CacheCommitKernelSpec(
            variant=operator_choice(variant, ('scatter_pa_kv_cache', 'mla_latent_cache_store', 'index_cache_writer', 'sparse_kv_offload', 'ssm_state_commit', 'conv_state_commit', 'pd_kv_handoff_cast')), state_plane=operator_choice(plane, ('gqa_kv', 'mla_latent', 'index_k', 'ssm_state', 'conv_state', 'engram')), tokens=rows,
            row_bytes=row_bytes, source_dtype=parse_dtype_code(dtype),
            cache_dtype=parse_dtype_code(cache_dtype or output_dtype), cache_layout=cache.kv_layout, speculative=spec,
            cache_quant_group_size=group_size, cache_quant_width=conversion_width,
            native_cache_quantization=native_quantization and bool(group_size),
        )
    if (family in _RECURRENT_FAMILIES or op.recipe == "short_convolution"
            or (family == "triangular_solve" and binding.aclnn_symbol in _TRIANGULAR_SOLVE_ABIS)):
        return _recurrent_spec(op, graph, Slot.of(case.value.runtime) if case.present else EMPTY_SLOT,
                               requests, "short_convolution" if op.recipe == "short_convolution" else family,
                               rows, width, dtype, spec, binding)
    if family in {"sparse_indexer", "indexer", "lightning_indexer", "pooled_indexer"}:
        indexer = _sparse_indexer_spec(op, dtype, width, rows, cache)
        if indexer.pool_indexer.present:
            if not {cann_symbols.PoolKeyIndexer, "PoolKeyIndexer"} & {binding.abi_id, binding.aclnn_symbol, implementation}:
                raise ModelingError(f"pool_key_indexer_requires_selected_abi:{op.op_id}")
            index_output = next((value for value in outputs if value["dtype"] == "int32"), None)
            if index_output is None:
                raise ModelingError(f"pool_key_indexer_requires_index_output:{op.op_id}")
            physical_rows, index_columns = index_output["logical_shape"]
            returns_values = any(value["output"] == "sparse_values" for value in outputs)
            indexer = replace(
                indexer, query_tokens=physical_rows, return_values=returns_values, pool_indexer=Slot.of(replace(
                    indexer.pool_indexer.value, physical_rows=physical_rows, index_columns=index_columns,
                    return_values=returns_values,
                )),
            )
        return indexer
    if family == "key_pool" and binding.abi_id == "KeyPool":
        queries, index_width, hidden = op.local_shape
        return SparseIndexerKernelSpec(
            variant="dsa_indexer_prolog", query_tokens=queries, index_dim=index_width, scanned_rows=hidden,
            compress_ratio=op.execution.attention.compress_ratio.value_or(1), query_dtype=parse_dtype_code(dtype),
        )
    if family in _MOE_ROUTING_FAMILIES:
        return _moe_routing_spec(op, family, routing, dtype, output_dtype, rows, width)
    axis = _axis(op)
    if family in {"mc2", "mc2_protocol", "moe_transport"} or (
        axis == "ep" and family in {"alltoall", "alltoallv", "allgather", "reduce_scatter"}
        and (routing.present or op.execution.moe.moe_transport_kind.text_or("") or _transport(op).moe_dispatch.present)
    ):
        if not routing.present and family == "alltoall":
            routing = _uniform_moe_routing(op, dtype, rows, width, layer, graph.parallel, spec)
        return _moe_dispatch_spec(op, binding, family, routing, dtype, output_dtype, rows, width, layer)
    if family in _COLLECTIVES | _OTHER_COLLECTIVES:
        collective_family = _COLLECTIVE_FAMILY_ALIASES.get(family) or family
        return _collective_spec(op, collective_family, axis, dtype, comm_group, runtime_env,
                                inputs=inputs, outputs=outputs, values=values)
    if binding.implementation_id == "hc_inv_rms":
        return VectorNormKernelSpec(
            variant="elementwise_generic", rows=1, width=round(op.mte2_bytes / dtype_bytes(dtype)),
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if binding.implementation_id == "hc_affine":
        return VectorNormKernelSpec(
            variant="elementwise_generic", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if family in {"mhc", "hyper_connections"} or family in _HYPER_VARIANTS:
        return _hyper_conn_spec(op, family, dtype, rows, width)
    if family in {"gated_rmsnorm", "norm_gate"} and (
        implementation == "_layer_norm_fwd_1pass_kernel_npu" or op.recipe == "linear_output_norm_gate"
    ):
        return VectorNormKernelSpec(
            variant="elementwise_generic", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    prefill_rotary_shape = op.execution.attention.prefill_rotary_shape.value_or(())
    split_qkv = op.recipe in _SPLIT_QKV_ROPE_RECIPES
    partial_rope = implementation in {ROTARY_PARTIAL_ABI, "v41_partial_rotary"} or binding.abi_id == "InplacePartialRotaryMul"
    is_rotary = (implementation in {ROTARY_MUL_ABI, ROTARY_PRECOMPUTE_ABI} | _TRITON_ROTARY_ABIS or prefill_rotary_shape
                 or family in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"})
    heads = op.local_shape[-2] if is_rotary and len(op.local_shape) >= 3 else 1
    if prefill_rotary_shape:
        tokens, heads, width = prefill_rotary_shape
        rows = tokens * heads
    rotary = _rotary_params(op, family, heads, width, coefficient_dtype=rotary_coefficient_dtype) if is_rotary else None
    if partial_rope and rotary is not None:
        rotary = replace(rotary, partial_inplace=True, interleaved=True)
    if prefill_rotary_shape and rotary is not None:
        rotary = replace(rotary, coefficient_dtype=parse_dtype_code(dtype))
    if rotary and op.recipe in _DRAFT_CONTEXT_ROPE_RECIPES and len(op.local_shape) == 1:
        width = rotary.rotary_dim
        rows = op.local_shape[0] // width
        rotary = replace(rotary, head_dim=width, coefficient_dtype=parse_dtype_code(dtype))
    vector_variant: VectorNormVariant
    if split_qkv:
        vector_variant = "triton" if implementation in _TRITON_ROTARY_ABIS else "elementwise_generic"
    elif rotary:
        vector_variant = "inplace_partial_rotary_mul" if rotary.partial_inplace else "rotary_embedding"
    elif implementation in ALL_TRITON_IMPLEMENTATION_IDS:
        vector_variant = "triton"
    else:
        vector_family = family
        if family in _VECTOR_FAMILY_ALIASES:
            vector_family = _VECTOR_FAMILY_ALIASES[family]
        vector_variant = resolve_vector_norm_variant(
            op.op_id, vector_family, recipe=op.recipe,
            implementation_id=binding.implementation_id, aclnn_symbol=binding.aclnn_symbol,
        )
    pointwise = op.execution.pointwise
    if vector_variant in {"rmsnorm", "layernorm", "add_rmsnorm", "add_rmsnorm_quant", SpecializedVectorAbi.UNIT_OFFSET_RMS}:
        reduction_width = pointwise.reduction_width.value_or(pointwise.hidden_size.value_or(width))
        if reduction_width and (rows * width) % reduction_width == 0:
            rows, width = rows * width // reduction_width, reduction_width
    input_dtype = op.quant.input_dtype.text_or(op.quant.input_format.text_or(inputs[0]["dtype"] if inputs else dtype))
    activation = pointwise.activation.value_or("none")
    gelu: Slot[Literal["gelu", "gelu_tanh"]] = EMPTY_SLOT
    if family in {"gelu", "activation"} and (activation == "gelu" or activation == "gelu_tanh"):
        gelu = Slot.of(activation)
    group_size = op.quant.activation_group_size.value_or(op.quant.group_size.value_or(0))
    scales = next((value for value in outputs if str(value["output"]) in _SCALE_OUTPUTS), None)
    scale_plane = _scale_kind(
        output_dtype, "group" if scales is not None and scales["dtype"] == "fp16" and group_size else "",
        Slot.of(scales) if scales is not None else EMPTY_SLOT,
    )
    active_rows: Slot[float] = EMPTY_SLOT
    if op.recipe in {"dynamic_quantize", "rmsnorm_quantize", "add_rmsnorm_quantize"}:
        active_rows = Slot.of(op.execution.token_work.expected_rows.value_or(float(rows)))
    pad_geometry: Slot[tuple[int, int]] = EMPTY_SLOT
    if op.recipe == "sequence_parallel_right_pad":
        pad_geometry = Slot.of((op.ports.input_shape.value[0], op.padded_shape[0]))
    kda_gate_width = 0
    if op.recipe == "delta_gates" and op.execution.recurrent.dk.present:
        rows, width, kda_gate_width = op.local_shape
    def port_dtype(values: _Values, names: frozenset[str]) -> str:
        return next((value["dtype"] for value in values
                     if str(value.get("consumer_field") or value["output"]) in names), dtype)
    return VectorNormKernelSpec(
        variant=vector_variant, rows=rows, width=width,
        input_dtype=parse_dtype_code(
            input_dtype if vector_variant in {"cast", "quantize"} else op.quant.input_format.text_or(dtype)
        ),
        output_dtype=parse_dtype_code(op.quant.output_dtype.text_or(output_dtype)),
        num_heads=rotary.num_heads if rotary else 1, head_dim=rotary.head_dim if rotary else 0,
        has_residual_add=family.startswith("add_rmsnorm"), has_bias=pointwise.norm_has_bias.value_or(False),
        has_norm_weight=pointwise.norm_has_weight.value_or(True),
        has_norm_weight_offset=bool(pointwise.norm_weight_offset.value_or(0.0)), gelu=gelu,
        quant_group_size=group_size, quant_scale_plane=scale_plane, active_rows=active_rows,
        dcp_lse_merge=_kernels(op).dcp_lse_merge, pad_geometry=pad_geometry, kda_gate_width=kda_gate_width,
        reduction_extent=pointwise.reduction_width.value_or(0) if vector_variant == "topk_sort" else 0,
        decay_input_dtype=parse_optional_dtype_code(port_dtype(inputs, frozenset({"alpha", "a"})))
        if vector_variant == "gdn_gating" else "",
        beta_input_dtype=parse_optional_dtype_code(port_dtype(inputs, frozenset({"beta", "b"})))
        if vector_variant == "gdn_gating" else "",
        beta_output_dtype=parse_optional_dtype_code(
            port_dtype(outputs, frozenset({"bf16_beta", "activation_beta", "beta_output"}))
        ) if vector_variant == "gdn_gating" else "",
        speculative=spec, rotary=Slot.of(rotary) if rotary is not None else Slot(), kv_pointwise_kind=op.kv_pointwise_kind,
    )


def validate_standalone_leaf_family(op: OpSpec) -> None:
    if op.family not in _STANDALONE_ABI_DISPATCH_FAMILIES | _DIFFUSION_FAMILIES:
        resolve_vector_norm_variant(op.op_id, op.family, recipe=op.recipe)


def _metadata_or_reduction_spec(
    op: OpSpec, family: str, binding: ResolvedAbiCapability, inputs: _Values, outputs: _Values,
) -> VectorNormKernelSpec:
    shape = tuple(outputs[0]["logical_shape"]) if outputs else op.local_shape
    output_dtype = outputs[0]["dtype"] if outputs else op.quant.output_format.text_or(op.dtype)
    input_dtype = inputs[0]["dtype"] if inputs else op.quant.input_format.text_or(op.dtype)
    if family == "attention_metadata" and (
        binding.implementation_id == "gbsa_metadata" or binding.aclnn_symbol == cann_symbols.SparseFlashMlaMetadata
    ):
        return VectorNormKernelSpec(
            variant="attention_metadata",
            input_dtype=parse_dtype_code(input_dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if family == "reduce" and binding.aclnn_symbol in {"ReduceSum", cann_symbols.ReduceSum}:
        elements = prod(shape)
        axis_extent = op.execution.pointwise.reduction_width.value_or(0)
        if inputs and elements:
            axis_extent, remainder = divmod(prod(inputs[0]["logical_shape"]), elements)
            if remainder:
                raise ModelingError(f"reduce_sum_input_shape_mismatch:{op.op_id}")
        if axis_extent > 0:
            return VectorNormKernelSpec(
                variant="reduce_sum", rows=elements, width=1, reduction_extent=axis_extent,
                input_dtype=parse_dtype_code(input_dtype), output_dtype=parse_dtype_code(output_dtype),
            )
    raise ModelingError(f"unmatched_lowering_op_family:{op.op_id}:{family}")


def _index_quant_cache_spec(
    op: OpSpec, binding: ResolvedAbiCapability, inputs: _Values, outputs: _Values,
    speculative: Slot[SpeculativeStepContract],
) -> CacheCommitKernelSpec:
    payload = next((value for value in inputs
                    if (value["consumer_field"] if "consumer_field" in value else value["output"])
                    in {"key", "updates", "x", "index_key", "input"}), None)
    if payload is None and inputs:
        payload = inputs[0]
    slots = next((value for value in inputs if (value["consumer_field"] if "consumer_field" in value else value["output"])
                  in {"slot_mapping", "slot_indices", "indices"}), None)
    attention = op.execution.attention
    shape = tuple(payload["logical_shape"]) if payload is not None else op.local_shape
    rows = attention.valid_store_rows.value_or(_kernels(op).write_rows.value_or(shape[0] if shape else 0))
    cache_dtype = op.quant.payload_dtype.text_or(op.quant.output_format.text_or(op.dtype))
    source_dtype = payload["dtype"] if payload is not None else op.quant.input_format.text_or(op.dtype)
    scale = next((value for value in outputs if value["output"] in _SCALE_OUTPUTS), None)
    width = prod(shape[1:])
    group = op.quant.group_size.value_or(op.quant.activation_group_size.value_or(0))
    scale_dtype = op.quant.scale_dtype.text_or(op.quant.scale_format.text_or(""))
    scale_plane = _scale_kind(cache_dtype, "", Slot.of(scale)) if scale else "none"
    scale_bytes = ceil(prod(scale["logical_shape"]) * dtype_bytes(scale["dtype"]) / rows) if scale and rows else 0
    if not scale and scale_dtype not in {"", "none"}:
        count = op.quant.scale_count.value_or(ceil(width / group) if group > 0 else 1)
        scale_bytes = ceil(count * dtype_bytes(scale_dtype))
        if scale_dtype in {"e8m0", "fp8_e8m0"}:
            scale_plane = "e8m0_block1x32"
        else:
            scale_plane = "per_group_fp16" if scale_dtype == "fp16" else "per_token_fp32"
    index_kind: Literal["scatter", "quantize", "mxfp4_quantize", "region_summary"] = "scatter"
    if binding.aclnn_symbol == cann_symbols.IndexerQuantCache:
        index_kind = "quantize"
    elif binding.aclnn_symbol in {"_update_decode", "_update_prefill", "_update_verify"}:
        index_kind = "region_summary"
    elif binding.aclnn_symbol == "_write_mxfp4_indexer_cache_kernel":
        index_kind = "mxfp4_quantize"
    return CacheCommitKernelSpec(
        variant="index_cache_writer", state_plane="index_k", tokens=rows,
        slot_count=slots["logical_shape"][0] if slots is not None and slots["logical_shape"] else rows,
        row_bytes=ceil(width * dtype_bytes(cache_dtype)) if rows else 0,
        page_size=attention.kv_block_size.value_or(_INDEX_CACHE_DEFAULT_PAGE_SIZE),
        source_dtype=parse_dtype_code(source_dtype), cache_dtype=parse_dtype_code(cache_dtype),
        scale_plane=scale_plane,
        scale_bytes_per_token=scale_bytes, speculative=speculative,
        index_write_kind=index_kind, index_tail_rows=attention.tail_rows.value_or(0),
        index_input_rows=op.execution.token_work.token_aligned_rows.value_or(shape[0] if shape else 0),
        index_payload_width=width,
    )


def _stream_domain(op: OpSpec) -> StreamDomain:
    if op.stream in {"shared_expert", "compute_shared_expert", "aux", "shared_stream"}:
        return "compute_shared_expert"
    if op.link_bytes:
        group_axis = op.sharding.group_axis if op.sharding.group_axis.present else op.sharding.comm_axis
        axis = group_axis.value.value if group_axis.present else ""
        domains: dict[str, StreamDomain] = {
            "ep": "comm_hccl_ep_mc2", "pcp": "comm_hccl_cp_ring", "dcp": "comm_hccl_dcp",
            "pp": "comm_hccl_pp", "ulysses": "comm_hccl_ulysses",
        }
        return domains.get(axis, "comm_hccl_tp_sp")
    if op.family.startswith("kv_offload"):
        return "dma_cache_offload"
    if op.family == "attention_metadata":
        return "aicpu_metadata"
    return "compute_main"


def _stream_links(ops: tuple[OpSpec, ...], graph_edges: Mapping[str, _Edges], stream_ids: Mapping[str, int], replica: int) -> dict[str, StreamOverlapContract]:
    domains = {op.op_id: _stream_domain(op) for op in ops}
    streams = {op.op_id: stream_ids[op.stream or "main"] for op in ops}
    signals: dict[str, StreamEventHandle] = {}
    waits: dict[str, list[StreamWaitHandle]] = defaultdict(list)
    for consumer, (data, controls) in graph_edges.items():
        for producer in dict.fromkeys((*data, *controls), True):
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


def _communication_group(
    topology: Topology, replica: int, op: OpSpec, hw: ResolvedHardwareEnv, *, owner_rank: int, axis: str = "",
) -> Slot[HcclCommGroup]:
    if (direction := _OFFLOAD_DIRECTIONS.get(op.family)) is not None:
        tier_name: Literal["host_d2h", "host_h2d"] = "host_d2h" if direction == "d2h" else "host_h2d"
        if not hw.fabric.present or not (host_tier := hw.fabric.value.tier(tier_name)).found:
            raise ModelingError(f"cache_offload_host_tier_missing:{op.op_id}:{tier_name}")
        host = host_tier.value
        if owner_rank not in topology.ranks(replica, op.stage):
            raise ModelingError(f"communication_group_owner_missing:{op.op_id}:{tier_name}:rank={owner_rank}")
        return Slot.of(HcclCommGroup(
            f"{tier_name}:{owner_rank}", (owner_rank,), "PCIe_D2H" if direction == "d2h" else "PCIe_H2D",
            fabric_tier=tier_name, link_semantics=host.semantics,
            effective_rank_peak_gbps=host.aggregate_physical_peak_gbps(1),
        ))
    if not op.link_bytes and not axis:
        return EMPTY_SLOT
    sharding = op.sharding
    axis = axis or _axis(op)
    axis = axis or ("pp" if op.family == "cache_transfer" else "tp")
    stage = sharding.source_stage.value_or(op.stage)
    ranks = next(
        (group for group in topology.groups(axis, replica, stage, sharding=sharding) if owner_rank in group),
        None,
    )
    if ranks is None:
        raise ModelingError(f"communication_group_owner_missing:{op.op_id}:{axis}:rank={owner_rank}")
    fabric = hw.fabric.value if hw.fabric.present else None
    transport: Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H"] = "RoCE" if op.link_scope in {"inter_node", "roce"} else "HCCS"
    group_id = f"{axis}:{','.join(map(str, ranks))}"
    if fabric is None:
        return Slot.of(HcclCommGroup(group_id, ranks, transport))
    if op.family == "engram_rh2d":
        tier = tier_result.value if (tier_result := fabric.tier("host_h2d")).found else None
        transport = "PCIe_H2D"
    else:
        pod_width = (fabric.superpod_size.value if fabric.superpod_size.present else None) or fabric.ranks_per_node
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
        return Slot.of(HcclCommGroup(group_id, ranks, transport))
    return Slot.of(HcclCommGroup(group_id, ranks, transport, fabric_tier=tier.tier,
                                 link_semantics=tier.semantics,
                                 effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks))))


def _abi_ports(
    values: _Values, ports: tuple[TensorPortContract, ...], *,
    matrix_inputs: bool = False, launch_rows: int = 0,
) -> Iterator[OperandPortSig]:
    for value, port in zip(values, ports, strict=True):
        if matrix_inputs and value["output"] in _SCALE_OUTPUTS:
            continue
        layout = str(value.get("layout_name") or value["layout_kind"]).upper()
        layout = "FRACTAL_NZ" if layout == "NZ" else "PA_BBND" if layout == "PA_BSND" else layout
        abi_layout = layout if _is_operand_layout(layout) else (
            port.storage_format if _is_operand_layout(port.storage_format) else "ND")
        shape = port.logical_shape
        access = value.get("access_shape")
        if (matrix_inputs and value["role"] == "activation" and access
                and shape and port.physical_shape and shape[0] < port.physical_shape[0]
                and prod(access) == prod(port.physical_shape)):
            # The projection reads the full token-row allocation, including padding.
            shape = port.physical_shape
        if (launch_rows and len(shape) == len(port.physical_shape) >= 2
                and shape[0] < launch_rows == port.physical_shape[0]
                and shape[1:] == port.physical_shape[1:]):
            shape = port.physical_shape
        group_shape = (port.scale_group_size,) if port.scale_group_size else ()
        yield OperandPortSig.create(
            port.port_name, _abi_dtype(port.dtype), abi_layout,
            bool(value.get("transposed")), shape,
            str(value.get("quant") or "none"), group_shape, _abi_dtype(port.scale_dtype) if port.scale_dtype else "none", port.scale_shape,
        )


def _ideal_input_ports(inputs: _Values, ports: tuple[TensorPortContract, ...]) -> _AbiPorts:
    # Several producer edges may expose the same output name to one consumer.
    # The ideal signature identifies those inputs by occurrence position.
    counts = Counter(port.port_name for port in ports)
    return tuple(
        replace(port, role=f"{index}:{port.role}") if counts[port.role] > 1 else port
        for index, port in enumerate(_abi_ports(inputs, ports))
    )


def _materialization_inputs(node: LogicalOpNode, op: OpSpec, inputs: _AbiPorts, output: OperandPortSig) -> _AbiPorts:
    """Use the caller's tensor views when producer edges expose whole allocations."""
    if node.semantic_kind != "tensor_copy":
        return inputs
    ports = op.ports
    reason = ports.materialization_reason.text_or("")
    if reason == "concatenate":
        layouts = tuple(view.layout.value for view in ports.source_views if view.layout.present)
        shapes = tuple(layout.shape.value_or(()) for layout in layouts)
        if shapes and sum(prod(shape) for shape in shapes) == prod(output.shape):
            if len(inputs) == 1 and all(layout.storage_shape.value_or(()) == inputs[0].shape for layout in layouts):
                inputs = inputs * len(shapes)
            if len(inputs) == len(shapes):
                return tuple(replace(port, shape=shape) for port, shape in zip(inputs, shapes, strict=True))
        return inputs
    source_shape = _layout_shape(ports.source_layout)
    if not source_shape:
        return inputs
    if not inputs and ports.source_input.present and (dtype := op.quant.input_format.text_or("")):
        return (_declared_abi_port("src", dtype, source_shape),)
    if not inputs or prod(source_shape) > prod(inputs[0].shape):
        return inputs
    source = replace(inputs[0], shape=source_shape)
    if len(inputs) == 2 and reason == "caller_owned_output":
        destination_shape = _layout_shape(ports.target_layout)
        if destination_shape and prod(destination_shape) <= prod(inputs[1].shape):
            return (source, replace(inputs[1], shape=destination_shape))
    return (source, *inputs[1:])


def _layout_shape(layout: Slot[TensorLayoutDeclaration]) -> tuple[int, ...]:
    return layout.value.shape.value_or(()) if layout.present else ()


def _matrix_quant_port(port: OperandPortSig, *, weight: bool, precision: Slot[TensorPrecisionABI], activation_scale: str) -> OperandPortSig:
    binding = precision.value if precision.present else None
    scale_dtype = port.scale_dtype
    group_shape = port.group_shape
    if weight and binding is not None and binding.weight_scale_dtype:
        scale_dtype = _abi_dtype(binding.weight_scale_dtype)
    elif not weight and scale_dtype == "none" and activation_scale:
        scale_dtype = _abi_dtype(activation_scale)
    if scale_dtype == "fp8_e8m0" and port.dtype in {"fp4_e2m1", "fp8_e4m3fn", "fp8_e5m2"}:
        mode = "mx_fp4" if port.dtype == "fp4_e2m1" else "mx_fp8"
        group_shape = (32,)
    elif port.dtype in {"int8", "int4"} and scale_dtype in {"fp32", "bf16", "fp16", "uint64"}:
        mode = ("w4a8_int" if port.dtype == "int4" else "per_channel_int8") if weight else "per_token_int8"
    elif port.dtype in {"fp8_e4m3fn", "fp8_e5m2"} and scale_dtype in {"fp32", "bf16", "fp16", "uint64"}:
        mode = "per_channel_fp8" if weight else "per_token_fp8"
    else:
        mode = "dense" if port.dtype in {"bf16", "fp16", "fp32"} else port.quant_mode
    return replace(port, quant_mode=mode, group_shape=group_shape, scale_dtype=scale_dtype)


_ROUTING_SIDE_ROLES = frozenset({"weights", "probs", "ids", "indices", "expert_idx",
                                "inverse_indices", "expanded_row_idx"})
_MATRIX_AUXILIARY_ROLES = _ROUTING_SIDE_ROLES | _SCALE_OUTPUTS | {"group_list", "bias"}


def _matrix_query_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts, by_id: _RankOpsById) -> tuple[_AbiPorts, _AbiPorts, bool]:
    grouped = op.family in {"grouped_gemm", "grouped_moe"}
    banks = op.execution.lowering.matrix_weight_bank_groups.value_or(0) if grouped else 0
    weight_index = next((idx for idx, port in enumerate(inputs)
                         if port.role == "weight" or (banks and port.role.startswith("weight_slice"))), None)
    if len(inputs) < 2 or len(outputs) != 1 or weight_index is None:
        return inputs, outputs, False
    weights = {weight_index}
    if banks:
        weights.update(idx for idx, port in enumerate(inputs) if port.role.startswith("weight_slice"))
    weight = inputs[weight_index]
    transpose_a, transpose_b = _matrix_transposes(op)
    expected_k = weight.shape[-2 if not transpose_b else -1] if len(weight.shape) >= 2 else None
    candidates = tuple(
        (idx, port) for idx, port in enumerate(inputs)
        if idx not in weights and len(port.shape) >= (2 if transpose_a else 1)
        and port.role not in _MATRIX_AUXILIARY_ROLES
    )
    if not candidates:
        return inputs, outputs, False
    activation_index, activation = next(
        ((idx, port) for idx, port in candidates if port.shape[-2 if transpose_a else -1] == expected_k),
        candidates[0],
    )
    auxiliary = tuple(port for idx, port in enumerate(inputs)
                      if idx not in weights and idx != activation_index
                      and port.role not in _ROUTING_SIDE_ROLES)
    output = outputs[0]
    batched = _native_view_kind(op) == "transpose_batchmatmul"
    precision = op.precision_abi.value if op.precision_abi.present else None
    resident = (precision.weight_layout if precision else op.ports.layout_b.text_or("")) or op.quant.weight_layout.text_or("")
    if resident and _storage_format(resident) == "NZ":
        weight = replace(weight, layout="FRACTAL_NZ")
    act_scale = precision.act_scale_dtype if precision else op.quant.activation_scale_format.text_or("")
    activation = _matrix_quant_port(activation, weight=False, precision=op.precision_abi, activation_scale=act_scale)
    weight = _matrix_quant_port(weight, weight=True, precision=op.precision_abi, activation_scale=act_scale)
    if banks and len(weight.shape) == 3:
        # The native grouped call binds the rank's full weight tensor. The
        # physical input ports still describe the active bank slices it reads.
        scale_shape = weight.scale_shape
        if len(scale_shape) >= len(weight.shape) and scale_shape[0] == weight.shape[0]:
            scale_shape = (banks, *scale_shape[1:])
        weight = replace(weight, shape=(banks, *(dim for index, dim in enumerate(weight.shape) if index)), scale_shape=scale_shape)
    activation = replace(activation, role="x" if grouped else "x1",
                         transposed=transpose_a)
    weight = replace(weight, role="w" if grouped else "x2",
                     transposed=transpose_b)
    output = replace(output, role="y")
    if batched:
        matrix = _matrix_execution(op)
        views = (*op.ports.native_tensor_views, *op.ports.tensor_inputs)
        if op.execution.lowering.native_implementation.present:
            call = op.execution.lowering.native_implementation.value
            views = (*views, *call.inputs, *call.outputs)
        shapes = {view.port.value: view.shape.value for view in views if view.shape.present}
        activation = replace(activation, shape=shapes.get("input", op.ports.input_shape.value_or(
            matrix.matrix_input_capacity_shape.value_or(activation.shape))), layout="ND", transposed=False)
        weight = replace(weight, shape=shapes.get("weight", weight.shape), layout="ND", transposed=False)
        output = replace(output, shape=shapes.get("output", op.ports.output_shape.value_or(
            matrix.matrix_output_capacity_shape.value_or(output.shape))), layout="ND")
    elif (not grouped and len(activation.shape) > 3 and not activation.transposed
          and activation.shape[-1] == expected_k):
        activation = replace(activation, shape=(prod(activation.shape[:-1]), expected_k), layout="ND")
        if len(output.shape) > 2 and prod(output.shape[:-1]) == activation.shape[0]:
            output = replace(output, shape=(activation.shape[0], output.shape[-1]), layout="ND")
    elif not grouped and not activation.transposed and expected_k and (
        len(activation.shape) == 1 or
        (len(activation.shape) >= 3 and activation.shape[-1] != expected_k)
    ):
        rows, remainder = divmod(prod(activation.shape), expected_k)
        leading_rows = {prod(activation.shape[:axis]) for axis in range(len(activation.shape))}
        if len(op.local_shape) == 3:
            leading_rows.add(op.local_shape[0])
        if not remainder and rows in leading_rows:
            activation = replace(activation, shape=(rows, expected_k), layout="ND")
            if len(output.shape) != 2 and prod(output.shape) == rows * weight.shape[-2 if transpose_b else -1]:
                output = replace(output, shape=(rows, weight.shape[-2 if transpose_b else -1]), layout="ND")
    elif len(op.local_shape) == 3:
        m, _, k = op.local_shape
        expected = (k, m) if activation.transposed else (m, k)
        factor = {"linear_decay_b": "f_a", "linear_gate_b": "g_a"}.get(op.recipe)
        packed_slice = factor is not None and any(
            part.port.value == factor
            and (part.rows.stop - part.rows.start, part.columns.stop - part.columns.start) == expected
            for dep in op.deps if dep in by_id for part in by_id[dep].ports.packed_projection_slices
        )
        zero_pruned = (
            grouped and _matrix_execution(op).zero_expert_num.value_or(0)
            and len(activation.shape) == 2 and activation.shape[1] == k
            and 0 < m <= activation.shape[0] and output.shape[0] == m
        )
        if packed_slice or zero_pruned or (not grouped and prod(activation.shape) == prod(expected)):
            activation = replace(activation, shape=expected,
                                 layout="ND" if activation.layout == "TND" else activation.layout)
            if (op.family in {"gemm", "matmul", "quant_matmul"} and len(output.shape) == 2
                    and output.shape[0] != m and output.shape[1] == op.local_shape[1]):
                output = replace(output, shape=(m, output.shape[1]),
                                 layout="ND" if output.layout == "TND" else output.layout)
    if grouped and (capacity := _matrix_execution(op).matrix_input_capacity_shape).present:
        activation = replace(activation, shape=capacity.value)
        output = replace(output, shape=_matrix_execution(op).matrix_output_capacity_shape.value_or(output.shape))
    if (not grouped and precision and precision.linear_method == "w4a16"
            and weight.dtype == "int4" and len(weight.shape) == 2):
        group = precision.weight_block[-1]
        k, n = reversed(weight.shape) if weight.transposed else weight.shape
        activation = replace(activation, role="x")
        weight = replace(
            weight, role="weight", quant_mode="antiquant_per_group", group_shape=(group,),
            scale_shape=((k + group - 1) // group, n),
        )
        scale = _declared_abi_port("antiquant_scale", weight.scale_dtype, weight.scale_shape)
        return (activation, weight, scale, *auxiliary), (output,), batched
    return (activation, weight, *auxiliary), (output,), batched


def _declared_abi_layout(layout: str) -> OperandLayout:
    if not _is_operand_layout(layout):
        raise ModelingError(f"operand_layout_unknown:{layout}")
    return layout


def _declared_abi_port(role: str, dtype: str, shape: tuple[int, ...], layout: str="ND") -> OperandPortSig:
    return OperandPortSig.create(role, _abi_dtype(dtype), _declared_abi_layout(layout), False, shape, "dense", (), "none", ())


_QFA_PAGE_TOKENS = 512
_QFA_SCALE_GROUP = 32
_QFA_SCALE_FRAGMENT = 16


def _qfa_query_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    q, k, v = inputs
    if len(q.shape) != 3:
        return inputs, outputs
    rows, heads, width = q.shape
    geometry = _attention_geometry(op)
    kv_heads = (geometry.value.num_kv_heads if geometry.present else
                op.execution.attention.kv_heads.value_or(k.shape[-2] if len(k.shape) >= 3 else 0))
    if not kv_heads or k.dtype != v.dtype or k.dtype != "fp8_e4m3fn":
        return inputs, outputs
    if geometry.present:
        lengths = geometry.value.sequences
    else:
        lengths = tuple((sequence.query, sequence.context) for sequence in op.execution.attention.sequences)
    if not lengths:
        lengths = tuple((query, query + history) for query, history in _request_shapes(op)) or ((rows, op.local_shape[1]),)
    page_counts = tuple(ceil(kv / _QFA_PAGE_TOKENS) for _, kv in lengths)
    blocks = sum(page_counts)
    max_query = max(query for query, _ in lengths)
    scale_layout, q_scale_shape = qfa_query_scale(rows, heads, kv_heads, width, max_query)
    # attention_c8_mxfp.py:118-149,219-223 uses distinct PA_NZ views:
    # K groups scales by channel, while V groups scales by page token.
    v_width = outputs[0].shape[-1]
    k_shape, v_shape = (
        (blocks, kv_heads, dim // _QFA_SCALE_GROUP, _QFA_PAGE_TOKENS, _QFA_SCALE_GROUP)
        for dim in (width, v_width)
    )
    scale_groups, scale_pair = q_scale_shape[-2:]
    k_scale_shape = (blocks, kv_heads, _QFA_PAGE_TOKENS // _QFA_SCALE_FRAGMENT,
                     scale_groups, _QFA_SCALE_FRAGMENT, scale_pair)
    v_scale_shape = (blocks, kv_heads, v_width // _QFA_SCALE_FRAGMENT,
                     _QFA_PAGE_TOKENS // (_QFA_SCALE_GROUP * scale_pair), _QFA_SCALE_FRAGMENT, scale_pair)
    scales = tuple(
        replace(_declared_abi_port(role, "fp8_e8m0", shape, layout), quant_mode="none")
        for role, shape, layout in (("q_descale", q_scale_shape, scale_layout),
                                    ("k_descale", k_scale_shape, "PA_NZ"),
                                    ("v_descale", v_scale_shape, "PA_NZ"))
    )
    payload = tuple(
        replace(port, dtype=k.dtype, shape=shape, layout=_declared_abi_layout(layout), quant_mode="mx_fp8",
                group_shape=(_QFA_SCALE_GROUP,), scale_dtype=scale.dtype, scale_shape=scale.shape)
        for port, shape, layout, scale in zip(
            (q, k, v), (q.shape, k_shape, v_shape), ("TND", "PA_NZ", "PA_NZ"), scales, strict=True)
    )
    table = replace(_declared_abi_port("block_table", "int32", (len(lengths), max(page_counts))), quant_mode="none")
    return (*payload, *scales, table), (replace(outputs[0], role="attn_out", layout="TND"),)


def _request_shapes(op: OpSpec) -> tuple[tuple[int, int], ...]:
    return tuple((request.shape[0], request.shape[1]) for request in op.ports.request_shapes if len(request.shape) >= 2)


def _tensor_port(tensor: TensorGeometry, role: str, dtype: str) -> OperandPortSig:
    layout = tensor.layout.value.format if tensor.layout.present else ""
    return _declared_abi_port(role, _text(tensor.dtype, dtype), tensor.shape.value_or(()), layout or "ND")


def _native_tensor_port(tensor: TensorGeometry, dtype: str) -> OperandPortSig:
    port = _tensor_port(tensor, tensor.port.value, dtype)
    if port.dtype in {"int32", "int64"} and port.role in {"slots", "slot_mapping", "query_ends"}:
        return replace(port, quant_mode="none")
    return port


def _attention_query_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    attention = op.execution.attention
    view = attention.attention_tensor_view.value_or(_EMPTY_VIEW)
    geometry = _attention_geometry(op)
    if view.query.present and view.key.present and view.value.present:
        inputs = tuple(_tensor_port(tensor, role, op.dtype)
                       for role, tensor in (("q", view.query.value), ("k", view.key.value), ("v", view.value.value)))
        if view.output.present:
            output = _tensor_port(view.output.value, "out", outputs[0].dtype)
            return inputs, (output, *outputs[1:])
    elif (_kernels(op).mla_attention_mode.text_or("") == "unabsorbed_prefill"
          or attention.unabsorbed_mla_prefill.value_or(False)) and len(op.local_shape) == 5:
        rows, cache_rows, heads, key_width, value_width = op.local_shape
        inputs = (
            _declared_abi_port("q", op.dtype, (rows, heads, key_width)),
            _declared_abi_port("k", op.dtype, (cache_rows, heads, key_width)),
            _declared_abi_port("v", op.dtype, (cache_rows, heads, value_width)),
        )
        outputs = (replace(outputs[0], shape=(rows, heads, value_width)), *outputs[1:])
    elif view.query.present and view.key.present and op.recipe in {"latent_attention0", "latent_attention_batch"}:
        q = _tensor_port(view.query.value, "q", op.dtype)
        key = _tensor_port(view.key.value, "k", _text(op.quant.kv_cache_dtype, op.dtype))
        output = _tensor_port(view.output.value, "out", outputs[0].dtype) if view.output.present else replace(outputs[0], role="out")
        cache_rows = (sum(length for _, length in geometry.value.sequences) if geometry.present else 0) or (
            op.local_shape[1] if len(op.local_shape) >= 4 else 0)
        if len(key.shape) == 2 and cache_rows:
            key = replace(key, shape=(cache_rows, *key.shape))
        value = replace(key, role="v", shape=(*key.shape[:-1], output.shape[-1]))
        return (q, key, value), (output, *outputs[1:])
    elif len(op.local_shape) == 4:
        rows, cache_rows, heads, width = op.local_shape
        declared = geometry.value if geometry.present else None
        width = attention.head_dim.value_or(declared.head_dim if declared else width)
        heads = attention.heads.value_or(declared.num_q_heads if declared else heads)
        kv_heads = declared.num_kv_heads if declared else op.ports.kv_ports[0].heads if op.ports.kv_ports else heads
        value_width = attention.v_head_dim.value_or(declared.v_head_dim if declared else outputs[0].shape[-1])
        query_shape = view.query.value.shape.value_or((rows, heads, width)) if view.query.present else (rows, heads, width)
        if not all((kv_heads, width, value_width, cache_rows)):
            return inputs, outputs
        query = next((port for port in inputs if prod(port.shape) == prod(query_shape)), None)
        packed = next((port for port in inputs if port is not query and len(port.shape) == 2
                       and port.shape[-1] == kv_heads * (width + value_width)), None)
        kv_rows = packed.shape[0] if packed else cache_rows
        query_dtype = _text(op.quant.query_dtype, declared.query_dtype if declared else query.dtype if query else op.dtype)
        kv_dtype = _text(op.quant.kv_cache_dtype, declared.kv_dtype if declared else packed.dtype if packed else "")
        if not query_dtype or not kv_dtype:
            return inputs, outputs
        inputs = (
            _declared_abi_port("q", query_dtype, query_shape),
            _tensor_port(view.key.value, "k", kv_dtype) if view.key.present else _declared_abi_port("k", kv_dtype, (kv_rows, kv_heads, width)),
            _tensor_port(view.value.value, "v", kv_dtype) if view.value.present else _declared_abi_port("v", kv_dtype, (kv_rows, kv_heads, value_width)),
        )
    else:
        return inputs, outputs
    return inputs, (replace(outputs[0], role="out", layout="ND"), *outputs[1:])


def _rotary_query_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    output = outputs[0]
    params = _rotary_params(op, _semantic_kind(op), 1, output.shape[-1] if output.shape else 0)
    if params.partial_inplace:
        x = replace(inputs[0], role="x", layout="ND", quant_mode="dense")
        coefficient_shape = (x.shape[0], *((1,) * (len(x.shape) - 2)), params.rotary_dim)
        coefficients = tuple(_declared_abi_port(role, params.coefficient_dtype, coefficient_shape)
                             for role in ("cos", "sin"))
        return (x, *coefficients), (replace(x, quant_mode="none"), *outputs[1:])
    shape = op.execution.attention.prefill_rotary_shape.value_or(()) or output.shape
    width = op.execution.attention.rotary_dim.value_or(params.rotary_dim if op.execution.attention.rope_parameters.present else 0)
    if len(shape) == 1:
        # The combined MLA rotary node records the total number of rotated elements.
        rows = next((port.shape[0] for port in inputs if len(port.shape) >= 2), 0)
        width = width or (shape[0] // rows if rows and shape[0] % rows == 0 else 0)
        if not width or shape[0] % width:
            return inputs, outputs
        shape = (shape[0] // width, width)
    elif 2 <= len(shape) <= 4:
        shape = (*shape[:-1], width or shape[-1])
    else:
        return inputs, outputs
    width = shape[-1]
    coefficient_shape = (shape[0], *((1,) * (len(shape) - 2)), width)
    x = _declared_abi_port("x", output.dtype, shape)
    coefficients = tuple(_declared_abi_port(role, output.dtype, coefficient_shape) for role in ("r1", "r2"))
    return (x, *coefficients), (replace(x, role="y", quant_mode="none"),)

def _norm_query_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    added = op.family == "add_rmsnorm"
    roles = ("x1", "x2") if added else ("self",)
    weight_roles = {"gamma", "weight"}
    activations = tuple(port for port in inputs if port.role not in weight_roles)
    output = outputs[0]
    shape = output.shape
    if not shape or op.execution.pointwise.norm_weight_offset.value_or(0.0) or (
        op.execution.pointwise.hc_mult.value_or(0) and op.execution.pointwise.hidden_size.value_or(0)
    ):
        return inputs, outputs
    if op.recipe == "compress_norm":
        # The ring update is a state dependency of the pooled activation.
        activations = activations[:1]
    if len(activations) != len(roles):
        return inputs, outputs
    sliced = op.recipe in {"q_norm", "k_norm", "kv_norm", "v_norm"}
    for port in activations:
        if not port.shape or port.dtype != output.dtype:
            return inputs, outputs
        if prod(port.shape) == prod(shape):
            continue
        same_rows = len(port.shape) >= 2 and port.shape[0] == shape[0]
        if not added and same_rows and (
            (sliced and prod(port.shape[1:]) >= prod(shape[1:]))
            or (len(port.shape) == 3 and len(shape) == 2 and port.shape[-1] == shape[-1])
        ):
            continue
        return inputs, outputs
    operands = tuple(_declared_abi_port(role, port.dtype, shape)
                     for role, port in zip(roles, activations, strict=True))
    gamma = next((port for port in inputs if port.role in weight_roles), None)
    if gamma is None:
        dtype = _text(op.quant.norm_parameter_dtype) or _text(op.quant.norm_weight_dtype) or output.dtype
        gamma = _declared_abi_port("gamma", dtype, (shape[-1],))
    else:
        gamma = replace(gamma, role="gamma", quant_mode="dense")
    rstd = _declared_abi_port("rstd", "fp32", (*shape[:-1], 1))
    results: _AbiPorts = (replace(output, role="y", layout="ND"), rstd)
    if added:
        residual = next((port for port in outputs if port.role == "residual"), output)
        results += (replace(residual, role="x_out", shape=shape, layout="ND"),)
    return (*operands, gamma), results


def _cache_query_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    quantizes_source = op.execution.memory.cache_source_residency.present
    if (op.execution.attention.cache_kind.text_or("") in {"index_store", "index_scale_store"}
            and len(inputs) == 3 and (inputs[1].role, inputs[2].role) == ("key_cache", "slot_mapping")):
        payload, cache, slots = inputs
        width = cache.shape[-1]
        cache = replace(cache, layout="ND", shape=(prod(cache.shape[:-1]), width))
        slots = replace(slots, layout="ND", shape=(prod(slots.shape), 1))
        return (cache, slots, replace(payload, role="updates", layout="ND")), (cache,)
    if op.execution.attention.packed_cache.present and op.execution.attention.kv_plane_count == Slot.of(1):
        payload, cache, slots = inputs
        cache = replace(cache, shape=(prod(cache.shape[:-1]), cache.shape[-1]))
        return (cache, replace(slots, shape=(*slots.shape, 1)), payload), (cache,)
    if tuple(port.role for port in inputs) == ("key", "value", "key_cache", "value_cache", "slot_mapping"):
        key, value, key_cache, value_cache, slots = inputs
        if quantizes_source:
            key, value = replace(key, dtype=key_cache.dtype), replace(value, dtype=value_cache.dtype)
        return (key, value, key_cache, value_cache, slots), (key_cache, value_cache)
    if len(inputs) >= 3 and inputs[-1].role == "slot_mapping" and inputs[-2].role in {"key_cache", "value_cache"}:
        inputs = inputs[:-2]
    if op.recipe == "compress_ring_cache_update":
        roles = ("projection", "gates", "pooled")
        if len(inputs) == len(roles):
            inputs = tuple(replace(port, role=role, quant_mode="dense")
                           for port, role in zip(inputs, roles, strict=True))
        return inputs, (replace(outputs[0], role="ring_state"), *outputs[1:])
    if op.recipe in {"index_cache_fold", "scatter_pa_kv_cache"} and len(inputs) == 1:
        return (replace(inputs[0], role="key", quant_mode="dense"),), (
            replace(outputs[0], role="key_cache"), *outputs[1:])
    if (op.recipe in {"kv_store", "cache_store"}
            and len(inputs) == len(outputs) == 1
            and inputs[0].role == "key"
            and outputs[0].dtype in {"int8", "fp8_e4m3fn"}
            and inputs[0].dtype in {"bf16", "fp16"}):
        return (replace(inputs[0], role="key", dtype=outputs[0].dtype),), outputs
    planes = op.ports.kv_ports
    if len(inputs) != 2 or (op.recipe != "kv_store" and not (op.family == "kv_compress" and planes)):
        return inputs, outputs
    operands = tuple(replace(port, role=role, quant_mode="dense")
                     for port, role in zip(inputs, ("key", "value"), strict=True))
    if len(planes) == 2:
        key, combined = operands
        value_width = planes[1].heads * planes[1].width
        if len(combined.shape) == 2 and combined.shape == (key.shape[0], key.shape[-1] + value_width):
            operands = (key, replace(combined, shape=(combined.shape[0], value_width)))
        if len(outputs) == 1:
            outputs = tuple(replace(outputs[0], role=f"{plane.port.value}_cache", dtype=_abi_dtype(plane.dtype.value),
                                    shape=(*outputs[0].shape[:-2], plane.heads, plane.width)) for plane in planes)
    if (quantizes_source
            and len(operands) == len(outputs) and all(
                source.dtype in {"bf16", "fp16"} and target.dtype in {"int8", "fp8_e4m3fn"}
                for source, target in zip(operands, outputs, strict=True)
            )):
        # The cache writer accounts for conversion; the scatter takes the payload planes.
        operands = tuple(replace(source, dtype=target.dtype)
                         for source, target in zip(operands, outputs, strict=True))
    return operands, outputs


def _routing_query_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    if op.recipe == "moe_receive_reorder":
        if len(inputs) == len(outputs) == 2:
            x, expert_ids = inputs
            permuted, inverse = outputs
            return (
                cann_symbols.MoeTokenPermute, "moe_token_permute",
                (replace(x, role="x", quant_mode="dense"), replace(expert_ids, role="idx", quant_mode="none")),
                (replace(permuted, role="permute_tokens"), replace(inverse, role="sorted_indices")),
            )
        if len(inputs) == len(outputs) == 3:
            x = inputs[0]
            permuted = outputs[0]
            dst = replace(permuted, role="self", layout="ND", quant_mode="dense",
                          group_shape=(), scale_dtype="none", scale_shape=())
            src = replace(x, role="src", layout="ND", quant_mode="dense",
                          group_shape=(), scale_dtype="none", scale_shape=())
            return (
                cann_symbols.InplaceCopy, "tensor_copy",
                (dst, src),
                (dst,),
            )
    if op.recipe == "moe_combine_unorder" and len(inputs) == 2:
        x, inverse_map = inputs
        return (
            cann_symbols.GatherV2, "gather",
            (replace(x, role="self", quant_mode="dense"), replace(inverse_map, role="indices", quant_mode="dense")),
            (replace(outputs[0], role="out"),),
        )
    payload = next((port for port in inputs if port.role not in _ROUTING_SIDE_ROLES), None)
    if op.recipe == "route_unpack":
        abi_id, motif = cann_symbols.MoeTokenUnpermute, "moe_token_unpermute"
        indices = next((port for port in inputs if port.role == "inverse_indices"), None)
        if payload is not None and indices is not None:
            inputs = (replace(payload, role="x", quant_mode="dense"),
                      replace(indices, role="idx", quant_mode="none"),
                      *(replace(port, role="probs", quant_mode="dense")
                        for port in inputs if port.role == "weights"))
            outputs = (replace(outputs[0], role="y"),)
        return abi_id, motif, inputs, outputs

    indices = next((port for port in inputs if port.role == "expert_idx"), None)
    expanded = next((port for port in outputs if port.role not in _ROUTING_SIDE_ROLES
                     and port.role != "expert_tokens_count"), None)
    row_idx = next((port for port in outputs if port.role in {"inverse_indices", "expanded_row_idx"}), None)
    count = next((port for port in outputs if port.role == "expert_tokens_count"), None)
    if payload is not None and indices is not None:
        inputs = (replace(payload, role="x", quant_mode="dense"),
                  replace(indices, quant_mode="dense"))
    if expanded is not None and row_idx is not None and count is not None:
        outputs = (replace(expanded, role="expanded_x"), replace(row_idx, role="expanded_row_idx"), count)
    return cann_symbols.MoeInitRoutingV3, "moe_init_routing_v3", inputs, outputs


_SCATTER_ND_COORD_WIDTH = 2
_MIN_ROW_TENSOR_RANK = 2
_MAX_ROW_TENSOR_RANK = 3
_MAX_TOPK_SCORE_OPERANDS = 2
_SCATTER_ND_SK_KINDS = frozenset({"ScatterNdUpdateSk", "_C_ascend.npu_scatter_nd_update_sk"})
_SCATTER_ND_STD_KINDS = frozenset({"ScatterNdUpdate", cann_symbols.ScatterNdUpdate})
_SCATTER_ND_ALL_KINDS = _SCATTER_ND_SK_KINDS | _SCATTER_ND_STD_KINDS
_MQSMLA_DSL_ABI = "tilelang_dsl.mixed_quant_sparse_flash_mla"
_MQSMLA_ABIS = frozenset({_MQSMLA_DSL_ABI, cann_symbols.MixedQuantSparseFlashMla})
_MQSMLA_ROPE_WIDTH = 64
_MQSMLA_DEFAULT_PAGE_SIZE = 128
_MQSMLA_METADATA_ELEMS = 64
_MQSMLA_KV_HEADS = 1
_MQSMLA_DSL_FP8_BYTES = 544
_MQSMLA_DSL_FP4_BYTES = 320
_MQSMLA_DSL_FP8_GROUP = 32
_MQSMLA_DSL_FP4_GROUP = 16
_MQSMLA_PACKED_608_BYTES = 608
_MQSMLA_PACKED_584_BYTES = 584
_MQSMLA_PACKED_GROUP = 64
_MQSMLA_QUANT_FP8 = 1
_MQSMLA_QUANT_MXFP8 = 2


def _mqsmla_query_ports(op: OpSpec) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    """Build full positional ABI ports for A5 MQSMLA (TileLang DSL 544/320 or CANN packed)."""
    contract = op.execution.attention.attention_contract.value
    geom = contract.geometry
    paged = geom.paged.value if geom.paged.present else None
    active_q = max(1, geom.query_tokens)
    heads = max(1, geom.num_q_heads)
    head_dim = geom.head_dim
    batch = max(1, geom.batch_size)
    page_size = max(1, paged.page_size if paged is not None else op.execution.attention.page_size.value_or(_MQSMLA_DEFAULT_PAGE_SIZE))
    topk = paged.selected_tokens.value_or(0) if paged is not None else op.execution.attention.sel_topk.value_or(0)
    compressed = (paged.cmp_ratio if paged is not None else op.execution.attention.compress_ratio.value_or(0)) > 0
    max_seq = max((q_len + ctx for q_len, ctx in geom.sequences), default=page_size)
    pages = max(1, (max_seq + page_size - 1) // page_size)
    is_dsl = contract.abi.value == _MQSMLA_DSL_ABI
    if is_dsl:
        abi_id, motif = _MQSMLA_DSL_ABI, "mixed_quant_sparse_flash_mla_dsl"
        ori_kv = OperandPortSig.create(
            "ori_kv", "fp8_e4m3fn", "PA_BBND", False,
            (pages, page_size, _MQSMLA_KV_HEADS, _MQSMLA_DSL_FP8_BYTES),
            "per_group_fp8", (_MQSMLA_DSL_FP8_GROUP,), "bf16", (),
        )
        cmp_kv = OperandPortSig.create(
            "cmp_kv", "fp4_e2m1", "PA_BBND", False,
            (pages, page_size, _MQSMLA_KV_HEADS, _MQSMLA_DSL_FP4_BYTES),
            "per_group_fp4", (_MQSMLA_DSL_FP4_GROUP,), "bf16", (),
        )
    else:
        abi_id, motif = cann_symbols.MixedQuantSparseFlashMla, "mixed_quant_sparse_flash_mla"
        is_mxfp8 = contract.quant_mode.value_or(_MQSMLA_QUANT_FP8) == _MQSMLA_QUANT_MXFP8
        row_bytes = _MQSMLA_PACKED_584_BYTES if is_mxfp8 else _MQSMLA_PACKED_608_BYTES
        qmode = "packed_kv_584" if is_mxfp8 else "packed_kv_608"
        scale_dt = "fp8_e8m0" if is_mxfp8 else "bf16"
        ori_kv = OperandPortSig.create(
            "ori_kv", "fp8_e4m3fn", "PA_BBND", False,
            (pages, page_size, _MQSMLA_KV_HEADS, row_bytes),
            qmode, (_MQSMLA_PACKED_GROUP,), scale_dt, (),
        )
        cmp_kv = replace(ori_kv, role="cmp_kv")
    q_port = _declared_abi_port("q", "bf16", (active_q, heads, head_dim))
    ori_bt = replace(_declared_abi_port("ori_block_table", "int32", (batch, pages)), quant_mode="none")
    cu_q = replace(_declared_abi_port("cu_seqlens_q", "int32", (batch + 1,)), quant_mode="none")
    seq_ori = replace(_declared_abi_port("seqused_ori_kv", "int32", (batch,)), quant_mode="none")
    sinks = _declared_abi_port("sinks", "fp32", (heads,))
    meta = replace(_declared_abi_port("metadata", "int32", (_MQSMLA_METADATA_ELEMS,)), quant_mode="none")
    operands: list[OperandPortSig] = [q_port, ori_kv]
    if compressed:
        operands.append(cmp_kv)
        if topk > 0:
            operands.append(replace(
                _declared_abi_port("cmp_sparse_indices", "int32", (active_q, _MQSMLA_KV_HEADS, topk)),
                quant_mode="none",
            ))
        operands.extend((
            ori_bt,
            replace(_declared_abi_port("cmp_block_table", "int32", (batch, pages)), quant_mode="none"),
            cu_q,
            seq_ori,
            replace(_declared_abi_port("seqused_cmp_kv", "int32", (batch,)), quant_mode="none"),
            sinks,
            meta,
        ))
    else:
        operands.extend((ori_bt, cu_q, seq_ori, sinks, meta))
    outputs: _AbiPorts = (_declared_abi_port("attn_out", "bf16", (active_q, heads, head_dim)),)
    return abi_id, motif, tuple(operands), outputs


def _kv_compress_query_ports(op: OpSpec, hw: ResolvedHardwareEnv, graph: LogicalModelGraph, source: OperandPortSig) -> tuple[_AbiPorts, _AbiPorts]:
    rows = op.local_shape[0]
    cache = graph.checkpoint_quant.cache_state_abi
    block_size = op.execution.attention.kv_block_size.value_or(0) or cache.kv_block_size_tokens
    blocks = _kernels(op).num_blocks.value_or(0) or max(
        1, (max(rows, graph.context_tokens) + block_size - 1) // block_size,
    )
    kv_heads = op.ports.kv_ports[0].heads if op.ports.kv_ports else 1
    native_kind = _text(op.execution.lowering.native_kind)
    if native_kind in _SCATTER_ND_ALL_KINDS:
        width = (
            source.shape[-1]
            if len(source.shape) == _MIN_ROW_TENSOR_RANK
            or (len(source.shape) == _MAX_ROW_TENSOR_RANK and source.shape[1] == 1)
            else int(op.execution.memory.cache_row_bytes.value_or(0) // dtype_bytes(op.dtype))
        )
        index_dtype = "int64" if native_kind in _SCATTER_ND_STD_KINDS else "int32"
        destination = _declared_abi_port("var", op.dtype, (blocks, block_size, kv_heads, width))
        slots = _declared_abi_port("indices", index_dtype, (rows, _SCATTER_ND_COORD_WIDTH))
        return (destination, slots, _declared_abi_port("updates", op.dtype, (rows, width))), (destination,)
    if (op.recipe == "kv_store" and not op.execution.attention.direct_cache_write.value_or(False)
            and source.dtype == op.dtype == "bf16"):
        # The flattened rotary result includes query rows. The cache caller
        # selects the latent key plane using the cache store's row geometry.
        width = int(op.execution.memory.cache_row_bytes.value_or(0) // dtype_bytes(op.dtype))
        destination = _declared_abi_port("key_cache", "bf16", (blocks, block_size, kv_heads, width))
        return (_declared_abi_port("key", "bf16", (rows, width)),), (destination,)
    width = (
        source.shape[-1]
        if len(source.shape) == _MIN_ROW_TENSOR_RANK
        or (len(source.shape) == _MAX_ROW_TENSOR_RANK and source.shape[1] == 1)
        else prod(source.shape[1:]) if len(source.shape) > _MIN_ROW_TENSOR_RANK
        else ceil(op.mte2_bytes / (rows * dtype_bytes(source.dtype)))
    )
    row_bytes = max(584 if hw.soc_arch == "A5" else 608, int(op.execution.memory.cache_row_bytes.value_or(0)))
    destination = replace(_declared_abi_port("cache", "uint8", (blocks, block_size, kv_heads, row_bytes)),
                          quant_mode="none")
    slots = replace(_declared_abi_port("slot_mapping", "int32", (rows,)), quant_mode="none")
    return (destination, _declared_abi_port("x", source.dtype, (rows, width)), slots), (destination,)


def _mla_prolog_query_ports(op: OpSpec, geometry: AttentionKernelSpec) -> tuple[_AbiPorts, _AbiPorts]:
    prolog = geometry.prolog.value
    attention = op.execution.attention
    tokens, hidden = geometry.query_tokens, prolog.hidden_size
    heads = attention.prepared_heads.value_or(geometry.num_q_heads)
    query_rank, latent_rank = prolog.q_lora_rank, prolog.kv_lora_rank
    nope, rope = prolog.qk_nope_head_dim, prolog.qk_rope_head_dim
    native = op.execution.lowering.native_call
    if native.present and native.value.inputs and native.value.outputs:
        return (tuple(_tensor_port(tensor, tensor.port.value, op.dtype) for tensor in native.value.inputs),
                tuple(_tensor_port(tensor, tensor.port.value, op.dtype) for tensor in native.value.outputs))
    weight_dtype = _text(op.quant.weight_dtype, op.dtype)
    norm, cache = _text(op.quant.norm_parameter_dtype, "bf16"), _text(op.quant.kv_cache_dtype, "bf16")

    def projection(role: str, dtype: str, shape: tuple[int, ...], layout: str="ND") -> OperandPortSig:
        port = _declared_abi_port(role, dtype, shape, layout)
        if port.dtype == "fp8_e4m3fn":
            rows, channels = shape if role == "token_x" else shape[::-1]
            return replace(port, quant_mode="mx_fp8", group_shape=(32,), scale_dtype="fp8_e8m0",
                           scale_shape=(rows, (channels + 31) // 32))
        if port.dtype == "int8":
            if role == "token_x":
                return replace(port, quant_mode="per_token_int8", scale_dtype="fp32",
                               scale_shape=(tokens, 1))
            return replace(port, quant_mode="per_channel_int8", scale_dtype="fp32",
                           scale_shape=(1, shape[-1]))
        return port

    inputs: _AbiPorts = (
        projection("token_x", geometry.query_dtype, (tokens, hidden)),
        projection("weight_dq", weight_dtype, (hidden, query_rank), "FRACTAL_NZ"),
        projection("weight_uq_qr", weight_dtype, (query_rank, heads * (nope + rope)), "FRACTAL_NZ"),
        _declared_abi_port("weight_uk", "bf16", (heads, nope, latent_rank)),
        projection("weight_dkv_kr", weight_dtype, (hidden, latent_rank + rope), "FRACTAL_NZ"),
        _declared_abi_port("rmsnorm_gamma_cq", norm, (query_rank,)),
        _declared_abi_port("rmsnorm_gamma_ckv", norm, (latent_rank,)),
    )
    if prolog.do_rope:
        inputs += tuple(_declared_abi_port(role, norm, (tokens, rope)) for role in ("rope_sin", "rope_cos"))
    if prolog.cache_mode == "packed_latent" and _abi_dtype(cache) == "fp8_e4m3fn":
        row_width = latent_rank + int(rope * dtype_bytes("bf16") + ceil(
            latent_rank / C8_MLA_SCALE_GROUP,
        ) * dtype_bytes(C8_MLA_SCALE_DTYPE))
        inputs += (
            _declared_abi_port("kv_cache_ref", cache, (tokens, 1, row_width)),
            _declared_abi_port("kr_cache_ref", "bf16", (0,)),
        )
    else:
        inputs += (
            _declared_abi_port("kv_cache_ref", cache, (tokens, 1, latent_rank)),
            _declared_abi_port("kr_cache_ref", cache, (tokens, 1, rope)),
        )
    query_norm = _abi_dtype(_text(op.quant.query_dtype, "bf16"))
    mx = query_norm == "fp8_e4m3fn"
    outputs = (
        _declared_abi_port("query_out", norm, (tokens, heads, latent_rank)),
        _declared_abi_port("query_rope_out", norm, (tokens, heads, rope)),
        _declared_abi_port("query_norm_out", query_norm, (tokens, query_rank)),
        _declared_abi_port("dequant_scale_q_norm_out", "fp8_e8m0" if mx else "fp32",
                           (tokens, (query_rank + 31) // 32) if mx else (tokens, 1)),
    )
    return inputs, outputs


def _megamoe_query(query: AbiQueryKey, geometry: MoeTransportGeometry, quant: LayerQuantBinding, layer: LayerPlan) -> AbiQueryKey:
    if len(query.operands) != 2 or len(query.outputs) != 1:
        return query
    # The contracted graph retains the payload and routing weights as graph values.
    # The native frame also binds routing IDs, resident weights, and expert counts.
    payload, weights = query.operands
    x = replace(payload, role="x", quant_mode="dense")
    top_k = geometry.top_k.value_or(layer.top_k)
    num_experts = layer.num_experts
    local_experts = num_experts // geometry.world_size.value_or(1)
    hidden, intermediate = geometry.width.value_or(x.shape[-1]), layer.moe_intermediate_size
    activation = query.activation_kind
    activation = {"silu": "swiglu", "situ": "situglu", "none": "swiglu"}.get(activation, activation)
    gate_width = intermediate if activation == "gelu" else 2 * intermediate
    weight_dtype = _abi_dtype(quant.ffn_routed_weight)
    if geometry.effective_enable_fused_mc2.value_or(0) == 1:
        int4 = weight_dtype == "int4"
        weights_and_scales = tuple(
            replace(_declared_abi_port(role, weight_dtype, (local_experts, cols, reduction), "FRACTAL_NZ"),
                    quant_mode="w4a8_int" if int4 else "per_channel_int8", scale_dtype="fp32")
            for role, cols, reduction in (("weight1", gate_width, hidden), ("weight2", hidden, intermediate))
        )
        scales = tuple(_declared_abi_port(role, "fp32", (local_experts, cols))
                       for role, cols in (("scale1", gate_width), ("scale2", hidden)))
        biases = tuple(replace(port, role=role) for role, port in zip(("bias1", "bias2"), scales, strict=True)) if int4 else ()
        return replace(
            query, graph_motif="moe_mc2_frame", top_k=top_k, moe_expert_num=num_experts,
            activation_kind=activation,
            operands=(x, *weights_and_scales,
                      replace(_declared_abi_port("expert_idx", "int32", (x.shape[0], top_k)), quant_mode="none"),
                      *scales, *biases, replace(weights, role="probs", dtype="fp32", quant_mode="dense")),
            outputs=(replace(query.outputs[0], role="out"),
                     _declared_abi_port("expert_token_nums", "int64", (local_experts,))),
        )
    mx_mode = {"fp4_e2m1": "mx_fp4", "fp8_e4m3fn": "mx_fp8", "fp8_e5m2": "mx_fp8"}.get(weight_dtype)
    layout = {"fp4_e2m1": "FRACTAL_NZ_C0_32", "fp8_e4m3fn": "FRACTAL_NZ"}.get(weight_dtype, "ND")
    expert_weights = tuple(
        _declared_abi_port(role, weight_dtype, (local_experts, n, k), layout)
        for role, n, k in (("weight1", gate_width, hidden), ("weight2", hidden, intermediate))
    )
    if mx_mode:
        expert_weights = tuple(
            replace(port, quant_mode=mx_mode, group_shape=(32,), scale_dtype="fp8_e8m0",
                    scale_shape=(*port.shape[:-1], (port.shape[-1] + 63) // 64, 2))
            for port in expert_weights
        )
    elif weight_dtype in {"int8", "int4"}:
        expert_weights = tuple(
            replace(port, shape=(port.shape[-1], port.shape[-2]), layout="FRACTAL_NZ",
                    scale_dtype="fp32", scale_shape=(port.shape[-2],),
                    quant_mode="w4a8_int" if weight_dtype == "int4" else "per_channel_int8")
            for port in expert_weights
        )
    return replace(
        query, graph_motif="moe_mc2_frame", top_k=top_k, moe_expert_num=num_experts,
        activation_kind=activation, dispatch_quant_mode=4 if mx_mode else 2 if weight_dtype in {"int8", "int4"} else 0,
        operands=(
            replace(_declared_abi_port("context", "int32", (1,)), quant_mode="none"), x,
            replace(_declared_abi_port("topk_ids", "int32", (x.shape[0], top_k)), quant_mode="none"),
            replace(weights, role="topk_weights", dtype="fp32", quant_mode="dense"), *expert_weights,
        ),
        outputs=(replace(query.outputs[0], role="y"),
                 _declared_abi_port("expert_token_nums", "int32", (local_experts,))),
    )


def _bind_dispatch_ffn_bf16(
    op: OpSpec, query: AbiQueryKey | None, quant: LayerQuantBinding,
) -> ResolvedAbiCapability:
    call = op.execution.lowering.native_call.value
    geometry = op.execution.moe.megamoe_geometry.value
    level = op.execution.moe.fused_mc2_level.value_or(0)
    out_shape = (geometry.base.logical_rows.value, geometry.base.width.value)
    in_rows = query.operands[0].shape[0] if query is not None and query.operands and query.operands[0].shape else 0
    if (query is None or query.soc_arch != "A3" or query.rank_placement != "hccs_single_node"
            or not 1 < query.world_size <= 32 or query.world_size != geometry.base.world_size.value_or(0)
            or level != 1
            or quant.ffn_routed_weight != "bf16" or quant.activation_dtype != "bf16"
            or len(query.operands) != 2 or len(query.outputs) != 1
            or not (0 < in_rows <= out_shape[0])
            or (query.operands[0].dtype, query.operands[0].layout, query.operands[0].shape)
            != ("bf16", "ND", (in_rows, out_shape[1]))
            or (query.outputs[0].dtype, query.outputs[0].layout, query.outputs[0].shape) != ("bf16", "ND", out_shape)
            or query.operands[1].shape != (in_rows, geometry.base.top_k.value)
            or query.operands[1].dtype not in {"bf16", "fp32"}
            or geometry.shared_intermediate or geometry.base.use_active_mask.value_or(False)
            or not call.source.present):
        raise ModelingError(f"dispatch_ffn_combine_bf16_ineligible_abi:{op.op_id}")
    # The upstream caller has a separate BF16 entry point. The sealed A3
    # dispatch row covers the scaled INT8/INT4 variants of the same caller.
    source = call.source.value
    return ResolvedAbiCapability(
        DISPATCH_FFN_COMBINE_BF16, DISPATCH_FFN_COMBINE_BF16, True, EMPTY_SLOT,
        "ascend_custom_ops", "caller", Slot.of(0), fused_mc2_mode=level,
        abi_id=DISPATCH_FFN_COMBINE_BF16, abi_verification_basis="caller_unverified",
        upstream_source_ref=f"{source.repository}@{source.revision}:{source.path}",
        device_kernel_expansion=(DISPATCH_FFN_COMBINE_BF16_KERNEL,),
        l1_backend=resolve_l1_backend_kind("ascend_custom_ops"),
    )


_VECTOR_NATIVE_PORTS: Mapping[str, tuple[tuple[str, ...], tuple[str, ...], str]] = MappingProxyType({
    cann_symbols.Clamp: (("self",), ("out",), "clamp"),
    NEG_ABI_ID: (("self",), ("out",), "neg"),
    cann_symbols.Muls: (("self",), ("out",), "situ_gate_scale"),
    cann_symbols.Sigmoid: (("x",), ("y",), "sigmoid"),
    cann_symbols.Mul: (("x1", "x2"), ("y",), "mul"),
    cann_symbols.Adds: (("x",), ("y",), "scalar_add"),
    cann_symbols.NeTensor: (("x1", "x2"), ("out",), "markov_nan_check"),
    cann_symbols.InplaceMaskedFillScalar: (("self", "mask"), ("self",), "router_group_mask"),
    cann_symbols.ArgMax: (("self",), ("out",), "markov_argmax"),
    cann_symbols.InplaceIndexCopy: (("var", "indices", "updates"), ("var",), "state_scatter"),
    "_fused_eh_norm_kernel": (
        ("pos_ptr", "embeds_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr"),
        ("out_ptr",),
        "fused_eh_norm",
    ),
    "_indexer_quant_cache_int8_kernel": (
        ("x", "slots", "key_cache", "scale_cache"),
        ("key_cache", "scale_cache"),
        "indexer_quant_cache",
    ),
    "TensorMove": (("x",), ("out",), "tensor_move"),
    "sk_scope_kernel_begin_dav_2201": (("x",), ("out",), "sk_scope_begin"),
    "sk_placeholder_kernel_dav_2201": (("x",), ("out",), "sk_placeholder"),
    "sk_scope_kernel_end_dav_2201": (("x",), ("out",), "sk_scope_end"),
    "sk_scope_kernel_begin_dav_3510": (("x",), ("out",), "sk_scope_begin"),
    "sk_placeholder_kernel_dav_3510": (("x",), ("out",), "sk_placeholder"),
    "sk_scope_kernel_end_dav_3510": (("x",), ("out",), "sk_scope_end"),
})
def _vector_native_launch(backend_kind: str) -> cann_symbols.AbiLaunchPath:
    if backend_kind == cann_symbols.CANN_API_BACKEND:
        return cann_symbols.CANN_CALL_NAMESPACE
    if backend_kind == "triton":
        return "triton"
    if backend_kind == "torch_npu":
        return "torch_npu"
    return "ascend_custom_ops"


def _bind_vector_native_abi(query: AbiQueryKey, snapshot: CannAbiSnapshot, hw: ResolvedHardwareEnv) -> ResolvedAbiCapability:
    registry = resolve_abi_registry()
    admitted = frozenset(row.entry_id for row in snapshot.entries if query.abi_id in {row.abi_id, row.symbol_or_kernel})
    providers = frozenset(hw.runtime_env.value.installed_providers) if hw.runtime_env.present else frozenset()
    verdict = registry.verify(query, entry_ids=admitted, installed_providers=providers)
    row = next((candidate for candidate in registry.lookup(query.abi_id, hw.soc_arch)
                if candidate.entry_id == verdict.matched_entry_id and candidate.entry_id in admitted), None)
    if row is None or verdict.status != "admitted_shipping":
        raise ModelingError(f"vector_native_abi_unavailable:{query.abi_id}:{verdict.rejection_reason}")
    launch = _vector_native_launch(row.backend_kind)
    source = row.source_ref
    implementation = GROUPED_SITU_IMPLEMENTATION if row.symbol_or_kernel == _GROUPED_SITU_MX else "ssa_vector"
    return ResolvedAbiCapability(
        implementation, row.symbol_or_kernel, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT,
        upstream_source_ref=f"{source.repository}@{source.revision}:{source.relative_path}", abi_id=row.abi_id,
        abi_verification_basis=row.verification_basis(_release(snapshot)).value,
        device_kernel_expansion=row.device_kernel_expansion,
        l1_backend=resolve_l1_backend_kind(row.backend_kind, role=row.role, abi_id=row.abi_id, symbol=row.symbol_or_kernel),
    )


def _offload_query_ports(op: OpSpec) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    declaration = op.execution.memory.memfabric_call
    rows = op.local_shape[0] if op.local_shape else 1
    entries = declaration.value.entries.value_or(rows) if declaration.present else rows
    payload = round(declaration.value.payload_bytes.value_or(op.mte3_bytes) if declaration.present else op.mte3_bytes)
    if entries <= 0 or payload <= 0:
        raise ModelingError(f"cache_offload_descriptor_geometry_invalid:{op.op_id}")
    dst = _declared_abi_port("dst", "uint8", (payload,))
    operands: tuple[tuple[str, str, tuple[int, ...]], ...]
    if op.recipe == "memfabric_entry_gather":
        motif, abi = "memfabric_entry_gather", _OFFLOAD_GATHER
        operands = (("ids", "int64", (entries,)), ("dst", "uint8", (payload,)), ("count", "uint32", (1,)))
    elif op.family == "kv_offload_exchange":
        motif, abi = "memfabric_kv_exchange", _OFFLOAD_EXCHANGE
        operands = (("metadata", "int64", (entries,)),)
    elif op.recipe in {"memfabric_sparse_copy_d2h", "memfabric_sparse_copy_h2d"}:
        motif = "memfabric_sparse_copy"
        abi = _OFFLOAD_SPARSE_KV if entries >= KV_COPY_MIN_ENTRIES else _OFFLOAD_SPARSE_MOE
        operands = (
            ("src_ptrs", "uint64", (entries,)), ("dst_ptrs", "uint64", (entries,)),
            ("lengths", "uint32", (entries,)), ("count", "uint32", (1,)),
        )
    else:
        motif, abi = "batch_block_transfer", _SWAP_BLOCKS
        operands = tuple((role, "int64", (entries,)) for role in ("src_ptrs", "dst_ptrs", "sizes"))
    return abi.symbol, motif, tuple(_declared_abi_port(*operand) for operand in operands), (dst,)


def _abi_query(
    node: LogicalOpNode, hw: ResolvedHardwareEnv, snapshot: CannAbiSnapshot, graph: LogicalModelGraph,
    group: Slot[HcclCommGroup], inputs: _AbiPorts, outputs: _AbiPorts,
    op: OpSpec, by_id: _RankOpsById, *, ideal: bool = False,
) -> Slot[AbiQueryKey]:
    """[Cohesive-Pipeline] Build the ABI query from the lowered node's operand signatures."""
    native = op.execution.lowering.native_implementation
    boundary = swiglu_boundary(op).text_or()
    declared_ports = (
        not ideal and not boundary and native.present and native.value.abi_id.present
        and bool(native.value.inputs and native.value.outputs)
    )
    if outputs:
        inputs = outputs if node.semantic_kind == "fill" and len(outputs) == 1 else _materialization_inputs(node, op, inputs, outputs[0])
    if (not inputs or not outputs) and not declared_ports and op.family not in _OFFLOAD_DIRECTIONS:
        return EMPTY_SLOT
    attributes, recurrent_call = node.logical_attrs, _kernels(op).recurrent
    if (len(inputs) == len(outputs) == 1
            and attributes.source_recipe.value_or("") in {"decode_q_l2norm", "decode_k_l2norm"}):
        caller_shape = _layout_shape(op.ports.source_layout)
        if caller_shape == outputs[0].shape and prod(caller_shape) <= prod(inputs[0].shape):
            inputs = (replace(inputs[0], shape=caller_shape),)
    abi_id: str = node.semantic_kind
    motif: str = node.semantic_kind
    params: tuple[tuple[str, float], ...] = ()
    algebra = op.semantics.value if op.semantics.present else None
    vector = algebra if isinstance(algebra, VectorSemantics) else None
    if vector is not None and native.present and native.value.abi_id.value_or("") == _GROUPED_SITU_MX:
        rows, columns, width = op.local_shape
        rows = _matrix_execution(op).matrix_capacity_rows.value_or(rows)
        experts = op.execution.lowering.matrix_weight_bank_groups.value_or(0)
        if not experts:
            experts = next(port.shape[0] for port in inputs if port.role == "weight" and len(port.shape) == 3)
        return Slot.of(grouped_situ_abi_query(
            sku=hw.canonical_sku, release=_release(snapshot).raw_version, rows=rows,
            input_width=width, expert_width=columns // 2, experts=experts,
            payload_dtype=vector.outputs[0][1].dtype,
        ))
    if vector is not None and native.present and native.value.abi_id.value_or("") == _SITU_MX:
        abi_id, motif = _SITU_MX, "situ_mx_quant"
        (_, situ_payload), (_, situ_scales) = vector.outputs
        inputs = (replace(inputs[0], role="x", layout="ND", quant_mode="dense"),)
        outputs = (_declared_abi_port("y", situ_payload.dtype, situ_payload.logical_shape),
                   _declared_abi_port("mxscale", situ_scales.dtype, situ_scales.logical_shape))
    elif vector is not None and native.present and native.value.abi_id.value_or("") in _VECTOR_NATIVE_PORTS:
        abi_id = native.value.abi_id.value
        roles, out_roles, motif = _VECTOR_NATIVE_PORTS[abi_id]
        inputs = tuple(
            replace(
                _declared_abi_port(role, port.dtype, port.shape),
                quant_mode="none" if port.dtype in {"int32", "int64", "uint32", "uint64", "bool"} and abi_id in {
                    "_fused_eh_norm_kernel", "_indexer_quant_cache_int8_kernel",
                } or role in {"key_cache", "scale_cache"} else "dense",
            )
            for role, port in zip(roles, inputs, strict=True)
        )
        outputs = tuple(
            _declared_abi_port(out_role, port.dtype, port.shape)
            for out_role, port in zip(out_roles, outputs, strict=True)
        )
    elif vector is not None and native.present and native.value.abi_id == Slot.of(cann_symbols.Slice):
        abi_id, motif = cann_symbols.Slice, "slice"
        inputs = tuple(_declared_abi_port("src", port.dtype, port.shape) for port in inputs)
        outputs = tuple(_declared_abi_port("out", port.dtype, port.shape) for port in outputs)
    elif vector is not None and vector.situ.present and len(vector.terms) == 1:
        abi_id = native.value.abi_id.value
        term = vector.terms[0]
        if term.operation in {"div", "mul"} and len(vector.inputs) == 1:
            motif = "situ_gate_div" if term.operation == "div" else "situ_gate_scale"
        elif term.operation in {"tanh", "sigmoid", "mul", "convert"}:
            motif = "cast" if term.operation == "convert" else term.operation
        inputs = tuple(replace(port, layout="ND", quant_mode="dense") for port in inputs)
    elif vector is not None and (
        op.execution.lowering.native_kind == Slot.of(SymbolName("RmsNormDynamicMxQuant"))
    ):
        abi_id, motif = cann_symbols.RmsNormDynamicMxQuant, "rmsnorm_dynamic_mx_quant"
        operands = {port.role: port for port in inputs}
        gamma = operands.get("gamma") or operands.get("weight")
        norm_payload = next(port for port in outputs if port.dtype != "fp8_e8m0")
        norm_scales = next(port for port in outputs if port.dtype == "fp8_e8m0")
        if gamma is None:
            gamma = _declared_abi_port("gamma", vector.inputs[1][1].dtype, (norm_payload.shape[-1],))
        activation = next(port for port in inputs if port.role not in {"gamma", "weight"})
        inputs = (replace(activation, role="x"), replace(gamma, role="gamma"))
        outputs = (replace(norm_payload, role="y"), replace(norm_scales, role="mxscale"),
                   _declared_abi_port("rstd", "fp32", (*norm_payload.shape[:-1], 1)))
    elif declared_ports:
        abi_id = native.value.abi_id.value_or(abi_id)
        motif = next((row.graph_motif for row in snapshot.entries if abi_id in {row.symbol_or_kernel, row.abi_id}), motif)
        inputs, outputs = (tuple(_native_tensor_port(port, op.dtype) for port in ports)
                           for ports in (native.value.inputs, native.value.outputs))
    elif op.family in _OFFLOAD_DIRECTIONS:
        abi_id, motif, inputs, outputs = _offload_query_ports(op)
    elif (node.semantic_kind == "mul" and len(inputs) == 2 and len(outputs) == 1
          and all(port.layout in {"ND", "TND"} and prod(port.shape) == prod(outputs[0].shape) for port in inputs)):
        inputs = tuple(replace(port, layout="ND", shape=outputs[0].shape) for port in inputs)
    elif op.recipe == "catalog_vision_attention":
        # The result's BSND allocation is published as contiguous token rows.
        return_shape = inputs[0].shape
        outputs = (replace(outputs[0], shape=return_shape),)
        params = (("scale", op.execution.attention.softmax_scale.value_or(0.0)),)
    elif _text(op.execution.lowering.native_kind) == cann_symbols.MsaIndexScore and len(inputs) == 2 and len(outputs) == 1:
        inputs = (replace(inputs[0], role="q", quant_mode="dense"),
                  replace(inputs[1], role="k", quant_mode="dense"))
        outputs = (replace(outputs[0], role="scores"),)
    elif (attributes.native_kind == Slot.of(SymbolName(cann_symbols.QuantLightningIndexerV2)) and len(inputs) == len(op.deps)
          and len(inputs) in {3, 4}
          and (source := by_id.get(op.deps[0])) is not None):
        query, weights, key = inputs[:3]
        scales = source.quant.scale_shape.value_or(())
        cache = graph.checkpoint_quant.cache_state_abi
        # Candidate filtering supplies the optional INT32 block table alongside
        # the five operands in the probed signature.
        block_table_valid = len(inputs) == 3 or (
            op.execution.attention.index_candidate_filter.value_or(False)
            and (candidate := by_id.get(op.deps[-1])) is not None
            and candidate.recipe == "candidate_blocks"
            and inputs[-1].dtype == "int32" and len(inputs[-1].shape) == 2
            and inputs[-1].shape[0] == outputs[0].shape[0]
        )
        if (block_table_valid and (query.dtype, weights.dtype, key.dtype) == ("int8", "fp16", "int8")
                and cache.index_scale_dtype == Slot.of(DTypeCode.FP16)
                and source.quant.scale_format.text_or("") == "fp16"
                and query.shape and key.shape and scales == (*query.shape[:-1], 1)):
            # CANN receives distinct descale views of the per-token INT8 query and cache.
            inputs = (
                replace(query, role="q", quant_mode="per_token_int8", scale_dtype="fp16"),
                replace(key, role="k", quant_mode="per_token_int8", scale_dtype="fp16"),
                replace(weights, role="w", quant_mode="dense"),
                _declared_abi_port("q_descale", "fp16", query.shape[:-1]),
                _declared_abi_port("k_descale", "fp16", key.shape[:-1]),
            )
    elif not ideal and op.recipe in HC_RECIPES:
        abi_id, motif, inputs, outputs, params = hc_query_ports(op, inputs, outputs)
    elif node.semantic_kind == "embedding":
        weight, token_ids = inputs
        inputs = (replace(weight, role="x", quant_mode="dense"), replace(token_ids, role="idx", quant_mode="none"))
        outputs = (replace(outputs[0], role="y"),)
    elif _text(op.execution.lowering.native_kind) == cann_symbols.KvRmsNormRopeCacheV2:
        abi_id, motif = cann_symbols.KvRmsNormRopeCacheV2, "kv_rmsnorm_rope_cache"
        kv, gamma, cos, sin, index, rope, latent = inputs
        inputs = tuple(
            _declared_abi_port(port.role, port.dtype, port.shape) for port in (kv, gamma, cos, sin)
        ) + (
            replace(index, quant_mode="none"),
            _declared_abi_port(rope.role, rope.dtype, rope.shape),
            _declared_abi_port(latent.role, latent.dtype, latent.shape),
        )
        outputs = (
            inputs[-2], inputs[-1],
            _declared_abi_port("k_rope", rope.dtype, cos.shape),
            _declared_abi_port("c_kv", latent.dtype, (*cos.shape[:-1], latent.shape[-1])),
        )
    elif _sparse_mla_prefill(op) or _kernels(op).paired_float_sfa.value_or(False):
        # The caller aliases the latent cache as both K and V. Rotary and
        # lengths are optional arguments in the matrix's required-port ABI.
        if _kernels(op).paired_float_sfa.value_or(False):
            rows, heads, latent_width = op.launch_shape
            cache_rows = sum(q + history for q, history in _request_shapes(op))
            cache_dtype = graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value
        else:
            rows, cache_rows, heads, _, latent_width = op.local_shape
            cache_dtype = _text(op.quant.kv_cache_dtype, graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value)
        indices = next((port for port in inputs if port.role == "sparse_indices"), None)
        if indices is None:
            int32 = tuple(port for port in inputs if port.dtype == "int32")
            if len(int32) == 1:
                indices = int32[0]
        if indices is None:
            raise ModelingError(f"sparse_attention_indices_required:{op.op_id}")
        cache_ports = {port.role: port for port in inputs}
        kv_shape = (cache_rows, 1, latent_width)
        inputs = (
            _declared_abi_port("query", op.dtype, (rows, heads, latent_width)),
            _declared_abi_port("key", cache_dtype, cache_ports["key"].shape if "key" in cache_ports else kv_shape),
            _declared_abi_port("value", cache_dtype, cache_ports["value"].shape if "value" in cache_ports else kv_shape),
            replace(indices, role="sparse_indices", quant_mode="none"),
        )
        output = replace(outputs[0], role="attention_out")
        outputs = (output, *(_declared_abi_port(role, "fp32", (rows, heads))
                             for role in ("softmax_max", "softmax_sum")))
        motif = "sparse_mla_attention"
        symbols = {
            entry.symbol_or_kernel for entry in snapshot.entries
            if entry.graph_motif == motif and entry.symbol_or_kernel in snapshot.available_symbols
        }
        if len(symbols) != 1:
            raise ModelingError("sparse_prefill_signature_unavailable")
        abi_id, = symbols
    elif node.semantic_kind == "pad" and len(inputs) == len(outputs) == 1:
        # The pad writes the full allocation before the graph takes a TP-local view.
        source_shape = tuple(op.ports.input_shape.value_or(inputs[0].shape))
        target_shape = _kernels(op).full_allocation_shape.value_or(
            op.padded_shape if op.recipe == "sequence_parallel_right_pad" else outputs[0].shape,
        )
        inputs = (replace(inputs[0], shape=source_shape),)
        outputs = (replace(outputs[0], shape=target_shape),)
    elif boundary == "grouped_epilogue":
        fused_payload, fused_scale = outputs
        inputs, (fused_payload,), _ = _matrix_query_ports(op, inputs, (fused_payload,), by_id)
        weight_dtype = inputs[1].dtype if len(inputs) >= 2 else _text(op.quant.weight_dtype)
        fused_abi = grouped_swiglu_abi(hw.soc_arch, weight_dtype=weight_dtype)
        if fused_abi is None:
            raise ModelingError(f"grouped_swiglu_unsupported_arch:{hw.soc_arch}")
        abi_id, motif = fused_abi.symbol, "gmm_swiglu_quant"
        if abi_id == cann_symbols.GroupedMatmulSwigluQuant and len(inputs) == 2:
            x, weight = inputs
            if x.scale_shape and len(weight.shape) == 3:
                rows, columns, _ = op.local_shape
                experts = weight.shape[0]
                inputs = (
                    x, replace(weight, role="weight"),
                    _declared_abi_port("weight_scale", weight.scale_dtype, (experts, columns)),
                    _declared_abi_port("x_scale", x.scale_dtype, x.scale_shape),
                    replace(_declared_abi_port("group_list", "int64", (experts,)), quant_mode="none"),
                )
        outputs = (fused_payload, replace(fused_scale, role="y_scale"))
    elif _is_matrix(node.semantic_kind, op):
        inputs, outputs, batched = _matrix_query_ports(op, inputs, outputs, by_id)
        if boundary == "shared_accumulator":
            abi_id, motif = cann_symbols.QuantMatmulV5, "quant_matmul"
        if node.semantic_kind in _MC2_MATRIX_KINDS:
            motif = "allgather_matmul" if node.semantic_kind in _AGMM_KINDS else "matmul_reducescatter"
            if (motif == "allgather_matmul" and _transport(op).mc2_contract.value_or(Mc2MatrixDeclaration()).padding.value_or("none") == "right_to_tp"
                    and group.present and len(inputs) == 2 and len(inputs[0].shape) == 2):
                shards = len(group.value.ranks)
                m = inputs[0].shape[-1 if inputs[0].transposed else -2] * shards
                y = outputs[0]
                if len(y.shape) == 2 and 0 <= m - y.shape[0] < shards:
                    outputs = (replace(y, shape=(m, y.shape[1])),)
            if motif == "matmul_reducescatter" and len(inputs) == 2 and len(op.local_shape) == 3:
                m, n, k = op.local_shape
                shard = tuple(op.ports.output_shape.value_or(()))
                padding = _transport(op).mc2_contract.value_or(Mc2MatrixDeclaration()).padding.value_or("none")
                if (shard and group.present and shard == (m // len(group.value.ranks), n)
                        and len(inputs[0].shape) == 2 and inputs[0].shape[-1] == k
                        and (inputs[0].shape[0] == m or (padding == "right_to_tp" and inputs[0].shape[0] < m))):
                    inputs = (replace(inputs[0], shape=(m, k)), inputs[1])
                    outputs = (replace(outputs[0], shape=shard),)
        elif batched:
            abi_id, motif = cann_symbols.TransposeBatchMatMul, "transpose_batchmatmul"
            params = (("perm_x1", 102.0),)
    elif (
        (
            node.semantic_kind in {"kv_compress", "kv_compress_epilog"}
            and (
                len(inputs[0].shape) in {_MIN_ROW_TENSOR_RANK, _MAX_ROW_TENSOR_RANK}
                or op.execution.attention.direct_cache_write.value_or(False)
                or (op.recipe == "kv_store" and inputs[0].dtype == op.dtype == "bf16")
            )
            and (
                not op.ports.kv_ports
                or op.execution.attention.direct_cache_write.value_or(False)
                or _text(op.execution.lowering.native_kind) in {"KvCompressEpilog", "KvCompressEpilogV2"}
            )
        )
        or (
            node.semantic_kind in {"cache_store", "kv_cache_write", "kv_compress", "kv_compress_epilog"}
            and _text(op.execution.lowering.native_kind) in _SCATTER_ND_ALL_KINDS
            and len(inputs) == 1
        )
    ):
        inputs, outputs = _kv_compress_query_ports(op, hw, graph, inputs[0])
    elif (
        not ideal
        and op.execution.attention.attention_contract.present
        and op.execution.attention.attention_contract.value.abi.value in _MQSMLA_ABIS
    ):
        abi_id, motif, inputs, outputs = _mqsmla_query_ports(op)
    elif node.semantic_kind == "mla_prolog" and (geometry := _attention_geometry(op)).present and geometry.value.prolog.present:
        inputs, outputs = _mla_prolog_query_ports(op, geometry.value)
    elif op.recipe == "attn_res_fwd":
        residual_ports = {view.port.value: view for view in op.ports.tensor_inputs}
        inputs = tuple(_tensor_port(residual_ports[role], role, op.dtype) for role in _ATTN_RES_INPUTS if role in residual_ports)
        # The residual bank is caller-owned state. Only the returned tensors are ABI outputs.
        outputs = tuple(port for role in op.returns for port in outputs if port.role == role)
    elif node.semantic_kind in {"attention", "qf", "mla", "paged_mla_attention"}:
        inputs, outputs = _attention_query_ports(op, inputs, outputs)
        if attributes.fa_quant_mode.text_or("") == "mxfp8_qfa" and node.semantic_kind in {"attention", "qf"} and len(inputs) == 3:
            inputs, outputs = _qfa_query_ports(op, inputs, outputs)
    elif node.semantic_kind == "gdn_gating" and op.ports.tensor_inputs:
        gate_views = {view.port.value: view for view in op.ports.tensor_inputs}
        inputs = tuple(_tensor_port(gate_views[role], role, op.dtype) for role in ("alpha", "beta"))
    elif node.semantic_kind == "gdn_prepare":
        # The stage signature uses the caller's Q/K/V views, which can share a producer.
        if views := op.ports.source_views:
            inputs = tuple(_tensor_port(view, view.port.value, op.dtype) for view in views)
        elif len(inputs) == 5:
            tokens = op.local_shape[-2]
            heads = op.execution.attention.heads.value_or(op.local_shape[-3])
            keys = _kernels(op).key_heads.value_or(heads)
            dk, dv = op.execution.recurrent.dk.value_or(0), op.execution.recurrent.dv.value_or(0)
            shapes = ((1, tokens, keys, dk), (1, tokens, keys, dk), (1, tokens, heads, dv),
                      (1, tokens, heads), (1, tokens, heads))
            inputs = tuple(replace(port, role=role, shape=shape) for port, role, shape in
                           zip(inputs, ("q", "k", "v", "gate", "beta"), shapes, strict=True))
    elif op.recipe.startswith("chunk_products") and op.execution.recurrent.recurrent_attention_kind.text_or("") == "gdn":
        tokens, heads, dk, _ = op.local_shape
        keys = _kernels(op).key_heads.value_or(heads)
        chunk = op.execution.recurrent.chunk.value
        inputs = tuple(_declared_abi_port(role, dtype, shape) for role, dtype, shape in (
            ("k", op.dtype, (tokens, keys, dk)),
            ("beta", op.dtype, (tokens, heads)),
            ("g_cumsum", "fp32", (tokens, heads)),
        ))
        outputs = (_declared_abi_port("a", "fp32", (tokens, heads, chunk)),)
    elif op.recipe in {"chunk_fwd_h", "pcp_gdn_fwd_h_rerun"}:
        tokens, heads, dk, dv = op.local_shape
        keys, chunks = _kernels(op).key_heads.value_or(heads), op.execution.recurrent.chunks.value_or(0)
        state_dtype = graph.checkpoint_quant.cache_state_abi.mamba_ssm_state_dtype
        chunk_state_shape = (heads, dk, dv)
        inputs = tuple(_declared_abi_port(role, dtype, shape) for role, dtype, shape in (
            ("k", op.dtype, (tokens, keys, dk)), ("v", op.dtype, (tokens, heads, dv)),
            ("w", op.dtype, (tokens, heads, dk)), ("g", "fp32", (tokens, heads)),
            ("h0", state_dtype, chunk_state_shape),
        ))
        outputs = tuple(_declared_abi_port(role, dtype, shape) for role, dtype, shape in (
            ("h", op.dtype, (chunks, *chunk_state_shape)), ("v_new", op.dtype, (tokens, heads, dv)),
            ("ht", state_dtype, chunk_state_shape),
        ))
        motif = "chunk_fwd_h"
    elif node.semantic_kind == "recurrent_output" and op.execution.recurrent.recurrent_attention_kind.text_or("") == "gdn":
        tokens, heads, dk, dv = op.local_shape
        keys = _kernels(op).key_heads.value_or(heads)
        chunk = op.execution.recurrent.chunk.value_or(0)
        inputs = tuple(_declared_abi_port(role, dtype, shape) for role, dtype, shape in (
            ("q", op.dtype, (tokens, keys, dk)), ("k", op.dtype, (tokens, keys, dk)),
            ("v", op.dtype, (tokens, heads, dv)), ("h", op.dtype, ((tokens + chunk - 1) // chunk, heads, dk, dv)),
            ("g", "fp32", (tokens, heads)),
        ))
        outputs = (_declared_abi_port("o", op.dtype, (tokens, heads, dv)),)
        motif = "chunk_fwd_o"
    elif _text(op.execution.lowering.native_kind) == "RecurrentKda":
        tokens, heads, dk, dv = op.local_shape
        keys = _kernels(op).key_heads.value_or(0)
        inputs = tuple(_declared_abi_port(role, op.dtype, shape) for role, shape in (
            ("q", (tokens, keys, dk)), ("k", (tokens, keys, dk)), ("v", (tokens, heads, dv)),
        ))
        outputs = (_declared_abi_port("out", op.dtype, (tokens, heads, dv)),)
        motif = "recurrent_kda"
    elif node.semantic_kind == "gdn" and _kernels(op).packed_gdn_prefill_inputs.value_or(False):
        tokens, heads, dk, dv = op.local_shape
        kernels = _kernels(op)
        recurrent = kernels.recurrent.value if kernels.recurrent.present else None
        gdn = recurrent.gdn.value if recurrent is not None and recurrent.gdn.present else None
        keys = kernels.key_heads.value_or(gdn.hk if gdn is not None else heads)
        sequences = len(kernels.lengths.value_or(recurrent.lengths if recurrent is not None else ()))
        gdn_state_shape = (sequences, heads, dv, dk)
        state_dtype = _text(
            op.quant.state_dtype,
            recurrent.state_dtype if recurrent is not None else graph.checkpoint_quant.cache_state_abi.mamba_ssm_state_dtype,
        )
        inputs = (
            _declared_abi_port("query", op.dtype, (tokens, keys, dk)),
            _declared_abi_port("key", op.dtype, (tokens, keys, dk)),
            _declared_abi_port("value", op.dtype, (tokens, heads, dv)),
            _declared_abi_port("beta", _text(op.quant.beta_dtype, "bf16"), (tokens, heads)),
            _declared_abi_port("initial_state", state_dtype, gdn_state_shape),
            replace(_declared_abi_port("actual_seq_lengths", "int32", (sequences,)), quant_mode="none"),
        )
        outputs = (
            _declared_abi_port("out", op.dtype, (tokens, heads, dv)),
            _declared_abi_port("final_state", state_dtype, gdn_state_shape),
        )
        motif = "chunk_gdn"
    elif recurrent_call.present and recurrent_call.value.variant == "recover_ssm_verify" and recurrent_call.value.gdn.present:
        inputs, abi_id, motif = gdn_call_builders.gdn_verify_query_ports(recurrent_call.value), _text(op.execution.lowering.native_kind), "gdn_recoverssm_verify"
    elif _kernels(op).packed_gdn_decode_inputs.value_or(False):
        tokens, heads, dk, dv = op.local_shape
        key_heads = _kernels(op).key_heads.value_or(0)
        inputs = tuple(_declared_abi_port(role, op.dtype, shape) for role, shape in (
            ("query", (tokens, key_heads, dk)), ("key", (tokens, key_heads, dk)),
            ("value", (tokens, heads, dv)), ("beta", (tokens, heads)),
        ))
    elif _kernels(op).indexer_kind.text_or("") == "qsa_lightning_indexer_v2" and len(inputs) == 2:
        query, key = inputs
        _, heads, head_dim = op.local_shape
        rows = query.shape[0]
        if prod(query.shape) == rows * heads * head_dim:
            # lightning_indexer_def.cpp:20-64 declares separate query,
            # key and head weights, followed by index and value outputs.
            inputs = (
                _declared_abi_port("query", query.dtype, (rows, heads, head_dim)),
                replace(key, role="key", layout="ND", quant_mode="dense"),
                _declared_abi_port("weights", query.dtype, (rows, heads)),
            )
            shape = (rows, op.execution.attention.sel_topk.value_or(0))
            outputs = (_declared_abi_port("sparse_indices", "int32", shape),
                       _declared_abi_port("sparse_values", "fp32", shape))
    elif op.recipe == "index_pack" and _text(op.execution.lowering.native_kind) == "_pack_qsa_group_indices_kernel":
        rows = outputs[0].shape[0]
        # qsa.py:344 passes the selected group buffer and query declaration to
        # Triton. The sealed signature describes the required declaration ports.
        inputs = tuple(replace(_declared_abi_port(role, dtype, shape), quant_mode="none")
                       for role, dtype, shape in (
                           ("raw_positions", "int64", (rows,)),
                           ("query_start_loc", "int32", (len(op.requests) + 1,))))
        outputs = (replace(outputs[0], role="group_indices"),)
    elif op.recipe == "cann_keypool_state_gather":
        output = outputs[0]
        # Gather the resident FP32 state pages. The query and weight edges
        # order the caller; neither is the page source of this operation.
        state = _kernels(op).state_shape.value_or(())
        inputs = (_declared_abi_port("self", output.dtype, state),
                  _declared_abi_port("index", "int64", output.shape))
        outputs = (replace(output, role="out"),)
    elif node.semantic_kind == "key_pool" and op.recipe == "cann_key_pool" and len(inputs) == 2:
        hidden, _ = inputs
        inputs = (replace(hidden, role="k", quant_mode="dense"),)
        outputs = (replace(outputs[0], role="pooled_k"),)
    elif op.recipe == "cann_keypool_nonempty_inputs":
        requests = _kernels(op).native_requests.value_or(0)
        inputs = tuple(
            replace(_declared_abi_port(role, "int32", (requests,)), quant_mode="none")
            for role in ("raw_lengths", "raw_positions")
        )
        outputs = (_declared_abi_port("nonempty_indices", "int32", (requests,)),)
    elif op.recipe == "cann_pool_key_indexer" and len(inputs) == 2:
        prepared, port_sig = inputs
        rows, heads, _ = prepared.shape
        query = replace(prepared, role="query",
                        dtype=_abi_dtype(_kernels(op).score_dtype.text_or("")), quant_mode="dense")
        key = replace(port_sig, role="key", quant_mode="dense")
        weights = _declared_abi_port("weights", prepared.dtype, (rows, heads))
        inputs = (query, key, weights)
        outputs = (replace(outputs[0], role="sparse_indices", dtype="int32"), *outputs[1:])
    elif (op.recipe == "generic_block_sparse_attention_metadata" and not op.execution.attention.region_csa.value_or(False)
          and len(inputs) == len(outputs) == 1 and inputs[0].dtype == "int32"):
        # The declaration call receives the block IDs and valid counts from
        # the caller's packed selection.
        call = op.execution.lowering.metadata_call
        if len(inputs[0].shape) == 3 and call.present and (
            counts := next((view for view in call.value.inputs if view.port.value == "select_num_idx"), None)
        ) is not None:
            # MSA passes the per-head block IDs and the declared valid-count tensor.
            inputs = (
                replace(inputs[0], role="sparse_block_idx", quant_mode="none"),
                replace(_tensor_port(counts, "sparse_block_count", "int32"), quant_mode="none"),
            )
        elif call.present and call.value.inputs:
            inputs = tuple(replace(_tensor_port(view, view.port.value, "int32"), quant_mode="none") for view in call.value.inputs)
        elif call.present:
            rows = call.value.query_rows.value_or(inputs[0].shape[0])
            top_k = op.execution.attention.sel_topk.value_or(inputs[0].shape[-1])
            heads = op.ports.kv_ports[0].heads if op.ports.kv_ports else 1
            inputs = tuple(replace(_declared_abi_port(role, "int32", shape), quant_mode="none")
                           for role, shape in (("sparse_block_idx", (rows, top_k)), ("sparse_block_count", (heads, rows))))
        outputs = (replace(outputs[0], role="metadata"),)
    elif op.recipe == "residual_add" and node.role == "draft" and len(inputs) == 1:
        if any(dep in by_id and by_id[dep].recipe == "draft_context_query_ready" for dep in op.deps):
            # The caller's query-ready barrier orders delivery of the draft
            # embedding, whose residual buffer has the attention output shape.
            inputs = (inputs[0], _declared_abi_port("x2", outputs[0].dtype, inputs[0].shape))
    elif node.semantic_kind == "tensor_copy" and _kernels(op).interleaved_qkvzba.value_or(False):
        # The aggregate output represents the materialization. Named slices remain in the graph.
        inputs = outputs = (outputs[0],)
    elif node.semantic_kind in {"rmsnorm", "add_rmsnorm"}:
        inputs, outputs = _norm_query_ports(op, inputs, outputs)
    elif node.semantic_kind == "layernorm" and len(inputs) == len(outputs) == 1:
        inputs = (replace(inputs[0], role="x", layout="ND", quant_mode="dense"),)
        outputs = (replace(outputs[0], role="y", layout="ND"),)
    elif node.semantic_kind == "quantize" and len(inputs) == 1:
        inputs = (replace(inputs[0], role="x", layout="ND", quant_mode="dense"),)
        outputs = tuple(replace(port, role="scale" if port.role in _SCALE_OUTPUTS else "y")
                        for port in outputs)
        if (hw.soc_arch == "A5" and len(outputs) == 2 and outputs[1].dtype == "fp8_e8m0"
                and (outputs[0].dtype == "fp4_e2m1" or outputs[1].shape[-1:] == (2,)
                     and len(outputs[1].shape) > len(outputs[0].shape))):
            abi_id = cann_symbols.DynamicMxQuant
        if op.recipe == "swiglu_quantize":
            abi_id, motif = cann_symbols.SwiGluQuant, "swiglu_quant"
    elif node.semantic_kind in {"moe_gating_topk", "moe_gating_topk_hash"} and op.recipe == "moe_gating_topk":
        inputs = tuple(replace(port, role=role, quant_mode="dense")
                       for port, role in zip(inputs, ("x", "bias")[:len(inputs)], strict=True)) if len(inputs) <= _MAX_TOPK_SCORE_OPERANDS else inputs
        weights_port = next((port for port in outputs if port.role == "weights"), None)
        ids = next((port for port in outputs if port.role == "ids"), None)
        if weights_port is not None and ids is not None:
            outputs = (replace(weights_port, role="y"), replace(ids, role="expert_idx"),
                       _declared_abi_port("out", "fp32", inputs[0].shape))
    elif node.semantic_kind in {"cache_store", "kv_cache_write", "kv_compress", "kv_compress_epilog"}:
        inputs, outputs = _cache_query_ports(op, inputs, outputs)
    elif _kernels(op).diffusion.present and _kernels(op).diffusion.value.norm_rope.present:
        diffusion = _kernels(op).diffusion.value
        norm = diffusion.norm_rope.value
        head_shape = (norm.num_heads, norm.head_dim)
        image_shape = (norm.batch_size, norm.image_seq_len, *head_shape)
        result_shape = (norm.batch_size, norm.image_seq_len + norm.encoder_seq_len, *head_shape)
        qkv_roles = ("query", "key", "value")
        inputs = tuple(_declared_abi_port(role, diffusion.dtype, image_shape) for role in qkv_roles)
        outputs = tuple(_declared_abi_port(f"{role}_output", diffusion.output_dtype, result_shape) for role in qkv_roles)
        abi_id, motif = "RmsNormRopeConcatFused", "norm_rope_concat"
    elif (op.recipe == "rotary" or node.semantic_kind in {"rotary", "inplace_partial_rotary_mul"}) and (
        op.recipe != "split_qkv_rmsnorm_mrope_fused"
    ):
        inputs, outputs = _rotary_query_ports(op, inputs, outputs)
    elif op.recipe == "kda_prepare_commit_plan":
        batch = op.local_shape[0]
        inputs = tuple(
            replace(_declared_abi_port(role, "int32", (batch,)), quant_mode="none")
            for role in ("num_accepted", "request_indices", "state_indices")
        ) + (replace(_declared_abi_port("query_start_loc", "int32", (batch + 1,)), quant_mode="none"),)
        outputs = tuple(_declared_abi_port(role, "int32", (batch,))
                        for role in ("commit_lens", "final_state_indices"))
        motif = "prepare_commit_plan"
    elif recurrent_call.present and recurrent_call.value.variant == "recover_ssm_commit" and recurrent_call.value.gdn.present:
        state_shape = (*outputs[0].shape, op.execution.recurrent.dk.value_or(0))
        state_port = _declared_abi_port("state", _text(op.quant.state_dtype), state_shape)
        replay = _declared_abi_port("replay", "fp32", state_shape)
        indices = replace(
            _declared_abi_port("state_indices", "int32", (_kernels(op).active_sequences.value_or(0),)), quant_mode="none",
        )
        abi_id = _text(op.execution.lowering.native_kind)
        inputs, outputs = (state_port, replay, indices), (replace(state_port, role="state_out"),)
    elif op.recipe == "draft_d2t_scatter" and len(inputs) == len(outputs) == 1:
        rows, vocab = outputs[0].shape
        draft_vocab = op.execution.speculation.draft_vocab_size.value_or(0)
        coordinates = (rows * draft_vocab, len(outputs[0].shape))
        var = _declared_abi_port("var", outputs[0].dtype, (rows, vocab))
        indices = _declared_abi_port("indices", "int64", coordinates)
        updates = _declared_abi_port("updates", var.dtype, (rows * draft_vocab,))
        inputs, outputs = (var, indices, updates), (replace(outputs[0], role="var"),)
    dispatch = op.recipe in {"expert_dispatch", "expert_dispatch_overlap"}
    inline_scales = dispatch and len(outputs) == 2 and outputs[1].role == "activation_scales"
    if inline_scales and node.semantic_kind in {"alltoall", "alltoallv"}:
        # The inline scale lane shares the HCCL payload buffer.
        outputs = (outputs[0],)
    alltoall_payload = node.semantic_kind == "alltoall" and len(inputs) > 1 and len(outputs) == 1
    alltoallv_dispatch = node.semantic_kind == "alltoallv" and (op.recipe == "expert_dispatch" or inline_scales)
    if (alltoall_payload or alltoallv_dispatch) and outputs[0].shape:
        target = outputs[0].shape
        payload = next((port for port in inputs if port.role not in _MATRIX_AUXILIARY_ROLES
                        and port.shape and port.shape[-1] == target[-1]
                        and (alltoall_payload or len(port.shape) == len(target))), None)
        if payload is not None:
            inputs = (payload,)
    if (node.semantic_kind in _COLLECTIVES or node.semantic_kind in _COLLECTIVE_FAMILY_ALIASES) and (
        len(inputs) == len(outputs) == 1
    ):
        inputs = (replace(inputs[0], role="x", quant_mode="dense"),)
        outputs = (replace(outputs[0], role="y"),)
        if node.semantic_kind == "engram_broadcast":
            motif = "catalog_engram_tp_broadcast"
        if (declared_integer := _kernels(op).kv_history_peer_rows).present:
            rows = declared_integer.value
            # The collective reads the resident history shard via block tables.
            # The producer edge orders availability of current KV writes.
            inputs = (_declared_abi_port("x", outputs[0].dtype, (rows, *outputs[0].shape[1:])),)
        elif (op.sharding.sequence_parallel.value.enabled if op.sharding.sequence_parallel.present else op.sharding.sp.value_or(False)):
            in_shape = tuple(op.ports.input_shape.value_or(()))
            out_shape = tuple(op.ports.output_shape.value_or(()))
            if in_shape and out_shape:
                inputs = (replace(inputs[0], shape=in_shape),)
                outputs = (replace(outputs[0], shape=out_shape),)
        if (node.semantic_kind == "alltoall" and _axis(op) == "local_tp"
                and prod(inputs[0].shape) == prod(outputs[0].shape)):
            # Local-TP exchanges pass flat HCCL buffers. The graph's
            # token-major and channel-major views can have different strides.
            elements = prod(inputs[0].shape)
            inputs = (replace(inputs[0], shape=(elements,), layout="ND"),)
            outputs = (replace(outputs[0], shape=(elements,), layout="ND"),)
    if op.recipe == "pcp_index_gather" and len(outputs) == 1:
        # The stored index and its packing declaration feed one flat HCCL buffer.
        output = outputs[0]
        inputs = (_declared_abi_port("x", output.dtype,
                                    (op.sharding.pcp_peer_rows.value_or(0), *output.shape[1:])),)
        outputs = (replace(output, role="y"),)
    if op.recipe == "dcp_query_allgather" and group.present and len(group.value.ranks) > 1:
        # HCCL gathers packed Q shards. The graph output is a head-major view of that buffer.
        rows, heads, head_width = op.local_shape
        ranks = len(group.value.ranks)
        if heads % ranks == 0:
            inputs = (_declared_abi_port("x", op.dtype, (rows * (heads // ranks) * head_width,)),)
            outputs = (_declared_abi_port("y", op.dtype, (rows * heads * head_width,)),)
    activation_kind = "swiglu" if boundary == "shared_dequant" else "none"
    if op.recipe == "swiglu_quantize":
        activation_kind = "swiglu"
    elif boundary == "grouped_epilogue":
        activation_kind = "swiglu"
        if (op.semantics.present and isinstance(algebra := op.semantics.value, NormPointwiseSemantics)
                and algebra.activation.clamp_limit.present):
            params = (("swiglu_limit", algebra.activation.clamp_limit.value),)
    elif boundary != "shared_dequant" and node.semantic_kind in {
        "swiglu", "geglu", "gelu", "silu", "situ", "situglu", "dequant_swiglu_quant", "grouped_matmul_swiglu_quant",
    }:
        activation_kind = attributes.activation_kind.value_or("none")
    if node.semantic_kind == "swiglu" and activation_kind == "swiglustep":
        abi_id, motif = "_swiglustep_kernel", "swiglustep"
        inputs = (replace(inputs[0], role="x", quant_mode="dense"), *inputs[1:])
        outputs = (replace(outputs[0], role="out"), *outputs[1:])
    elif op.recipe in {"route_pack", "moe_init_routing_v3", "route_unpack",
                       "moe_receive_reorder", "moe_combine_unorder"}:
        abi_id, motif, inputs, outputs = _routing_query_ports(op, inputs, outputs)
    width = len(group.value.ranks) if group.present else 1
    placement = "local"
    if width > 1:
        placement = {"RoCE": "roce_flat_cross_node", "URMA": "urma_cross_supernode"}.get(
            group.value.transport, "ub_ccu_intramachine" if hw.soc_arch == "A5" else "hccs_single_node")
    return Slot.of(AbiQueryKey.create(
        soc_arch=hw.soc_arch, sku_id=hw.canonical_sku, abi_id=abi_id,
        graph_motif=motif, model_scope="draft" if node.role == "draft" else "target",
        draft_quant_mode=attributes.draft_quant_mode.value_or("none"), pr_track="shipping",
        operands=inputs, outputs=outputs, rank_placement=operator_choice(placement, ('local', 'hccs_single_node', 'hccs_supernode_a3', 'a2_switched_multinode', 'ub_ccu_intramachine', 'ub_aicpu_supernode', 'urma_cross_supernode', 'layered_ub_roce', 'roce_flat_cross_node')),
        world_size=width, comm_group_id=group.value.group_id if group.present else "none",
        comm_domain_width=width, comm_dtype=attributes.comm_dtype.value.value if attributes.comm_dtype.present else "none",
        reduction_kind=attributes.reduction_kind.value_or("none"),
        activation_kind=activation_kind, activation_params=params,
        has_bias=attributes.has_bias.value_or(False), has_active_mask=attributes.has_active_mask.value_or(False),
        dispatch_quant_mode=attributes.dispatch_quant_mode.value_or(-1),
        shared_experts_per_rank=attributes.shared_experts_per_rank.value_or(0),
        top_k=attributes.top_k.value_or(0), moe_expert_num=attributes.num_experts.value_or(0),
        qk_rope_head_dim=(
            attributes.qk_rope_head_dim.value_or(_MQSMLA_ROPE_WIDTH)
            if abi_id in _MQSMLA_ABIS
            else attributes.qk_rope_head_dim.value_or(0)
        ),
        mla_variant="latent_mla" if attributes.program_kind.text_or("") in {"indexed_attention", "latent_attention"} else "none",
        sfa_dcp_active=attributes.sfa_dcp_active.value_or(False), pcp_size=graph.parallel.pcp,
        kv_cache_dtype=graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value,
        has_kpool_indexer=attributes.has_kpool_indexer.value_or(False), dcp_size=graph.parallel.dcp,
        is_act_and_mul=attributes.is_act_and_mul.value_or(False), enabled_stack_passes=frozenset(),
        stack_or_cann_version=StackReleasePin.IDEAL_TARGET.value if ideal else _release(snapshot).raw_version,
    ))


def _declared_work(op: OpSpec) -> ResourceWorkTerms:
    matrix_work = tuple((work.dtype.value, work.flops) for work in op.matrix_flops_typed) or op.matrix_flops
    if op.flops and not any(work for _, work in matrix_work):
        compute_dtype = op.precision_abi.value.compute_dtype if op.precision_abi.present else ""
        matrix_work = ((compute_dtype, op.flops),)
    if any(work > 0 and (not isinstance(dtype, str) or not dtype.strip()) for dtype, work in matrix_work):
        raise ModelingError(f"matrix_compute_dtype_required:{op.op_id}")
    fixpipe = op.quant.fixpipe_bytes.value_or(0.0)
    return ResourceWorkTerms(
        aic_flops=tuple((_matrix_precision(dtype), work) for dtype, work in matrix_work if work),
        aiv_ops=op.vector_ops, hbm_read_bytes=op.mte2_bytes,
        mte3_bytes=op.mte3_bytes, fixpipe_bytes=fixpipe,
        hbm_write_bytes=op.mte3_bytes + fixpipe, hccl_bytes=op.link_bytes,
    )


def _bind_matrix_scale_ports(
    op: OpSpec, spec: LeafKernelSpec, ports: tuple[TensorPortContract, ...], inputs: _Values,
) -> tuple[TensorPortContract, ...]:
    if not isinstance(spec, MatrixKernelSpec):
        return ports
    dtype = spec.weight_scale_format
    if not spec.m or not spec.n or not spec.k:
        return ports
    if any(port.port_name in {"weight_scale", "weight_scales", "scale_b", "x2_scale", "antiquant_scale"} for port in ports):
        return ports
    block = op.precision_abi.value.weight_block if op.precision_abi.present else ()
    if spec.grouped.present and any(
        port.port_name.startswith("weight_slice")
        or (port.port_name == "weight" and len(port.logical_shape) == len(value["storage_shape"]) == 3
            and port.logical_shape[0] < value["storage_shape"][0])
        for port, value in zip(ports, inputs, strict=True)
    ):
        return _bind_sliced_weight_scales(ports, inputs, spec, dtype, block)
    if len(block) == 2 and block[0] > 1 and dtype in {"bf16", "fp16", "fp32", "e8m0", "fp8_e8m0", "ue8m0"}:
        return _bind_block_weight_scales(ports, spec, dtype, (block[0], block[1]))
    if dtype not in {"bf16", "fp16", "fp32"}:
        return ports
    epilogue = spec.mx_quant
    group = epilogue.value.weight_scale_group_size if epilogue.present else 0
    if spec.dtype_b == "int4" and op.precision_abi.present and op.precision_abi.value.weight_block:
        group = op.precision_abi.value.weight_block[-1]
    banks = op.execution.lowering.matrix_groups.value_or(1)
    result = []
    for port in ports:
        if port.port_name == "weight" and not port.scale_dtype:
            experts = port.logical_shape[:-2] or ((banks,) if banks > 1 else ())
            slots = 2 if op.quant.int8_weight_metadata.text_or("") == "scale_offset" else 1
            shape = (*experts, spec.n, ceil(spec.k / group) if group else slots)
            scales = ScalePlane(
                "per_channel_fp32", parse_dtype_code(dtype), "scale_offset" if slots > 1 and not group else "",
                shape, ceil(prod(shape) * dtype_bytes(dtype)), group,
            )
            port = replace(port, scales=scales)
        result.append(port)
    return tuple(result)


def _bind_sliced_weight_scales(
    ports: tuple[TensorPortContract, ...], inputs: _Values, spec: MatrixKernelSpec, dtype: str,
    block: tuple[int, ...],
) -> tuple[TensorPortContract, ...]:
    packed = dtype in {"e8m0", "fp8_e8m0", "ue8m0"}
    if not packed and dtype not in {"bf16", "fp16", "fp32"}:
        return ports
    block_rows, group = block if len(block) == 2 and (block != (1, 1) or spec.dtype_b == "int4") else (
        1, _MX_SCALE_DEFAULT_GROUP if packed else spec.k,
    )
    groups = ceil(spec.k / group)
    if packed:
        groups = ceil(groups / _MX_SCALE_PACK) * _MX_SCALE_PACK
    kind: ScalePlaneKind = "e8m0_block1x32" if packed else "per_channel_fp32"
    result = []
    for port, value in zip(ports, inputs, strict=True):
        if (port.port_name == "weight" or port.port_name.startswith("weight_slice")) and not port.scale_dtype:
            count, columns, reduction = port.logical_shape
            layout = value["layout"]
            _, full_columns, _ = value["storage_shape"]
            bank_size = full_columns * reduction
            start = layout["offset"] // bank_size
            stride = layout["strides"][0] // bank_size
            shape = count, ceil(columns / block_rows), groups
            port = replace(port, scales=ScalePlane(
                kind, parse_dtype_code(dtype), "block2d", shape, ceil(prod(shape) * dtype_bytes(dtype)), group,
                expert_banks=tuple(range(start, start + count * stride, stride)),
            ))
        result.append(port)
    return tuple(result)


def _bind_block_weight_scales(
    ports: tuple[TensorPortContract, ...], spec: MatrixKernelSpec, dtype: str, block: tuple[int, int],
) -> tuple[TensorPortContract, ...]:
    block_rows, block_cols = block
    kind: ScalePlaneKind = "e8m0_block1x32" if dtype in {"e8m0", "fp8_e8m0", "ue8m0"} else "per_channel_fp32"
    groups = ceil(spec.k / block_cols)
    if kind == "e8m0_block1x32":
        groups = ceil(groups / _MX_SCALE_PACK) * _MX_SCALE_PACK
    dtype_code = parse_dtype_code(dtype)
    return tuple(
        replace(port, scales=ScalePlane(
            kind, dtype_code, "block2d",
            (blocks := (*port.logical_shape[:-2], ceil(spec.n / block_rows), groups)),
            ceil(prod(blocks) * dtype_bytes(dtype)), block_cols,
        )) if port.port_name == "weight" and not port.scale_dtype else port
        for port in ports
    )


_FUSED_MOE_MX_SCALE_GROUP = 32
_FUSED_MOE_MSD_SCALE_GROUP = 128
_MLA_PROLOG_FP8_BLOCK = 128
_MLA_PROLOG_FP8_WEIGHT_MODE = 4


def _fused_expert_scale_ports(
    op: OpSpec, spec: LeafKernelSpec, quant: LayerQuantBinding, layer: LayerPlan | None,
) -> tuple[TensorPortContract, ...]:
    if (not op.contraction_members or not isinstance(spec, MoeDispatchKernelSpec)
            or spec.stage != "fused_dispatch_ffn_combine" or layer is None):
        return ()
    geometry = op.execution.moe.megamoe_geometry.value
    tokens, width, intermediate = round(spec.tokens), spec.hidden_size, spec.intermediate_size
    routing = spec.routing.value
    rows, active_banks = routing.local_received_tokens, routing.active_experts_per_rank
    mx = spec.fused_mc2_mode != 1 and spec.dispatch_dtype != "int8"
    if not mx and spec.dispatch_dtype in {"bf16", "fp16"}:
        return ()
    result = []

    def plane(name: str, payload_dtype: str, records: int, columns: int, group: int, *, weight: bool) -> None:
        if not records or not columns:
            return
        payload_shape = (records, columns)
        shape: tuple[int, ...]
        if mx:
            groups = ceil(columns / _FUSED_MOE_MX_SCALE_GROUP)
            shape = records, ceil(groups / 2), 2
            scale = ScalePlane("e8m0_block1x32", DTypeCode.FP8_E8M0, "", shape, prod(shape), _FUSED_MOE_MX_SCALE_GROUP)
        else:
            shape = (records, ceil(columns / group)) if group else (records,)
            kind: ScalePlaneKind = "per_channel_fp32" if weight else "per_token_fp32"
            scale = ScalePlane(kind, DTypeCode.FP32, "", shape, ceil(prod(shape) * dtype_bytes("fp32")), group)
        payload_bytes = ceil(prod(payload_shape) * dtype_bytes(payload_dtype))
        result.append(TensorPortContract(
            name, "ND", parse_dtype_code(payload_dtype), payload_shape, payload_shape, payload_bytes, payload_bytes,
            scales=scale, onchip_ub_resident=True,
        ))

    dtype = canonical_format(quant.ffn_routed_weight)
    input_dtype = "fp8_e4m3" if mx else spec.dispatch_dtype
    up_cols = intermediate if op.execution.pointwise.activation.text_or("") in {"gelu", "gelu_tanh"} and not mx else 2 * intermediate
    down_cols = _gmm2_width_for_fused_moe(op, intermediate)
    up_group = _FUSED_MOE_MSD_SCALE_GROUP if geometry.gmm1_msd_w4a8 else 0
    down_group = _FUSED_MOE_MSD_SCALE_GROUP if geometry.gmm2_msd_w4a8 else 0
    plane("weight1", dtype, active_banks * up_cols, width, up_group, weight=True)
    plane("weight2", dtype, active_banks * width, down_cols, down_group, weight=True)
    plane("dispatch_source", input_dtype, tokens * spec.top_k, width, 0, weight=False)
    plane("dispatch_received", input_dtype, rows, width, 0, weight=False)
    plane("down_activation", input_dtype, rows, down_cols, 0, weight=False)
    if shared := geometry.shared_intermediate:
        shared_dtype = canonical_format(quant.ffn_shared_weight)
        plane("shared_weight1", shared_dtype, 2 * shared, width, 0, weight=True)
        plane("shared_weight2", shared_dtype, width, shared, 0, weight=True)
        plane("shared_activation", input_dtype, tokens, width, 0, weight=False)
        plane("shared_down_activation", input_dtype, tokens, shared, 0, weight=False)
    return tuple(result)


def _gmm2_width_for_fused_moe(op: OpSpec, intermediate: int) -> int:
    level = op.execution.moe.megamoe_geometry.value.base.effective_enable_fused_mc2.value
    ungated = op.execution.pointwise.activation.text_or("") in {"gelu", "gelu_tanh"}
    return 2 * intermediate if ungated and level != 1 else intermediate


def _prolog_scale_ports(
    spec: LeafKernelSpec, query: AbiQueryKey | None,
) -> tuple[TensorPortContract, ...]:
    if not isinstance(spec, AttentionKernelSpec) or not spec.prolog.present or query is None:
        return ()
    prolog = spec.prolog.value
    result = []
    for operand in query.operands:
        if operand.role not in {"weight_dq", "weight_dkv_kr", "weight_uq_qr"} or len(operand.shape) != 2:
            continue
        reduced, columns = operand.shape
        dtype = "fp8_e4m3" if operand.dtype == "fp8_e4m3fn" else canonical_format(operand.dtype)
        payload = ceil(reduced * columns * dtype_bytes(dtype))
        pack = ""
        group = 0
        shape = operand.scale_shape
        scale_dtype_code: DTypeCode | Literal[""] = (
            "" if operand.scale_dtype in {"", "none"} else parse_dtype_code(operand.scale_dtype)
        )
        if prolog.weight_quant_mode == _MLA_PROLOG_FP8_WEIGHT_MODE:
            group = _MLA_PROLOG_FP8_BLOCK
            pack = "block2d"
            shape = ceil(columns / group), ceil(reduced / group)
            scale_dtype_code = DTypeCode.FP32
        elif operand.group_shape:
            group = operand.group_shape[-1]
        scale_bytes = ceil(prod(shape) * dtype_bytes(scale_dtype_code)) if shape and scale_dtype_code else 0
        kind: ScalePlaneKind = "none"
        if scale_bytes:
            kind = "e8m0_block1x32" if scale_dtype_code is DTypeCode.FP8_E8M0 else "per_channel_fp32"
        result.append(TensorPortContract(
            operand.role, "NZ", parse_dtype_code(dtype), (columns, reduced), (columns, reduced), payload, payload,
            scales=ScalePlane(kind, scale_dtype_code, pack, shape, scale_bytes, group),
        ))
    if not prolog.emit_query_norm_out and (spec.query_dtype == "int8"
                                          or prolog.weight_quant_mode == _MLA_PROLOG_FP8_WEIGHT_MODE):
        rows, width = spec.query_tokens, prolog.q_lora_rank
        group = width if spec.query_dtype == "int8" else _MLA_PROLOG_FP8_BLOCK
        scale_shape = (rows, ceil(width / group))
        payload = ceil(rows * width * dtype_bytes(spec.query_dtype))
        result.append(TensorPortContract(
            "query_norm_out", "ND", parse_dtype_code(spec.query_dtype), (rows, width), (rows, width), payload, payload,
            scales=ScalePlane("per_token_fp32", DTypeCode.FP32, "", scale_shape,
                              ceil(prod(scale_shape) * dtype_bytes("fp32")), group),
            onchip_ub_resident=True,
        ))
    return tuple(result)


def _is_vision_op(op: OpSpec) -> bool:
    return op.op_id.rsplit(":", 1)[-1].startswith("vision.")


def _occurrence_quant(
    op: OpSpec,
    layer_bindings: Mapping[int, LayerQuantBinding],
    case: Case,
    *,
    draft: DraftSpec | None = None,
    layer: LayerPlan | None = None,
) -> LayerQuantBinding:
    if op.layer != -1 and not op.phase.startswith("draft") and not _is_vision_op(op):
        if op.layer not in layer_bindings:
            raise ModelingError(f"layer_quant_binding_required:{op.op_id}:{op.layer}")
        return layer_bindings[op.layer]
    precision = op.precision_abi.value if op.precision_abi.present else None
    if (
        precision is None
        and op.phase.startswith("draft")
        and draft is not None
        and case.model.quant.present
    ):
        dq = draft_quant(case.model, draft)
        if layer is not None:
            dq = apply_layer_quant_override(dq, layer)
        qkv_cat, out_cat = ("mla", "mla.o") if (layer is not None and layer.attention == "mla") else ("attn.qkv", "attn.o")
        qkv_act = parse_dtype_code(dq.for_category(qkv_cat).activation_format)
        routed_act = parse_dtype_code(dq.for_category("routed_expert").activation_format)
        qkv_weight = dq.format_for(qkv_cat)
        out_weight = dq.format_for(out_cat)
        routed_weight = dq.format_for("routed_expert")
        shared_weight = dq.format_for("shared_expert")
        routed_slot = Slot.of(routed_act) if layer is not None and layer.num_experts and routed_act != qkv_act else EMPTY_SLOT
        return LayerQuantBinding(
            op.layer, qkv_weight, out_weight, routed_weight, shared_weight,
            qkv_act, "stack_default", EMPTY_SLOT, routed_activation_dtype=routed_slot,
        )
    activation = parse_dtype_code(precision.input_dtype if precision else op.dtype or case.model.activation_dtype)
    weight = (precision.weight_dtype if precision else "") or activation.value
    return LayerQuantBinding(op.layer, weight, weight, weight, weight, activation, "stack_default")


_AFFINE_VIEW_FAMILIES = frozenset({"slice_view", "tensor_view"})
@dataclass(frozen=True, slots=True)
class _AffineAbsorber:
    op_id: str
    abi_symbol: str


def _affine_glue(
    op: OpSpec, inputs: _Values, outputs: _Values, *, absorber: _AffineAbsorber | None = None,
) -> LegalizationVerdict | None:
    """Legalize one declared view or conversion against its named producer port."""
    view = op.family in _AFFINE_VIEW_FAMILIES
    source = op.ports.source_layout
    if view and not source.present and op.ports.alias_of.present:
        source = op.ports.output_layout
    copy = op.family == "tensor_copy" and op.ports.materialization_reason.text_or("") in {
        "layout_conversion", "token_slice", "split_qkv_native_output",
    }
    if not (view or copy or op.family == "cast") or len(inputs) != 1 or len(outputs) != 1:
        return None
    if not source.present and view:
        if op.layout.strip().lower() == "strided":
            src = parse_dtype_code(_abi_dtype(inputs[0]["dtype"]))
            dst = parse_dtype_code(_abi_dtype(outputs[0]["dtype"]))
            return MaterializeGlueOpWitness(
                "Slice" if src == dst else "Cast", src, dst, "declared_strided_view",
            )
        return None

    parent, = inputs
    producer = parent.get("layout")
    src_dtype = parse_dtype_code(_abi_dtype(parent["dtype"]))
    dst_dtype = parse_dtype_code(_abi_dtype(outputs[0]["dtype"]))
    if producer is None or (not source.present and src_dtype == dst_dtype):
        return None
    bits = int(8 * dtype_bytes(src_dtype))
    alignment = max(8, bits)
    shape = source.value.shape.value_or(op.local_shape) if source.present else producer["shape"]
    offset = source.value.offset if source.present else producer["offset"]
    strides = source.value.strides if source.present else producer["strides"]
    if not strides and shape:
        if op.layout.strip().lower() == "strided":
            return MaterializeGlueOpWitness("Slice", src_dtype, dst_dtype, "declared_strided_view")
        strides = TensorLayout.contiguous(shape).strides
    shape_alloc_bits = prod(producer["storage_shape"]) * bits
    declared_storage_bytes = parent.get("storage_bytes")
    if (parent.get("materialized")
            and isinstance(declared_storage_bytes, (int, float))
            and declared_storage_bytes >= 0):
        alloc_bits = min(shape_alloc_bits, int(declared_storage_bytes * 8))
    else:
        alloc_bits = shape_alloc_bits
    if (parent.get("materialized") and producer["offset"] == 0 and producer["storage_shape"]
            and parent.get("write_bytes") == parent.get("storage_bytes")):
        start, end = 0, alloc_bits
    else:
        producer_offset = producer["offset"] * bits
        producer_deltas = tuple(
            (extent - 1) * stride * bits
            for extent, stride in zip(producer["shape"], producer["strides"], strict=True)
        ) if 0 not in producer["shape"] else ()
        start = producer_offset + sum(min(0, delta) for delta in producer_deltas)
        end = producer_offset + sum(max(0, delta) for delta in producer_deltas) + (
            bits if 0 not in producer["shape"] else 0
        )
    version = parent.get("state_version")
    auth = AuthorizedBitRegion(parent["producer"], str(parent["output"]), version or 0, start, end)
    layout = BitAffineLayout(
        parent["value_id"], alloc_bits, alignment, offset * bits, shape,
        tuple(stride * bits for stride in strides), bits, src_dtype,
    )
    conversion = "Slice" if src_dtype == dst_dtype else "Cast"
    accepted = QKV_AFFINE_ABIS if conversion == "Slice" else CAST_ABSORBING_ABIS
    fused_owner = absorber.op_id if absorber is not None and absorber.abi_symbol in accepted else ""
    return legalize_affine_edge(layout, auth, ConsumerPortContract(
        op.op_id, "src", dst_dtype, alignment, absorbed_by_fused_op_id=fused_owner,
        absorbed_conversion=conversion if fused_owner else "",
    ))


def _affine_fusion_owners(
    ops: tuple[OpSpec, ...], edges: Mapping[str, _Edges],
) -> dict[str, _AffineAbsorber]:
    """Bind retained conversion declarations to a contraction with the raw operands."""
    owners: dict[str, _AffineAbsorber] = {}
    used = {dep for data, _ in edges.values() for dep in data}
    for op in ops:
        fusion = op.execution.fusion
        for boundary in (*fusion.fusion_boundary.entries, *fusion.transform_boundary.entries):
            native = domain_id_text(boundary.native)
            if native not in QKV_AFFINE_ABIS | CAST_ABSORBING_ABIS:
                continue
            operands = frozenset(edges[op.op_id][0])
            for source in boundary.replaced_occurrences:
                if (source in edges and source != op.op_id and source not in used
                        and edges[source][0] and operands.issuperset(edges[source][0])):
                    owners[source] = _AffineAbsorber(op.op_id, native)
    return owners


def _rank_affine_edges(
    ops: tuple[OpSpec, ...], by_id: _RankOpsById, values: dict[str, _Values], edges: Mapping[str, _Edges],
) -> tuple[frozenset[str], dict[str, MaterializeGlueOpWitness], dict[str, tuple[AbsorbedByFusedKernelWitness, ...]]]:
    aliases: set[str] = set()
    glue: dict[str, MaterializeGlueOpWitness] = {}
    absorbed: defaultdict[str, list[AbsorbedByFusedKernelWitness]] = defaultdict(list)
    owners = _affine_fusion_owners(ops, edges)
    for op in ops:
        family = op.family
        if family not in _AFFINE_VIEW_FAMILIES | {"cast", "tensor_copy"}:
            continue
        if family != "cast" and not op.ports.source_layout.present and op.layout.strip().lower() != "strided":
            continue
        verdict = _affine_glue(
            op, _inputs(op, edges[op.op_id][0], values, by_id), values[op.op_id],
            absorber=owners.get(op.op_id),
        )
        match verdict:
            case ExplicitCapabilityGap():
                raise ModelingError(f"affine_legalization:{op.op_id}:{verdict.reason}")
            case AbsorbedByFusedKernelWitness():
                aliases.add(op.op_id)
                absorbed[verdict.fused_op_id].append(verdict)
            case AliasZeroCopyWitness() if family in _AFFINE_VIEW_FAMILIES and not op.ports.materialized.value_or(False):
                aliases.add(op.op_id)
            case MaterializeGlueOpWitness():
                glue[op.op_id] = verdict
                if family in _AFFINE_VIEW_FAMILIES:
                    # Publish the dense allocation before binding downstream views or ABI operands.
                    old, = values[op.op_id]
                    values[op.op_id] = (typed_value(
                        producer=op.op_id, output=old["output"], dtype=old["dtype"],
                        shape=old["logical_shape"], materialized=True, layout_kind="ND",
                        role=old["role"], source="affine_materialization",
                    ),)
    return frozenset(aliases), glue, {owner: tuple(witnesses) for owner, witnesses in absorbed.items()}


@dataclass(frozen=True, slots=True)
class _RankInputs:
    values: _ValuesById
    edges: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]]
    executable_edges: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]]
    stream_ids: Mapping[str, int]
    overlaps: Mapping[str, StreamOverlapContract]
    replay_scope: str
    affine_glue: Mapping[str, MaterializeGlueOpWitness]
    absorbed_conversions: Mapping[str, tuple[AbsorbedByFusedKernelWitness, ...]]
    affine: AffineRankRewrite


def _rank_inputs(entry: RankOps) -> _RankInputs:
    ops = entry.ops
    by_id = {op.op_id: op for op in ops}
    values = {op.op_id: _produced(op, by_id) for op in ops}
    for op in ops:
        if op.recipe == "paired_mla_pool_input":
            values[op.op_id][0]["alias_of"] = op.ports.alias_of.value.value
    streams = dict.fromkeys(("main", *(op.stream or "main" for op in ops)), True)
    stream_ids = {stream: index for index, stream in enumerate(streams)}
    edges = {op.op_id: _ordered_edges(op, by_id) for op in ops}
    aliases, affine_glue, absorbed = _rank_affine_edges(ops, by_id, values, edges)
    affine = prepare_affine_ports(entry, by_id, values, edges, _inputs, aliases, affine_glue)
    ops = affine.ops
    executable = executable_edges(ops, edges, aliases, affine_glue)
    overlaps = _stream_links(
        tuple(op for op in ops if op.op_id in executable), executable, stream_ids, entry.replica,
    )
    replay_scope = next(
        (scope for op in ops if (scope := op.capture_replay.graph_replay_scope.text_or(""))),
        "none",
    )
    return _RankInputs(values, edges, executable, stream_ids, overlaps, replay_scope, affine_glue, absorbed, affine)


def _structural_aliases(
    entry: RankOps, prepared: _RankInputs, topology: Topology,
) -> Iterator[StructuralAliasWitness]:
    by_id = {op.op_id: op for op in prepared.affine.ops}
    for op in entry.ops:
        if op.op_id in prepared.executable_edges or op.ports.materialized.value_or(False):
            continue
        deps = prepared.edges[op.op_id][0]
        inputs = prepared.affine.inputs.get(op.op_id)
        if inputs is None:
            inputs = _inputs(op, deps, prepared.values, by_id)
        if len(inputs) != 1:
            continue
        operand, = inputs
        parent = by_id.get(operand["producer"])
        if parent is None:
            continue
        owner = topology.ranks(entry.replica, op.stage)[0]
        producer_die = topology.ranks(entry.replica, parent.stage)[0]
        for port in _ports(prepared.values[op.op_id]):
            yield StructuralAliasWitness(
                (entry.replica, op.stage, owner, op.op_id),
                (entry.replica, parent.stage, producer_die, parent.op_id),
                str(operand["output"]), port.port_name, port.payload_bytes,
                source_output_address_runs(op, port.port_name, port.logical_shape, port.dtype, port.payload_bytes),
                parse_dtype_code(port.dtype), port.logical_shape,
            )


_WEIGHTED_NORMS = frozenset({"rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"})
_PERSISTENT_PORT_ROLES = MappingProxyType({
    "weight": "embedding_weight", "gamma": "norm_gamma", "k": "kv_cache", "k_descale": "kv_cache",
    "key_cache": "kv_cache", "value_cache": "kv_cache", "scale_cache": "kv_cache", "cos_sin_table": "rope_coefficients",
})
_PAIRED_MLA_BUFFER_PREFIX = "paired_mla_pool:"


def _persistent_port_role(port_name: str, producer: str, rank: int) -> str | None:
    if producer.startswith(f"r{rank}:{_PAIRED_MLA_BUFFER_PREFIX}") and port_name in {"src", "k_cache", "ckv_cache"}:
        return "kv_cache"
    return _PERSISTENT_PORT_ROLES.get(port_name)


def _value_cache_source(
    op: OpSpec, inputs: _Values, by_id: _RankOpsById, values: _ValuesById,
    edges: Mapping[str, _Edges],
) -> LoweringValue:
    named = next((value for value in inputs if value["output"] in {"value", "v"}), None)
    if named is not None:
        return named
    payloads = tuple(value for value in inputs if value["output"] not in _SCALE_OUTPUTS)
    if len(payloads) == 2:
        return payloads[1]
    # Fused rotary can publish Q and K while V remains a view of the packed QKV.
    pending = [inputs[0]["producer"]]
    visited: set[str] = set()
    while pending:
        producer = pending.pop()
        if producer in visited or producer not in by_id:
            continue
        visited.add(producer)
        available = values[producer]
        named = next((value for value in available if value["output"] in {"value", "v"}), None)
        if named is not None:
            return named
        source = by_id[producer]
        packed_qkv = source.family == "qkv_projection" or (
            source.family in _AGMM_KINDS and any(
                origin.family.present and origin.family.value.value == "qkv_projection"
                for origin in source.execution.fusion.fused_origin_scopes
            )
        )
        if packed_qkv and available:
            return available[0]
        pending.extend(reversed(edges[producer][0]))
    raise ModelingError(f"cache_write_value_producer_required:{op.op_id}")

def _cache_write_operands(
    op: OpSpec, inputs: _Values, graph: LogicalModelGraph,
    rank: int, requests: tuple[RequestView, ...], by_id: _RankOpsById, prepared: _RankInputs,
) -> _Values:
    if not inputs or op.family not in {"cache_store", "kv_cache_write"}:
        return inputs
    planes = tuple((plane.port.value, plane.heads, plane.width, plane.dtype.value) for plane in op.ports.kv_ports)
    rows = op.local_shape[0]
    kind = op.execution.attention.cache_kind.text_or("")
    if not planes:
        if (kind not in {"mla", "latent", "swa", "index_store", "index_scale_store"} and op.recipe != "draft_context_kv_scatter"
                or not rows or (not op.mte3_bytes and kind not in {"index_store", "index_scale_store"})):
            return inputs
        width = (
            ceil(op.mte3_bytes / (rows * dtype_bytes(op.dtype)))
            if op.mte3_bytes else max(1, prod(op.local_shape[1:]))
        )
        planes = (("key", 1, width, op.dtype),)
    cache = graph.checkpoint_quant.cache_state_abi
    block = cache.kv_block_size_tokens
    blocks = sum(ceil((view.context + view.logical_q_len) / block) for view in requests if not view.padding)
    blocks = max(1, blocks, ceil(rows / block))
    if kind in {"index_store", "index_scale_store"} and cache.kv_pool_num_blocks.value_or(0) > 0:
        blocks = cache.kv_pool_num_blocks.value
    view = op.ports.kv_ports
    sources: _Values = (inputs[0],)
    if len(planes) == 2:
        sources += (_value_cache_source(op, inputs, by_id, prepared.values, prepared.edges),)
    prefix = "draft." if op.phase.startswith("draft") else ""
    if kind in {"index_store", "index_scale_store"} or (op.family == "kv_cache_write" and not view):
        prefix += "index.scale." if kind == "index_scale_store" else "index."
    payloads: list[LoweringValue] = list(inputs) if len(planes) == 1 else []
    destinations: list[LoweringValue] = []
    for (role, heads, width, dtype), source in zip(planes, sources, strict=True):
        if len(planes) == 2:
            payloads.append({
                **_bound_operand(role, source["dtype"], (rows, heads, width),
                                 producer=source["producer"], output=str(source["output"])),
                "value_id": source["value_id"],
            })
        name = f"{role}_cache"
        layout = op.execution.attention.kv_layout.value_or(cache.kv_layout)
        state_shape = (blocks, block, heads, width)
        if layout in {"NZ", "PA_NZ"}:
            lane = 32 if dtype_bytes(dtype) == 1 else 16
            storage = (blocks, ceil(heads * width / lane), block, lane)
            layout = "PA_NZ"
        else:
            storage = state_shape
        destinations.append(_bound_operand(
            name, dtype, state_shape, producer=f"r{rank}:{prefix}l{op.layer}.{name}",
            layout=layout, storage_shape=storage,
        ))
    slot = op.quant.slot_dtype
    slot_dtype = _text(slot, "int64" if len(planes) == 1 else "int32")
    slots = _bound_operand("slot_mapping", slot_dtype, (rows,))
    return (*payloads, *destinations, slots)


def _is_norm_gamma_shift(op: OpSpec) -> bool:
    return (op.family == "elementwise" and not op.deps
            and op.quant.weight_offset.value_or(0.0) != 0.0)


_ATTN_RES_INPUTS = ("prefix_sum", "addend", "block_residual", "proj_weight", "norm_weight", "output_norm_weight")


def _declared_native_inputs(
    op: OpSpec, declaration: NativeCallDeclaration, inputs: _Values, by_id: _RankOpsById, values: _ValuesById,
    *, rank: int,
) -> _Values:
    positional = len(inputs) == len(declaration.inputs) and not any(port.producer.present for port in declaration.inputs)
    native_operands: list[LoweringValue] = []
    for index, geometry in enumerate(declaration.inputs):
        port = _native_tensor_port(geometry, op.dtype)
        producer = _text(geometry.producer)
        output = _text(geometry.producer_port)
        if producer and producer in values:
            source = next((value for value in values[producer]
                           if not output or value["output"] == output), None)
            if source is None:
                raise ModelingError(f"native_operand_producer_port_missing:{op.op_id}:{producer}:{output}")
        elif producer:
            source = next((value for value in inputs if value["producer"] in by_id
                           and producer in by_id[value["producer"]].contraction_source_ids), None)
            if source is None:
                raise ModelingError(f"native_operand_producer_missing:{op.op_id}:{producer}")
        else:
            source = next((value for value in inputs if (
                ("consumer_field" in value and value["consumer_field"] == port.role)
                or value["output"] == port.role
            )), inputs[index] if positional else None)
        dtype, shape = port.dtype, port.shape
        if source is not None:
            producer, output = source["producer"], str(source["output"])
            if _abi_dtype(source["dtype"]) != dtype and geometry.producer_port.present:
                # Native byte views retain the producer's storage type on the physical edge.
                storage_shape = tuple(source["storage_shape"])
                if prod(storage_shape) * dtype_bytes(source["dtype"]) != prod(shape) * dtype_bytes(dtype):
                    raise ModelingError(f"native_operand_view_size_mismatch:{op.op_id}:{port.role}")
                dtype, shape = source["dtype"], storage_shape
        elif not producer and op.family == "indexer_quant_cache" and port.role in {"key_cache", "scale_cache"}:
            prefix = "draft." if op.phase.startswith("draft") else ""
            prefix += "index.scale." if port.role == "scale_cache" else "index."
            producer = f"r{rank}:{prefix}l{op.layer}.{port.role}"
            output = port.role
        native_operands.append(_bound_operand(port.role, dtype, shape, layout=port.layout,
                                              producer=producer, output=output))
    return tuple(native_operands)


def _physical_inputs(
    op: OpSpec, inputs: _Values, graph: LogicalModelGraph,
    rank: int, vocab_size: int, hidden_size: int, requests: tuple[RequestView, ...],
    by_id: _RankOpsById, prepared: _RankInputs, *, embedding_tp: int, ideal: bool,
) -> _Values:
    if op.recipe == "attn_res_fwd":
        geometry = {port.port.value: port for port in op.ports.tensor_inputs}
        operands: list[LoweringValue] = []
        for role in _ATTN_RES_INPUTS:
            port = geometry.get(role)
            if port is None or not port.shape.present:
                continue
            source_id = port.producer.value.value if port.producer.present else ""
            source_port = port.producer_port.value.value if port.producer_port.present else ""
            if source_id and source_id not in by_id:
                resolved = next((
                    value for value in inputs
                    if (parent := by_id.get(value["producer"])) is not None
                    and source_id in parent.contraction_source_ids
                ), None)
                if resolved is None:
                    raise ModelingError(f"attn_res_operand_producer_missing:{op.op_id}:{role}:{source_id}")
                source_id, source_port = resolved["producer"], str(resolved["output"])
            if source_id and not source_port:
                source_op = by_id[source_id]
                source_port = ("prefix_out" if role == "prefix_sum" and source_op.recipe == "attn_res_fwd"
                               else str(prepared.values[source_id][0]["output"]))
            operands.append(_bound_operand(
                role, port.dtype.value_or(DTypeCode(op.dtype)).value, port.shape.value,
                producer=source_id, output=source_port,
            ))
        return tuple(operands)
    if _text(op.execution.lowering.native_kind) == cann_symbols.KvRmsNormRopeCacheV2:
        inputs_by_role = {field: value for value in inputs if (field := value.get("consumer_field")) is not None}
        rope, latent = (inputs_by_role[name] for name in ("k_cache", "ckv_cache"))
        projection = next(value for value in inputs if value["producer"].endswith(".kv_a"))
        rows = op.local_shape[0]
        latent_width, rope_width = latent["logical_shape"][-1], rope["logical_shape"][-1]
        model_input = _bound_operand("kv", op.dtype, (rows, 1, 1, latent_width + rope_width),
                                     producer=projection["producer"], output=str(projection["output"]))
        plane_inputs = []
        for plane in (rope, latent):
            anchor = by_id[plane["producer"]]
            plane_inputs.append(
                {**plane, "producer": f"r{rank}:{_PAIRED_MLA_BUFFER_PREFIX}{anchor.ports.alias_of.value.value}"}
                if anchor.recipe == "paired_mla_pool_input" else plane
            )
        coeff_shape = (rows, 1, 1, rope_width)
        return (
            model_input,
            _bound_operand("gamma", op.dtype, (latent_width,),
                           producer=f"r{rank}:{projection['producer'].removesuffix('.kv_a')}.kv_norm.gamma"),
            _bound_operand("cos", op.dtype, coeff_shape),
            _bound_operand("sin", op.dtype, coeff_shape),
            _bound_operand("index", "int64", (rows,)),
            *plane_inputs,
        )
    if (indexer := _kernels(op).sparse_indexer).present and indexer.value.quant_v2_reduction.present:
        return bind_indexer_v2_operands(op, inputs, prepared.values, rank)
    if op.recipe in HC_RECIPES or op.recipe == "hc_silu":
        return hc_physical_inputs(op, inputs, by_id, rank=rank)
    boundary = swiglu_boundary(op).text_or()
    if boundary == "shared_dequant":
        return shared_swiglu_inputs(op, inputs)
    if boundary == "shared_accumulator":
        return shared_gate_inputs(op, inputs)
    if boundary == "grouped_epilogue":
        return tuple({**value, "layout_name": "FRACTAL_NZ"} if value["role"] == "weight" else value
                     for value in inputs)
    if op.phase == "decode" and _semantic_kind(op) == "attention":
        inputs = tuple(
            {**value, "consumer_field": "kv_cache"}
            if value["output"] == "output" and (producer := by_id.get(value["producer"])) is not None
            and producer.family == "cache_store" else value
            for value in inputs
        )
    if op.recipe == "quant_lightning_indexer":
        prefix = "draft." if op.phase.startswith("draft") else ""
        inputs = tuple(
            {
                **value,
                "producer": f"r{rank}:{prefix}{'index.scale.' if value['output'] == 'scale_cache' else 'index.'}l{op.layer}.{value['output']}",
            }
            if value["output"] in {"key_cache", "scale_cache"}
            and (producer := by_id.get(value["producer"])) is not None
            and producer.family == "indexer_quant_cache"
            else value
            for value in inputs
        )
    if op.family == "embedding":
        width = op.local_shape[-1] if len(op.local_shape) > 1 else hidden_size
        rows = prod(op.local_shape) // width
        vocab = vocab_parallel_rows(vocab_size, 1 if op.sharding.replicated.value_or(False) else embedding_tp)
        buffer_id = (f"r{rank}:embedding_weight" if op.recipe == "embedding"
                     else f"r{rank}:{op.op_id}.embedding_weight")
        ids = next((value for value in inputs if value["dtype"] in {"int32", "int64"}), None)
        token_ids = (_bound_operand("token_ids", "int64", (rows,)) if ids is None
                     else {**ids, "consumer_field": "token_ids"})
        return _bound_operand("weight", op.dtype, (vocab, width), producer=buffer_id), token_ids
    if op.recipe == "vocab_embedding_mask":
        return (*inputs, _bound_operand("mask", "bool", (op.local_shape[0], 1)))
    if _is_norm_gamma_shift(op):
        return (*inputs, _bound_operand(
            "gamma", op.dtype, op.local_shape, producer=f"r{rank}:{op.op_id.removesuffix('.gamma_shift')}.gamma",
            output="weight",
        ))
    if op.family in _WEIGHTED_NORMS:
        inputs = tuple(
            {**value, "consumer_field": "gamma"}
            if ((source := by_id.get(value["producer"])) is not None
                and _is_norm_gamma_shift(source))
            else value for value in inputs
        )
        if not inputs and not graph.nodes_by_rank:
            # Isolated replay times producer events separately from this call.
            dtype = op.quant.input_format.text_or(op.dtype)
            roles = ("x1", "x2") if op.family in {"add_rmsnorm", "add_rmsnorm_quant"} else ("x",)
            inputs = tuple(_bound_operand(role, dtype, op.local_shape) for role in roles)
    if (op.family in _WEIGHTED_NORMS and op.execution.pointwise.norm_has_weight.value_or(True)
            and not any(value.get("consumer_field", value["output"]) in {"gamma", "weight"} for value in inputs)):
        width = op.execution.pointwise.reduction_width.value_or(op.execution.pointwise.hidden_size.value_or(op.local_shape[-1]))
        dtype = _text(op.quant.norm_parameter_dtype) or _text(op.quant.norm_weight_dtype) or op.dtype
        inputs = (*inputs, _bound_operand(
            "gamma", dtype, (width,), producer=f"r{rank}:{op.op_id}.gamma", output="weight",
        ))
    native = op.execution.lowering.native_implementation
    if not ideal and native.present and native.value.abi_id.present and native.value.inputs and native.value.outputs:
        return _declared_native_inputs(op, native.value, inputs, by_id, prepared.values, rank=rank)
    return _cache_write_operands(op, inputs, graph, rank, requests, by_id, prepared)


def _local_producer(
    port: TensorPortContract, op: OpSpec, rank: int, by_id: _RankOpsById, prepared: _RankInputs,
) -> TensorPortContract:
    producer = port.producer_op_id
    if not producer or (_persistent_port_role(port.port_name, producer, rank) and producer.startswith(f"r{rank}:")):
        return port
    if producer == "analysis_input":
        # Body replay schedules this input externally, without a rank-local launch.
        return replace(port, producer_op_id="")
    source = by_id.get(producer)
    if source is None:
        raise ModelingError(f"input_port_producer_required:{op.op_id}:{port.port_name}:{producer}")
    if source.stage != op.stage:
        # Pipeline payloads arrive from a peer rank, outside this rank's kernel graph.
        return replace(port, producer_op_id="")
    if producer in prepared.executable_edges:
        return port

    # A structural view has no launch. Follow its data edges to the
    # allocation that the view references, leaving ABI shapes untouched.
    parents = prepared.edges[producer][0]
    if not parents:
        return replace(port, producer_op_id="")
    parent = next(
        (dep for dep in parents if any(value["output"] == port.producer_port_name
                                       for value in prepared.values[dep])),
        parents[0],
    )
    result = next((value["output"] for value in prepared.values[parent]
                   if value["output"] == port.producer_port_name), None)
    if result is None and prepared.values[parent]:
        result = str(prepared.values[parent][0]["output"])
    return _local_producer(
        replace(port, producer_op_id=parent, producer_port_name=result or port.producer_port_name),
        op, rank, by_id, prepared,
    )


_SPLIT_QKV_ROPE_SIMT = "split_qkv_rmsnorm_rope_simt_kernel"
# The existing QKV contraction uses the shared MRoPE ABI row for some 1D calls.
_SPLIT_QKV_SHARED_ABI = "split_qkv_rmsnorm_mrope_kernel"
_SPLIT_QKV_ROPE_RECIPES = frozenset({
    "split_qkv_rmsnorm_mrope_fused", "split_qkv_rmsnorm_rope_fused",
})
_TRITON_ROTARY_ABIS = frozenset({"_triton_rope", "split_qkv_rmsnorm_rope_kernel", _SPLIT_QKV_ROPE_SIMT})
_VECTOR_TRITON_IDS = frozenset(kernel.value for kernel in VECTOR_TRITON_KERNELS)
ROPE_PRECOMPUTE_SYMBOL = "precompute_rope_cos_sin_kernel"


def companion_parent_id(op: PhysicalKernelOp) -> str:
    """Resolve the source call that owns a device companion's capture declaration."""
    if op.family == "aicpu_comm":
        return op.occurrence_key[-1].removesuffix(".aicpu_comm")
    if op.abi_binding.aclnn_symbol == ROPE_PRECOMPUTE_SYMBOL:
        return op.occurrence_key[-1].removesuffix(".rope_precompute")
    return affine_parent_id(op)


def _uses_1d_text_rope(model: ModelSpec) -> bool:
    facts = dict(model.catalog_facts)
    rope = facts.get("rope_parameters")
    return not (
        model.vision.present or facts.get("gemma4_v_norm")
        or facts.get("mrope_section") or "mrope_interleaved" in facts
        or isinstance(rope, Mapping) and (rope.get("mrope_section") or "mrope_interleaved" in rope)
        or model.attention == "gdn" or any(
            layer.attention == "gdn" or layer.q_output_gate
            for layer in model.layer_plans
        )
    )


def _kernel_companions(
    kernel: PhysicalKernelOp, hw: ResolvedHardwareEnv, *, uses_1d_text_rope: bool,
) -> Iterator[PhysicalKernelOp]:
    replica, stage, rank, op_id = kernel.occurrence_key
    abi, spec = kernel.abi_binding, kernel.spec
    semantics = kernel.semantics.value if kernel.semantics.present else None
    is_mrope = isinstance(semantics, RotaryPositionalSemantics) and (
        semantics.rope_variant == "mrope_3d" or len(semantics.section_dims) > 1
    )
    is_simt = abi.aclnn_symbol == _SPLIT_QKV_ROPE_SIMT or (
        abi.aclnn_symbol == _SPLIT_QKV_SHARED_ABI and kernel.capture_mode != "eager"
        and kernel.logical_attrs.source_recipe.value_or("") in _SPLIT_QKV_ROPE_RECIPES
    )
    if hw.soc_arch == "A5" and uses_1d_text_rope and is_simt and not is_mrope and isinstance(spec, VectorNormKernelSpec):
        existing = next((port for port in kernel.input_ports if port.port_name in ROTARY_COEFFICIENT_PORTS), None)
        rotary = spec.rotary.value if spec.rotary.present else None
        query = next((port for port in kernel.output_ports if port.port_name in {"query", "out_q"}), None)
        width = rotary.rotary_dim if rotary is not None else spec.head_dim or (
            query.logical_shape[-1] if query is not None else spec.width
        )
        query_rows = prod(query.physical_shape) // rotary.head_dim if query is not None and rotary is not None else spec.rows
        shape = existing.physical_shape if existing is not None else (query_rows, width)
        dtype = existing.dtype if existing is not None else spec.input_dtype
        dtype_code = parse_dtype_code(dtype)
        size = ceil(prod(shape) * dtype_bytes(dtype))
        buffer = f"r{rank}:rope_coefficients"
        companion_id = f"{op_id}.rope_precompute"
        output_layout = PhysicalTensorLayout(f"{companion_id}.cos_sin_table", shape, shape, "ND", dtype_code, size, size)
        output_port = TensorPortContract("cos_sin_table", "ND", dtype_code, shape, shape, size, size)
        yield PhysicalKernelOp(
            (replica, stage, rank, companion_id), (), "vector",
            ResolvedAbiCapability(
                cann_symbols.Cast, ROPE_PRECOMPUTE_SYMBOL, True, EMPTY_SLOT, "triton", abi.binding_origin,
                EMPTY_SLOT, upstream_source_ref=abi.upstream_source_ref,
                abi_verification_basis=(
                    "theoretical_hardware_envelope" if abi.binding_origin == "ideal_hardware_primitive"
                    else "caller_unverified"
                ),
                l1_backend=resolve_l1_backend_kind("triton"),
            ),
            (PhysicalTensorLayout(buffer, shape, shape, "ND", dtype_code, size, size),), (output_layout,),
            VectorNormKernelSpec(variant="elementwise_generic", input_dtype=dtype, output_dtype=dtype),
            0, EMPTY_SLOT, kernel.stream_id, kernel.capture_mode, (), kernel.control_deps,
            (TensorPortContract("cos_sin_table", "ND", dtype_code, shape, shape, size, size,
                                producer_op_id=buffer, producer_port_name="cos_sin_table"),),
            (output_port,),
            capture_eligibility=kernel.capture_eligibility,
            semantics=kernel.semantics, logical_attrs=kernel.logical_attrs,
        )
        # The fused leaf already charges coefficient traffic. Precompute carries
        # the resident operand and shares the capture group's replay launch.
        kernel = replace(kernel, control_deps=(*kernel.control_deps, companion_id))
    expansion = resolve_aicpu_kernel_expansion(kernel, hw)
    if (expansion.companion_kernel and isinstance(spec, CollectiveKernelSpec)
            and kernel.hccl_group.present and expansion.mode and expansion.collective):
        group = kernel.hccl_group.value
        companion_id = f"{op_id}.aicpu_comm"
        if kernel.stream_overlap.present:
            overlap = kernel.stream_overlap.value
            kernel_waits = tuple(w for w in overlap.wait_events if not w.wait_stage)
            stage_waits = tuple(w for w in overlap.wait_events if w.wait_stage)
            companion_overlap: Slot[StreamOverlapContract] = Slot.of(
                replace(overlap, wait_events=kernel_waits, signal_events=()),
            )
            primary_overlap: Slot[StreamOverlapContract] = Slot.of(replace(overlap, wait_events=stage_waits))
        else:
            companion_overlap = EMPTY_SLOT
            primary_overlap = EMPTY_SLOT
        companion_deps = tuple(dict.fromkeys((*kernel.data_deps, *kernel.control_deps)))
        yield PhysicalKernelOp(
            (replica, stage, rank, companion_id), (), "aicpu_comm",
            ResolvedAbiCapability(
                "aicpu_comm_companion", expansion.companion_kernel, True, EMPTY_SLOT, "hccl",
                abi.binding_origin, EMPTY_SLOT, upstream_source_ref=abi.upstream_source_ref,
                abi_verification_basis=(
                    "theoretical_hardware_envelope" if abi.binding_origin == "ideal_hardware_primitive"
                    else "caller_unverified"
                ),
                hccl_expansion_mode=Slot.of(expansion.mode),
                device_kernel_expansion=(expansion.companion_kernel,),
            ),
            (), (),
            AicpuCommKernelSpec(
                collective=expansion.collective, comm_axis=spec.comm_axis,
                comm_domain=group.group_id, group_ranks=group.ranks,
                stream_kind="aicpu_comm", payload_bytes=spec.payload_bytes,
                dtype=spec.dtype, transfers=(),
                eager_unfold_event_count=expansion.eager_unfold_event_count,
            ),
            0, kernel.hccl_group, kernel.stream_id, kernel.capture_mode, (), companion_deps,
            stream_overlap=companion_overlap, capture_eligibility=kernel.capture_eligibility,
            semantics=kernel.semantics, logical_attrs=kernel.logical_attrs,
        )
        updated_abi = (
            replace(abi, device_kernel_expansion=(expansion.substitute_primary_kernel,))
            if expansion.substitute_primary_kernel else abi
        )
        kernel = replace(
            kernel,
            abi_binding=updated_abi,
            spec=replace(spec, aicpu_launch_externalized=True),
            control_deps=(*kernel.control_deps, companion_id),
            stream_overlap=primary_overlap,
        )
    yield kernel


def _compile_rank(
    entry: RankOps, logical: tuple[LogicalOpNode, ...], hw: ResolvedHardwareEnv,
    policy: StackBindingPolicy, snapshot: CannAbiSnapshot, resolver: PlanAbiResolver,
    graph: LogicalModelGraph, topology: Topology, feature_plan: Slot[ResolvedFeaturePlan],
    case: Case, requests: tuple[RequestView, ...], *,
    prepared: _RankInputs, prepared_replica: int,
    reused: Mapping[str, PhysicalKernelOp] = MappingProxyType({}),
) -> Iterator[PhysicalKernelOp]:
    """[Cohesive-Pipeline] Resolve ABIs and assemble the executable rank plan."""
    quant = graph.checkpoint_quant
    ideal = policy.stack_id == StackReleasePin.IDEAL_TARGET.value
    nodes = {node.op_id: node for node in logical}
    ops = prepared.affine.ops
    by_id = {op.op_id: op for op in ops}
    draft = None
    if any(op.phase.startswith("draft") for op in ops):
        method = next((op.execution.speculation.draft_mode.value for op in ops
                       if op.phase.startswith("draft") and op.execution.speculation.draft_mode.present), graph.speculative.method)
        draft = optional_draft_spec(case.model, "mtp" if method == "none" else method)
    layer_bindings = {binding.layer_idx: binding for binding in quant.layer_bindings}
    values, edges = prepared.values, prepared.edges
    stream_ids, executable_edges, replay_scope = prepared.stream_ids, prepared.executable_edges, prepared.replay_scope
    for op in ops:
        if op.op_id not in executable_edges:
            continue
        if (kernel := reused.get(op.op_id)) is not None:
            yield kernel
            continue
        glue = prepared.affine_glue.get(op.op_id)
        if glue is not None:
            op = materialize_affine_op(op, glue, values[op.op_id])
        transfer = prepared.affine.transfers.get(op.op_id)
        layers = draft.layer_plans if draft is not None and op.phase.startswith("draft") else case.model.layer_plans
        layer = layers[op.layer] if not _is_vision_op(op) and 0 <= op.layer < len(layers) else None
        attention = op.execution.attention
        recurrent = op.execution.recurrent
        if layer is not None and layer.attention in {"kda", "gdn"} and op.recipe.rstrip("0123456789") in _RECURRENT_ABIS:
            source = by_id.get(op.deps[0], op) if op.recipe.startswith("triangular_solve") and op.deps else op
            recurrent = replace(recurrent, recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(layer.attention)))
            if len(source.local_shape) == 4:
                _, heads, dk, dv = source.local_shape
                recurrent = replace(recurrent, dk=Slot.of(dk), dv=Slot.of(dv))
                attention = replace(attention, heads=Slot.of(heads))
        if draft is not None and op.recipe in _DRAFT_CONTEXT_ROPE_RECIPES and len(op.local_shape) == 1 and not attention.rotary_dim.present:
            dim = draft.qk_rope_head_dim if op.recipe == "draft_context_kv_rope" else _layer_rotary_dim(draft, op.layer, draft.head_dim)
            attention = replace(attention, rotary_dim=Slot.of(dim))
        if op.recipe == "rotary" and len(op.local_shape) == 1 and 0 <= op.layer < len(case.model.layer_plans):
            dim = attention.rotary_dim.value_or(case.model.layer_plans[op.layer].qk_rope_head_dim)
            attention = replace(attention, rotary_dim=Slot.of(dim))
            if (op.phase == "prefill" and layer is not None and layer.attention == "mla"
                    and op.family == "elementwise" and dim and op.capture.present
                    and (tokens := op.capture.value.graph_physical_query_rows.value_or(0))
                    and len(op.deps) == 2 and all(by_id[dep].local_shape[:1] == (tokens,) for dep in op.deps)):
                shape = combined_rotary_shape(op.local_shape[0], tokens, dim)
                if shape is not None:
                    attention = replace(attention, prefill_rotary_shape=Slot.of(shape))
        if op.recipe == "short_convolution" and layer is not None and not recurrent.kernel_width.present:
            recurrent = replace(recurrent, kernel_width=Slot.of(layer.conv_kernel))
        if attention is not op.execution.attention or recurrent is not op.execution.recurrent:
            op = op.with_execution(replace(op.execution, attention=attention, recurrent=recurrent))
        data, controls = executable_edges[op.op_id]
        sources = op.contraction_source_ids
        node = next((nodes[source] for source in sources if source in nodes), None)
        if node is None:
            node = next(logical_nodes((op,), policy.phase, quant.cache_state_abi))
        node = replace(node, op_id=op.op_id, data_deps=data, control_deps=controls,
                       semantic_kind=_semantic_kind(op),
                       logical_attrs=replace(
                           _logical_attributes(op, quant.cache_state_abi),
                           iteration_attention_join_rows=node.logical_attrs.iteration_attention_join_rows,
                       ))
        inputs, outputs = prepared.affine.inputs.get(op.op_id), values[op.op_id]
        if inputs is None:
            inputs = _inputs(op, edges[op.op_id][0], values, by_id)
        rank = topology.ranks(entry.replica, op.stage)[0]
        draft_op = draft if draft is not None and op.phase.startswith("draft") else None
        vocab_size = (draft_op.vocab_size if draft_op is not None else 0) or case.model.vocab_size
        hidden_size = draft_op.hidden_size if draft_op is not None else case.model.hidden_size
        if draft_op is not None and op.recipe == "markov_embedding":
            hidden_size = draft_op.markov_rank
        inputs = _physical_inputs(
            op, inputs, graph, rank, vocab_size, hidden_size, requests, by_id, prepared,
            embedding_tp=op.sharding.local_tp_width.value_or(graph.parallel.tp), ideal=ideal,
        )
        if transfer is not None and len(inputs) == 1:
            pool_source = by_id.get(inputs[0]["producer"])
            if pool_source is not None and pool_source.recipe == "paired_mla_pool_input":
                inputs = ({**inputs[0], "producer": f"r{rank}:{_PAIRED_MLA_BUFFER_PREFIX}{transfer.source.alloc_id}"},)
        inputs = tuple(
            {**value, "dtype": canonical_format(value["dtype"])}
            if value["producer"].startswith(f"r{rank}:")
            and _persistent_port_role(str(value.get("consumer_field") or value["output"]), value["producer"], rank)
            == "kv_cache"
            else value for value in inputs
        )
        input_ports, output_ports = tuple(_ports(inputs, inputs=True)), tuple(_ports(outputs))
        comm_group = _communication_group(topology, entry.replica, op, hw, owner_rank=rank)
        matrix = _is_matrix(node.semantic_kind, op)
        launch_rows = op.local_shape[0] if op.recipe == "route_unpack" else 0
        input_launch_rows = launch_rows or (
            output_ports[0].logical_shape[0]
            if node.semantic_kind == "mul" and len(output_ports) == 1 and len(output_ports[0].logical_shape) == 2
            else 0
        )
        abi_inputs = tuple(_abi_ports(inputs, input_ports, matrix_inputs=matrix, launch_rows=input_launch_rows))
        if matrix and op.capture.present and len(op.local_shape) == 3 and op.family not in {"grouped_gemm", "grouped_moe"}:
            rows, _, width = op.local_shape
            transposed, _ = _matrix_transposes(op)
            activation_shape = (width, rows) if transposed else (rows, width)
            if any(port.role not in _MATRIX_AUXILIARY_ROLES | {"weight"} and port.shape == activation_shape
                   for port in abi_inputs):
                launch_rows = rows
        abi_outputs = tuple(_abi_ports(outputs, output_ports, launch_rows=launch_rows))
        query = query_slot.value if (query_slot := _abi_query(
            node, hw, snapshot, graph, comm_group,
            abi_inputs, abi_outputs, op, by_id, ideal=ideal,
        )).present else None
        layout = quant.cache_state_abi.kv_layout if op.family == "attention" else op.layout
        declared_work = _declared_work(op)
        abi_node = node
        sparse_mla_prefill = _sparse_mla_prefill(op)
        recurrent_call = _kernels(op).recurrent
        if query is not None and (sparse_mla_prefill or query.abi_id in {cann_symbols.MoeTokenUnpermute, "_swiglustep_kernel"}
                                  or (not ideal and op.recipe in HC_RECIPES)
                                  or recurrent_call.present and recurrent_call.value.variant == "recover_ssm_verify"
                                  and recurrent_call.value.gdn.present):
            abi_node = replace(node, semantic_kind=query.abi_id)
            if query.abi_id == "_swiglustep_kernel":
                query = replace(query, activation_kind="none")
        if swiglu_boundary(op).text_or() == "grouped_epilogue" and op.precision_abi.present:
            layout = op.precision_abi.value.weight_layout
            abi_node = replace(node, semantic_kind=query.abi_id if query is not None else node.semantic_kind,
                               logical_attrs=replace(node.logical_attrs, program_kind=EMPTY_SLOT))
        quant_binding = _occurrence_quant(op, layer_bindings, case, draft=draft_op, layer=layer)
        if node.semantic_kind == "mc2_protocol":
            native_query, side_inputs, side_outputs = bind_mc2_call(query, op, by_id, case.model, case.runtime.parallel)
            if native_query is not None and native_query is not query:
                query = native_query
                inputs, outputs = (*inputs, *side_inputs), (*outputs, *side_outputs)
                input_ports, output_ports = (*input_ports, *_ports(side_inputs, inputs=True)), (*output_ports, *_ports(side_outputs))
                abi_node = replace(abi_node, logical_attrs=replace(
                    abi_node.logical_attrs, comm_quant_mode=Slot.of(max(0, query.dispatch_quant_mode)),
                ))
        native_call = op.execution.lowering.native_call
        native_vector = op.execution.lowering.native_implementation
        local_policy = policy
        algebra = op.semantics.value if op.semantics.present else None
        vector_declaration = algebra if isinstance(algebra, VectorSemantics) else None
        if (not ideal and vector_declaration is not None and native_vector.present
                and _binding_for(policy.caller_pins, abi_node).value_or("") == ""):
            pin = query.abi_id if query is not None else native_vector.value.abi_id.value_or("")
            if pin:
                local_policy = replace(policy, caller_pins=(*policy.caller_pins, AbiPinBinding(op.op_id, KernelId(pin))))
        if transfer is not None:
            abi = bind_affine_transfer(transfer, snapshot, hw.soc_arch, ideal=ideal)
        elif (not ideal and vector_declaration is not None and query is not None
              and (query.abi_id in {_SITU_MX, GROUPED_SITU_IMPLEMENTATION, cann_symbols.RmsNormDynamicMxQuant}
                   or native_vector.present and query.abi_id in _VECTOR_NATIVE_PORTS)):
            abi = _bind_vector_native_abi(query, snapshot, hw)
        elif (not ideal and native_call.present and native_call.value.abi_id.value_or("") == DISPATCH_FFN_COMBINE_BF16
                and _binding_for(policy.caller_pins, abi_node).value_or(DISPATCH_FFN_COMBINE_BF16)
                == DISPATCH_FFN_COMBINE_BF16):
            abi = _bind_dispatch_ffn_bf16(op, query, quant_binding)
        else:
            if query is not None and (geometry := op.execution.moe.megamoe_geometry).present and layer is not None:
                query = _megamoe_query(query, geometry.value.base, quant_binding, layer)
            if ideal:
                abi_inputs = _ideal_input_ports(inputs, input_ports)
                abi_node = replace(
                    abi_node,
                    logical_inputs=tuple(TensorSpec(p.role, p.shape, parse_dtype_code(p.dtype), port.payload_bytes)
                                         for p, port in zip(abi_inputs, input_ports, strict=True)),
                    logical_outputs=tuple(TensorSpec(p.role, p.shape, parse_dtype_code(p.dtype), port.payload_bytes)
                                          for p, port in zip(abi_outputs, output_ports, strict=True)),
                )
                if query is not None:
                    query = replace(query, operands=abi_inputs, outputs=abi_outputs)
            evidence_query = gdn_call_builders.gdn_state_abi_evidence(query, recurrent_call) if query is not None and not ideal else query
            abi = resolver.resolve_abi(
                logical_op=abi_node, hw=hw, cann_abi_snapshot=snapshot,
                stack_policy=local_policy, quant_binding=quant_binding,
                requested_layout=layout, abi_query=Slot.of(evidence_query) if evidence_query is not None else Slot(),
                feature_plan=feature_plan,
            )
            if evidence_query is not query:
                abi = replace(abi, abi_verification_basis="range_inferred_shipping")
        caller_kernels = op.execution.lowering.native_kinds
        if not ideal and vector_declaration is not None and vector_declaration.situ.present and native_vector.present:
            abi = replace(abi, device_kernel_expansion=native_vector.value.native_kinds)
            if abi.aclnn_symbol == _GROUPED_SITU_MX:
                abi = replace(abi, implementation_id=GROUPED_SITU_IMPLEMENTATION)
        if (caller_kernels and _text(op.execution.lowering.aclnn_symbol) == abi.aclnn_symbol
                and abi.device_kernel_expansion == (abi.aclnn_symbol,) and abi.aclnn_symbol in {cann_symbols.Sigmoid, cann_symbols.Mul}):
            abi = replace(abi, device_kernel_expansion=tuple(name.value for name in caller_kernels))
        if op.family == "embedding" and abi.device_kernel_expansion == ("GatherV2",):
            axis = _bound_operand("axis", "int64", (1,))
            inputs = (*inputs, axis)
            input_ports = (*input_ports, *_ports((axis,), inputs=True))
        if op.recipe == "vocab_embedding_mask" and abi.device_kernel_expansion == ("MaskedFill",):
            fill_value = _bound_operand("fill_value", op.dtype, ())
            inputs = (*inputs, fill_value)
            input_ports = (*input_ports, *_ports((fill_value,), inputs=True))
        validate_affine_contraction(op, abi, (*(prepared.absorbed_conversions.get(op.op_id) or ()),
                                             *(prepared.affine.absorbed.get(op.op_id) or ())), inputs)
        if sparse_mla_prefill and abi.implementation_id != PCP_SPARSE_PREFILL:
            abi = replace(abi, implementation_id=PCP_SPARSE_PREFILL)
        if comm_group.present:
            expansion: str = _collective(op).hccl_expansion_mode.value_or("HOST") if _collective(op).hccl_expansion_mode.present else ""
            expansion = "AI_CPU" if expansion == "AICPU" else expansion
            if expansion in {"AIV", "AI_CPU", "CCU_SCHED"}:
                mode: HcclOpExpansionMode = operator_choice(expansion, ("AIV", "AI_CPU", "CCU_SCHED"))
                abi = replace(abi, hccl_expansion_mode=Slot.of(mode))
            elif hw.runtime_env.present:
                abi = replace(abi, hccl_expansion_mode=Slot.of(hw.runtime_env.value.hccl_op_expansion_mode))
            comm_group = Slot.of(replace(comm_group.value, comm_quant_mode=abi.comm_quant_mode.value if abi.comm_quant_mode.present else "default"))
        capture: Literal["eager", "aclgraph_full", "aclgraph_piecewise"] = "eager"
        replay = op.capture_replay
        if op.family != "barrier" and (glue is not None or not is_zero_kernel_view(op)) and replay.graph_captured.value_or(replay_scope == "full"):
            capture = "aclgraph_full" if replay_scope == "full" else "aclgraph_piecewise"
        if replay.segment.present:
            capture = replay.mode.value_or(capture)
        rotary_coefficient_dtype = "fp32"
        if abi.implementation_id == ROTARY_MUL_ABI and query is not None:
            coefficients = next((port for port in query.operands if port.role == "r1"), None)
            if coefficients is not None:
                rotary_coefficient_dtype = coefficients.dtype
                if len(op.local_shape) == 1 and len(query.operands[0].shape) == 2 and not op.execution.attention.prefill_rotary_shape.present:
                    tokens, width = query.operands[0].shape
                    op = op.with_execution(replace(
                        op.execution,
                        attention=replace(op.execution.attention, prefill_rotary_shape=Slot.of((tokens, 1, width))),
                    ))
        vector = (Slot.of(_affine_vector_semantics(transfer, input_ports, output_ports)) if transfer is not None
                  else _bound_vector(op, abi, input_ports, output_ports, outputs, case.model.norm_eps))
        spec: LeafKernelSpec = replace(affine_leaf_spec(transfer), vector_terms=vector) if transfer is not None else _kernel_spec(
            op, graph, abi, outputs, Slot.of(case), requests,
            feature_plan=feature_plan, comm_group=comm_group,
            runtime_env=hw.runtime_env, layer=Slot.of(layer) if layer is not None else EMPTY_SLOT, inputs=inputs,
            rotary_coefficient_dtype=rotary_coefficient_dtype, values=values, vector=vector,
        )
        if spec.kind == "vector_norm" and spec.vector_terms.present and transfer is None:
            abi = replace(abi, implementation_id="ssa_vector")
            declared_work = replace(
                declared_work, aiv_ops=sum(vector_semantic_work(spec.vector_terms.value.terms).values()),
            )
        input_ports = _bind_matrix_scale_ports(op, spec, input_ports, inputs)
        native_scales = (*_fused_expert_scale_ports(op, spec, quant_binding, layer), *_prolog_scale_ports(spec, query))
        if (not comm_group.present and spec.kind == "attention" and spec.variant == "mla_decode"
                and spec.cp.present and spec.cp.value.dcp_degree > 1
                and "universal_dcp_query_gather" in abi.active_feature_flags):
            comm_group = _communication_group(topology, entry.replica, op, hw, owner_rank=rank, axis="dcp")
        if spec.kind == "moe_dispatch":
            transport = bind_moe_transport(op, case.runtime, abi)
            spec = replace(spec, comm_quant_mode=transport.comm_quant_mode if transport.comm_quant_mode != "default" else 0)
        if spec.kind == "cache_commit":
            if op.family == "cache_transfer":
                spec = _cache_transfer(op, spec, topology, entry.replica, comm_group)
            elif (direction := _OFFLOAD_DIRECTIONS.get(op.family)) is not None:
                spec = _host_cache_transfer(op, spec, comm_group.value, direction)
        lineage = contraction_features(op.family, sources)
        overlap = prepared.overlaps[op.op_id]
        if prepared_replica != entry.replica:
            overlap = _rebase_stream(overlap, prepared_replica, entry.replica)
        if overlap.stream_domain == "compute_shared_expert":
            lineage = (*lineage, "shared_expert_multistream_overlap")
        physical_family = node.semantic_kind if op.recipe == "catalog_vision_attention" else parse_kernel_family(op.family)
        attrs = node.logical_attrs
        if spec.kind == "attention":
            attention = op.execution.attention
            traffic = attention.attention_traffic_plan
            pairs = attention.local_pairs if attention.local_pairs.present else (
                traffic.value.local_pairs if traffic.present and traffic.value.local_pairs.present
                else attention.attention_score_pairs
            )
            attrs = replace(attrs, attention_local_pairs=pairs)
        if spec.kind == "moe_dispatch" and spec.stage == "mc2_gemm":
            m, n, k = op.local_shape
            attrs = replace(attrs, matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k)))
        kernel = PhysicalKernelOp(
            (entry.replica, op.stage, rank, op.op_id), sources, physical_family, abi,
            (*tuple(replace(layout, scale_bytes=port.scale_bytes) for layout, port in zip(
                _layouts(inputs), input_ports, strict=True,
            )), *(PhysicalTensorLayout(
                port.port_name, port.logical_shape, port.physical_shape, port.storage_format,
                parse_dtype_code(port.dtype),
                port.payload_bytes, port.physical_bytes, port.scale_bytes,
            ) for port in native_scales)), _layouts(outputs), spec, ceil(_kernels(op).workspace_bytes.value_or(0.0) or 0),
            comm_group, stream_ids[op.stream or "main"],
            capture, data, controls,
            (*(_local_producer(port, op, rank, by_id, prepared) for port in input_ports), *native_scales), output_ports,
            Slot.of(overlap), declared_work, feature_lineage_ids=lineage,
            capture_eligibility=Slot.of(capture_eligibility(
                op, "full" if capture == "aclgraph_full" else "piecewise",
            )) if spec.kind == "recurrent" and spec.kda.present and capture != "eager" else EMPTY_SLOT,
            semantics=Slot.of(vector.value) if vector.present else _algebraic_semantics(
                op, quant.cache_state_abi, layer, case.model.vocab_size, graph.speculative.num_speculative_tokens,
                comm_group=comm_group,
            ), logical_attrs=attrs,
            fused_expert_geometry=op.execution.moe.megamoe_geometry,
            fused_expert_compute_dtypes=(
                parse_optional_dtype_code(op.quant.compute_dtype.text_or(op.quant.compute_format.text_or(op.dtype))),
                parse_optional_dtype_code(quant_binding.ffn_shared_weight),
            ) if op.execution.moe.megamoe_geometry.present else ("", ""),
            matrix_epilogue_ops_per_element=(
                op.quant.matrix_epilogue.value.operations_per_output if op.quant.matrix_epilogue.present else 0
            ),
            output_address_runs=tuple(
                OutputAddressRunBinding(PortName(port.port_name), source_output_address_runs(
                    op, port.port_name, port.logical_shape, port.dtype, port.payload_bytes,
                )) for port in output_ports
            ),
        )
        rotary_work = abi_rotary_work(kernel)
        if rotary_work > kernel.declared_work.total_aiv_ops:
            kernel = replace(kernel, declared_work=replace(kernel.declared_work, aiv_ops=float(rotary_work)))
        kernel.validate_executable_abi(allow_ideal=ideal)
        if abi.implementation_id in ALL_TRITON_IMPLEMENTATION_IDS:
            kernel = _bind_triton_profile(kernel, op)
        yield seal_affine_inputs(kernel, prepared.affine)


def _bind_triton_profile(op: PhysicalKernelOp, source: OpSpec) -> PhysicalKernelOp:
    spec = op.spec
    if not isinstance(spec, (VectorNormKernelSpec, MoeRoutingKernelSpec, AttentionKernelSpec, RecurrentKernelSpec)):
        raise ModelingError(f"triton_invalid_profile_spec:{op.occurrence_key}:{spec.kind}")
    launch = _kernels(source).triton.value_or(TritonLaunchDeclaration())
    program = triton_program_for_op(op, TritonLaunchGeometry(
        atomic_contention=launch.atomic_contention.value_or(1),
        ngram_scan_tile=launch.ngram_scan_tile.value_or(TritonLaunchGeometry().ngram_scan_tile),
        rows_per_program=launch.rows_per_program.value_or(1),
        rotary_dim=source.execution.attention.rotary_dim,
        q_width=launch.q_width, k_width=launch.k_width, v_width=launch.v_width,
    ))
    bound_spec: LeafKernelSpec
    match spec:
        case VectorNormKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
        case MoeRoutingKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
        case AttentionKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
        case RecurrentKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
    return replace(op, spec=bound_spec)


def _symmetric_receive_buffers(kernels: Mapping[int, Sequence[PhysicalKernelOp]]) -> tuple[PersistentBufferSpec, ...]:
    capacities: dict[tuple[int, str], int] = defaultdict(int)
    for ops in kernels.values():
        for kernel in ops:
            spec = kernel.spec
            if (spec.kind != "moe_dispatch" or not spec.symmetric_recv_buffer_bytes
                    or not spec.variant.startswith(("mc2_", "megamoe_", "dispatch_ffn_combine"))):
                continue
            group = kernel.hccl_group.value if kernel.hccl_group.present else None
            ranks = group.ranks if group else (kernel.occurrence_key[2],)
            group_id = group.group_id if group else "local"
            for rank in ranks:
                key = rank, group_id
                capacities[key] = max(capacities[key], ceil(spec.symmetric_recv_buffer_bytes))
    return tuple(
        PersistentBufferSpec(
            f"megamoe_symbuf:{group_id}:r{rank}", "megamoe_symbuf", rank,
            PhysicalTensorLayout("megamoe_symbuf", (size,), (size,), "ND", DTypeCode.UINT8, size, size),
        )
        for (rank, group_id), size in sorted(capacities.items())
    )


@dataclass(frozen=True, slots=True)
class _CompiledRank:
    entry: RankOps
    logical: tuple[LogicalOpNode, ...]
    requests: tuple[RequestView, ...]
    prepared: _RankInputs
    kernels: tuple[PhysicalKernelOp, ...]


_RankValue = TypeVar("_RankValue")


def _same_rank_value(left: _RankValue, right: _RankValue) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and isinstance(right, float):
        return left.hex() == right.hex()
    return left == right


def _rebase_stream(overlap: StreamOverlapContract, source: int, destination: int) -> StreamOverlapContract:
    if not (overlap.wait_events or overlap.signal_events):
        return overlap
    prefix = f"r{source}:"

    def rebase_event(event: StreamEventHandle) -> StreamEventHandle:
        return replace(event, event_id=f"r{destination}:" + event.event_id.removeprefix(prefix))

    def rebase_wait(event: StreamWaitHandle) -> StreamWaitHandle:
        return replace(event, event_id=f"r{destination}:" + event.event_id.removeprefix(prefix))

    return replace(overlap, wait_events=tuple(map(rebase_wait, overlap.wait_events)),
                   signal_events=tuple(map(rebase_event, overlap.signal_events)))


def _reuse_rank(
    template: _CompiledRank, entry: RankOps, logical: tuple[LogicalOpNode, ...], requests: tuple[RequestView, ...],
    topology: Topology, hw: ResolvedHardwareEnv, *, rank_invariant_ep_owner: bool = False,
) -> Slot[dict[str, PhysicalKernelOp]]:
    if len(template.requests) != len(requests) or not all(_same_rank_value(old, replace(new, request_id=old.request_id))
               for old, new in zip(template.requests, requests, strict=True)):
        return EMPTY_SLOT
    request_ids = {old.request_id: new.request_id for old, new in zip(template.requests, requests, strict=True)}
    destination_ids = set(request_ids.values())
    if (len(request_ids) != len(requests) or len(destination_ids) != len(requests)
            or len(template.logical) != len(logical)):
        return EMPTY_SLOT
    for prior_node, node in zip(template.logical, logical, strict=True):
        if prior_node is not node and prior_node != node:
            return EMPTY_SLOT
    changed = set()
    ops = {}
    for old, new in zip(template.entry.ops, entry.ops, strict=True):
        if tuple(request_ids.get(key, key) for key in old.requests) != new.requests:
            return EMPTY_SLOT
        if any(key not in request_ids and key in destination_ids for key in old.requests):
            return EMPTY_SLOT
        comparison = new
        if rank_invariant_ep_owner and old.family == new.family == "grouped_gemm" and old.sharding.ep_rank != new.sharding.ep_rank:
            comparison = new.with_sharding(replace(new.sharding, ep_rank=old.sharding.ep_rank))
        if not _same_rank_operator(old, comparison):
            return EMPTY_SLOT
        if not _same_rank_value(old.owner_schedule, new.owner_schedule):
            changed.add(new.op_id)
        ops[new.op_id] = new
    rebound = {}
    source, destination = template.entry.replica, entry.replica
    rank_by_stage = {stage: topology.ranks(destination, stage)[0]
                     for stage in {kernel.occurrence_key[1] for kernel in template.kernels}}
    for kernel in template.kernels:
        _, stage, source_rank, op_id = kernel.occurrence_key
        dest_rank = rank_by_stage[stage]
        if op_id in changed or kernel.family == "cache_transfer":
            continue
        if kernel.hccl_group.present:
            op = ops[op_id]
            group = _communication_group(
                topology, destination, op, hw, owner_rank=dest_rank, axis="" if op.link_bytes else "dcp",
            )
            if not group.present or replace(group.value, comm_quant_mode=kernel.hccl_group.value.comm_quant_mode) != kernel.hccl_group.value:
                # ABI admission and transfer geometry can depend on the full
                # communication group, including its placement and identity.
                continue
        rank_prefix = f"r{source_rank}:"
        input_ports = tuple(
            replace(port, producer_op_id=f"r{dest_rank}:" + port.producer_op_id.removeprefix(rank_prefix))
            if source_rank != dest_rank and port.producer_op_id.startswith(rank_prefix) else port
            for port in kernel.input_ports
        )
        inputs = tuple(
            replace(layout, name=f"r{dest_rank}:" + layout.name.removeprefix(rank_prefix))
            if source_rank != dest_rank and layout.name.startswith(rank_prefix) else layout
            for layout in kernel.inputs
        )
        rebound[op_id] = replace(
            kernel,
            occurrence_key=(destination, stage, dest_rank, op_id),
            inputs=inputs,
            hccl_group=kernel.hccl_group,
            input_ports=input_ports,
            stream_overlap=Slot(tuple(_rebase_stream(overlap, source, destination)
                                      for overlap in kernel.stream_overlap.entries)),
        )
    return Slot.of(rebound)


def _bind_floating_mla_transpose_bmm(
    entry: RankOps, hw: ResolvedHardwareEnv,
    witnesses: dict[tuple[int, str], FloatingTransposePrecision] | None = None,
) -> RankOps:
    """Bind floating operands for MLA transpose BMM callers."""
    by_id = {op.op_id: op for op in entry.ops}
    bypassed = set()
    rebound = False
    for op in entry.ops:
        matrix = _matrix_execution(op)
        abi = op.precision_abi.value if op.precision_abi.present else None
        if _native_view_kind(op) != "transpose_batchmatmul" or abi is None:
            continue
        floating_absorption = (
            hw.soc_arch == "A5" and op.recipe in {"q_absorb", "v_expand"}
            and abi.input_dtype == abi.weight_dtype
            and (abi.input_dtype == "int8"
                 or (abi.input_dtype == "fp8_e4m3" and abi.linear_method != "mx_fp8"))
        )
        floating_grouped_output = op.recipe == "grouped_output_a" and (
            abi.linear_method == "w4a16"
            or (hw.soc_arch in {"A3", "A5"} and abi.input_dtype == "int8" and abi.weight_dtype in {"int8", "int4"})
            or (hw.soc_arch == "A5" and abi.input_dtype == abi.weight_dtype == "fp8_e4m3" and abi.linear_method != "mx_fp8")
        )
        if not (floating_absorption or floating_grouped_output):
            continue
        deps = op.deps
        conversion = ""
        if deps and (
            _text(op.ports.activation_producer) == "explicit_quantization"
            or ((producer := by_id.get(deps[0])) is not None and producer.family == "quantize")
        ):
            conversion, *other = deps
            deps = (*by_id[conversion].deps, *other)
            bypassed.add(conversion)
        rebound = True
        # SFA's weight loader supplies dense KV-B slices. The floating grouped
        # output caller binds dense w_uv weights as well.
        dtype = abi.output_dtype
        if witnesses is not None:
            dst_code = parse_dtype_code(dtype)
            witnesses[entry.replica, op.op_id] = FloatingTransposePrecision(
                PrecisionTransition(parse_dtype_code(abi.input_dtype), dst_code),
                PrecisionTransition(parse_dtype_code(abi.weight_dtype), dst_code),
                conversion,
            )
        quant = QuantSpec(name=dtype, weight_format=dtype, activation_format=dtype, native_format=dtype)
        m, n, k = op.local_shape
        grouped_weight = next((view for view in op.ports.native_tensor_views if view.port.value == "weight"), None)
        groups = grouped_weight.shape.value[0] if grouped_weight is not None and grouped_weight.shape.present else 1
        dense = gemm_op(
            op_id=op.op_id, deps=deps, stage=op.stage, layer=op.layer,
            requests=op.requests, m=m, n=n, k=k, quant=quant, category=domain_id_text(matrix.quant_category),
            phase=op.phase, recipe=op.recipe, family=op.family, weight_count=op.execution.lowering.matrix_groups.value_or(groups),
            semantic_shape=Slot.of(op.semantic_shape),
        )
        by_id[op.op_id] = replace(
            op, deps=deps, dtype=dense.dtype, layout=dense.layout, matrix_flops_typed=dense.matrix_flops_typed,
            precision_abi=dense.precision_abi, quant=dense.quant,
            ports=replace(op.ports, activation_producer=EMPTY_SLOT),
            execution=replace(op.execution, matrix=Slot.of(replace(
                matrix, mx_quant=EMPTY_SLOT, matrix_output_contract=EMPTY_SLOT,
                activation_scale_pack=EMPTY_SLOT, weight_scale_pack=EMPTY_SLOT,
            ))),
            vector_ops=dense.vector_ops, hbm_bytes=dense.hbm_bytes,
            mte2_bytes=dense.mte2_bytes, mte3_bytes=dense.mte3_bytes,
        )
    if not rebound:
        return entry
    consumed = {dependency for op in by_id.values() for dependency in op.deps}
    return replace(entry, ops=tuple(op for op in by_id.values()
                                    if op.op_id not in bypassed or op.op_id in consumed))


def _receipt_owned_buffers(kernels: Mapping[int, Sequence[PhysicalKernelOp]]) -> tuple[PersistentBufferSpec, ...]:
    buffers: dict[tuple[int, str], PersistentBufferSpec] = {}
    for rank, ops in kernels.items():
        for op in ops:
            for port, layout in zip(op.input_ports, op.inputs, strict=True):
                if not port.producer_op_id.startswith(f"r{rank}:"):
                    continue
                role = _persistent_port_role(port.port_name, port.producer_op_id, rank)
                if role is None:
                    continue
                spec = PersistentBufferSpec(port.producer_op_id, role, rank, layout)
                key = rank, spec.buffer_id
                previous = buffers.get(key)
                if previous is None or previous.layout.physical_bytes < layout.physical_bytes:
                    buffers[key] = spec
    return tuple(buffers[key] for key in sorted(buffers))


def _bind_grouped_swiglu(
    entry: RankOps, nodes: tuple[LogicalOpNode, ...], hw: ResolvedHardwareEnv,
    snapshot: CannAbiSnapshot, graph: LogicalModelGraph, symbols: frozenset[str],
) -> RankOps:
    """Contract only a closed gate-up/activation/quantizer with a verified caller ABI."""
    registry = resolve_abi_registry()
    entries_by_symbol = {
        sym: frozenset(row.entry_id for row in snapshot.entries if row.symbol_or_kernel == sym)
        for sym in symbols
    }
    by_id, consumers = consumer_index(entry.ops)
    node_by_id = {node.op_id: node for node in nodes}
    control_sources = {dep for op in entry.ops for dep in declared_control_order(op.ports)}
    removed: set[str] = set()
    control_aliases: dict[str, str] = {}
    replacements: dict[str, OpSpec] = {}
    for gate in entry.ops:
        gate_users = consumers.get(gate.op_id, ())
        if (gate.family != "grouped_gemm" or gate.recipe not in {"grouped_gate_up", "balanced_grouped_gate_up"}
                or not gate.precision_abi.present or len(gate.local_shape) != 3
                or len(gate_users) != 1):
            continue
        _, activation = gate_users[0]
        activation_users = [
            item for item in consumers.get(activation.op_id, ())
            if activation.op_id in item[1].deps
            and activation.op_id not in declared_control_order(item[1].ports)
        ]
        scalar = activation.semantics.value if activation.semantics.present else None
        in_abi = _abi_dtype(gate.precision_abi.value.input_dtype)
        clipped_swiglu = (
            isinstance(scalar, NormPointwiseSemantics)
            and ((hw.soc_arch == "A5" and in_abi == "fp8_e4m3fn")
                 or (hw.soc_arch == "A3" and in_abi == "int8"))
            and scalar.activation.kind == "clipped_swiglu"
            and scalar.activation.alpha == 1.0 and scalar.activation.beta == 0.0
        )
        if (activation.recipe == "grouped_swiglu" or clipped_swiglu) and len(activation_users) == 1:
            _, tail = activation_users[0]
            members = [gate, activation, tail]
        elif activation.recipe == "swiglu_quantize" and "swiglu" in activation.execution.fusion.member_recipes:
            tail = activation
            members = [gate, tail]
        else:
            continue
        if (tail.family != "quantize" or tail.op_id not in node_by_id
                or any(right.deps != (left.op_id,) for left, right in zip(members[:-1], members[1:], strict=True))
                or any(not any(group.role.text_or("") == "grouped_gate_up_activation_quant"
                               for group in op.execution.lowering.structure_subgraph_memberships)
                       for op in members[:-1])
                or any(op.ports.component_exit.value_or(False)
                       or op.ports.published_call_output.present for op in members[:-1])
                or any(op.plan_required or op.source_boundary or op.link_bytes
                       or (op.stage, op.layer, op.phase, op.stream, op.capture_replay.segment) !=
                          (gate.stage, gate.layer, gate.phase, gate.stream, gate.capture_replay.segment)
                       or op.capture_replay.graph_captured != gate.capture_replay.graph_captured
                       for op in members)):
            continue
        outputs = _produced(tail, by_id)
        rows, columns, _ = gate.local_shape
        if (len(outputs) != 2 or outputs[0]["logical_shape"] != [rows, columns // 2]
                or columns % 2 or outputs[1]["output"] not in _SCALE_OUTPUTS):
            continue
        fused = grouped_swiglu_candidate(
            gate, tail, members, outputs, _matrix_execution(gate),
            _matrix_spec(gate, gate.dtype, EMPTY_SLOT, gate.family).mx_quant.value_or(MxQuantEpilogueParams()),
            _scale_kind(outputs[0]["dtype"], "", Slot.of(outputs[1])),
            clipped_activation=activation.semantics if clipped_swiglu else EMPTY_SLOT,
        )
        data, _ = _ordered_edges(fused, by_id)
        values = {dep: _produced(by_id[dep], by_id) for dep in data if dep in by_id}
        inputs: _Values = tuple({**value, "layout_name": "FRACTAL_NZ"} if value["role"] == "weight" else value
                                for value in _inputs(fused, data, values, by_id))
        node = replace(node_by_id[tail.op_id], semantic_kind=fused.family,
                       logical_attrs=_logical_attributes(fused, graph.checkpoint_quant.cache_state_abi))
        query = _abi_query(
            node, hw, snapshot, graph, EMPTY_SLOT, tuple(_abi_ports(inputs, tuple(_ports(inputs, inputs=True)),
                                                                  matrix_inputs=True)),
            tuple(_abi_ports(outputs, tuple(_ports(outputs)))), fused, by_id,
        )
        if not query.present:
            continue
        gate_abi = grouped_swiglu_abi(hw.soc_arch, weight_dtype=_abi_dtype(gate.precision_abi.value.weight_dtype))
        gate_entries = entries_by_symbol.get(gate_abi.symbol) if gate_abi is not None else None
        if not gate_entries:
            continue
        verdict = registry.verify(query.value, entry_ids=gate_entries)
        if verdict.status == "admitted_shipping" and verdict.matched_entry_id in gate_entries:
            replacements[tail.op_id] = fused
            for member in members[:-1]:
                removed.add(member.op_id)
                if member.op_id in control_sources:
                    control_aliases[member.op_id] = tail.op_id
    if not removed:
        return entry
    rewritten_ops: list[OpSpec] = []
    for op in entry.ops:
        if op.op_id in removed:
            continue
        current = replacements.get(op.op_id, op)
        if control_aliases:
            if any(dep in control_aliases for dep in current.deps):
                remapped_list: list[str] = []
                for dep in current.deps:
                    target = dep
                    if dep in control_aliases:
                        target = control_aliases[dep]
                    if target != current.op_id and target not in remapped_list:
                        remapped_list.append(target)
                current = replace(current, deps=tuple(remapped_list))
            if current.ports.control_edges.present:
                edges = current.ports.control_edges.value
                if any(edge.predecessor.value in control_aliases for edge in edges):
                    remapped_edges = tuple(
                        new_edge
                        for new_edge in (
                            replace(
                                edge,
                                predecessor=NodeId(control_aliases[edge.predecessor.value]),
                                rewritten_from=Slot.of(edge.predecessor),
                            )
                            if edge.predecessor.value in control_aliases else edge
                            for edge in edges
                        )
                        if new_edge.predecessor.value != current.op_id
                    )
                    current = replace(
                        current,
                        ports=replace(
                            current.ports,
                            control_edges=Slot.of(remapped_edges) if remapped_edges else EMPTY_SLOT,
                        ),
                    )
        rewritten_ops.append(current)
    return replace(entry, ops=tuple(rewritten_ops))


_SITU_MX = "_C_ascend.situ_mx_quant"
_GROUPED_SITU_MX = "_C_ascend.grouped_matmul_situ_quant_weight_nz"


def _bind_situ_tensor_capacity(op: OpSpec, inputs: tuple[int, ...], outputs: tuple[int, ...]) -> OpSpec:
    matrix = replace(
        _matrix_execution(op), matrix_capacity_rows=Slot.of(outputs[0]),
        matrix_input_capacity_shape=Slot.of(inputs), matrix_output_capacity_shape=Slot.of(outputs),
    )
    geometry = tuple(
        replace(port, layout=Slot.of(TensorLayoutDeclaration(
            shape=port.shape, storage_shape=Slot.of((outputs[0], *port.shape.value[1:])), format="ND",
        )))
        for port in op.ports.tensor_outputs
    )
    return replace(op, ports=replace(op.ports, tensor_outputs=geometry),
                   execution=replace(op.execution, matrix=Slot.of(matrix)))


def _bind_situ_mx(entry: RankOps, snapshot: CannAbiSnapshot, model: ModelSpec) -> RankOps:
    """Contract the admitted A5 SiTU caller and its E8M0 quantizer."""
    by_id, consumers = consumer_index(entry.ops)
    control_sources = {dep for op in entry.ops for dep in declared_control_order(op.ports)}
    removed: set[str] = set()
    replacements: dict[str, OpSpec] = {}
    for activation in entry.ops:
        users = consumers.get(activation.op_id)
        algebra = activation.semantics.value if activation.semantics.present else None
        if (activation.family != "situ" or len(activation.deps) != 1 or users is None or len(users) != 1
                or not isinstance(algebra, VectorSemantics) or not algebra.situ.present
                or activation.dtype != "bf16" or len(activation.local_shape) != 2):
            continue
        situ = algebra.situ.value
        _, tail = users[0]
        if tail.family != "quantize" or tail.deps != (activation.op_id,):
            continue
        gate = by_id.get(activation.deps[0])
        if gate is None:
            continue
        outputs = _produced(tail, by_id)
        ports = tuple(_ports(outputs))
        rows, width = activation.local_shape
        if (len(ports) != 2 or ports[0].dtype not in {"fp8_e4m3", "fp8_e5m2"}
                or ports[1].dtype != "fp8_e8m0" or ports[0].logical_shape != (rows, width)
                or width % (2 * MX32_SCALE_GROUP) or ports[1].logical_shape != (rows, width // (2 * MX32_SCALE_GROUP), 2)):
            continue
        grouped = False
        matrix = _matrix_execution(gate)
        matrix_spec: MatrixKernelSpec | None = None
        if (gate.family == "grouped_gemm" and gate.precision_abi.present and len(consumers[gate.op_id]) == 1
                and situ.linear_beta.value_or(0.0) > 0):
            matrix_spec = _matrix_spec(gate, gate.dtype, EMPTY_SLOT, gate.family)
            grouped = (
                matrix_spec.grouped.present and matrix_spec.grouped.value.group_list_type != "key_value"
                and _abi_dtype(matrix_spec.dtype_a) == "fp8_e4m3fn" and _abi_dtype(matrix_spec.dtype_b) == "fp4_e2m1"
                and matrix_spec.n == 2 * width
                and matrix_spec.mx_quant.present and matrix_spec.mx_quant.value.weight_scale_group_size == MX32_SCALE_GROUP
                and _GROUPED_SITU_MX in snapshot.available_symbols
            )
        members: tuple[OpSpec, ...] = (gate, activation, tail) if grouped else (activation, tail)
        if any(member.op_id in control_sources or member.ports.component_exit.value_or(False)
               or member.ports.published_call_output.present or member.source_boundary or member.plan_required
               or member.link_bytes or (member.stage, member.layer, member.phase, member.stream, member.capture_replay.segment)
               != (tail.stage, tail.layer, tail.phase, tail.stream, tail.capture_replay.segment)
               for member in members[:-1]):
            continue
        symbol, device = (_GROUPED_SITU_MX, "GroupedMatmulSituQuant") if grouped else (_SITU_MX, "SituMxQuant")
        if symbol not in snapshot.available_symbols:
            continue
        packed_shape = (rows, 2 * width)
        packed_bytes = prod(packed_shape) * 2
        packed = TensorPortContract("packed", "ND", DTypeCode.BF16, packed_shape, packed_shape, packed_bytes, packed_bytes,
                                    onchip_ub_resident=grouped)
        vector = situ_vector_semantics(packed, ports[0], situ,
                                       scales=Slot.of(ports[1]), group_size=MX32_SCALE_GROUP)
        if grouped and matrix_spec is not None:
            fused = grouped_swiglu_candidate(
                gate, tail, members, outputs, matrix, matrix_spec.mx_quant.value, "e8m0_block1x32",
                clipped_activation=Slot.of(vector),
            )
            precision = replace(fused.precision_abi.value, weight_layout="FRACTAL_NZ")
            fused = replace(fused, precision_abi=Slot.of(precision), quant=replace(
                fused.quant, precision_abi_signature=Slot.of(precision.abi_signature),
            ))
            fused = fused.with_execution(replace(fused.execution, matrix=Slot.of(replace(
                _matrix_execution(fused),
                mx_quant=Slot.of(replace(
                    _matrix_execution(fused).mx_quant.value, epilogue_activation="situ",
                    act_mx_scaled=True, weight_mx_scaled=True, act_mx_padded=True, weight_mx_padded=True,
                )),
            ))))
            tail_users = consumers.get(tail.op_id)
            if tail_users is not None and len(tail_users) == 1:
                _, down = tail_users[0]
                allocation = down.execution.moe.assignment_ledger
                if (down.family == "grouped_gemm" and down.deps == (tail.op_id,)
                        and allocation.present and allocation.value.allocated_global_tokens.present
                        and 0 <= down.layer < len(model.layer_plans)):
                    capacity = allocation.value.allocated_global_tokens.value * model.layer_plans[down.layer].top_k
                    if capacity > rows:
                        fused = _bind_situ_tensor_capacity(fused, (capacity, matrix_spec.k), (capacity, width))
                        _, output_width, input_width = down.local_shape
                        output_dtype = down.quant.output_format.text_or(down.dtype)
                        output = TensorGeometry(
                            down.ports.primary_output.value_or(PortName("output")), Slot.of(DTypeCode(output_dtype)),
                            Slot.of((down.local_shape[0], output_width)),
                        )
                        down = down.with_ports(replace(down.ports, tensor_outputs=(output,)))
                        replacements[down.op_id] = _bind_situ_tensor_capacity(
                            down, (capacity, input_width), (capacity, output_width),
                        )
        else:
            fused = replace(tail, deps=activation.deps, semantics=Slot.of(vector),
                            mte2_bytes=packed_bytes, hbm_bytes=packed_bytes + tail.mte3_bytes,
                            execution=fold_fusion_execution(tail, members, implementation=device))
        replacements[tail.op_id] = fused.with_execution(replace(
            fused.execution, lowering=replace(
                fused.execution.lowering, native_kind=Slot.of(SymbolName(device)),
                native_implementation=Slot.of(NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(device,))),
            ),
        ))
        removed.update(member.op_id for member in members[:-1])
    bound = {**by_id, **replacements}
    return replace(entry, ops=tuple(bound[op.op_id] for op in entry.ops
                                   if op.op_id not in removed)) if removed else entry


def _freeze_sources(
    graph: LogicalModelGraph, snapshot: tuple[RankOps, ...], topology: Topology, executable: tuple[RankOps, ...],
) -> SubgraphDemandLedger:
    expanded: list[RankOps] = []
    recovered: dict[tuple[int, str], LogicalOpNode] = {}
    for entry in snapshot:
        members = tuple(member for op in entry.ops for member in op.contraction_members)
        if not members:
            expanded.append(entry)
            continue
        ops = tuple(
            member for op in entry.ops for member in (
                _fused_expert_source_members(op) if op.contraction_members else (op,)
            )
        )
        member_ids = {member.op_id for member in members}
        recovered.update({
            (entry.replica, node.op_id): node
            for node in logical_nodes(ops, graph.phase, graph.checkpoint_quant.cache_state_abi)
            if node.op_id in member_ids
        })
        expanded.append(replace(entry, ops=ops))
    owners = {(entry.replica, op.stage) for entry in expanded for op in entry.ops}
    prolog_members = frozenset(
        (entry.replica, source) for entry in executable for op in entry.ops
        if op.execution.fusion.fusion_role.text_or("") == "mla_prolog"
        for source in op.contraction_source_ids
    )
    frozen = freeze_pre_contraction_demand(
        graph, expanded, die_by_replica_stage={owner: topology.ranks(*owner)[0] for owner in owners},
        contracted_nodes=recovered, fused_members=frozenset(recovered), prolog_members=prolog_members,
    )
    programs: dict[tuple[int, str], tuple[VectorTermBinding, ...]] = {}
    for entry in expanded:
        by_id = {op.op_id: op for op in entry.ops}
        for op in entry.ops:
            declaration = op.semantics.value if op.semantics.present else None
            if isinstance(declaration, VectorSemantics):
                programs[entry.replica, op.op_id] = declaration.terms
            elif op.family == "quantize" and len(op.deps) == 1 and op.deps[0] in by_id:
                source = by_id[op.deps[0]]
                upstream = source.semantics.value if source.semantics.present else None
                shape, scale = op.local_shape, op.quant.activation_scale_shape
                group = op.quant.activation_group_size.value_or(0)
                if (isinstance(upstream, VectorSemantics) and upstream.situ.present and scale.present
                        and group == MX32_SCALE_GROUP and shape and shape[-1] % (2 * group) == 0
                        and op.quant.activation_scale_format.text_or("") == "fp8_e8m0"):
                    programs[entry.replica, op.op_id] = mx_quant_terms(
                        "input", shape, scale.value, _semantic_dtype(op.quant.output_format.text_or(op.dtype)),
                        group, input_dtype=_semantic_dtype(source.dtype),
                    )
    if not programs:
        return frozen
    demands = []
    for item in frozen.entries:
        terms = programs.get((item.replica, item.source_id))
        if terms is not None and item.semantic_role == f"{item.source_id}:compute":
            vector = tuple(
                SemanticWorkItem(f"{item.source_id}:{kind}:{dtype}", kind, dtype, amount, ("aiv_simd", "aiv_simt"),
                                 replica=item.replica, pp_stage=item.pp_stage, die=item.die)
                for (kind, dtype), amount in vector_semantic_work(terms).items()
            )
            item = replace(item, required_aiv_ops=sum(work.logical_ops for work in vector),
                           semantic_work=(*tuple(work for work in item.semantic_work if work.kind in CUBE_WORK_KINDS), *vector))
        demands.append(item)
    return SubgraphDemandLedger.from_entries(tuple(demands), lineage=frozen.lineage)


def _fused_expert_source_members(fused: OpSpec) -> tuple[OpSpec, ...]:
    geometry = fused.execution.moe.megamoe_geometry.value
    revised = []
    for member in fused.contraction_members:
        if member.recipe in {"grouped_gate_up", "grouped_down"}:
            msd = geometry.gmm1_msd_w4a8 if member.recipe == "grouped_gate_up" else geometry.gmm2_msd_w4a8
            if msd:
                flops = member.flops * 2
                member = replace(member, flops=flops, matrix_flops_typed=(DTypeFlops(DTypeCode.INT4, flops),))
        revised.append(member)
    return tuple(revised)


def compile_plan(
    program: VerifiedLogicalProgram, rewritten: RewrittenStep, case: Case, hw: ResolvedHardwareEnv,
    policy: StackBindingPolicy, snapshot: CannAbiSnapshot, resolver: PlanAbiResolver, *,
    resource_fusion: bool, rewrite_names: tuple[str, ...],
    source_snapshot: tuple[RankOps, ...] = (),
    demand_snapshot: Slot[SubgraphDemandLedger] = EMPTY_SLOT,
    feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    reuse_ranks: bool = True, rank_invariant_ep_owner: bool = False,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    persistent_buffers: tuple[PersistentBufferSpec, ...] = (),
) -> PhysicalKernelPlan:
    """Bind one ABI and one layout per admitted executable occurrence."""
    graph = program.graph
    topology = Topology(case.machine, case.runtime.parallel)
    witnesses: dict[tuple[int, str], FloatingTransposePrecision] = {}
    sources = tuple(_bind_floating_mla_transpose_bmm(source, hw, witnesses) for source in rewritten.executable)
    if not demand_snapshot.present:
        original = tuple(_bind_floating_mla_transpose_bmm(entry, hw) for entry in source_snapshot) if source_snapshot else sources
        demand_snapshot = Slot.of(_freeze_sources(graph, original, topology, sources))
    logical = dict(graph.nodes_by_rank)
    kernels: dict[int, list[PhysicalKernelOp]] = defaultdict(list)
    demand_sources: list[RankOps] = []
    affine_demands: list[SubgraphDemandEntry] = []
    structural_aliases: list[StructuralAliasWitness] = []
    templates: dict[tuple[int, tuple[tuple[int, int], ...]], _CompiledRank] = {}
    uses_1d_text_rope = hw.soc_arch == "A5" and _uses_1d_text_rope(case.model)
    native_fusion = (
        resource_fusion and hw.soc_arch == snapshot.soc_arch
        and policy.stack_id not in {"raw-eager", StackReleasePin.IDEAL_TARGET.value} and not policy.caller_pins
        and (not feature_plan.present or feature_plan.value.feature_track != "eager")
    )
    sinkhorn_iters = native_hc_iterations(case.model, snapshot, resolve_abi_registry()) if native_fusion else {}
    text_gated = native_fusion and text_gated_admitted(snapshot)
    grouped_swiglu_symbols = frozenset(
        abi.symbol for abi in (
            grouped_swiglu_abi(hw.soc_arch),
            grouped_swiglu_abi(hw.soc_arch, weight_dtype="int4"),
        )
        if abi is not None and abi.symbol in snapshot.available_symbols
    )
    bind_grouped_swiglu = (
        native_fusion and feature_plan.present and feature_plan.value.fusions.gmm_swiglu_quant
        and case.runtime.environment_declaration.package_state("cann_ops_transformer") is not False
        and bool(grouped_swiglu_symbols)
    )
    for entry in sources:
        nodes = logical[entry.replica]
        if native_fusion and hw.soc_arch == "A5":
            entry = _bind_situ_mx(entry, snapshot, case.model)
        if bind_grouped_swiglu:
            entry = _bind_grouped_swiglu(entry, nodes, hw, snapshot, graph, grouped_swiglu_symbols)
        entry = replace(entry, ops=rewrite_hyper_connections(
            entry.ops, sinkhorn_iters, text_gated=text_gated,
            combine_norm=native_fusion and "_hc_combine_norm_kernel" in snapshot.available_symbols,
        ))
        requests = rewritten.request_views.get(entry.replica, ())
        key = len(entry.ops), tuple((view.q_len, view.context) for view in requests)
        typed_affine = has_affine_ports(entry)
        template = templates.get(key) if not typed_affine else None
        reused = _reuse_rank(
            template, entry, nodes, requests, topology, hw,
            rank_invariant_ep_owner=rank_invariant_ep_owner,
        ) if template is not None else EMPTY_SLOT
        if template is not None and reused.present:
            prepared, prepared_replica = template.prepared, template.entry.replica
        else:
            prepared, prepared_replica = _rank_inputs(entry), entry.replica
        structural_aliases.extend(_structural_aliases(entry, prepared, topology))
        if reused.present and len(reused.value) == len(prepared.executable_edges):
            compiled = tuple(reused.value.values())
        else:
            compiled = tuple(_compile_rank(entry, nodes, hw, policy, snapshot, resolver, graph, topology, feature_plan,
                                           case, requests, prepared=prepared, prepared_replica=prepared_replica, reused=reused.value_or({})))
        if reuse_ranks and template is None and not typed_affine:
            templates[key] = _CompiledRank(entry, nodes, requests, prepared, compiled)
        demand_sources.append(replace(entry, ops=tuple(op for op in prepared.affine.ops if op.op_id in prepared.executable_edges)))
        affine_demands.extend(affine_transfer_demands(entry, prepared.affine, lambda replica, stage: topology.ranks(replica, stage)[0]))
        source_ops = {op.op_id: op for op in prepared.affine.ops}
        for kernel in compiled:
            op_id = kernel.occurrence_key[-1]
            kernel = bind_implicit_weight_scale_declaration(kernel, source_ops[op_id])
            if not kernel.declared_work.aic_flops and (work := abi_cube_work(kernel)):
                kernel = replace(kernel, declared_work=replace(
                    kernel.declared_work, aic_flops=tuple((_matrix_precision(dtype), float(amount)) for dtype, amount in work),
                ))
            if (witness := witnesses.get((entry.replica, op_id))) is not None:
                kernel = replace(kernel, floating_transpose_precision=Slot.of(witness))
            kernels[kernel.occurrence_key[2]].extend(
                _kernel_companions(kernel, hw, uses_1d_text_rope=uses_1d_text_rope),
            )
    regions = _extract_prepared_semantic_regions(
        rewritten, effective_case=case, runtime_quant_plan=rewritten.base.runtime_quant_plan.value if rewritten.base.runtime_quant_plan.present else None,
        stack_id=policy.stack_id,
    )
    kernels_by_rank = tuple((rank, tuple(ops)) for rank, ops in sorted(kernels.items()))
    subgraph_demand = derive_subgraph_demand_ledger(
        graph, demand_sources, (kernel for _, group in kernels_by_rank for kernel in group),
    )
    logical_roots = graph.boundary_roots
    payload_sha256 = program.graph_payload_sha256
    if affine_demands:
        frozen = demand_snapshot.value
        demand_snapshot = Slot.of(SubgraphDemandLedger.from_entries((*frozen.entries, *affine_demands), lineage=frozen.lineage))
    plan = PhysicalKernelPlan(
        logical_boundary_sha256(payload_sha256, logical_roots),
        hw, policy.stack_id,
        canonical_sha256((rewritten.base.stack_lowering_plan.value.plan_digest, resource_fusion, rewrite_names)),
        kernels_by_rank,
        tuple(SemanticRegion(region.region_id, region.kind, region.scope, region.stage,
                             region.layer, region.op_ids, region.entry_op_ids, region.exit_op_ids,
                             replica=region.replica, die=region.die)
              for region in regions),
        (*_symmetric_receive_buffers(kernels), *_receipt_owned_buffers(kernels), *persistent_buffers),
        feature_plan=feature_plan,
        subgraph_demand=Slot.of(subgraph_demand),
        pre_contraction_demand=project_frozen_subgraph_demand(demand_snapshot, (), kernels_by_rank),
        structural_aliases=tuple(structural_aliases),
    )
    plan.verify_work_conservation()
    envelope = seal_execution(
        plan, graph, case, rewritten.request_views, scope=rewritten.base.request.step.value.scope
        if rewritten.base.request.step.present else "model", primitive_table=primitive_table,
        logical_boundary=(payload_sha256, logical_roots),
    )
    return replace(plan, execution_envelope=Slot.of(envelope))



@dataclass(frozen=True, slots=True)
class SuperKernelTransaction:
    """An HBM transaction accounted for by a phase delivery counter."""

    transaction_id: str
    direction: Literal["read", "write"]
    bytes: int
    producer: LogicalNodeKey
    consumers: tuple[LogicalNodeKey, ...]
    version: int
    coherence_domain: ValidatedDomainId


@dataclass(frozen=True, slots=True, kw_only=True)
class SealedSuperKernelProgram(SealedRegionProgram):
    """Serial compiler phases with the ABI and post-kernel cache effect sealed in."""

    abi: SuperKernelAbiBinding
    dcci_writeback_bytes: Slot[int]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = SealedRegionProgram.canonical_fields(self, encode)
        fields.update(abi=encode(self.abi), dcci_writeback_bytes=encode(self.dcci_writeback_bytes))
        return fields


def _superkernel_traffic(
    phases: tuple[LeafExecutionProgram, ...], transactions: Mapping[str, SuperKernelTransaction],
) -> frozenset[str]:
    delivered: defaultdict[str, float] = defaultdict(float)
    for phase in phases:
        for stage, count in phase.stage_runs():
            amounts: defaultdict[str, float] = defaultdict(float)
            for term in stage.deliveries:
                if (tx := transactions.get(term.counter_id)) is not None:
                    if term.amount <= 0 or not isfinite(term.amount):
                        raise ModelingError(f"superkernel_invalid_delivery:{term.counter_id}")
                    delivered[term.counter_id] += term.amount * count
                    amounts[tx.direction] += term.amount
            for direction, raw in (("read", stage.work.hbm_read_bytes), ("write", stage.work.hbm_write_bytes)):
                actual = (sum(access.dram_service_bytes for access in stage.hbm_accesses
                              if access.direction == direction) if stage.hbm_accesses else raw)
                if actual != amounts[direction]:
                    raise ModelingError(f"superkernel_unbound_hbm_transaction:{phase.occurrence_key}:{stage.stage_id}:{direction}")
    for tx_id, amount in delivered.items():
        if amount != transactions[tx_id].bytes:
            raise ModelingError(f"superkernel_transaction_bytes_mismatch:{tx_id}")
    return frozenset(delivered)


def _superkernel_elimination_peak(
    op: PhysicalKernelOp, abi: SuperKernelAbiBinding, hw: ResolvedHardwareEnv,
    phases: tuple[LeafExecutionProgram, ...], unfused: tuple[LeafExecutionProgram, ...],
    transactions: tuple[SuperKernelTransaction, ...],
) -> int:
    witnesses = abi.region.eliminations
    peak = max(phase.memory_delta.l2_working_set_bytes for phase in phases)
    if not witnesses and not unfused and not transactions:
        return peak
    if tuple(phase.occurrence_key for phase in unfused) != tuple(phase.occurrence_key for phase in phases):
        raise ModelingError("superkernel_unfused_phase_identity_mismatch")
    by_id = {tx.transaction_id: tx for tx in transactions}
    if len(by_id) != len(transactions):
        raise ModelingError("superkernel_duplicate_transaction_id")
    old = _superkernel_traffic(unfused, by_id)
    new = _superkernel_traffic(phases, by_id)
    if old - new != {witness.transaction_id for witness in witnesses} or old | new != by_id.keys():
        raise ModelingError("superkernel_elimination_inventory_mismatch")
    arch = hw.microarch.value
    capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
    position = {member: index for index, member in enumerate(abi.region.members)}
    reservations = [phase.memory_delta.l2_working_set_bytes for phase in phases]
    l2_demand = [sum(stage.work.l2_bytes * count for stage, count in phase.stage_runs()) for phase in phases]
    resident_deliveries: list[defaultdict[str, float]] = []
    for phase in phases:
        delivery: defaultdict[str, float] = defaultdict(float)
        for stage, count in phase.stage_runs():
            for term in stage.deliveries:
                delivery[term.counter_id] += term.amount * count
        resident_deliveries.append(delivery)
    residences: set[str] = set()
    for witness in witnesses:
        tx = by_id[witness.transaction_id]
        producer = position.get(tx.producer, -1)
        consumers = tuple(position.get(member, -1) for member in tx.consumers)
        if (not consumers or producer < 0 or min(consumers) <= producer
                or witness.producer.value_or((-1, "")) != tx.producer or witness.consumers != tx.consumers
                or witness.version != tx.version or witness.bytes != tx.bytes
                or not witness.coherence_domain.present or witness.coherence_domain.value != tx.coherence_domain
                or tx.coherence_domain.value != f"die:{op.occurrence_key[2]}:l2"):
            raise ModelingError(f"superkernel_elimination_identity_mismatch:{tx.transaction_id}")
        if (witness.life_lo > producer or not max(consumers) <= witness.life_hi < len(phases)
                or witness.capacity_bytes > capacity or witness.replacement_residence_id in residences
                or witness.replacement_residence_id in by_id):
            raise ModelingError(f"superkernel_elimination_residence_mismatch:{tx.transaction_id}")
        residences.add(witness.replacement_residence_id)
        for index in (producer, *consumers):
            l2_demand[index] -= witness.bytes
            if l2_demand[index] < 0:
                raise ModelingError(f"superkernel_replacement_l2_service_required:{tx.transaction_id}")
            if resident_deliveries[index][witness.replacement_residence_id] != witness.bytes:
                raise ModelingError(f"superkernel_replacement_delivery_mismatch:{tx.transaction_id}")
        for index in range(witness.life_lo, witness.life_hi + 1):
            reservations[index] += witness.bytes
    peak = max(reservations)
    if peak > capacity:
        raise ModelingError(f"superkernel_simultaneous_l2_capacity_exceeded:{peak}:{capacity}")
    return peak


def _superkernel_dcci_phase(
    op: PhysicalKernelOp, last: LeafExecutionProgram, writeback_bytes: int, floor_ms: float,
) -> LeafExecutionProgram:
    work = ResourceWorkTerms(l2_bytes=writeback_bytes, hbm_write_bytes=writeback_bytes)
    return LeafExecutionProgram(
        op.occurrence_key, op.family, op.abi_binding.implementation_id, "dag", work,
        replace(last.lineage, occurrence_key=op.occurrence_key, family=op.family,
                implementation_id=op.abi_binding.implementation_id, aclnn_symbol=op.abi_binding.aclnn_symbol,
                source_logical_ids=op.source_logical_ids),
        StreamOverlapContract(op.stream_id, last.stream_overlap.stream_domain),
        stages=(LeafStageSpec(DCCI_AFTER_KERNEL_END, work=work, latency_ms=floor_ms, keep_empty=True),),
    )


def _superkernel_ports_match(signatures: tuple[OperandPortSig, ...], ports: tuple[TensorPortContract, ...]) -> bool:
    return len(signatures) == len(ports) and all(
        (sig.role, sig.dtype, sig.shape, sig.layout) == (
            port.port_name, _abi_dtype(port.dtype), port.logical_shape, _declared_abi_layout(port.storage_format),
        )
        for sig, port in zip(signatures, ports, strict=True)
    )


def seal_superkernel_region(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, phases: tuple[LeafExecutionProgram, ...], *,
    unfused: tuple[LeafExecutionProgram, ...] = (), transactions: tuple[SuperKernelTransaction, ...] = (),
    dcci_writeback_bytes: Slot[int] = EMPTY_SLOT, phase_handoffs_ms: Slot[tuple[float, ...]] = EMPTY_SLOT,
) -> SealedSuperKernelProgram:
    """Seal compiler-supplied physical phases for an already contracted occurrence."""
    abi = op.abi_binding
    if not isinstance(abi, SuperKernelAbiBinding) or op.family != SUPERKERNEL_FAMILY:
        superkernel_capability_gap(op.family, "superkernel_verified_abi_required", entry="phase_lowering")
    if (abi.query.soc_arch != hw.soc_arch or abi.query.sku_id.lower() != hw.canonical_sku.lower()
            or not _superkernel_ports_match(abi.query.operands, op.input_ports)
            or not _superkernel_ports_match(abi.query.outputs, op.output_ports)
            or len(op.inputs) != len(op.input_ports) or len(op.outputs) != len(op.output_ports)):
        raise ModelingError("superkernel_phase_abi_binding_mismatch")
    replica, stage, die, _ = op.occurrence_key
    members = tuple((phase.occurrence_key[0], phase.occurrence_key[3]) for phase in phases)
    if (not phases or members != abi.region.members
            or tuple(member[1] for member in members) != op.source_logical_ids
            or any(phase.occurrence_key[1] != stage or phase.occurrence_key[2] != die
                   or phase.occurrence_key[0] != replica or phase.execution_kind == "native_peer"
                   for phase in phases)):
        raise ModelingError("superkernel_phase_membership_mismatch")
    if any(phase.stream_overlap.wait_events or phase.stream_overlap.signal_events for phase in phases):
        raise ModelingError("superkernel_phase_stream_events_require_region_boundary_binding")
    has_cube = any(phase.total_work.total_aic_flops > 0 for phase in phases)
    has_vector = any(phase.total_work.total_aiv_ops > 0 for phase in phases)
    if has_cube != (abi.core_type == "MIX_AIC") or not has_vector:
        raise ModelingError(f"superkernel_phase_core_mismatch:{abi.core_type}")
    floor_ms = superkernel_dcci_floor(hw, abi.aclnn_symbol, abi.core_type, dcci_enabled=abi.dcci_enabled)
    if abi.dcci_enabled:
        capacity = hw.microarch.value.l2_bytes
        if (not dcci_writeback_bytes.present or type(dcci_writeback_bytes.value) is not int
                or not 0 <= dcci_writeback_bytes.value <= capacity):
            superkernel_capability_gap(DCCI_AFTER_KERNEL_END, "superkernel_dcci_writeback_evidence_required",
                                      entry="phase_lowering")
    elif dcci_writeback_bytes.present:
        raise ModelingError("superkernel_unexpected_dcci_writeback")
    l2_peak = _superkernel_elimination_peak(op, abi, hw, phases, unfused, transactions)
    if l2_peak > hw.microarch.value.l2_bytes * hw.microarch.value.l2_effective_fraction:
        raise ModelingError(f"superkernel_simultaneous_l2_capacity_exceeded:{l2_peak}")
    if phase_handoffs_ms.present and len(phase_handoffs_ms.value) != len(phases):
        raise ModelingError("superkernel_handoff_phase_count_mismatch")
    if abi.dcci_enabled:
        phases = (*phases, _superkernel_dcci_phase(op, phases[-1], dcci_writeback_bytes.value, floor_ms))
        if phase_handoffs_ms.present:
            phase_handoffs_ms = Slot.of((*phase_handoffs_ms.value, 0.0))
    return SealedSuperKernelProgram(
        phases, handoff_ms=0.0, phase_handoffs_ms=phase_handoffs_ms,
        memory_delta=MemoryFootprintDelta(l2_working_set_bytes=l2_peak),
        abi=abi, dcci_writeback_bytes=dcci_writeback_bytes,
    )

def _seal_memory_access(access: MemoryAccessSpec) -> ReplayPhysicsRecord:
    return ReplayPhysicsRecord(
        sector_bytes=access.sector_bytes,
        burst_turn_penalty=tuple(
            ReplayBurstPenalty(
                row.domain, row.min_stride_bytes, row.max_stride_bytes, row.penalty_bytes, row.evidence_id,
            )
            for row in access.burst_turn_penalty
        ),
        l2_line_bytes=access.l2_line_bytes,
        l2_sector_bytes=access.l2_sector_bytes,
        hbm_burst_granule_bytes=access.hbm_burst_granule_bytes,
        hbm_scatter_row_open_bytes=access.hbm_scatter_row_open_bytes,
    )


def _seal_stars(stars: StarsSpec) -> ReplayStars:
    return ReplayStars(
        queue_scope=stars.queue_scope,
        queue_depth=stars.queue_depth,
        lanes=stars.lanes,
        issue_interval_us=stars.issue_interval_us,
        first_issue_us=stars.first_issue_us,
        release_policy=stars.release_policy,
        evidence_id=stars.evidence_id,
    )


def _seal_ssm_boundary(boundary: RecoverSsmBoundary) -> ReplaySsmBoundary:
    return ReplaySsmBoundary(
        null_block_id=boundary.null_block_id,
        source_state_idx=boundary.source_state_idx.entries,
        final_state_idx=boundary.final_state_idx,
        boundary_state_idx=boundary.boundary_state_idx,
        boundary_tokens=boundary.boundary_tokens,
    )


def seal_request_view(view: RequestView) -> ReplayRequestView:
    """Project the admitted request into its architecture-neutral replay record."""
    return ReplayRequestView(
        request_id=view.request_id,
        q_len=view.q_len,
        context=view.context,
        samples=view.samples,
        phase=parse_execution_phase(view.phase),
        prefix_tokens=view.prefix_tokens,
        priority=view.priority,
        padding=view.padding,
        semantic_phase=parse_execution_phase(view.semantic_phase) if view.semantic_phase else "",
        execution_mode=view.execution_mode,
        media_encoded=view.media_encoded,
        draft_verify=view.draft_verify,
        draft_prepare=view.draft_prepare,
        draft_proposal_tokens=view.draft_proposal_tokens,
        draft_accepted_tokens=view.draft_accepted_tokens,
        draft_advanced_tokens=view.draft_advanced_tokens,
        prompt_tokens=view.prompt_tokens,
        global_q_len=view.global_q_len,
        query_ranges=view.query_ranges,
        prefix_identity=ReplayPrefixIdentity(view.prefix_identity.cache_key, view.prefix_identity.generation),
        padded_q_len=view.padded_q_len,
        padded_seq_len=view.padded_seq_len,
        state_version=view.state_version,
        state_slot=view.state_slot,
        state_generation=view.state_generation,
        previous_state_publication=view.previous_state_publication,
        next_draft_proposal_tokens=view.next_draft_proposal_tokens,
        mamba_block_table=view.mamba_block_table,
        recover_ssm_boundary=view.recover_ssm_boundary.map(_seal_ssm_boundary),
        draft_acceptance_resolved=view.draft_acceptance_resolved,
    )


def seal_die_physics(devices: tuple[Device, ...]) -> tuple[SealedDiePhysics, ...]:
    service_classes: dict[tuple[Hashable, ...], int] = {}
    result = []
    for device in devices:
        service_class = service_classes.setdefault(device.resource_signature, len(service_classes))
        _, datapath = datapath_for_devices((device,))
        hierarchy = device.physical_mechanisms.memory_hierarchy
        result.append(SealedDiePhysics(
            device.rank, device.node, device.package, service_class, str(datapath.arch_id),
            int(hierarchy.l2_capacity_bytes * hierarchy.l2_effective_fraction),
            datapath.memory_access.map(_seal_memory_access), datapath.stars_spec.map(_seal_stars),
        ))
    return tuple(result)


def seal_execution(
    plan: PhysicalKernelPlan, graph: LogicalModelGraph, case: Case,
    views: Mapping[int, tuple[RequestView, ...]], *,
    scope: Literal["model", "body", "subgraph"], primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    logical_boundary: tuple[str, tuple[tuple[int, str], ...]] | None = None,
) -> SealedExecutionEnvelope:
    """Resolve fixed placement, submission and capacity before entering replay."""
    hardware = plan.hardware_env
    machine, runtime = case.machine, case.runtime
    parallel = runtime.parallel
    topology = Topology(machine, parallel)
    query = max((sum(view.logical_q_len + view.draft_proposal_tokens for view in requests)
                 for requests in views.values()), default=0)
    memory = Memory(case, workspace_tokens=max(1, query))
    baseline = memory.resident_memory_ledger(graph, plan, views, scheduled_by_die={})
    block_tokens = graph.checkpoint_quant.cache_state_abi.kv_block_size_tokens
    pool_blocks = max((sum(ceil((view.context + view.q_len) / block_tokens)
                           for view in requests if not view.padding) for requests in views.values()), default=0)
    bottleneck = baseline.bottleneck_die
    kv_bytes = sum(plane.allocated_hbm_bytes for plane in bottleneck.state_planes.planes
                   if plane.plane in {"gqa_kv", "mla_latent", "index_k"})
    submission = submission_policy_for(runtime.submission)
    runner_io = runtime.model_runner_v2 and not submission.device_only
    transfers = []
    if runner_io:
        for replica, requests in sorted(views.items()):
            if requests and all(view.phase == "decode" for view in requests):
                transfer = RunnerTransfers.for_decode(runtime, requests)
                transfers.append((replica, SealedRunnerTransfers(
                    transfer.index_bytes, transfer.query_offsets_bytes, transfer.logits_offsets_bytes, transfer.state_bytes,
                )))
    host_rates = tuple(HostDmaRateEntry(ResourceKey(resource.name), resource.rate)
                       for resource in host_dma_resources_for_dies(machine, machine.dies)) if transfers else ()
    host_paths = tuple((die.rank, tuple(host_transfer_demand(machine, die, "h2d", 1)),
                        tuple(host_transfer_demand(machine, die, "d2h", 1))) for die in machine.dies) if transfers else ()
    capture: Literal["aclgraph_full", "aclgraph_piecewise", "eager"] = "aclgraph_full" if runtime.graph_capture_mode == "full" else (
        "aclgraph_piecewise" if runtime.graph_capture_mode == "piecewise" else "eager"
    )
    primitive = hardware.primitive_binding
    table = primitive_table.value if primitive_table.present else None
    if primitive.mode == "bundled" and table is None:
        table = load_primitives(hardware.canonical_sku)
    if primitive.mode == "disabled":
        table = None
    if logical_boundary is None:
        payload_sha256 = graph.graph_payload_sha256
        logical_roots = graph.boundary_roots if graph.nodes_by_rank or not plan.replay_context.present else (
            plan.replay_context.value.logical_op_ids
        )
    else:
        payload_sha256, logical_roots = logical_boundary
    return SealedExecutionEnvelope(
        ReplayScopeSpec(step_scope=scope),
        SealedPlacementPhysics(
            hardware.env_sha256, len(machine.dies), sum(die.hbm_bytes for die in machine.dies),
            canonical_sha256(hardware.fabric), seal_die_physics(machine.dies),
            tuple(((replica, stage), topology.ranks(replica, stage))
                  for replica in range(parallel.external_dp * parallel.dp) for stage in range(parallel.pp)),
            len({die.rank // hardware.die_count_per_node for die in machine.dies}), host_rates, host_paths,
        ),
        SealedRunnerSchedule(
            capture, "device_only" if submission.device_only else "framework",
            len({op.stream_id for _, kernels in plan.kernels_by_rank for op in kernels}),
            submission, runner_io, tuple(transfers),
            requires_pre_replay_sync(runtime, "aclgraph_full", draft=False),
            requires_pre_replay_sync(runtime, "aclgraph_full", draft=True),
        ),
        SealedCapacityState(
            runtime.gpu_memory_utilization, pool_blocks if kv_bytes else 0, ceil(kv_bytes / pool_blocks) if pool_blocks else 0,
            bottleneck.weights.resident_hbm_total_bytes, Slot.of(baseline),
        ),
        SealedPrimitiveSupply(
            table.envelope_sha256 if table is not None else primitive.manifest_sha256,
            canonical_sha256(table.provenance.to_dict()) if table is not None else primitive.manifest_sha256,
            len(primitive.bands), encode_json(table.to_envelope_dict()) if table is not None else "",
        ),
        canonical_sha256(tuple(sorted({(op.family, op.abi_binding.implementation_id)
                                       for _, kernels in plan.kernels_by_rank for op in kernels}))),
        logical_roots=logical_roots,
        logical_graph_payload_sha256=payload_sha256,
        subgraph_demand_sha256=plan.subgraph_demand.value.ledger_sha256 if plan.subgraph_demand.present else "",
        pre_contraction_demand_sha256=(
            plan.pre_contraction_demand.value.ledger_sha256 if plan.pre_contraction_demand.present else ""
        ),
    ).with_port_bindings(plan.logical_graph_sha256, executable_port_bindings(plan.kernels_by_rank))
