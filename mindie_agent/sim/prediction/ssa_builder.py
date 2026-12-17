# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Minimal SSA LogicalGraphBuilder and pure shape/scale transfer rules.

[Role] Construct strongly-typed LogicalOpNode SSA graphs directly from typed
  TensorValue handles across the domain-typed planning-compiler primitives,
  attaching AffinePortRealization on view-to-dense boundaries and emitting native
  LogicalOpNode graphs via ``emit_logical_nodes``.
[Invariants] Every primitive derives output geometry exclusively via pure
  ``infer_outputs``. Zero-copy views (narrow/permute/reshape) emit zero
  kernels and hand off non-dense consumer edges to ``legalize_affine_edge``.
[Timeouts & Locks] Pure O(ops) metadata construction; no I/O or locks.
[Side-Effect Policy] Mutates only builder-owned node lists; all emitted IR
  records and TensorValue handles are frozen.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, overload

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import (
    leaf_linkage,
    leaf_specs,
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
    op_semantics,
)
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import (
    BufferName,
    DTypeCode,
    ModelingError,
    NodeId,
    PortName,
    RegionId,
)
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentMode,
    CaptureIntentSpec,
    CrossStreamEventSpec,
    EventId,
    ExplicitPaddingPlan,
    LogicalOpNode,
    LogicalRole,
    PortFourLayerGeometry,
    SourceBoundaryKind,
    StateAliasKind,
    StateAliasSpec,
    StateHandleId,
    StateObligationPlane,
    StateTransactionOp,
    StateVersionRef,
    StreamId,
    TensorSpec,
    TransactionId,
)
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.assemble import (
    _attention_metadata_attrs,
    _attention_node_attrs,
    _grouped_matmul_node_spec,
    _matmul_node_spec,
    _primitive_spec,
    _sparse_indexer_node_spec,
    _ssa_role,
    _tensor_geometry,
    quant_output_contract,
)
from mindie_agent.sim.prediction.ssa.events import (
    CaptureIntentStack,
    CaptureRegionScope,
    build_record_event_spec,
    build_wait_event_spec,
)
from mindie_agent.sim.prediction.ssa.infer import (
    _build_vector_semantics,
    _infer_vector,
    _is_affine_view,
    _validate_storage_layout,
    bit_affine_index_map,
    build_affine_realization,
    infer_outputs,
    infer_quant_outputs,
    scale_tensor_shape,
)
from mindie_agent.sim.prediction.ssa.params import (
    _DEFAULT_MATRIX_SPLIT_ALIGNMENT,
    _DEFAULT_MX_GROUP_SIZE,
    _DEFAULT_MX_SCALE_PACK,
    _DEFAULT_OUTPUT_PORT,
    _ELEMENTWISE_FAMILY,
    _FP32_VARIANCE_TREE,
    _RESIDUAL_PORT,
    _VIEW_PORT,
    AttentionMetadataParams,
    AttentionParams,
    CacheStoreParams,
    CollectiveParams,
    CompressedCachePlaneSpec,
    CrossStreamEventParams,
    DynamicQuantParams,
    FillParams,
    GroupedMatmulParams,
    InferredTensor,
    MatmulParams,
    MoeRoutingParams,
    MoeTransportParams,
    NarrowParams,
    NativeVectorParams,
    NormParams,
    NormResult,
    PermuteParams,
    QuantPair,
    RecurrentParams,
    ReshapeParams,
    RotaryParams,
    SparseIndexerParams,
    SsaAttentionKind,
    SsaBridgePhase,
    SsaCacheStoreKind,
    SsaCollectiveKind,
    SsaCollectivePadPolicy,
    SsaIndexerKind,
    SsaMoeRoutingKind,
    SsaMoeTransportKind,
    SsaNormKind,
    SsaOpSpec,
    SsaPrimitiveParams,
    SsaRecurrentKind,
    SsaRotaryMode,
    SsaShardingFactor,
    StateTransactionParams,
    SyncBarrierParams,
    VectorSsaParams,
    _logical_bytes,
    _PrimitiveCall,
)
from mindie_agent.sim.prediction.ssa.state import SsaStateTracker
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue


@dataclass(frozen=True, slots=True)
class SsaNodeContractSpec:
    """Declarative IR contract overlay applied during ``emit_logical_nodes`` assembly."""

    semantic_kind: Slot[op_enums.KernelFamily] = EMPTY_SLOT
    lowering: Slot[op_execution_contracts.OpLoweringContract] = EMPTY_SLOT
    clear_native_implementation: bool = False
    pointwise: Slot[op_execution_contracts.OpPointwiseContract] = EMPTY_SLOT
    pointwise_override: Slot[op_execution_contracts.OpPointwiseContract] = EMPTY_SLOT
    hyper_conn: Slot[leaf_specs.HyperConnKernelSpec] = EMPTY_SLOT
    kernels_override: Slot[op_extended_contracts.KernelExecutionDeclarations] = EMPTY_SLOT
    token_work: Slot[op_execution_contracts.OpTokenWorkContract] = EMPTY_SLOT
    memory: Slot[op_execution_contracts.OpMemoryContract] = EMPTY_SLOT
    moe: Slot[op_execution_contracts.OpMoeContract] = EMPTY_SLOT
    transport: Slot[op_extended_contracts.TransportExecutionDeclaration] = EMPTY_SLOT
    quant: Slot[op_contracts.OpQuantContract] = EMPTY_SLOT
    quant_override: Slot[op_contracts.OpQuantContract] = EMPTY_SLOT
    sharding: Slot[op_contracts.OpShardingContract] = EMPTY_SLOT
    sharding_override: Slot[op_contracts.OpShardingContract] = EMPTY_SLOT
    logical_attrs: Slot[op_domain_contracts.LogicalOpAttributes] = EMPTY_SLOT
    ports: Slot[op_contracts.OpPortContract] = EMPTY_SLOT
    ports_override: Slot[op_contracts.OpPortContract] = EMPTY_SLOT
    physical_in_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    physical_out_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    clear_input_bindings: bool = False
    clear_materialized: bool = False
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    clear_gamma_offset: bool = False
    capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT
    padding_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT
    source_boundary: Slot[SourceBoundaryKind] = EMPTY_SLOT
    state_aliases: tuple[StateAliasSpec, ...] = ()
    clear_inputs: bool = False
    clear_data_deps: bool = False
    data_deps_override: Slot[tuple[str, ...]] = EMPTY_SLOT
    logical_inputs_override: tuple[TensorSpec, ...] = ()
    extra_inputs: tuple[tuple[TensorSpec, str, str], ...] = ()
    outputs_override: tuple[TensorSpec, ...] = ()
    extra_outputs: tuple[TensorSpec, ...] = ()
    is_component_exit: Slot[bool] = EMPTY_SLOT


def _merge_lowering(
    base: op_execution_contracts.OpLoweringContract,
    patch: op_execution_contracts.OpLoweringContract,
    *,
    clear_native_implementation: bool = False,
) -> op_execution_contracts.OpLoweringContract:
    return replace(
        base,
        abi_id=patch.abi_id if patch.abi_id.present else base.abi_id,
        execution_core=patch.execution_core if patch.execution_core.present else base.execution_core,
        implementation=patch.implementation if patch.implementation.present else base.implementation,
        program_kind=patch.program_kind if patch.program_kind.present else base.program_kind,
        linear_role=patch.linear_role if patch.linear_role.present else base.linear_role,
        rms_norm_source_class=(
            patch.rms_norm_source_class if patch.rms_norm_source_class.present else base.rms_norm_source_class
        ),
        semantic_family=patch.semantic_family if patch.semantic_family.present else base.semantic_family,
        structure_block=patch.structure_block if patch.structure_block.present else base.structure_block,
        structure_role=patch.structure_role if patch.structure_role.present else base.structure_role,
        kernel=patch.kernel if patch.kernel.present else base.kernel,
        native_kind=patch.native_kind if patch.native_kind.present else base.native_kind,
        launch_count=patch.launch_count if patch.launch_count.present else base.launch_count,
        matrix_groups=patch.matrix_groups if patch.matrix_groups.present else base.matrix_groups,
        metadata_batch=patch.metadata_batch if patch.metadata_batch.present else base.metadata_batch,
        native_call=patch.native_call if patch.native_call.present else base.native_call,
        program_execution=(
            patch.program_execution if patch.program_execution.present else base.program_execution
        ),
        native_implementation=(
            EMPTY_SLOT
            if clear_native_implementation
            else (patch.native_implementation if patch.native_implementation.present else base.native_implementation)
        ),
        native_source=patch.native_source if patch.native_source.present else base.native_source,
        source=patch.source if patch.source.present else base.source,
        native_kinds=patch.native_kinds if patch.native_kinds else base.native_kinds,
        structure_subgraphs=(
            (*base.structure_subgraphs, *patch.structure_subgraphs)
            if patch.structure_subgraphs
            else base.structure_subgraphs
        ),
    )


def _merge_pointwise(
    base: op_execution_contracts.OpPointwiseContract,
    patch: op_execution_contracts.OpPointwiseContract,
) -> op_execution_contracts.OpPointwiseContract:
    return replace(
        base,
        activation=patch.activation if patch.activation.present else base.activation,
        clipped_swiglu_stage=(
            patch.clipped_swiglu_stage if patch.clipped_swiglu_stage.present else base.clipped_swiglu_stage
        ),
        formula=patch.formula if patch.formula.present else base.formula,
        norm_type=patch.norm_type if patch.norm_type.present else base.norm_type,
        normalization=patch.normalization if patch.normalization.present else base.normalization,
        bias=patch.bias if patch.bias.present else base.bias,
        gate_present=patch.gate_present if patch.gate_present.present else base.gate_present,
        norm_has_bias=patch.norm_has_bias if patch.norm_has_bias.present else base.norm_has_bias,
        norm_has_weight=patch.norm_has_weight if patch.norm_has_weight.present else base.norm_has_weight,
        norm_eps=patch.norm_eps if patch.norm_eps.present else base.norm_eps,
        norm_gamma_runtime_bytes=(
            patch.norm_gamma_runtime_bytes if patch.norm_gamma_runtime_bytes.present else base.norm_gamma_runtime_bytes
        ),
        norm_weight_offset=patch.norm_weight_offset if patch.norm_weight_offset.present else base.norm_weight_offset,
        hc_mult=patch.hc_mult if patch.hc_mult.present else base.hc_mult,
        hc_role=patch.hc_role if patch.hc_role.present else base.hc_role,
        vocab_mask=patch.vocab_mask if patch.vocab_mask.present else base.vocab_mask,
        hidden_size=patch.hidden_size if patch.hidden_size.present else base.hidden_size,
        reduction_width=patch.reduction_width if patch.reduction_width.present else base.reduction_width,
    )


def _merge_quant(
    base: op_contracts.OpQuantContract,
    patch: op_contracts.OpQuantContract,
) -> op_contracts.OpQuantContract:
    return replace(
        base,
        accum_dtype=patch.accum_dtype if patch.accum_dtype.present else base.accum_dtype,
        compute_dtype=patch.compute_dtype if patch.compute_dtype.present else base.compute_dtype,
        input_dtype=patch.input_dtype if patch.input_dtype.present else base.input_dtype,
        norm_weight_dtype=patch.norm_weight_dtype if patch.norm_weight_dtype.present else base.norm_weight_dtype,
        output_dtype=patch.output_dtype if patch.output_dtype.present else base.output_dtype,
        payload_dtype=patch.payload_dtype if patch.payload_dtype.present else base.payload_dtype,
        scale_dtype=patch.scale_dtype if patch.scale_dtype.present else base.scale_dtype,
        weight_dtype=patch.weight_dtype if patch.weight_dtype.present else base.weight_dtype,
        input_format=patch.input_format if patch.input_format.present else base.input_format,
        output_format=patch.output_format if patch.output_format.present else base.output_format,
        weight_format=patch.weight_format if patch.weight_format.present else base.weight_format,
        compute_format=patch.compute_format if patch.compute_format.present else base.compute_format,
        weight_layout=patch.weight_layout if patch.weight_layout.present else base.weight_layout,
        packed_layout=patch.packed_layout if patch.packed_layout.present else base.packed_layout,
        quantization_scope=patch.quantization_scope if patch.quantization_scope.present else base.quantization_scope,
        scale_granularity=patch.scale_granularity if patch.scale_granularity.present else base.scale_granularity,
        dequant=patch.dequant if patch.dequant.present else base.dequant,
        linear_method=patch.linear_method if patch.linear_method.present else base.linear_method,
        activation_quant_mode=(
            patch.activation_quant_mode if patch.activation_quant_mode.present else base.activation_quant_mode
        ),
        weight_offset=patch.weight_offset if patch.weight_offset.present else base.weight_offset,
        activation_scale_shape=(
            patch.activation_scale_shape if patch.activation_scale_shape.present else base.activation_scale_shape
        ),
        scale_shape=patch.scale_shape if patch.scale_shape.present else base.scale_shape,
    )


def _merge_sharding(
    base: op_contracts.OpShardingContract,
    patch: op_contracts.OpShardingContract,
) -> op_contracts.OpShardingContract:
    return replace(
        base,
        comm_axis=patch.comm_axis if patch.comm_axis.present else base.comm_axis,
        group_axis=patch.group_axis if patch.group_axis.present else base.group_axis,
        collective=patch.collective if patch.collective.present else base.collective,
        collective_id=patch.collective_id if patch.collective_id.present else base.collective_id,
        reverse_of_collective=(
            patch.reverse_of_collective if patch.reverse_of_collective.present else base.reverse_of_collective
        ),
        reduce_op=patch.reduce_op if patch.reduce_op.present else base.reduce_op,
        gather_position=patch.gather_position if patch.gather_position.present else base.gather_position,
        tp_output_placement=patch.tp_output_placement if patch.tp_output_placement.present else base.tp_output_placement,
        traffic_model=patch.traffic_model if patch.traffic_model.present else base.traffic_model,
        cp=patch.cp if patch.cp.present else base.cp,
        data_parallel_context=(
            patch.data_parallel_context if patch.data_parallel_context.present else base.data_parallel_context
        ),
        dcp_degree=patch.dcp_degree if patch.dcp_degree.present else base.dcp_degree,
        dcp_row_shard=patch.dcp_row_shard if patch.dcp_row_shard.present else base.dcp_row_shard,
        destination_stage=patch.destination_stage if patch.destination_stage.present else base.destination_stage,
        dp=patch.dp if patch.dp.present else base.dp,
        ep=patch.ep if patch.ep.present else base.ep,
        group_count=patch.group_count if patch.group_count.present else base.group_count,
        comm_group_size=patch.comm_group_size if patch.comm_group_size.present else base.comm_group_size,
        local_heads=patch.local_heads if patch.local_heads.present else base.local_heads,
        local_experts=patch.local_experts if patch.local_experts.present else base.local_experts,
        local_tp_width=patch.local_tp_width if patch.local_tp_width.present else base.local_tp_width,
        local_tp_partition=patch.local_tp_partition if patch.local_tp_partition.present else base.local_tp_partition,
        local_tp_stride=patch.local_tp_stride if patch.local_tp_stride.present else base.local_tp_stride,
        local_tp_template_rows=(
            patch.local_tp_template_rows if patch.local_tp_template_rows.present else base.local_tp_template_rows
        ),
        local_tp_degree=patch.local_tp_degree if patch.local_tp_degree.present else base.local_tp_degree,
        local_tp_axis=patch.local_tp_axis if patch.local_tp_axis.present else base.local_tp_axis,
        local_tp_stage=patch.local_tp_stage if patch.local_tp_stage.present else base.local_tp_stage,
        local_tp_applied=patch.local_tp_applied if patch.local_tp_applied.present else base.local_tp_applied,
        pcp=patch.pcp if patch.pcp.present else base.pcp,
        pcp_peer_rows=patch.pcp_peer_rows if patch.pcp_peer_rows.present else base.pcp_peer_rows,
        pcp_c2_ring_rows=patch.pcp_c2_ring_rows if patch.pcp_c2_ring_rows.present else base.pcp_c2_ring_rows,
        pcp_c2_send_rows=patch.pcp_c2_send_rows if patch.pcp_c2_send_rows.present else base.pcp_c2_send_rows,
        pcp_c2_ring_write_rows=(
            patch.pcp_c2_ring_write_rows if patch.pcp_c2_ring_write_rows.present else base.pcp_c2_ring_write_rows
        ),
        pcp_c2_genuine_ring_writes=(
            patch.pcp_c2_genuine_ring_writes
            if patch.pcp_c2_genuine_ring_writes.present
            else base.pcp_c2_genuine_ring_writes
        ),
        pcp_c2_peer_send_counts=(
            patch.pcp_c2_peer_send_counts if patch.pcp_c2_peer_send_counts else base.pcp_c2_peer_send_counts
        ),
        row_shard_tp=patch.row_shard_tp if patch.row_shard_tp.present else base.row_shard_tp,
        source_stage=patch.source_stage if patch.source_stage.present else base.source_stage,
        steps=patch.steps if patch.steps.present else base.steps,
        tp=patch.tp if patch.tp.present else base.tp,
        dcp_q_replicate=patch.dcp_q_replicate if patch.dcp_q_replicate.present else base.dcp_q_replicate,
        enable_pcp_o_proj_weight_sharding=(
            patch.enable_pcp_o_proj_weight_sharding
            if patch.enable_pcp_o_proj_weight_sharding.present
            else base.enable_pcp_o_proj_weight_sharding
        ),
        enable_shared_expert_dp=(
            patch.enable_shared_expert_dp if patch.enable_shared_expert_dp.present else base.enable_shared_expert_dp
        ),
        quantized_allreduce=patch.quantized_allreduce if patch.quantized_allreduce.present else base.quantized_allreduce,
        replicated=patch.replicated if patch.replicated.present else base.replicated,
        sp=patch.sp if patch.sp.present else base.sp,
        idle_pcp_hupdate=patch.idle_pcp_hupdate if patch.idle_pcp_hupdate.present else base.idle_pcp_hupdate,
        pcp_restore=patch.pcp_restore if patch.pcp_restore.present else base.pcp_restore,
        sequence_parallel=patch.sequence_parallel if patch.sequence_parallel.present else base.sequence_parallel,
        assembled_shape=patch.assembled_shape if patch.assembled_shape.present else base.assembled_shape,
        group_ranks=patch.group_ranks if patch.group_ranks else base.group_ranks,
        group_rows=patch.group_rows if patch.group_rows else base.group_rows,
        reverse_of_collective_parts=(
            patch.reverse_of_collective_parts
            if patch.reverse_of_collective_parts
            else base.reverse_of_collective_parts
        ),
    )


def _merge_ports(
    base: op_contracts.OpPortContract,
    patch: op_contracts.OpPortContract,
    *,
    clear_input_bindings: bool = False,
    clear_materialized: bool = False,
) -> op_contracts.OpPortContract:
    bindings = (
        EMPTY_SLOT
        if clear_input_bindings
        else (patch.input_bindings if patch.input_bindings.present else base.input_bindings)
    )
    mat = (
        EMPTY_SLOT
        if clear_materialized
        else (patch.materialized if patch.materialized.present else base.materialized)
    )
    return replace(
        base,
        input_bindings=bindings,
        kv_ports=patch.kv_ports if patch.kv_ports else base.kv_ports,
        control_edges=patch.control_edges if patch.control_edges.present else base.control_edges,
        primary_output=patch.primary_output if patch.primary_output.present else base.primary_output,
        materialized=mat,
        component_exit=patch.component_exit if patch.component_exit.present else base.component_exit,
        published_call_output=(
            patch.published_call_output if patch.published_call_output.present else base.published_call_output
        ),
        materialization=patch.materialization if patch.materialization.present else base.materialization,
        materialization_reason=(
            patch.materialization_reason if patch.materialization_reason.present else base.materialization_reason
        ),
        source_layout=patch.source_layout if patch.source_layout.present else base.source_layout,
        target_layout=patch.target_layout if patch.target_layout.present else base.target_layout,
        output_layout=patch.output_layout if patch.output_layout.present else base.output_layout,
        tensor_inputs=patch.tensor_inputs if patch.tensor_inputs else base.tensor_inputs,
        tensor_outputs=patch.tensor_outputs if patch.tensor_outputs else base.tensor_outputs,
        source_views=(*base.source_views, *patch.source_views) if patch.source_views else base.source_views,
        affine_realizations=(
            patch.affine_realizations if patch.affine_realizations else base.affine_realizations
        ),
    )


def _merge_logical_attrs(
    base: op_domain_contracts.LogicalOpAttributes,
    patch: op_domain_contracts.LogicalOpAttributes,
) -> op_domain_contracts.LogicalOpAttributes:
    return replace(
        base,
        hc_mult=patch.hc_mult if patch.hc_mult.present else base.hc_mult,
        hidden_size=patch.hidden_size if patch.hidden_size.present else base.hidden_size,
        num_tokens=patch.num_tokens if patch.num_tokens.present else base.num_tokens,
        root_storage_shape=patch.root_storage_shape if patch.root_storage_shape.present else base.root_storage_shape,
        vocab_size=patch.vocab_size if patch.vocab_size.present else base.vocab_size,
        dim=patch.dim if patch.dim.present else base.dim,
        elements=patch.elements if patch.elements.present else base.elements,
        linear_role=patch.linear_role if patch.linear_role.present else base.linear_role,
        projection_role=patch.projection_role if patch.projection_role.present else base.projection_role,
        materialization_reason=(
            patch.materialization_reason if patch.materialization_reason.present else base.materialization_reason
        ),
        native_kind=patch.native_kind if patch.native_kind.present else base.native_kind,
        program_kind=patch.program_kind if patch.program_kind.present else base.program_kind,
        norm_weight_offset=patch.norm_weight_offset if patch.norm_weight_offset.present else base.norm_weight_offset,
        norm_weight_dtype=patch.norm_weight_dtype if patch.norm_weight_dtype.present else base.norm_weight_dtype,
        weight_dtype=patch.weight_dtype if patch.weight_dtype.present else base.weight_dtype,
        kv_dtype=patch.kv_dtype if patch.kv_dtype.present else base.kv_dtype,
        fa_quant_mode=patch.fa_quant_mode if patch.fa_quant_mode.present else base.fa_quant_mode,
        speculative_role=patch.speculative_role if patch.speculative_role.present else base.speculative_role,
        abi=patch.abi if patch.abi.present else base.abi,
        source_views=(*base.source_views, *patch.source_views) if patch.source_views else base.source_views,
        state_obligation_planes=(
            patch.state_obligation_planes if patch.state_obligation_planes else base.state_obligation_planes
        ),
    )


def _merge_memory(
    base: op_execution_contracts.OpMemoryContract,
    patch: op_execution_contracts.OpMemoryContract,
) -> op_execution_contracts.OpMemoryContract:
    return replace(
        base,
        cache_row_bytes=patch.cache_row_bytes if patch.cache_row_bytes.present else base.cache_row_bytes,
        key_row_bytes=patch.key_row_bytes if patch.key_row_bytes.present else base.key_row_bytes,
        kv_row_bytes=patch.kv_row_bytes if patch.kv_row_bytes.present else base.kv_row_bytes,
        row_bytes=patch.row_bytes if patch.row_bytes.present else base.row_bytes,
        cache_source_residency=(
            patch.cache_source_residency if patch.cache_source_residency.present else base.cache_source_residency
        ),
        initial_residency=patch.initial_residency if patch.initial_residency.present else base.initial_residency,
        payload_kind=patch.payload_kind if patch.payload_kind.present else base.payload_kind,
        storage_mode=patch.storage_mode if patch.storage_mode.present else base.storage_mode,
        workspace=patch.workspace if patch.workspace.present else base.workspace,
        memory_accesses=patch.memory_accesses if patch.memory_accesses else base.memory_accesses,
    )


def _apply_node_contract_spec(node: SsaOpSpec, spec: SsaNodeContractSpec) -> SsaOpSpec:
    ex = node.execution
    low = _merge_lowering(
        ex.lowering,
        spec.lowering.value_or(op_execution_contracts.EMPTY_OP_LOWERING_CONTRACT),
        clear_native_implementation=spec.clear_native_implementation,
    )
    pw = (
        spec.pointwise_override.value
        if spec.pointwise_override.present
        else (_merge_pointwise(ex.pointwise, spec.pointwise.value) if spec.pointwise.present else ex.pointwise)
    )
    kernels = spec.kernels_override if spec.kernels_override.present else ex.kernels
    if spec.hyper_conn.present:
        k_base = kernels.value if kernels.present else op_extended_contracts.KernelExecutionDeclarations()
        kernels = Slot.of(replace(k_base, hyper_connection=spec.hyper_conn))
    memory = _merge_memory(ex.memory, spec.memory.value) if spec.memory.present else ex.memory
    transport = ex.transport
    if spec.transport.present:
        t_base = transport.value_or(op_extended_contracts.TransportExecutionDeclaration())
        t_patch = spec.transport.value
        transport = Slot.of(replace(
            t_base,
            moe_dispatch=t_patch.moe_dispatch if t_patch.moe_dispatch.present else t_base.moe_dispatch,
            mc2_phase=t_patch.mc2_phase if t_patch.mc2_phase.present else t_base.mc2_phase,
            mc2_contract=t_patch.mc2_contract if t_patch.mc2_contract.present else t_base.mc2_contract,
            collective=t_patch.collective if t_patch.collective.present else t_base.collective,
        ))
    ex = replace(
        ex,
        lowering=low,
        pointwise=pw,
        kernels=kernels,
        memory=memory,
        moe=spec.moe.value if spec.moe.present else ex.moe,
        token_work=spec.token_work.value if spec.token_work.present else ex.token_work,
        transport=transport,
    )
    ports = spec.ports_override.value if spec.ports_override.present else node.ports
    if spec.ports.present or spec.clear_input_bindings or spec.clear_materialized:
        ports = _merge_ports(
            ports,
            spec.ports.value_or(op_contracts.EMPTY_OP_PORT_CONTRACT),
            clear_input_bindings=spec.clear_input_bindings,
            clear_materialized=spec.clear_materialized,
        )
    if spec.physical_in_shape.present:
        in_layout = Slot.of(
            op_domain_contracts.TensorLayoutDeclaration(
                shape=spec.physical_in_shape, storage_shape=spec.physical_in_shape,
            ),
        )
        t_ins = (
            (replace(ports.tensor_inputs[0], shape=spec.physical_in_shape, layout=in_layout), *ports.tensor_inputs[1:])
            if ports.tensor_inputs else ports.tensor_inputs
        )
        ports = replace(ports, source_layout=in_layout, tensor_inputs=t_ins)
    if spec.physical_out_shape.present:
        out_layout = Slot.of(
            op_domain_contracts.TensorLayoutDeclaration(
                shape=spec.physical_out_shape, storage_shape=spec.physical_out_shape,
            ),
        )
        t_outs = (
            (replace(ports.tensor_outputs[0], shape=spec.physical_out_shape, layout=out_layout), *ports.tensor_outputs[1:])
            if ports.tensor_outputs else ports.tensor_outputs
        )
        ports = replace(ports, output_layout=out_layout, tensor_outputs=t_outs)
    quant = (
        spec.quant_override.value
        if spec.quant_override.present
        else (_merge_quant(node.quant, spec.quant.value) if spec.quant.present else node.quant)
    )
    sharding = (
        spec.sharding_override.value
        if spec.sharding_override.present
        else (_merge_sharding(node.sharding, spec.sharding.value) if spec.sharding.present else node.sharding)
    )
    outputs = spec.outputs_override if spec.outputs_override else node.logical_outputs
    if spec.extra_outputs:
        seen = {s.name for s in outputs}
        outputs = (*outputs, *(s for s in spec.extra_outputs if s.name not in seen))
    inputs: tuple[TensorSpec, ...] = (
        spec.logical_inputs_override
        if spec.logical_inputs_override
        else (() if spec.clear_inputs else node.logical_inputs)
    )
    deps: tuple[str, ...] = (
        spec.data_deps_override.value
        if spec.data_deps_override.present
        else (() if (spec.clear_inputs or spec.clear_data_deps) else node.data_deps)
    )
    prods: tuple[tuple[int, str, str], ...] = () if spec.clear_inputs else node.input_producers
    if spec.extra_inputs:
        in_l, dep_l, prod_l = list(inputs), list(deps), list(prods)
        for in_spec, src_id, src_port in spec.extra_inputs:
            prod_l.append((len(in_l), src_id, src_port))
            in_l.append(in_spec)
            if src_id and src_id not in dep_l:
                dep_l.append(src_id)
        inputs, deps, prods = tuple(in_l), tuple(dep_l), tuple(prod_l)
    sem = spec.semantics if spec.semantics.present else node.semantics
    if spec.clear_gamma_offset and sem.present and isinstance(sem.value, NormPointwiseSemantics):
        sem = Slot.of(replace(sem.value, gamma_offset=0.0))
    attrs = _merge_logical_attrs(node.logical_attrs, spec.logical_attrs.value) if spec.logical_attrs.present else node.logical_attrs
    pw_patch = (
        spec.pointwise_override.value
        if spec.pointwise_override.present
        else (spec.pointwise.value if spec.pointwise.present else None)
    )
    q_patch = (
        spec.quant_override.value
        if spec.quant_override.present
        else (spec.quant.value if spec.quant.present else None)
    )
    low_nk = spec.lowering.value.native_kind if spec.lowering.present else EMPTY_SLOT
    if (
        low_nk.present
        or (pw_patch is not None and (pw_patch.hidden_size.present or pw_patch.hc_mult.present or pw_patch.norm_weight_offset.present))
        or (q_patch is not None and q_patch.norm_weight_dtype.present)
    ):
        attrs = replace(
            attrs,
            native_kind=low_nk if low_nk.present else attrs.native_kind,
            hidden_size=pw_patch.hidden_size if (pw_patch is not None and pw_patch.hidden_size.present) else attrs.hidden_size,
            hc_mult=pw_patch.hc_mult if (pw_patch is not None and pw_patch.hc_mult.present) else attrs.hc_mult,
            norm_weight_offset=(
                pw_patch.norm_weight_offset
                if (pw_patch is not None and pw_patch.norm_weight_offset.present)
                else attrs.norm_weight_offset
            ),
            norm_weight_dtype=(
                q_patch.norm_weight_dtype
                if (q_patch is not None and q_patch.norm_weight_dtype.present)
                else attrs.norm_weight_dtype
            ),
        )
    return replace(
        node,
        semantic_kind=spec.semantic_kind.value if spec.semantic_kind.present else node.semantic_kind,
        logical_inputs=inputs,
        logical_outputs=outputs,
        data_deps=deps,
        input_producers=prods,
        ports=ports,
        quant=quant,
        sharding=sharding,
        logical_attrs=attrs,
        execution=ex,
        semantics=sem,
        source_boundary=spec.source_boundary.value if spec.source_boundary.present else node.source_boundary,
        capture=spec.capture if spec.capture.present else node.capture,
        padding_plan=spec.padding_plan if spec.padding_plan.present else node.padding_plan,
        state_aliases=(*node.state_aliases, *spec.state_aliases) if spec.state_aliases else node.state_aliases,
        is_component_exit=spec.is_component_exit.value if spec.is_component_exit.present else node.is_component_exit,
    )


class LogicalGraphBuilder:
    """First-class SSA LogicalOpNode graph builder with automatic view realization."""

    def __init__(
        self, *, prefix: str = "", layer_idx: int = 0, role: LogicalRole = "decode",
        stage: int = 0, requests: tuple[str, ...] = (), replica: int = 0,
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
        read_barriers: tuple[tuple[TensorValue, NodeId], ...] = (),
    ) -> None:
        self._read_barriers = read_barriers
        self._prefix, self._layer_idx, self._role, self._stage, self._requests = prefix, layer_idx, role, stage, requests
        self._replica = replica
        self._records: list[_PrimitiveCall] = []
        self._node_index: dict[str, int] = {}
        self._contract_specs: dict[str, list[SsaNodeContractSpec]] = {}
        self._view_temporaries: dict[TensorValue, str] = {}
        self._state_tracker = SsaStateTracker()
        self._capture_stack = CaptureIntentStack(capture_intent)
        self._counter = 0

    @property
    def nodes(self) -> tuple[LogicalOpNode, ...]:
        return self.emit_logical_nodes()

    def realizations_for(self, op_id: NodeId) -> tuple[AffinePortRealization, ...]:
        if op_id.value not in self._node_index:
            raise ModelingError(f"ssa_node_not_found:{op_id.value}")
        return self._records[self._node_index[op_id.value]].realizations

    def _lookup_temp(self, val: TensorValue, override: str = "") -> str:
        if override:
            return override
        if val in self._view_temporaries:
            return self._view_temporaries[val]
        return ""

    def _next_op_id(self, name: str, default_stem: str, recipe: str = "") -> tuple[NodeId, str]:
        stem = name if name else f"{default_stem}_{self._counter}"
        self._counter += 1
        full = f"{self._prefix}.{stem}" if self._prefix else stem
        if full in self._node_index:
            raise ModelingError(f"duplicate_ssa_op_id:{full}")
        return NodeId(full), (recipe if recipe else stem)

    def _emit_node(
        self, *, op_id: NodeId, semantic_kind: OpFamilyId, quant_role: op_enums.QuantRole,
        named_inputs: tuple[tuple[PortName, TensorValue], ...], inferred: tuple[InferredTensor, ...],
        params: Slot[SsaPrimitiveParams], recipe: str = "", semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
        logical_attrs: op_domain_contracts.LogicalOpAttributes = op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES,
        accepts_strided: bool = False, explicit_realizations: tuple[AffinePortRealization, ...] = (),
        shared_temporaries: Mapping[PortName, str] | None = None,
        extra_deps: Sequence[NodeId] = (), control_deps: Sequence[NodeId] = (),
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        port_geometries: Sequence[PortFourLayerGeometry] = (),
        state_aliases: Sequence[StateAliasSpec] = (),
        state_transactions: Sequence[StateTransactionOp] = (),
        cross_stream_events: Sequence[CrossStreamEventSpec] = (),
        padding_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT,
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        explicit_ports = {item.port_name for item in explicit_realizations}
        producers_by_out: dict[str, set[str]] = {}
        for _, val in named_inputs:
            if val.producer:
                producers_by_out.setdefault(str(val.output), set()).add(val.producer)
        resolved_inputs, realizations = list[tuple[PortName, TensorValue]](), list(explicit_realizations)
        for port_name, val in named_inputs:
            temp = self._lookup_temp(val, shared_temporaries[port_name] if shared_temporaries is not None and port_name in shared_temporaries else "")
            needs_real = _is_affine_view(val) and not accepts_strided and val.layout.elements > 0 and port_name.value not in explicit_ports
            if needs_real and val.producer and len(producers_by_out[str(val.output)]) > 1:
                stem = op_id.value[len(self._prefix) + 1:] if self._prefix and op_id.value.startswith(f"{self._prefix}.") else op_id.value
                resolved_inputs.append((port_name, self.materialize_view(val, name=f"{stem}.{port_name.value}_view", shared_temporary=temp)))
            else:
                resolved_inputs.append((port_name, val))
                if needs_real:
                    realizations.append(build_affine_realization(val, port_name, accepts_strided=False, shared_temporary=temp))

        data_deps, ctrl_deps, input_producers, logical_inputs, source_views = [], [], [], [], []
        for index, (port_name, val) in enumerate(resolved_inputs):
            val_dtype = val.dtype
            logical_inputs.append(TensorSpec(str(val.output) if val.producer else port_name.value, val.layout.shape, val_dtype, _logical_bytes(val.layout.shape, val_dtype)))
            if val.producer:
                if val.producer not in data_deps:
                    data_deps.append(val.producer)
                if val.binding != "external":
                    input_producers.append((index, val.producer, str(val.output)))
            if _is_affine_view(val):
                source_views.append(_tensor_geometry(port_name, val))
        for dep in extra_deps:
            if dep.value and dep.value not in data_deps:
                data_deps.append(dep.value)
        for dep in control_deps:
            if dep.value and dep.value not in ctrl_deps:
                ctrl_deps.append(dep.value)
        # An affine view reads the same producer port as its base. The
        # dependency belongs on the first real read, including a Slice.
        for source, barrier in self._read_barriers:
            if barrier.value not in ctrl_deps and any(
                v.producer == source.producer and v.output == source.output for _, v in resolved_inputs
            ):
                ctrl_deps.append(barrier.value)
        logical_outputs = tuple(TensorSpec(o.port.value, o.shape, o.dtype, o.logical_bytes) for o in inferred)
        geom_list = list(port_geometries)
        bound_out_ports = {g.port.value for g in geom_list if g.direction == "output"}
        for o in inferred:
            if o.four_layer_geometry.present and o.port.value not in bound_out_ports:
                geom_list.append(PortFourLayerGeometry(o.port, "output", o.four_layer_geometry.value))
        eff_padding = padding_plan if padding_plan.present else (inferred[0].padding_plan if inferred else EMPTY_SLOT)
        eff_intent = capture_intent if capture_intent.present else self._capture_stack.current
        attrs = replace(logical_attrs, source_views=(*logical_attrs.source_views, *source_views)) if source_views else logical_attrs
        spec = SsaOpSpec(
            op_id.value, op_enums.parse_kernel_family(semantic_kind.value), self._role,
            tuple(logical_inputs), logical_outputs, tuple(data_deps), tuple(ctrl_deps), quant_role,
            semantics=semantics, input_producers=tuple(input_producers), logical_attrs=attrs,
            stream=stream, capture=capture, port_geometries=tuple(geom_list),
            state_aliases=tuple(state_aliases), padding_plan=eff_padding,
        )
        outputs = tuple(TensorValue(op_id.value, o.dtype, o.layout, o.port.value, layout_kind="ND" if o.layout.is_contiguous else "strided") for o in inferred)
        self._node_index[op_id.value] = len(self._records)
        self._records.append(_PrimitiveCall(
            spec, params, tuple(resolved_inputs), outputs, tuple(realizations), recipe,
            tuple(state_transactions), tuple(cross_stream_events), eff_intent,
        ))
        return outputs

    def input(
        self, name: str, shape: Sequence[int], dtype: DTypeCode, *, producer: NodeId | None = None,
        port: PortName = _DEFAULT_OUTPUT_PORT, layout: TensorLayout | None = None,
        layout_kind: Literal["strided", "nz", "fractal", "ND", "TND", "PA_NZ"] = "ND",
        binding: Literal["static", "symbolic", "event", "external"] = "external",
    ) -> TensorValue:
        dims = tuple(shape)
        if any(type(d) is not int or d < 0 for d in dims):
            raise ModelingError(f"ssa_input_invalid_shape:{name}:{dims}")
        eff_layout = TensorLayout.contiguous(dims) if layout is None else _validate_storage_layout(layout, dims, tag=f"ssa_input:{name}")
        eff_binding: Literal["static", "symbolic", "event", "external"] = "static" if producer is not None and binding == "external" else binding
        return TensorValue(producer.value if producer is not None else "", dtype, eff_layout, port.value, layout_kind=layout_kind, binding=eff_binding, binding_name=name if eff_binding != "static" else "")

    def matmul(
        self, x: TensorValue, *, weight_shape: tuple[int, int], transpose_b: bool = True,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, accum_dtype: DTypeCode = DTypeCode.FP32,
        has_bias: bool = False, semantic_n: Slot[int] = EMPTY_SLOT, tile_alignment: int = 1,
        port_geometries: Sequence[PortFourLayerGeometry] = (), control_deps: Sequence[NodeId] = (),
        name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT, router: bool = False,
        weight: Slot[TensorValue] = EMPTY_SLOT,
    ) -> TensorValue:
        inputs: tuple[tuple[PortName, TensorValue], ...] = ((PortName("x"), x),)
        if weight.present:
            w = weight.value
            if w.layout.shape != weight_shape or w.dtype != weight_dtype.value_or(x.dtype):
                raise ModelingError(f"ssa_matmul_weight_mismatch:{w.layout.shape}:{w.dtype}:{weight_shape}")
            inputs += ((PortName("weight"), w),)
        params = MatmulParams(weight_shape, transpose_b, output_dtype, weight_dtype, compute_dtype, accum_dtype, has_bias, semantic_n, tile_alignment)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "matmul", recipe)
        semantics, attrs = _matmul_node_spec(x, params, inferred[0])
        family = OpFamilyId("router" if router else "gemm")
        if router:
            attrs = replace(attrs, program_kind=Slot.of("matmul"), linear_role=Slot.of(OpFamilyId("moe.router")))
        value, = self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="linear",
            named_inputs=inputs, inferred=inferred, params=Slot.of(params),
            semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided,
            shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None,
            control_deps=control_deps, stream=stream, capture=capture,
            port_geometries=port_geometries, capture_intent=capture_intent,
        )
        if router:
            self.configure_node(value, SsaNodeContractSpec(
                lowering=Slot.of(op_execution_contracts.OpLoweringContract(semantic_family=Slot.of(family))),
                quant=Slot.of(op_contracts.OpQuantContract(linear_method=Slot.of("dense"), weight_layout=Slot.of("ND"))),
            ))
        return value

    def grouped_matmul(
        self, x: TensorValue, *, weight_shape: tuple[int, int, int], group_rows: Sequence[int] = (),
        transpose_b: bool = False, capacity_rows: Slot[int] = EMPTY_SLOT,
        weight_storage_shape: Slot[tuple[int, ...]] = EMPTY_SLOT, weight_layout: op_enums.TensorLayout = "NZ",
        group_list_encoding: Literal["none", "cumsum", "count", "key_value"] = "count",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, accum_dtype: DTypeCode = DTypeCode.FP32,
        has_bias: bool = False, epilogue: Slot[op_domain_contracts.MatrixEpilogueContract] = EMPTY_SLOT,
        mx_quant: Slot[leaf_specs.MxQuantEpilogueParams] = EMPTY_SLOT, tile_alignment: int = 1,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), port_geometries: Sequence[PortFourLayerGeometry] = (),
        control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, shared_temporary: str = "", stream: str = "",
        capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> TensorValue:
        params = GroupedMatmulParams(weight_shape, tuple(group_rows), transpose_b, capacity_rows, weight_storage_shape, weight_layout, group_list_encoding, output_dtype, weight_dtype, compute_dtype, accum_dtype, has_bias, epilogue, mx_quant, tile_alignment)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "grouped_matmul", recipe)
        semantics, attrs = _grouped_matmul_node_spec(x, params, inferred[0])
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("grouped_gemm"), quant_role="grouped_gemm", named_inputs=((PortName("x"), x), *tuple(extra_inputs)), inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None, control_deps=control_deps, stream=stream, capture=capture, port_geometries=port_geometries, capture_intent=capture_intent)[0]

    def split_matrix(
        self, x: TensorValue, *, weight_shape: tuple[int, int] | tuple[int, int, int],
        axis: Literal["row", "col"], cut: int,
        group_rows_parts: tuple[tuple[int, ...], tuple[int, ...]] = ((), ()),
        transpose_b: bool = True, tile_alignment: int = _DEFAULT_MATRIX_SPLIT_ALIGNMENT,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, accum_dtype: DTypeCode = DTypeCode.FP32,
        has_bias: bool = False, name: str = "", overlap_suffix: str = "_overlap", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, TensorValue]:
        if type(cut) is not int or cut <= 0:
            raise ModelingError(f"ssa_split_matrix_invalid_cut:{cut}")
        base_name = name if name else f"split_matrix_{self._counter}"
        second_name = f"{base_name}{overlap_suffix}"
        def _gmm(inp: TensorValue, ws: tuple[int, int, int], groups: tuple[int, ...], op_name: str) -> TensorValue:
            return self.grouped_matmul(inp, weight_shape=ws, group_rows=groups, transpose_b=transpose_b, output_dtype=output_dtype, weight_dtype=weight_dtype, compute_dtype=compute_dtype, accum_dtype=accum_dtype, has_bias=has_bias, tile_alignment=tile_alignment, name=op_name, recipe=recipe, accepts_strided=accepts_strided, stream=stream, capture=capture)

        def _mm(inp: TensorValue, ws: tuple[int, int], op_name: str) -> TensorValue:
            return self.matmul(inp, weight_shape=ws, transpose_b=transpose_b, output_dtype=output_dtype, weight_dtype=weight_dtype, compute_dtype=compute_dtype, accum_dtype=accum_dtype, has_bias=has_bias, tile_alignment=tile_alignment, name=op_name, recipe=recipe, accepts_strided=accepts_strided, stream=stream, capture=capture)

        if axis == "row":
            if len(x.layout.shape) < 2 or cut >= x.layout.shape[0]:
                raise ModelingError(f"ssa_split_matrix_row_cut_oob:cut={cut}:rows={x.layout.shape[0] if x.layout.shape else 0}")
            x0, x1 = self.narrow(x, axis=0, start=0, length=cut), self.narrow(x, axis=0, start=cut, length=x.layout.shape[0] - cut)
            if len(weight_shape) == 3:
                g0, g1 = group_rows_parts
                return _gmm(x0, weight_shape, g0, base_name), _gmm(x1, weight_shape, g1, second_name)
            return _mm(x0, weight_shape, base_name), _mm(x1, weight_shape, second_name)
        if len(weight_shape) == 3:
            e_dim, w1, w2 = weight_shape
            n_dim, k_dim = (w1, w2) if transpose_b else (w2, w1)
            if cut >= n_dim:
                raise ModelingError(f"ssa_split_matrix_col_cut_oob:cut={cut}:n={n_dim}")
            rem = n_dim - cut
            ws0: tuple[int, int, int] = (e_dim, cut, k_dim) if transpose_b else (e_dim, k_dim, cut)
            ws1: tuple[int, int, int] = (e_dim, rem, k_dim) if transpose_b else (e_dim, k_dim, rem)
            g0, g1 = group_rows_parts
            return _gmm(x, ws0, g0, base_name), _gmm(x, ws1, g1, second_name)
        w0, w1 = weight_shape
        n_dim, k_dim = (w0, w1) if transpose_b else (w1, w0)
        if cut >= n_dim:
            raise ModelingError(f"ssa_split_matrix_col_cut_oob:cut={cut}:n={n_dim}")
        rem = n_dim - cut
        m_ws0: tuple[int, int] = (cut, k_dim) if transpose_b else (k_dim, cut)
        m_ws1: tuple[int, int] = (rem, k_dim) if transpose_b else (k_dim, rem)
        return _mm(x, m_ws0, base_name), _mm(x, m_ws1, second_name)

    def collective(
        self, x: TensorValue, *, kind: SsaCollectiveKind, axis: MeshAxisName, group_size: int, dim: int = 0,
        ordered_group_ranks: tuple[int, ...] = (), received_extent: Slot[int] = EMPTY_SLOT,
        padded_extent: Slot[int] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT, pad_policy: SsaCollectivePadPolicy = "forbid",
        valid_extent: Slot[int] = EMPTY_SLOT, padding_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT,
        port_geometries: Sequence[PortFourLayerGeometry] = (), control_deps: Sequence[NodeId] = (),
        name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> TensorValue:
        params = CollectiveParams(kind, axis, group_size, dim, ordered_group_ranks, received_extent, padded_extent, output_layout, sharding_spec, pad_policy, valid_extent, padding_plan)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        semantics = op_semantics.CollectiveSemantics(collective_kind=kind, comm_domain=axis, ordered_group_ranks=ordered_group_ranks)
        attrs = op_domain_contracts.LogicalOpAttributes(group_axis=Slot.of(AxisName(axis)), world_size=Slot.of(group_size), dim=Slot.of(dim), comm_dtype=Slot.of(inferred[0].dtype))
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="collective", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None, control_deps=control_deps, stream=stream, capture=capture, port_geometries=port_geometries, capture_intent=capture_intent)[0]

    @overload
    def attention(self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *, kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, return_lse: Literal[False] = False, kv_layout: op_enums.TensorLayout = "ND", output_layout: Slot[TensorLayout] = EMPTY_SLOT, attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT, attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT, semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT, global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT, physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT, lse_dtype: DTypeCode = DTypeCode.FP32, extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), port_geometries: Sequence[PortFourLayerGeometry] = (), control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> TensorValue: ...

    @overload
    def attention(self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *, kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, return_lse: Literal[True], kv_layout: op_enums.TensorLayout = "ND", output_layout: Slot[TensorLayout] = EMPTY_SLOT, attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT, attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT, semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT, global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT, physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT, lse_dtype: DTypeCode = DTypeCode.FP32, extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), port_geometries: Sequence[PortFourLayerGeometry] = (), control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> tuple[TensorValue, TensorValue]: ...

    @overload
    def attention(self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *, kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, return_lse: bool, kv_layout: op_enums.TensorLayout = "ND", output_layout: Slot[TensorLayout] = EMPTY_SLOT, attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT, attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT, semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT, global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT, physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT, lse_dtype: DTypeCode = DTypeCode.FP32, extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), port_geometries: Sequence[PortFourLayerGeometry] = (), control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> TensorValue | tuple[TensorValue, TensorValue]: ...

    def attention(
        self, query: TensorValue, key: TensorValue | None = None, value: TensorValue | None = None, *,
        kind: SsaAttentionKind = "attention", v_head_dim: int = 0, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        return_lse: bool = False, kv_layout: op_enums.TensorLayout = "ND", output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        attention_spec: Slot[leaf_specs.AttentionKernelSpec] = EMPTY_SLOT, attention_contract: Slot[op_execution_contracts.NativeAttentionContract] = EMPTY_SLOT,
        semantics: Slot[op_semantics.AttentionSemantics] = EMPTY_SLOT, global_kv_rows: Slot[int] = EMPTY_SLOT, physical_query_rows: Slot[int] = EMPTY_SLOT,
        physical_heads: Slot[int] = EMPTY_SLOT, physical_kv_rows: Slot[int] = EMPTY_SLOT, lse_dtype: DTypeCode = DTypeCode.FP32,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), port_geometries: Sequence[PortFourLayerGeometry] = (), control_deps: Sequence[NodeId] = (),
        name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "",
        capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        params = AttentionParams(
            kind, v_head_dim, output_dtype, return_lse, kv_layout, output_layout,
            attention_spec, attention_contract, semantics, global_kv_rows,
            physical_query_rows, physical_heads, physical_kv_rows, lse_dtype,
        )
        outputs = self._emit_attention(
            query, key, value, params, extra_inputs=extra_inputs, port_geometries=port_geometries,
            control_deps=control_deps, name=name, recipe=recipe, accepts_strided=accepts_strided,
            stream=stream, capture=capture, capture_intent=capture_intent,
        )
        return (outputs[0], outputs[1]) if return_lse else outputs[0]

    def sparse_attention_partials(
        self, query: TensorValue, key: TensorValue, *, spec: leaf_specs.AttentionKernelSpec,
        extra_inputs: Sequence[tuple[PortName, TensorValue]], port_geometries: Sequence[PortFourLayerGeometry],
        control_deps: Sequence[NodeId], name: str, capture: Slot[op_contracts.PhysicalCaptureDeclaration],
    ) -> tuple[TensorValue, TensorValue, TensorValue]:
        """Expose sparse attention's separate maximum and exponential sum to the DCP pack."""
        shape = (spec.query_tokens, spec.num_q_heads)
        stats = tuple(
            op_domain_contracts.TensorGeometry(PortName(role), Slot.of(DTypeCode.FP32), Slot.of(shape))
            for role in ("softmax_max", "softmax_sum")
        )
        params = AttentionParams(
            kind="mla", v_head_dim=spec.v_head_dim, kv_layout=op_enums.parse_tensor_layout(spec.kv_layout),
            attention_spec=Slot.of(spec), extra_outputs=stats,
        )
        partial, maxima, totals = self._emit_attention(
            query, key, None, params, extra_inputs=extra_inputs, port_geometries=port_geometries,
            control_deps=control_deps, name=name, recipe="", accepts_strided=True,
            stream="", capture=capture, capture_intent=EMPTY_SLOT,
        )
        return partial, maxima, totals

    def _emit_attention(
        self, query: TensorValue, key: TensorValue | None, value: TensorValue | None, params: AttentionParams, *,
        extra_inputs: Sequence[tuple[PortName, TensorValue]], port_geometries: Sequence[PortFourLayerGeometry],
        control_deps: Sequence[NodeId], name: str, recipe: str, accepts_strided: bool, stream: str,
        capture: Slot[op_contracts.PhysicalCaptureDeclaration], capture_intent: Slot[CaptureIntentSpec],
    ) -> tuple[TensorValue, ...]:
        kind, semantics = params.kind, params.semantics
        pos_inputs: list[TensorValue] = [query]
        named_inputs: list[tuple[PortName, TensorValue]] = [(PortName("q"), query)]
        if key is not None:
            pos_inputs.append(key)
            named_inputs.append((PortName("k"), key))
        if value is not None:
            pos_inputs.append(value)
            named_inputs.append((PortName("v"), value))
        named_inputs.extend(extra_inputs)
        inferred = infer_outputs(tuple(pos_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        attrs = _attention_node_attrs(query, params)
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        outputs = self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="attention",
            named_inputs=tuple(named_inputs), inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, control_deps=control_deps, stream=stream,
            capture=capture, port_geometries=port_geometries, capture_intent=capture_intent,
        )
        return outputs

    @overload
    def sparse_indexer(self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer", spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: Literal[False] = False, values_dtype: DTypeCode = DTypeCode.FP32, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT, native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False, extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT) -> TensorValue: ...

    @overload
    def sparse_indexer(self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer", spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: Literal[True], values_dtype: DTypeCode = DTypeCode.FP32, output_ports: Slot[tuple[PortName, PortName]] = EMPTY_SLOT, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT, native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False, extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT) -> tuple[TensorValue, TensorValue]: ...

    @overload
    def sparse_indexer(self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer", spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: bool, values_dtype: DTypeCode = DTypeCode.FP32, output_ports: Slot[tuple[PortName, PortName]] = EMPTY_SLOT, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT, native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False, extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT) -> TensorValue | tuple[TensorValue, TensorValue]: ...

    def sparse_indexer(
        self, query: TensorValue, key: TensorValue | None = None, *, kind: SsaIndexerKind = "indexer",
        spec: leaf_specs.SparseIndexerKernelSpec, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, return_values: bool = False,
        values_dtype: DTypeCode = DTypeCode.FP32, semantics: Slot[op_semantics.SparseIndexerSemantics] = EMPTY_SLOT,
        output_ports: Slot[tuple[PortName, PortName]] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, msa_head_major: bool = False,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        params = SparseIndexerParams(
            kind, spec, output_dtype, output_layout, return_values, values_dtype, semantics,
            native_call, msa_head_major, output_ports,
        )
        named_inputs: list[tuple[PortName, TensorValue]] = [(PortName("q"), query)]
        pos_inputs: list[TensorValue] = [query]
        if key is not None:
            named_inputs.append((PortName("k"), key))
            pos_inputs.append(key)
        named_inputs.extend(extra_inputs)
        inferred = infer_outputs(tuple(pos_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        sem, attrs = _sparse_indexer_node_spec(params, self._layer_idx)
        outputs = self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="indexer", named_inputs=tuple(named_inputs), inferred=inferred, params=Slot.of(params), semantics=Slot.of(sem), logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture)
        return (outputs[0], outputs[1]) if return_values else outputs[0]

    def attention_metadata(
        self, inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]] = (), *,
        metadata_call: op_domain_contracts.NativeCallDeclaration, heads: int, head_dim: int,
        sel_topk: int = 0, sequences: Sequence[op_contracts.SequenceLengthPair] = (),
        schedule: Slot[op_enums.MetadataSchedule] = EMPTY_SLOT, region_csa: bool = False,
        batch_query_grid: bool = False, extra_deps: Sequence[NodeId] = (),
        name: str = "", recipe: str = "", stream: str = "",
        capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        named_inputs = tuple(inputs.items()) if isinstance(inputs, Mapping) else tuple(inputs)
        params = AttentionMetadataParams(metadata_call, heads, head_dim, sel_topk, tuple(sequences), schedule, region_csa, batch_query_grid)
        inferred = infer_outputs(tuple(v for _, v in named_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, "attention_metadata", recipe)
        attrs = _attention_metadata_attrs(metadata_call, heads, head_dim)
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("attention_metadata"), quant_role="attention_metadata", named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), logical_attrs=attrs, extra_deps=extra_deps, stream=stream, capture=capture)

    def cache_store(
        self, x: TensorValue, *, kind: SsaCacheStoreKind = "cache_store",
        cache_format: Slot[op_contracts.CacheRepresentation] = EMPTY_SLOT,
        cache_kind: Slot[op_enums.CacheKind] = EMPTY_SLOT, direct_cache_write: bool = False,
        kv_plane_count: Slot[int] = EMPTY_SLOT, kv_layout: op_enums.TensorLayout = "ND",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, row_bytes: Slot[int] = EMPTY_SLOT,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), port_geometries: Sequence[PortFourLayerGeometry] = (),
        state_aliases: Sequence[StateAliasSpec] = (), control_deps: Sequence[NodeId] = (),
        name: str = "", recipe: str = "", accepts_strided: bool = False, stream: str = "",
        capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> TensorValue:
        params = CacheStoreParams(kind, cache_format, cache_kind, direct_cache_write, kv_plane_count, kv_layout, output_dtype, row_bytes)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        attrs = op_domain_contracts.LogicalOpAttributes(cache_kind=cache_kind, kv_plane_count=kv_plane_count)
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="cache_store",
            named_inputs=((PortName("x"), x), *tuple(extra_inputs)), inferred=inferred, params=Slot.of(params),
            logical_attrs=attrs, accepts_strided=accepts_strided, control_deps=control_deps, stream=stream,
            capture=capture, port_geometries=port_geometries, state_aliases=state_aliases, capture_intent=capture_intent,
        )[0]

    def cache_store_multi(
        self, x: TensorValue, *, kind: SsaCacheStoreKind = "kv_compress",
        compressed_planes: Sequence[CompressedCachePlaneSpec] = (),
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        cache_format: Slot[op_contracts.CacheRepresentation] = EMPTY_SLOT, cache_kind: Slot[op_enums.CacheKind] = EMPTY_SLOT,
        direct_cache_write: bool = False, kv_plane_count: Slot[int] = EMPTY_SLOT, kv_layout: op_enums.TensorLayout = "ND",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, row_bytes: Slot[int] = EMPTY_SLOT,
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), port_geometries: Sequence[PortFourLayerGeometry] = (),
        state_aliases: Sequence[StateAliasSpec] = (), control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        params = CacheStoreParams(kind, cache_format, cache_kind, direct_cache_write, kv_plane_count, kv_layout, output_dtype, row_bytes, emit_output=True, compressed_planes=tuple(compressed_planes), extra_outputs=tuple(extra_outputs))
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        attrs = op_domain_contracts.LogicalOpAttributes(cache_kind=cache_kind, kv_plane_count=kv_plane_count)
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="cache_store",
            named_inputs=((PortName("x"), x), *tuple(extra_inputs)), inferred=inferred, params=Slot.of(params),
            logical_attrs=attrs, accepts_strided=accepts_strided, control_deps=control_deps, stream=stream,
            port_geometries=port_geometries, state_aliases=state_aliases, capture_intent=capture_intent,
        )

    def state_writeback(
        self, inputs: Sequence[tuple[PortName, TensorValue]], *, state_id: StateHandleId, alias_kind: StateAliasKind,
        kind: SsaCacheStoreKind = "cache_store", cache_kind: Slot[op_enums.CacheKind] = EMPTY_SLOT,
        backing_pool_id: Slot[BufferName] = EMPTY_SLOT, indexed_by_port: Slot[PortName] = EMPTY_SLOT,
        transaction_id: Slot[TransactionId] = EMPTY_SLOT, port_geometries: Sequence[PortFourLayerGeometry] = (),
        control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "", stream: str = "",
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> NodeId:
        """Emit a zero-output in-place state writeback; never self-certifies source obligations."""
        named = tuple(inputs)
        if not named:
            raise ModelingError("ssa_state_writeback_requires_input")
        alias = self._state_tracker.advance_inplace(state_id, alias_kind=alias_kind, backing_pool_id=backing_pool_id, indexed_by_port=indexed_by_port, transaction_id=transaction_id)
        params = CacheStoreParams(kind, cache_kind=cache_kind, direct_cache_write=True, emit_output=False)
        inferred = infer_outputs((named[0][1],), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        attrs = op_domain_contracts.LogicalOpAttributes(cache_kind=cache_kind, state=Slot.of(True))
        self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="cache_store", named_inputs=named, inferred=inferred, params=Slot.of(params), logical_attrs=attrs, control_deps=control_deps, stream=stream, port_geometries=port_geometries, state_aliases=(alias,), capture_intent=capture_intent)
        return op_id

    def moe_transport(
        self, x: TensorValue, *, kind: SsaMoeTransportKind, axis: MeshAxisName = "ep", world_size: int = 1,
        stage: Literal["dispatch", "combine", "fused_dispatch_ffn_combine"] = "dispatch",
        output_rows: Slot[int] = EMPTY_SLOT, capacity_rows: Slot[int] = EMPTY_SLOT,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        family: Slot[OpFamilyId] = EMPTY_SLOT, dispatch_spec: Slot[leaf_specs.MoeDispatchKernelSpec] = EMPTY_SLOT,
        megamoe_geometry: Slot[op_contracts.FusedExpertTransportGeometry] = EMPTY_SLOT,
        routing: Slot[leaf_linkage.RoutingRealizationContract] = EMPTY_SLOT,
        semantics: Slot[op_semantics.MoeRoutingSemantics | op_semantics.CollectiveSemantics] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), ungated: bool = False,
        mode_one: bool = False, name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        params = MoeTransportParams(
            kind, axis, world_size, stage, output_rows, capacity_rows, output_dtype, output_layout,
            family, dispatch_spec, megamoe_geometry, routing, semantics, tuple(extra_outputs), ungated, mode_one,
        )
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        eff_family = family.value if family.present else OpFamilyId("grouped_gemm" if kind == "megamoe" else kind)
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(
            group_axis=Slot.of(AxisName(axis)) if world_size > 1 else EMPTY_SLOT,
            world_size=Slot.of(world_size) if world_size > 1 else EMPTY_SLOT,
            comm_dtype=Slot.of(inferred[0].dtype),
        )
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=eff_family, quant_role="moe_transport",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture,
        )

    def moe_routing(
        self, x: TensorValue, *, kind: SsaMoeRoutingKind = "routing",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_width: Slot[int] = EMPTY_SLOT,
        single_block_launch: Slot[bool] = EMPTY_SLOT, routing_spec: Slot[leaf_specs.MoeRoutingKernelSpec] = EMPTY_SLOT,
        semantics: Slot[op_semantics.MoeRoutingSemantics] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        primary_output: PortName = _DEFAULT_OUTPUT_PORT,
    ) -> tuple[TensorValue, ...]:
        params = MoeRoutingParams(kind, output_dtype, output_width, single_block_launch, routing_spec, semantics, native_call, tuple(extra_outputs), primary_output)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind)
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="routing",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, stream=stream, capture=capture,
        )

    def recurrent(
        self, x: TensorValue, *, kind: SsaRecurrentKind = "recurrent_scan",
        recurrent_spec: Slot[leaf_specs.RecurrentKernelSpec] = EMPTY_SLOT,
        semantics: Slot[op_semantics.RecurrentSemantics] = EMPTY_SLOT,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        output_ports: Sequence[PortName] = (), family: Slot[OpFamilyId] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_inputs: Sequence[tuple[PortName, TensorValue]] = (),
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT,
        port_geometries: Sequence[PortFourLayerGeometry] = (), state_aliases: Sequence[StateAliasSpec] = (),
        control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "", accepts_strided: bool = False,
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        params = RecurrentParams(
            kind, recurrent_spec, semantics, output_dtype, output_layout,
            tuple(output_ports), family, tuple(extra_outputs), native_call,
        )
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        eff_family = family.value if family.present else OpFamilyId(kind)
        sem_slot: Slot[OpAlgebraicSemantics] = Slot.of(semantics.value) if semantics.present else EMPTY_SLOT
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind)
        named_inputs = ((PortName("x"), x), *tuple(extra_inputs))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=eff_family, quant_role="recurrent",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=sem_slot,
            logical_attrs=attrs, accepts_strided=accepts_strided, control_deps=control_deps, stream=stream,
            capture=capture, port_geometries=port_geometries, state_aliases=state_aliases, capture_intent=capture_intent,
        )

    def rotary(
        self, primary: TensorValue, secondary: TensorValue | None = None, *, mode: SsaRotaryMode = "apply_qk",
        rope_dim: int = 0, cos_dtype: Slot[DTypeCode] = EMPTY_SLOT, sin_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, extra_inputs: Sequence[tuple[PortName, TensorValue]] = (),
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (), port_geometries: Sequence[PortFourLayerGeometry] = (),
        control_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "", stream: str = "",
        capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        params = RotaryParams(mode, rope_dim, cos_dtype, sin_dtype, output_dtype, tuple(extra_outputs))
        pos_in = (primary, secondary) if secondary is not None else (primary,)
        first_port = PortName("positions") if mode == "sincos_table" else PortName("q")
        named: list[tuple[PortName, TensorValue]] = [(first_port, primary)]
        if secondary is not None:
            named.append((PortName("k"), secondary))
        named.extend(extra_inputs)
        inferred = infer_outputs(pos_in, params)
        op_id, resolved_recipe = self._next_op_id(name, "rotary", recipe)
        # A TND/TND pair with positions indexes one cached table. Rank-two
        # index keys, pre-gathered cos/sin and table generation use other ABIs.
        semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
        if (
            mode == "apply_qk" and secondary is not None
            and len(primary.layout.shape) == len(secondary.layout.shape) == 3
            and tuple(p.value for p, _ in extra_inputs) == ("positions",)
            and not output_dtype.present and not extra_outputs
        ):
            q, k = primary.layout.shape, secondary.layout.shape
            positions = extra_inputs[0][1]
            if (
                q[0] != k[0] or q[-1] != k[-1] or primary.dtype != secondary.dtype
                or not 0 < rope_dim <= q[-1] or rope_dim % 2 or positions.layout.shape != (q[0],)
                or positions.dtype != DTypeCode.INT64
            ):
                raise ModelingError(f"ssa_indexed_rotary_pair_geometry:{q}:{k}:{rope_dim}:{positions.layout.shape}")
            pair = (PortName("query"), PortName("key"))
            named = [*zip(pair, pos_in, strict=True), *extra_inputs]
            inferred = tuple(replace(out, port=port) for out, port in zip(inferred, pair, strict=True))
            semantics = Slot.of(op_semantics.RotaryPositionalSemantics("neox_1d", rope_dim, (), "cached_cos_sin_index"))
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("rotary"), quant_role="rotary",
            named_inputs=tuple(named), inferred=inferred, params=Slot.of(params), semantics=semantics,
            control_deps=control_deps, stream=stream, port_geometries=port_geometries, capture_intent=capture_intent,
        )

    def inplace_fill(
        self, target_shape: Sequence[int], dtype: DTypeCode, *, control_deps: Sequence[NodeId] = (),
        port_geometries: Sequence[PortFourLayerGeometry] = (), name: str = "", recipe: str = "",
        stream: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> NodeId:
        params = FillParams(tuple(target_shape), dtype, inplace=True)
        op_id, resolved_recipe = self._next_op_id(name, "fill", recipe)
        self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("fill"), quant_role="fill", named_inputs=(), inferred=infer_outputs((), params), params=Slot.of(params), control_deps=control_deps, stream=stream, port_geometries=port_geometries, capture_intent=capture_intent)
        return op_id

    def sync_barrier(
        self, *, barrier_role: op_enums.BarrierRole = "input_ready", control_deps: Sequence[NodeId] = (),
        name: str = "", recipe: str = "", stream: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
    ) -> NodeId:
        params = SyncBarrierParams(barrier_role)
        op_id, resolved_recipe = self._next_op_id(name, "barrier", recipe)
        self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("barrier"), quant_role="barrier", named_inputs=(), inferred=infer_outputs((), params), params=Slot.of(params), control_deps=control_deps, stream=stream, capture_intent=capture_intent)
        return op_id

    def declare_state(
        self, state_id: StateHandleId, plane: StateObligationPlane, *,
        initial_version: int = 0, native_layer_id: Slot[int] = EMPTY_SLOT,
    ) -> StateVersionRef:
        return self._state_tracker.declare(state_id, plane, initial_version=initial_version, native_layer_id=native_layer_id, replica=self._replica)

    def current_state(self, state_id: StateHandleId) -> StateVersionRef:
        return self._state_tracker.current(state_id)

    def advance_state_alias(
        self, state_id: StateHandleId, *, alias_kind: StateAliasKind,
        backing_pool_id: Slot[BufferName] = EMPTY_SLOT, indexed_by_port: Slot[PortName] = EMPTY_SLOT,
        transaction_id: Slot[TransactionId] = EMPTY_SLOT,
    ) -> StateAliasSpec:
        return self._state_tracker.advance_inplace(state_id, alias_kind=alias_kind, backing_pool_id=backing_pool_id, indexed_by_port=indexed_by_port, transaction_id=transaction_id)

    def _emit_state_tx(self, tx: StateTransactionOp, *, control_deps: Sequence[NodeId], name: str, stream: str, capture_intent: Slot[CaptureIntentSpec]) -> NodeId:
        params = StateTransactionParams(tx)
        op_id, resolved_recipe = self._next_op_id(name, f"state_tx_{tx.action}")
        self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("state_publish"), quant_role="state_publish", named_inputs=(), inferred=infer_outputs((), params), params=Slot.of(params), control_deps=control_deps, stream=stream, state_transactions=(tx,), capture_intent=capture_intent)
        return op_id

    def begin_state_transaction(self, transaction_id: TransactionId, state_id: StateHandleId, *, control_deps: Sequence[NodeId] = (), name: str = "", stream: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> NodeId:
        return self._emit_state_tx(self._state_tracker.begin_transaction(transaction_id, state_id), control_deps=control_deps, name=name, stream=stream, capture_intent=capture_intent)

    def commit_state_transaction(self, transaction_id: TransactionId, state_id: StateHandleId, *, accepted_tokens: Slot[int] = EMPTY_SLOT, control_deps: Sequence[NodeId] = (), name: str = "", stream: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> NodeId:
        return self._emit_state_tx(self._state_tracker.commit_transaction(transaction_id, state_id, accepted_tokens=accepted_tokens), control_deps=control_deps, name=name, stream=stream, capture_intent=capture_intent)

    def rollback_state_transaction(self, transaction_id: TransactionId, state_id: StateHandleId, *, accepted_tokens: Slot[int] = EMPTY_SLOT, control_deps: Sequence[NodeId] = (), name: str = "", stream: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> NodeId:
        return self._emit_state_tx(self._state_tracker.rollback_transaction(transaction_id, state_id, accepted_tokens=accepted_tokens), control_deps=control_deps, name=name, stream=stream, capture_intent=capture_intent)

    def record_event(self, event_id: EventId, *, stream_id: StreamId, peer_stream_id: Slot[StreamId] = EMPTY_SLOT, control_deps: Sequence[NodeId] = (), name: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> NodeId:
        ev = build_record_event_spec(event_id, stream_id, peer_stream_id=peer_stream_id, replica=self._replica)
        params = CrossStreamEventParams(ev)
        op_id, resolved_recipe = self._next_op_id(name, "record_event")
        self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("event"), quant_role="event", named_inputs=(), inferred=infer_outputs((), params), params=Slot.of(params), control_deps=control_deps, stream=stream_id.value, cross_stream_events=(ev,), capture_intent=capture_intent)
        return op_id

    def wait_event(self, event_id: EventId, *, stream_id: StreamId, peer_stream_id: Slot[StreamId] = EMPTY_SLOT, control_deps: Sequence[NodeId] = (), name: str = "", capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT) -> NodeId:
        ev = build_wait_event_spec(event_id, stream_id, peer_stream_id=peer_stream_id, replica=self._replica)
        params = CrossStreamEventParams(ev)
        op_id, resolved_recipe = self._next_op_id(name, "wait_event")
        self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("event"), quant_role="event", named_inputs=(), inferred=infer_outputs((), params), params=Slot.of(params), control_deps=control_deps, stream=stream_id.value, cross_stream_events=(ev,), capture_intent=capture_intent)
        return op_id

    def capture_region(self, capture_mode: CaptureIntentMode, *, capture_region_id: Slot[RegionId] = EMPTY_SLOT, allow_fallback_eager: bool = False) -> CaptureRegionScope:
        return self._capture_stack.region(capture_mode, capture_region_id=capture_region_id, allow_fallback_eager=allow_fallback_eager)

    def native_vector(
        self, inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]] = (), *,
        family: OpFamilyId = _ELEMENTWISE_FAMILY, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        output_layout: Slot[TensorLayout] = EMPTY_SLOT, reduce_axes: Sequence[int] = (),
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT,
        semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
        extra_outputs: Sequence[op_domain_contracts.TensorGeometry] = (),
        extra_deps: Sequence[NodeId] = (), name: str = "", recipe: str = "",
        accepts_strided: bool = False, shared_temporaries: Mapping[PortName, str] | None = None,
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        named_inputs = tuple(inputs.items()) if isinstance(inputs, Mapping) else tuple(inputs)
        params = NativeVectorParams(
            family, output_dtype, output_layout, tuple(reduce_axes), sharding_spec,
            native_call, semantics, tuple(extra_outputs),
        )
        inferred = infer_outputs(tuple(v for _, v in named_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, family.value, recipe)
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind) if nat_kind.present else op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES
        return self._emit_node(
            op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="vector",
            named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=semantics,
            logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries=shared_temporaries,
            extra_deps=extra_deps, stream=stream, capture=capture,
        )

    def dynamic_quant(self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.INT8, scale_dtype: DTypeCode = DTypeCode.FP32, group: int = 0, pack: int = 1, name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "") -> QuantPair:
        return self._emit_quant(x, DynamicQuantParams(dtype, scale_dtype, group, pack, mx_block=False), name=name, recipe=recipe, accepts_strided=accepts_strided, shared_temporary=shared_temporary)

    def dynamic_mx_quant(self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.FP8_E4M3, scale_dtype: DTypeCode = DTypeCode.FP8_E8M0, group: int = _DEFAULT_MX_GROUP_SIZE, pack: int = _DEFAULT_MX_SCALE_PACK, name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "") -> QuantPair:
        return self._emit_quant(x, DynamicQuantParams(dtype, scale_dtype, group, pack, mx_block=True), name=name, recipe=recipe, accepts_strided=accepts_strided, shared_temporary=shared_temporary)

    def quantized_gate(self, x: TensorValue, *, width: int, params: DynamicQuantParams, name: str) -> QuantPair:
        """Consume packed gate/up directly and publish only the quantized activation and its scale."""
        if not x.layout.shape or x.layout.shape[-1] != 2 * width:
            raise ModelingError(f"ssa_quantized_gate_width:{x.layout.shape}:{width}")
        outputs = infer_quant_outputs((*x.layout.shape[:-1], width), params)
        return self._emit_quant(x, params, name=name, recipe="", accepts_strided=False, shared_temporary="", outputs=outputs)

    def _emit_quant(
        self, x: TensorValue, params: DynamicQuantParams, *, name: str, recipe: str, accepts_strided: bool,
        shared_temporary: str, outputs: tuple[InferredTensor, ...] = (),
    ) -> QuantPair:
        inferred = outputs or infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "dynamic_mx_quant" if params.mx_block else "dynamic_quant", recipe)
        native = SymbolName("DynamicMxQuant" if params.mx_block else "DynamicQuant")
        payload, scales = self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("quantize"), quant_role="quantize", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), logical_attrs=op_domain_contracts.LogicalOpAttributes(native_kind=Slot.of(native)), accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None)
        return QuantPair(payload=payload, scale=scales)

    def norm(
        self, x: TensorValue, *, kind: SsaNormKind = "rmsnorm", residual: TensorValue | None = None,
        eps: Slot[float] = EMPTY_SLOT, gamma_offset: float = 0.0, has_weight: bool = True,
        has_norm_bias: bool = False, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, name: str = "",
        recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
        primary_output: PortName = _DEFAULT_OUTPUT_PORT,
        capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> NormResult:
        has_res = residual is not None
        params = NormParams(kind, has_res, eps, gamma_offset, has_weight, has_norm_bias, output_dtype, primary_output)
        inferred = infer_outputs((x, residual) if residual is not None else (x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        semantics = op_semantics.NormPointwiseSemantics(kind, eps, gamma_offset, has_weight, has_norm_bias, "pre_add_emit_both" if has_res else "none", "norm_before_gate" if kind == "gated_rmsnorm" else "none", Slot.of(_FP32_VARIANCE_TREE), op_semantics.ActivationScalarSpec("none"), EMPTY_SLOT)
        named_inputs: tuple[tuple[PortName, TensorValue], ...] = ((PortName("x"), x), (_RESIDUAL_PORT, residual)) if residual is not None else ((PortName("x"), x),)
        family = OpFamilyId("add_rmsnorm" if kind in {"add_rmsnorm", "add_rmsnorm_bias"} else "layernorm" if kind == "layernorm" else "rmsnorm")
        outputs = self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="norm", named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None, capture=capture)
        return NormResult(normed=outputs[0], residual=Slot.of(outputs[1]) if has_res else EMPTY_SLOT)

    def _alias_view(self, source: TensorValue, layout: TensorLayout, *, shared_temporary: str = "") -> TensorValue:
        origin = source.alias_of if source.alias_of else f"{source.producer or source.binding_name}:{source.output}"
        view = replace(source, layout=layout, layout_kind="ND" if layout.is_contiguous else "strided", alias_of=origin)
        if shared_temporary:
            self._view_temporaries[view] = shared_temporary
        return view

    def narrow(self, x: TensorValue, *, axis: int, start: int, length: int, shared_temporary: str = "") -> TensorValue:
        return self._alias_view(x, infer_outputs((x,), NarrowParams(axis, start, length))[0].layout, shared_temporary=shared_temporary)

    def permute(self, x: TensorValue, axes: Sequence[int], *, shared_temporary: str = "") -> TensorValue:
        return self._alias_view(x, infer_outputs((x,), PermuteParams(tuple(axes)))[0].layout, shared_temporary=shared_temporary)

    def partition_rows(self, x: TensorValue, plan: ExplicitPaddingPlan, *, name: str) -> TensorValue:
        """Expose one equal TP chunk of a right-padded leading dimension."""
        if (not x.layout.shape or plan.axis != 0 or plan.pad_before or not plan.local_padded_extent.present
                or x.layout.shape[0] != plan.valid_extent):
            raise ModelingError(f"ssa_partition_rows_invalid:{x.layout.shape}:{plan}")
        chunk = (plan.local_padded_extent.value, *x.layout.shape[1:])
        result = self.materialize_view(x, name=name, output_shape=chunk)
        self.configure_node(result, SsaNodeContractSpec(padding_plan=Slot.of(plan)))
        return result

    def materialize_view(self, x: TensorValue, *, name: str = "", recipe: str = "", required_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_shape: tuple[int, ...] | None = None, shared_temporary: str = "") -> TensorValue:
        dst_dtype, out_shape = required_dtype.value_or(x.dtype), x.layout.shape if output_shape is None else output_shape
        op_id, resolved_recipe = self._next_op_id(name, "materialize", recipe)
        in_port, temp = PortName(str(x.output)) if x.producer else _VIEW_PORT, self._lookup_temp(x, shared_temporary)
        explicit = (build_affine_realization(x, in_port, required_dtype=Slot.of(dst_dtype), accepts_strided=False, shared_temporary=temp),) if x.layout.elements > 0 else ()
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("view"), quant_role="view", named_inputs=((in_port, x),), inferred=(InferredTensor(_DEFAULT_OUTPUT_PORT, dst_dtype, TensorLayout.contiguous(out_shape)),), params=EMPTY_SLOT, logical_attrs=op_domain_contracts.LogicalOpAttributes(view=Slot.of(True)), explicit_realizations=explicit)[0]

    def reshape(self, x: TensorValue, shape: Sequence[int], *, name: str = "", recipe: str = "", shared_temporary: str = "") -> TensorValue:
        target_shape = tuple(shape)
        inferred = infer_outputs((x,), ReshapeParams(target_shape))[0]
        if not inferred.requires_materialization:
            return self._alias_view(x, inferred.layout, shared_temporary=shared_temporary)
        return self.materialize_view(x, name=name, recipe=recipe, output_shape=target_shape, shared_temporary=shared_temporary)

    def vector_ssa_multi(
        self, terms: Sequence[VectorTermBinding], inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]],
        output_bindings: Sequence[tuple[PortName, PortName]] = (), *, independent_rows: int = 0, name: str = "",
        recipe: str = "", accepts_strided: bool = False, family: OpFamilyId = _ELEMENTWISE_FAMILY,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT, extra_deps: Sequence[NodeId] = (),
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        shared_temporaries: Mapping[PortName, str] | None = None,
    ) -> tuple[TensorValue, ...]:
        named_inputs = tuple(inputs.items()) if isinstance(inputs, Mapping) else tuple(inputs)
        params = VectorSsaParams(tuple(terms), tuple(p for p, _ in named_inputs), tuple(output_bindings), independent_rows, situ, native_call, compute_dtype, output_layout, sharding_spec)
        semantics = _build_vector_semantics(tuple(val for _, val in named_inputs), params)
        inferred = _infer_vector(tuple(val for _, val in named_inputs), params)
        op_id, resolved_recipe = self._next_op_id(name, "vector_ssa", recipe)
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind) if nat_kind.present else op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="vector", named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries=shared_temporaries, extra_deps=extra_deps, stream=stream, capture=capture)

    def vector_ssa(
        self, terms: Sequence[VectorTermBinding], inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]],
        *, output_bindings: Sequence[tuple[PortName, PortName]] = (), independent_rows: int = 0, name: str = "",
        recipe: str = "", accepts_strided: bool = False, family: OpFamilyId = _ELEMENTWISE_FAMILY,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_layout: Slot[TensorLayout] = EMPTY_SLOT,
        sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT, extra_deps: Sequence[NodeId] = (),
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        shared_temporaries: Mapping[PortName, str] | None = None,
    ) -> TensorValue:
        outputs = self.vector_ssa_multi(terms, inputs, output_bindings, independent_rows=independent_rows, name=name, recipe=recipe, accepts_strided=accepts_strided, family=family, native_call=native_call, situ=situ, compute_dtype=compute_dtype, output_layout=output_layout, sharding_spec=sharding_spec, extra_deps=extra_deps, stream=stream, capture=capture, shared_temporaries=shared_temporaries)
        if len(outputs) != 1:
            raise ModelingError(f"ssa_vector_expected_single_output:{len(outputs)}")
        return outputs[0]

    def mark_component_exit(self, value: TensorValue, *, published_port: PortName | None = None) -> None:
        if value.producer not in self._node_index:
            raise ModelingError(f"ssa_exit_producer_not_found:{value.producer}")
        idx = self._node_index[value.producer]
        rec = self._records[idx]
        pub = Slot.of(published_port.value) if published_port is not None else rec.spec.published_call_output_port
        self._records[idx] = replace(rec, spec=replace(rec.spec, is_component_exit=True, published_call_output_port=pub))

    def add_control_dep(self, target: TensorValue | NodeId, predecessor: TensorValue | NodeId) -> None:
        target_id = target.value if isinstance(target, NodeId) else target.producer
        if target_id not in self._node_index:
            raise ModelingError(f"ssa_control_target_not_found:{target_id}")
        pred_id = predecessor.value if isinstance(predecessor, NodeId) else predecessor.producer
        if not pred_id:
            raise ModelingError("ssa_control_predecessor_missing")
        idx = self._node_index[target_id]
        rec = self._records[idx]
        if pred_id not in rec.spec.control_deps:
            self._records[idx] = replace(rec, spec=replace(rec.spec, control_deps=(*rec.spec.control_deps, pred_id)))

    def configure_node(self, target: TensorValue | NodeId, spec: SsaNodeContractSpec) -> None:
        """Register a typed contract overlay applied when ``emit_logical_nodes`` builds ``target``."""
        target_id = target.value if isinstance(target, NodeId) else target.producer
        if target_id not in self._node_index:
            raise ModelingError(f"ssa_configure_target_not_found:{target_id}")
        self._contract_specs.setdefault(target_id, []).append(spec)

    def emit_logical_nodes(
        self, *, stage: int | None = None, requests: tuple[str, ...] | None = None,
        phase: SsaBridgePhase | None = None, layer_idx: int | None = None, stream: str = "", start: int = 0,
        configure: Callable[[SsaOpSpec], SsaOpSpec] | None = None,
    ) -> tuple[LogicalOpNode, ...]:
        """Emit complete, strongly-typed SSA ``LogicalOpNode`` records."""
        return emit_logical_nodes(
            self, stage=stage, requests=requests, phase=phase, layer_idx=layer_idx, stream=stream, start=start,
            configure=configure,
        )


def _assemble_logical_node(
    builder: LogicalGraphBuilder,
    record: _PrimitiveCall,
    *,
    stage: int,
    requests: tuple[str, ...],
    role: LogicalRole,
    layer_idx: int | None,
    stream: str,
    configure: Callable[[SsaOpSpec], SsaOpSpec] | None,
) -> LogicalOpNode:
    built = _primitive_spec(record, requests=requests, role=role, stream=stream)
    specs = cur_specs if (cur_specs := builder._contract_specs.get(built.op_id)) is not None else ()
    for spec in specs:
        built = _apply_node_contract_spec(built, spec)
    if configure is not None:
        built = configure(built)
        if not isinstance(built, SsaOpSpec) or built.op_id != record.spec.op_id:
            raise ModelingError(f"ssa_invalid_primitive_specialization:{record.spec.op_id}")
    if built.semantic_kind in {"event", "state_publish"} and built.execution.lowering.launch_count != Slot.of(0):
        built = replace(
            built,
            execution=replace(
                built.execution,
                lowering=replace(built.execution.lowering, launch_count=Slot.of(0)),
            ),
        )
    return LogicalOpNode(
        op_id=built.op_id, semantic_kind=built.semantic_kind, role=built.role,
        layer_idx=builder._layer_idx if layer_idx is None else layer_idx, stage=stage,
        logical_inputs=built.logical_inputs, logical_outputs=built.logical_outputs,
        data_deps=built.data_deps, control_deps=built.control_deps, quant_role=built.quant_role,
        input_producers=built.input_producers, semantics=built.semantics, logical_attrs=built.logical_attrs,
        ports=built.ports, quant=built.quant, sharding=built.sharding, execution=built.execution,
        capture=built.capture, requests=built.requests, stream=built.stream, source_boundary=built.source_boundary,
        contraction_members=built.contraction_members, speculative_role=built.speculative_role,
        port_geometries=built.port_geometries, state_aliases=built.state_aliases, padding_plan=built.padding_plan,
        state_transactions=record.state_transactions, cross_stream_events=record.cross_stream_events,
        capture_intent=record.capture_intent, is_component_exit=built.is_component_exit,
        published_call_output_port=built.published_call_output_port,
    )


def emit_logical_nodes(
    builder: LogicalGraphBuilder, *, stage: int | None = None, requests: tuple[str, ...] | None = None,
    phase: SsaBridgePhase | None = None, layer_idx: int | None = None, stream: str = "", start: int = 0,
    configure: Callable[[SsaOpSpec], SsaOpSpec] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Emit complete, strongly-typed SSA ``LogicalOpNode`` records from ``builder``."""
    if not 0 <= start <= len(builder._records):
        raise ModelingError(f"ssa_invalid_emit_offset:{start}:{len(builder._records)}")
    eff_stage = builder._stage if stage is None else stage
    eff_reqs = builder._requests if requests is None else requests
    eff_role = _ssa_role(builder._role if phase is None else phase)
    return tuple(
        _assemble_logical_node(
            builder, r, stage=eff_stage, requests=eff_reqs, role=eff_role, layer_idx=layer_idx, stream=stream,
            configure=configure,
        )
        for r in builder._records[start:]
    )


__all__ = (
    "AttentionMetadataParams", "AttentionParams", "CacheStoreParams", "CaptureIntentSpec",
    "CaptureRegionScope", "CollectiveParams", "CompressedCachePlaneSpec", "CrossStreamEventParams",
    "CrossStreamEventSpec", "DynamicQuantParams", "EventId", "ExplicitPaddingPlan", "FillParams",
    "GroupedMatmulParams", "InferredTensor", "LogicalGraphBuilder", "MatmulParams",
    "MoeRoutingParams", "MoeTransportParams", "NarrowParams", "NativeVectorParams", "NormParams",
    "NormResult", "PermuteParams", "PortFourLayerGeometry", "QuantPair", "RecurrentParams",
    "ReshapeParams", "RotaryParams", "SparseIndexerParams", "SsaAttentionKind", "SsaBridgePhase",
    "SsaCacheStoreKind", "SsaCollectiveKind", "SsaCollectivePadPolicy", "SsaIndexerKind",
    "SsaMoeRoutingKind", "SsaMoeTransportKind", "SsaNodeContractSpec", "SsaNormKind",
    "SsaOpSpec", "SsaPrimitiveParams", "SsaRecurrentKind", "SsaRotaryMode", "SsaShardingFactor",
    "SsaStateTracker", "StateAliasKind", "StateAliasSpec", "StateHandleId", "StateTransactionOp",
    "StateTransactionParams", "StateVersionRef", "StreamId", "SyncBarrierParams",
    "TransactionId", "VectorSsaParams",
    "bit_affine_index_map", "build_affine_realization", "emit_logical_nodes",
    "infer_outputs", "infer_quant_outputs", "quant_output_contract", "scale_tensor_shape",
)
