# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Primitive SSA contract inference.

[Role] Derive all strongly-typed ``ir/`` sub-contracts (``ports``, ``quant``,
  ``sharding``, ``execution``, ``capture``, ``stage``, ``requests``, ``stream``,
  ``source_boundary``) for the unpublished operation arguments supplied by
  ``LogicalGraphBuilder``.
[Invariants] ``_primitive_spec`` returns typed construction parameters with zero parallel
  legacy shapes or precomputed scalar budgets, ignores ``recipe``, and emits
  zero deprecated ``ports.input_shape``/``ports.output_shape`` slots.
[Timeouts & Locks] Pure O(nodes) construction; no I/O or locks.
[Side-Effect Policy] No mutable state.
"""
from __future__ import annotations

import math
from dataclasses import replace
from itertools import accumulate

from mindie_agent.sim.ir import (
    leaf_specs,
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
    op_semantics,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.logical_graph import (
    LogicalRole,
    SourceBoundaryKind,
    TensorSpec,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.infer import _expand_sharded_shape
from mindie_agent.sim.prediction.ssa.params import (
    _FP32_VARIANCE_TREE,
    _PAYLOAD_PORT,
    _WEIGHT_PORT,
    AttentionMetadataParams,
    AttentionParams,
    CacheStoreParams,
    CollectiveParams,
    CrossStreamEventParams,
    DynamicQuantParams,
    FillParams,
    GroupedMatmulParams,
    InferredTensor,
    MatmulParams,
    MoeRoutingParams,
    MoeTransportParams,
    NativeVectorParams,
    NormParams,
    RecurrentParams,
    RotaryParams,
    SparseIndexerParams,
    SsaBridgePhase,
    SsaOpSpec,
    StateTransactionParams,
    SyncBarrierParams,
    VectorSsaParams,
    _logical_bytes,
    _PrimitiveCall,
)
from mindie_agent.sim.schema.tensors import TensorValue


def _ssa_role(phase: SsaBridgePhase) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    return phase


def _matmul_node_spec(
    x: TensorValue, params: MatmulParams, out: InferredTensor,
) -> tuple[op_semantics.LinearSemantics, op_domain_contracts.LogicalOpAttributes]:
    in_dtype, w_dtype = x.dtype, params.weight_dtype.value_or(x.dtype)
    m_dim = math.prod(x.layout.shape[:-1]) if len(x.layout.shape) > 1 else 1
    semantics = op_semantics.LinearSemantics(
        transpose_b=params.transpose_b, has_bias=params.has_bias, accum_dtype=params.accum_dtype,
        act_quant=op_semantics.QuantPlaneSpec("unquantized", in_dtype),
        weight_quant=op_semantics.QuantPlaneSpec("unquantized", w_dtype),
        output_quant=op_semantics.QuantPlaneSpec("unquantized", out.dtype),
    )
    attrs = op_domain_contracts.LogicalOpAttributes(
        matrix_geometry=Slot.of(op_domain_contracts.LogicalMatrixGeometry(m_dim, out.shape[-1], x.layout.shape[-1])),
        transpose_b=Slot.of(params.transpose_b), weight_dtype=Slot.of(w_dtype),
    )
    return semantics, attrs


def _grouped_matmul_node_spec(
    x: TensorValue, params: GroupedMatmulParams, out: InferredTensor,
) -> tuple[op_semantics.LinearSemantics, op_domain_contracts.LogicalOpAttributes]:
    in_dtype, w_dtype = x.dtype, params.weight_dtype.value_or(x.dtype)
    m_dim = math.prod(x.layout.shape[:-1]) if len(x.layout.shape) > 1 else 1
    semantics = op_semantics.LinearSemantics(
        transpose_b=params.transpose_b, has_bias=params.has_bias, accum_dtype=params.accum_dtype,
        group_mode="grouped", group_list_encoding=params.group_list_encoding,
        act_quant=op_semantics.QuantPlaneSpec("unquantized", in_dtype),
        weight_quant=op_semantics.QuantPlaneSpec("unquantized", w_dtype),
        output_quant=op_semantics.QuantPlaneSpec("unquantized", out.dtype),
    )
    attrs = op_domain_contracts.LogicalOpAttributes(
        matrix_geometry=Slot.of(op_domain_contracts.LogicalMatrixGeometry(
            m_dim, out.shape[-1], x.layout.shape[-1], group_rows=params.group_rows,
        )),
        transpose_b=Slot.of(params.transpose_b), weight_dtype=Slot.of(w_dtype),
        group_list_type=Slot.of(params.group_list_encoding),
    )
    return semantics, attrs


def _attention_node_attrs(
    query: TensorValue, params: AttentionParams,
) -> op_domain_contracts.LogicalOpAttributes:
    attn_geom = (
        params.attention_contract.value.geometry if params.attention_contract.present
        else params.attention_spec.value if params.attention_spec.present else None
    )
    q_heads = (
        attn_geom.num_q_heads if attn_geom is not None and attn_geom.num_q_heads > 0
        else params.semantics.value.q_heads_local if params.semantics.present
        else query.layout.shape[-2] if len(query.layout.shape) >= 3 else 0
    )
    h_dim = (
        attn_geom.head_dim if attn_geom is not None and attn_geom.head_dim > 0
        else query.layout.shape[-1] if query.layout.shape else 0
    )
    return op_domain_contracts.LogicalOpAttributes(
        num_tokens=Slot.of(query.layout.shape[0]),
        local_q_heads=Slot.of(q_heads) if q_heads > 0 else EMPTY_SLOT,
        head_dim=Slot.of(h_dim) if h_dim > 0 else EMPTY_SLOT,
        native_kind=Slot.of(params.attention_contract.value.abi) if params.attention_contract.present else EMPTY_SLOT,
    )


def _sparse_indexer_node_spec(
    params: SparseIndexerParams, layer_idx: int,
) -> tuple[op_semantics.SparseIndexerSemantics, op_domain_contracts.LogicalOpAttributes]:
    spec = params.spec
    sem = params.semantics.value if params.semantics.present else op_semantics.SparseIndexerSemantics(
        "quant_lightning_int8" if spec.query_dtype == DTypeCode.INT8 else "lightning_fp16",
        spec.index_heads, spec.index_dim, spec.topk_items,
        spec.manager_block_size or spec.page_size or max(1, spec.block_size),
        layer_idx, _FP32_VARIANCE_TREE,
    )
    nat_kind = (
        Slot.of(SymbolName(params.native_call.value.native_kinds[0]))
        if params.native_call.present and params.native_call.value.native_kinds else EMPTY_SLOT
    )
    attrs = op_domain_contracts.LogicalOpAttributes(
        native_kind=nat_kind, head_dim=Slot.of(spec.index_dim), top_k=Slot.of(spec.topk_items),
    )
    return sem, attrs


def _attention_metadata_attrs(
    metadata_call: op_domain_contracts.NativeCallDeclaration, heads: int, head_dim: int,
) -> op_domain_contracts.LogicalOpAttributes:
    nat_sym = (
        Slot.of(SymbolName(metadata_call.abi_id.value)) if metadata_call.abi_id.present and metadata_call.abi_id.value
        else Slot.of(SymbolName(metadata_call.native_kinds[0])) if metadata_call.native_kinds else EMPTY_SLOT
    )
    return op_domain_contracts.LogicalOpAttributes(
        native_kind=nat_sym, head_dim=Slot.of(head_dim), local_q_heads=Slot.of(heads),
    )


def _tensor_geometry(port: PortName, value: TensorValue) -> op_domain_contracts.TensorGeometry:
    lay = value.layout
    decl = op_domain_contracts.TensorLayoutDeclaration(
        Slot.of(lay.shape), lay.strides,
        Slot.of(lay.storage_shape) if lay.storage_shape else EMPTY_SLOT, offset=lay.offset,
    )
    return op_domain_contracts.TensorGeometry(
        port, Slot.of(value.dtype), Slot.of(lay.shape), Slot.of(decl),
        producer=Slot.of(NodeId(value.producer)) if value.producer else EMPTY_SLOT,
        producer_port=Slot.of(PortName(str(value.output))),
    )


def _lowering_from_native_call(
    native_call: Slot[op_domain_contracts.NativeCallDeclaration],
) -> op_execution_contracts.OpLoweringContract:
    if not native_call.present:
        return op_execution_contracts.OpLoweringContract()
    call = native_call.value
    abi_symbol = Slot.of(SymbolName(call.abi_id.value)) if call.abi_id.present and call.abi_id.value else EMPTY_SLOT
    nat_kind = Slot.of(SymbolName(call.native_kinds[0])) if call.native_kinds else abi_symbol
    return op_execution_contracts.OpLoweringContract(
        aclnn_symbol=abi_symbol, native_kind=nat_kind, native_kinds=tuple(SymbolName(k) for k in call.native_kinds),
        implementation=call.implementation, native_source=call.source, native_implementation=native_call,
    )


def _matmul_contracts(
    record: _PrimitiveCall, mm: MatmulParams,
) -> tuple[op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract]:
    in_dtype = record.inputs[0][1].dtype
    out_dtype = record.spec.logical_outputs[0].dtype
    w_dtype = mm.weight_dtype.value_or(in_dtype)
    compute_dt = mm.compute_dtype.value_or(in_dtype)
    quant = op_contracts.OpQuantContract(
        input_dtype=Slot.of(in_dtype), weight_dtype=Slot.of(w_dtype), output_dtype=Slot.of(out_dtype),
        compute_dtype=Slot.of(compute_dt), accum_dtype=Slot.of(mm.accum_dtype),
        input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_dtype.value)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype.value)),
    )
    execution = op_execution_contracts.OpExecutionContract(
        lowering=op_execution_contracts.OpLoweringContract(program_kind=Slot.of("matmul")),
        matrix=Slot.of(op_extended_contracts.MatrixExecutionDeclaration(b_transposed=Slot.of(mm.transpose_b))),
    )
    return quant, execution


def _grouped_matmul_contracts(
    record: _PrimitiveCall, gm: GroupedMatmulParams, shape: tuple[int, ...],
) -> tuple[
    op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract,
    tuple[op_domain_contracts.TensorGeometry, ...],
]:
    in_val, out_dtype = record.inputs[0][1], record.spec.logical_outputs[0].dtype
    in_dtype, w_dtype = in_val.dtype, gm.weight_dtype.value_or(in_val.dtype)
    compute_dt = gm.compute_dtype.value_or(in_dtype)
    m_dim = math.prod(in_val.layout.shape[:-1]) if len(in_val.layout.shape) > 1 else 1
    k_dim, n_dim = in_val.layout.shape[-1], shape[-1]
    active_groups = sum(1 for r in gm.group_rows if r > 0) if gm.group_rows else gm.weight_shape[0]
    weight_bytes = active_groups * _logical_bytes((gm.weight_shape[1], gm.weight_shape[2]), w_dtype)
    quant = op_contracts.OpQuantContract(
        input_dtype=Slot.of(in_dtype), weight_dtype=Slot.of(w_dtype), output_dtype=Slot.of(out_dtype),
        compute_dtype=Slot.of(compute_dt), accum_dtype=Slot.of(gm.accum_dtype),
        activation_format=Slot.of(in_dtype),
        input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_dtype.value)),
        weight_layout=Slot.of(gm.weight_layout),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype.value)),
        compute_format=Slot.of(op_enums.parse_numeric_format(compute_dt.value)),
        packed_weight_bytes=Slot.of(weight_bytes),
        matrix_epilogue=gm.epilogue,
    )
    allocated = gm.capacity_rows.value_or(m_dim)
    group_list = (
        tuple(accumulate(gm.group_rows)) if gm.group_list_encoding == "cumsum"
        else gm.group_rows if gm.group_list_encoding == "count" else ()
    )
    grouped_params = leaf_specs.GroupedMatrixParams(
        group_rows=gm.group_rows, group_list=group_list,
        group_list_type=gm.group_list_encoding, allocated_rows=allocated,
    )
    execution = op_execution_contracts.OpExecutionContract(
        lowering=op_execution_contracts.OpLoweringContract(
            program_kind=Slot.of("matmul"), matrix_groups=Slot.of(active_groups),
            matrix_group_rows=gm.group_rows, matrix_weight_bank_groups=Slot.of(gm.weight_shape[0]),
        ),
        matrix=Slot.of(op_extended_contracts.MatrixExecutionDeclaration(
            variant=Slot.of("grouped_gemm"), b_transposed=Slot.of(gm.transpose_b),
            expert_rows=Slot.of(gm.group_rows) if gm.group_rows else EMPTY_SLOT,
            matrix_capacity_rows=gm.capacity_rows,
            matrix_input_capacity_shape=Slot.of((gm.capacity_rows.value, k_dim)) if gm.capacity_rows.present else EMPTY_SLOT,
            matrix_output_capacity_shape=Slot.of((gm.capacity_rows.value, n_dim)) if gm.capacity_rows.present else EMPTY_SLOT,
            group_list_values=Slot.of(group_list) if group_list else EMPTY_SLOT,
            grouped=Slot.of(grouped_params), mx_quant=gm.mx_quant,
        )),
    )
    w_storage = gm.weight_storage_shape.value_or(gm.weight_shape)
    weight_geom = op_domain_contracts.TensorGeometry(
        _WEIGHT_PORT, Slot.of(w_dtype), Slot.of(gm.weight_shape),
        Slot.of(op_domain_contracts.TensorLayoutDeclaration(
            shape=Slot.of(gm.weight_shape), storage_shape=Slot.of(w_storage), format=gm.weight_layout,
        )),
    )
    return quant, execution, (weight_geom,)


def _attention_contracts(
    record: _PrimitiveCall, attn: AttentionParams, shape: tuple[int, ...],
    tensor_inputs: tuple[op_domain_contracts.TensorGeometry, ...],
) -> tuple[
    op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract,
    tuple[op_domain_contracts.TensorGeometry, ...],
]:
    attn_geom = (
        attn.attention_contract.value.geometry if attn.attention_contract.present
        else attn.attention_spec.value if attn.attention_spec.present else None
    )
    attn_heads = (
        Slot.of(attn_geom.num_q_heads) if attn_geom is not None and attn_geom.num_q_heads > 0
        else Slot.of(attn.semantics.value.q_heads_local) if attn.semantics.present
        else Slot.of(shape[-2]) if len(shape) >= 3 else EMPTY_SLOT
    )
    attn_head_dim = (
        Slot.of(attn_geom.head_dim) if attn_geom is not None and attn_geom.head_dim > 0
        else Slot.of(record.inputs[0][1].layout.shape[-1]) if record.inputs else EMPTY_SLOT
    )
    attn_v_dim = (
        Slot.of(attn.v_head_dim) if attn.v_head_dim > 0
        else Slot.of(attn_geom.v_head_dim) if attn_geom is not None and attn_geom.v_head_dim > 0
        else Slot.of(shape[-1]) if len(shape) >= 3 else EMPTY_SLOT
    )
    k_val = next((v for p, v in record.inputs if p.value in {"k", "key"}), None)
    context_rows = (
        attn.global_kv_rows if attn.global_kv_rows.present
        else Slot.of(k_val.layout.shape[0]) if k_val is not None and k_val.layout.shape
        else EMPTY_SLOT
    )
    if attn.physical_kv_rows.present:
        phys_kv = attn.physical_kv_rows.value
        updated_inputs: list[op_domain_contracts.TensorGeometry] = []
        for geom_in in tensor_inputs:
            if geom_in.port.value in {"k", "key"} and geom_in.shape.present and geom_in.shape.value:
                k_shape = geom_in.shape.value
                if phys_kv < k_shape[0]:
                    raise ModelingError(f"ssa_attention_physical_kv_rows_below_logical:{phys_kv}<{k_shape[0]}")
                k_storage = (phys_kv, *k_shape[1:])
                base_layout = (
                    geom_in.layout.value if geom_in.layout.present
                    else op_domain_contracts.TensorLayoutDeclaration(shape=Slot.of(k_shape))
                )
                geom_in = replace(geom_in, layout=Slot.of(replace(base_layout, storage_shape=Slot.of(k_storage))))
            updated_inputs.append(geom_in)
        tensor_inputs = tuple(updated_inputs)
    lowering = (
        op_execution_contracts.OpLoweringContract(native_kind=Slot.of(attn.attention_contract.value.abi))
        if attn.attention_contract.present else op_execution_contracts.OpLoweringContract()
    )
    execution = op_execution_contracts.OpExecutionContract(
        attention=op_execution_contracts.OpAttentionContract(
            attention_contract=attn.attention_contract, kv_layout=Slot.of(attn.kv_layout),
            query_rows=Slot.of(record.inputs[0][1].layout.shape[0]),
            context_rows=context_rows, physical_query_rows=attn.physical_query_rows,
            heads=attn_heads, head_dim=attn_head_dim, v_head_dim=attn_v_dim,
        ),
        lowering=lowering,
    )
    quant = (
        op_contracts.OpQuantContract(
            query_dtype=Slot.of(attn_geom.query_dtype), kv_cache_dtype=Slot.of(attn_geom.kv_dtype),
            output_dtype=Slot.of(attn_geom.output_dtype),
        )
        if attn_geom is not None else op_contracts.EMPTY_OP_QUANT_CONTRACT
    )
    return quant, execution, tensor_inputs


def _vector_contracts(
    vec: VectorSsaParams, out_dtype: DTypeCode,
) -> tuple[op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract]:
    quant = (
        op_contracts.OpQuantContract(output_dtype=Slot.of(out_dtype), compute_dtype=vec.compute_dtype)
        if vec.compute_dtype.present else op_contracts.EMPTY_OP_QUANT_CONTRACT
    )
    execution = (
        op_execution_contracts.OpExecutionContract(lowering=_lowering_from_native_call(vec.native_call))
        if vec.native_call.present else op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT
    )
    return quant, execution


def quant_output_contract(
    in_dtype: DTypeCode, width: int, scale_spec: TensorSpec, dq: DynamicQuantParams,
) -> op_contracts.OpQuantContract:
    """Share scale geometry across a quantizer and a quantized epilogue."""
    return op_contracts.OpQuantContract(
        input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)),
        output_format=Slot.of(op_enums.parse_numeric_format(dq.payload_dtype.value)),
        activation_group_size=Slot.of(width if dq.group == 0 else dq.group),
        activation_scale_shape=Slot.of(scale_spec.shape),
        activation_scale_format=Slot.of(op_enums.parse_scale_format(dq.scale_dtype.value)),
        activation_scale_bytes=Slot.of(float(scale_spec.logical_bytes)),
    )


def _primitive_spec(
    record: _PrimitiveCall,
    *,
    requests: tuple[str, ...],
    role: LogicalRole,
    stream: str = "",
) -> SsaOpSpec:
    """Infer the primitive contracts before applying the stack declarations."""
    node = record.spec
    primary_out = node.logical_outputs[0] if node.logical_outputs else None
    primary_val = record.outputs[0] if record.outputs else None
    shape = primary_out.shape if primary_out is not None else ()
    storage_shape = (
        primary_val.layout.storage_shape if primary_val.layout.storage_shape else shape
    ) if primary_val is not None else ()
    # Ports are positional. Separate affine views of one output (e.g.
    # gathered latent Q and RoPE) must retain both operand positions.
    input_bindings = tuple(
        op_contracts.PortBindingRecord(NodeId(v.producer), PortName(str(v.output)))
        for _, v in record.inputs if v.producer
    )
    control_edges = tuple(op_contracts.ControlEdgeRecord(NodeId(dep)) for dep in node.control_deps)
    tensor_inputs = tuple(_tensor_geometry(p, v) for p, v in record.inputs)
    tensor_outputs = tuple(_tensor_geometry(PortName(str(v.output)), v) for v in record.outputs)
    primary_port: Slot[PortName] = EMPTY_SLOT
    quant = op_contracts.EMPTY_OP_QUANT_CONTRACT
    sharding = op_contracts.EMPTY_OP_SHARDING_CONTRACT
    execution = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT
    source_boundary: SourceBoundaryKind = ""
    logical_attrs = node.logical_attrs
    event_stream = ""
    if record.params.present:
        match record.params.value:
            case MatmulParams() as mm:
                quant, execution = _matmul_contracts(record, mm)
            case GroupedMatmulParams() as gm:
                quant, execution, extra_in = _grouped_matmul_contracts(record, gm, shape)
                tensor_inputs = (*tensor_inputs, *extra_in)
            case CollectiveParams() as comm:
                assembled = Slot.of(_expand_sharded_shape(shape, comm.sharding_spec)) if comm.sharding_spec.present else EMPTY_SLOT
                sharding = op_contracts.OpShardingContract(
                    group_axis=Slot.of(AxisName(comm.axis)), comm_axis=Slot.of(AxisName(comm.axis)),
                    collective=Slot.of(comm.kind), comm_group_size=Slot.of(comm.group_size),
                    assembled_shape=assembled,
                )
            case DynamicQuantParams() as dq:
                in_dtype, scale_spec = record.inputs[0][1].dtype, node.logical_outputs[1]
                tensor_outputs, primary_port = (), Slot.of(_PAYLOAD_PORT)
                quant = quant_output_contract(in_dtype, shape[-1], scale_spec, dq)
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=op_execution_contracts.OpLoweringContract(
                        native_kind=Slot.of(SymbolName("DynamicMxQuant" if dq.mx_block else "DynamicQuant")),
                    ),
                )
            case NormParams() as nm:
                norm_label: op_enums.NormKind = (
                    "layernorm" if nm.kind == "layernorm"
                    else "gated_rmsnorm" if nm.kind == "gated_rmsnorm" else "rmsnorm"
                )
                execution = op_execution_contracts.OpExecutionContract(pointwise=op_execution_contracts.OpPointwiseContract(
                    norm_type=Slot.of(norm_label), norm_eps=nm.eps, norm_weight_offset=Slot.of(nm.gamma_offset),
                    norm_has_weight=Slot.of(nm.has_weight), norm_has_bias=Slot.of(nm.has_norm_bias),
                    hidden_size=Slot.of(shape[-1]) if shape else EMPTY_SLOT,
                ))
            case VectorSsaParams() as vec:
                out_dt = primary_out.dtype if primary_out is not None else DTypeCode.BF16
                quant, execution = _vector_contracts(vec, out_dt)
                if vec.sharding_spec.present:
                    sharding = op_contracts.OpShardingContract(
                        assembled_shape=Slot.of(_expand_sharded_shape(shape, vec.sharding_spec)),
                    )
            case AttentionParams() as attn:
                quant, execution, tensor_inputs = _attention_contracts(record, attn, shape, tensor_inputs)
            case SparseIndexerParams() as idx:
                spec = idx.spec
                out_dt = primary_out.dtype if primary_out is not None else spec.output_dtype
                quant = op_contracts.OpQuantContract(
                    query_dtype=Slot.of(spec.query_dtype), kv_cache_dtype=Slot.of(spec.cache_dtype),
                    weight_dtype=Slot.of(spec.head_weight_dtype), output_dtype=Slot.of(out_dt),
                    selection_output_dtype=Slot.of(out_dt) if spec.fused_topk else EMPTY_SLOT,
                )
                execution = op_execution_contracts.OpExecutionContract(
                    attention=op_execution_contracts.OpAttentionContract(
                        query_rows=Slot.of(spec.query_tokens), heads=Slot.of(spec.index_heads),
                        head_dim=Slot.of(spec.index_dim), sel_topk=Slot.of(spec.topk_items),
                        compress_ratio=Slot.of(spec.compress_ratio),
                        page_size=Slot.of(spec.page_size) if spec.page_size else EMPTY_SLOT,
                    ),
                    lowering=_lowering_from_native_call(idx.native_call),
                    kernels=Slot.of(op_extended_contracts.KernelExecutionDeclarations(sparse_indexer=Slot.of(spec))),
                )
            case AttentionMetadataParams() as meta:
                call = meta.metadata_call
                tensor_inputs = call.inputs if call.inputs else tensor_inputs
                tensor_outputs = call.outputs
                source_boundary = "kernel"
                nat_sym = (
                    Slot.of(SymbolName(call.abi_id.value)) if call.abi_id.present and call.abi_id.value
                    else Slot.of(SymbolName(call.native_kinds[0])) if call.native_kinds else EMPTY_SLOT
                )
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=op_execution_contracts.OpLoweringContract(
                        kernel=nat_sym, native_kind=nat_sym, implementation=call.implementation,
                        execution_core=Slot.of("aicpu"), invocation_class=Slot.of("aicpu"),
                        metadata_schedule=meta.schedule, source=call.source, metadata_call=Slot.of(call),
                        metadata_batch=call.batch,
                    ),
                    attention=op_execution_contracts.OpAttentionContract(
                        heads=Slot.of(meta.heads), head_dim=Slot.of(meta.head_dim),
                        sel_topk=Slot.of(meta.sel_topk) if meta.sel_topk else EMPTY_SLOT,
                        physical_query_rows=call.query_rows, sequences=meta.sequences,
                        region_csa=Slot.of(True) if meta.region_csa else EMPTY_SLOT,
                    ),
                )
            case CacheStoreParams() as cs:
                execution = op_execution_contracts.OpExecutionContract(
                    attention=op_execution_contracts.OpAttentionContract(
                        cache_format=cs.cache_format, cache_kind=cs.cache_kind,
                        direct_cache_write=Slot.of(cs.direct_cache_write),
                        kv_plane_count=cs.kv_plane_count, kv_layout=Slot.of(cs.kv_layout),
                    ),
                    memory=op_execution_contracts.OpMemoryContract(
                        cache_row_bytes=Slot.of(float(cs.row_bytes.value)) if cs.row_bytes.present else EMPTY_SLOT,
                    ),
                )
            case MoeTransportParams() as mt:
                if mt.world_size > 1:
                    coll: op_contracts.CollectiveKind = "alltoallv" if mt.kind == "alltoallv" else "alltoall"
                    sharding = op_contracts.OpShardingContract(
                        group_axis=Slot.of(AxisName(mt.axis)), comm_axis=Slot.of(AxisName(mt.axis)),
                        comm_group_size=Slot.of(mt.world_size), collective=Slot.of(coll),
                    )
                if mt.megamoe_geometry.present:
                    source_boundary = "kernel"
                transport_decl = (
                    Slot.of(op_extended_contracts.TransportExecutionDeclaration(moe_dispatch=mt.dispatch_spec))
                    if mt.dispatch_spec.present else EMPTY_SLOT
                )
                execution = op_execution_contracts.OpExecutionContract(
                    moe=op_execution_contracts.OpMoeContract(
                        megamoe_geometry=mt.megamoe_geometry, routing_realization=mt.routing,
                    ),
                    transport=transport_decl,
                )
            case MoeRoutingParams() as mr:
                routing_kernels = (
                    Slot.of(op_extended_contracts.KernelExecutionDeclarations(routing=mr.routing_spec))
                    if mr.routing_spec.present else EMPTY_SLOT
                )
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=_lowering_from_native_call(mr.native_call),
                    kernels=routing_kernels,
                )
            case RecurrentParams() as rec:
                recurrent_kernels = (
                    Slot.of(op_extended_contracts.KernelExecutionDeclarations(recurrent=rec.recurrent_spec))
                    if rec.recurrent_spec.present else EMPTY_SLOT
                )
                execution = op_execution_contracts.OpExecutionContract(
                    lowering=_lowering_from_native_call(rec.native_call),
                    kernels=recurrent_kernels,
                )
            case NativeVectorParams() as nv:
                if nv.sharding_spec.present:
                    sharding = op_contracts.OpShardingContract(
                        assembled_shape=Slot.of(_expand_sharded_shape(shape, nv.sharding_spec)),
                    )
                execution = op_execution_contracts.OpExecutionContract(lowering=_lowering_from_native_call(nv.native_call))
            case RotaryParams() as rotary:
                if primary_out is not None:
                    quant = op_contracts.OpQuantContract(output_dtype=Slot.of(primary_out.dtype))
                if node.semantics.present and isinstance(node.semantics.value, op_semantics.RotaryPositionalSemantics):
                    head, width = Slot.of(shape[-1]), Slot.of(rotary.rope_dim)
                    logical_attrs = replace(logical_attrs, head_dim=head, qk_rope_head_dim=width)
                    kernel = Slot.of(SymbolName("_triton_rope"))
                    execution = op_execution_contracts.OpExecutionContract(
                        lowering=op_execution_contracts.OpLoweringContract(native_kind=kernel),
                        attention=op_execution_contracts.OpAttentionContract(head_dim=head, rotary_dim=width),
                    )
            case FillParams() as fl:
                quant = op_contracts.OpQuantContract(output_dtype=Slot.of(fl.dtype))
            case SyncBarrierParams() as sb:
                logical_attrs = replace(logical_attrs, barrier_role=Slot.of(sb.barrier_role))
            case CrossStreamEventParams() as ev:
                event_stream = ev.event.stream_id.value
            case StateTransactionParams():
                pass
    out_layout_decl = (
        Slot.of(op_domain_contracts.TensorLayoutDeclaration(
            shape=Slot.of(shape), strides=primary_val.layout.strides,
            storage_shape=Slot.of(storage_shape), offset=primary_val.layout.offset,
        ))
        if primary_val is not None and storage_shape != shape else EMPTY_SLOT
    )
    ports = op_contracts.OpPortContract(
        input_bindings=Slot.of(input_bindings) if input_bindings else EMPTY_SLOT,
        control_edges=Slot.of(control_edges) if control_edges else EMPTY_SLOT,
        primary_output=primary_port, tensor_inputs=tensor_inputs, tensor_outputs=tensor_outputs,
        output_layout=out_layout_decl, affine_realizations=record.realizations,
        component_exit=Slot.of(True) if node.is_component_exit else EMPTY_SLOT,
        published_call_output=Slot.of(PortName(node.published_call_output_port.value)) if node.published_call_output_port.present else EMPTY_SLOT,
        materialized=Slot.of(False) if node.semantic_kind == "view" else EMPTY_SLOT,
    )
    return replace(
        node, role=role, requests=requests, stream=node.stream or event_stream or stream,
        logical_attrs=logical_attrs, ports=ports, quant=quant, sharding=sharding,
        execution=execution, source_boundary=source_boundary,
    )
