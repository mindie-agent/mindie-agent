# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical clean-sheet L5 Dense FFN and Routed/Shared MoE builder with MC2, MSO, and EPLB.

[Role] Emit typed SSA ``LogicalOpNode`` graphs for Dense MLP (merged/split, SwiGLU/GeGLU/SiTU)
  and Routed/Shared MoE (router, EPLB, local/AllGather/AllToAll/MC2/MegaMoE, MSO dual-stream).
[Invariants] Strictly L5; branches ONLY on ``StackPolicyBundle.moe`` & ``effective_fused_mc2``; zero model/arch branching.
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends detached explain nodes to ``ExplainAccumulator``.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.lowering.ssa_ops import (
    situ_vector_semantics,
)
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    NodeId,
    PortName,
)
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MoeRoutingKernelSpec,
    MxQuantEpilogueParams,
    mx_quant_terms,
    situ_terms,
    vector_cast,
)
from mindie_agent.sim.ir.logical_graph import EventId, LogicalOpNode, StreamId, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    StructureMembership,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import FfnCategory
from mindie_agent.sim.ir.op_execution_contracts import OpPointwiseContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    NormPointwiseSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import ExplicitPaddingPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    QuantPair,
    SsaNodeContractSpec,
    SsaOpSpec,
    quant_output_contract,
)
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model_types import FfnActivation, LayerFfn, LayerPlan, RouterMode
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
)
from .ffn_moe_comm import (
    LinearQuantPlan,
    MoeAllgatherSetup,
    MoeDispatchArtifacts,
    MoeDispatchPlan,
    MoeLayerPlan,
    SinglePassFfnEmitter,
    balanced_expert_rows,
    build_matrix_quant_contract,
    emit_moe_allgather_setup,
    emit_moe_combine,
    emit_moe_dispatch,
    expert_group_encoding,
    ffn_quant_params,
    ffn_quantized_epilogue,
    is_raw_eager_runtime,
    megamoe_quant_contract,
    plan_moe_layer,
    scale_slot,
    uses_moe_muls_add,
    with_capacity_outputs,
)
from .ffn_quant import resolve_ffn_quant_plan, resolve_proj_output_dtype
from .modes import (
    AttentionProvider,
    CommKind,
    EpilogueKind,
    EpilogueResult,
    ExpertNormPosition,
    ExpertOperation,
    FfnBoundaryMode,
    MoeScope,
    OpKind,
    ProjectionScope,
    ResidualKind,
    WeightLayout,
)
from .norm_residual import (
    FfnBoundary,
    NormResidualContext,
    emit_ffn_branch_norm,
    emit_ffn_pre_norm,
    emit_fused_latent_norm_mx_quant,
    emit_parallel_moe_inputs,
    finish_ffn_residual,
)
from .quantization import (
    ActivationQuant,
    LinearMethod,
    ProjectionRole,
    SituFusion,
)
from .spmd import SpmdPlan, emit_moe_tp_gather, emit_moe_tp_shard

__all__ = ("FfnBoundary", "build_ffn_layer")

_GELU_EXACT_INV_SQRT2 = math.sqrt(0.5)
_GELU_TANH_CUBIC_COEFF = 0.044715
_GELU_SIGMOID_SCALE = 2.0 * math.sqrt(2.0 / math.pi)
_GROUPED_SITU_MX_ABI = "_C_ascend.grouped_matmul_situ_quant_weight_nz"
_SITU_MX_ABI = "_C_ascend.situ_mx_quant"
_INT32_BYTES = 4
_STEP5_SWIGLU_LIMIT = 7.0
_PRIMARY_OUTPUT = PortName("output")
_NORM_PAYLOAD = PortName("payload")
_ConfigureOp: TypeAlias = Callable[[SsaOpSpec], SsaOpSpec]
_STANDARD_BOUNDARY = FfnBoundary()


def _dedupe_strs(items: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def _compose_specs(first: _ConfigureOp | None, second: _ConfigureOp | None) -> _ConfigureOp | None:
    if first is None:
        return second
    if second is None:
        return first
    return lambda node: second(first(node))


def _finalize_quant_node(
    node: SsaOpSpec, *, qplan: LinearQuantPlan, stream: str = "",
    control_deps: tuple[NodeId, ...] = (), capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    category: FfnCategory | None = None, dense_situ_mx_semantics: bool = False,
) -> SsaOpSpec:
    deps = _dedupe_strs((*node.control_deps, *(d.value for d in control_deps)))
    updated = replace(node, stream=stream or node.stream, control_deps=deps, capture=capture if capture.present else node.capture)
    if updated.semantic_kind == OpKind.QUANTIZE.value and not updated.execution.token_work.expected_rows.present and updated.logical_outputs and len(updated.logical_outputs[0].shape) >= 2:
        q_rows = float(updated.logical_outputs[0].shape[0])
        updated = replace(updated, execution=replace(updated.execution, token_work=replace(updated.execution.token_work, expected_rows=Slot.of(q_rows))))
    if category is not None:
        updated = replace(updated, execution=replace(updated.execution, moe=replace(updated.execution.moe, ffn_category=Slot.of(category))))
    if qplan.act_quant_kind == ActivationQuant.STATIC_QUANT.value:
        aq_sym = Slot.of(SymbolName("AscendQuantV2"))
        updated = replace(
            updated, source_boundary="kernel", logical_outputs=updated.logical_outputs[:1],
            ports=replace(updated.ports, tensor_outputs=updated.ports.tensor_outputs[:1]),
            quant=replace(updated.quant, activation_scale_format=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT),
            logical_attrs=replace(updated.logical_attrs, native_kind=aq_sym),
            execution=replace(updated.execution, lowering=replace(updated.execution.lowering, native_kind=aq_sym)),
        )
    elif not qplan.is_mx and qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value and qplan.activation_group_size > 0:
        updated = replace(
            updated, logical_attrs=replace(updated.logical_attrs, native_kind=EMPTY_SLOT),
            execution=replace(updated.execution, lowering=replace(updated.execution.lowering, native_kind=EMPTY_SLOT)),
        )
    if dense_situ_mx_semantics and updated.semantic_kind == OpKind.QUANTIZE.value and not updated.semantics.present and len(updated.logical_outputs) >= 2 and len(updated.logical_outputs[0].shape) == 2 and updated.logical_inputs:
        rows_q, cols_q = updated.logical_outputs[0].shape
        in_dt_q, out_dt_q, sc_spec = updated.logical_inputs[0].dtype, updated.logical_outputs[0].dtype, updated.logical_outputs[1]
        in_b_q = round(rows_q * cols_q * dtype_bytes(in_dt_q.value))
        in_p = TensorPortContract("x", "ND", in_dt_q, (rows_q, cols_q), (rows_q, cols_q), in_b_q, in_b_q, producer_op_id=updated.data_deps[0] if updated.data_deps else "", producer_port_name="output")
        pay_p = TensorPortContract("payload", "ND", out_dt_q, (rows_q, cols_q), (rows_q, cols_q), updated.logical_outputs[0].logical_bytes, updated.logical_outputs[0].logical_bytes)
        sc_p = TensorPortContract("activation_scales", "ND", sc_spec.dtype, sc_spec.shape, sc_spec.shape, sc_spec.logical_bytes, sc_spec.logical_bytes)
        q_terms = (vector_cast("x_f32", "x", (rows_q, cols_q), in_dt_q, DTypeCode.FP32), *mx_quant_terms("x_f32", (rows_q, cols_q), sc_spec.shape, out_dt_q, 32))
        q_sem = VectorSemantics(((PortName("x"), in_p),), q_terms, ((PortName("mx_payload"), pay_p), (PortName("mx_scales"), sc_p)), independent_rows=rows_q)
        updated = replace(updated, semantics=Slot.of(q_sem))
    return updated


def _emit_quant_node(
    emitter: SinglePassFfnEmitter,
    x: TensorValue,
    *,
    qplan: LinearQuantPlan,
    name: str,
    stream: str = "",
    control_deps: tuple[NodeId, ...] = (),
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    category: FfnCategory | None = None,
    dense_situ_mx_semantics: bool = False,
) -> QuantPair:
    def _finalize_quant(node: SsaOpSpec) -> SsaOpSpec:
        return _finalize_quant_node(
            node, qplan=qplan, stream=stream, control_deps=control_deps,
            capture=capture, category=category, dense_situ_mx_semantics=dense_situ_mx_semantics,
        )

    if qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value:
        return emitter.dynamic_mx_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=name, configure=_finalize_quant)
    return emitter.dynamic_quant(
        x, dtype=qplan.quant_act_dtype, scale_dtype=qplan.scale_dtype.value,
        group=qplan.activation_group_size, name=name, configure=_finalize_quant,
    )


def _finalize_proj_node(
    node: SsaOpSpec, *, qplan: LinearQuantPlan | None, output_dtype: DTypeCode,
    category: FfnCategory | None = None,
    ffn_role: Slot[Literal["gate_up", "gate", "up", "activation", "down"]] = EMPTY_SLOT,
    linear_role: Slot[OpFamilyId] = EMPTY_SLOT,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> SsaOpSpec:
    updated = node
    m_dim = updated.logical_outputs[0].shape[0] if updated.logical_outputs and len(updated.logical_outputs[0].shape) >= 2 else 0
    n_dim = updated.logical_outputs[0].shape[-1] if updated.logical_outputs and len(updated.logical_outputs[0].shape) >= 2 else 0
    k_dim = updated.logical_inputs[0].shape[-1] if updated.logical_inputs and len(updated.logical_inputs[0].shape) >= 2 else 0
    if category is not None or ffn_role.present:
        moe_u = replace(
            updated.execution.moe,
            ffn_category=Slot.of(category) if category is not None else updated.execution.moe.ffn_category,
            ffn_role=ffn_role if ffn_role.present else updated.execution.moe.ffn_role,
        )
        updated = replace(updated, execution=replace(updated.execution, moe=moe_u))
    if linear_role.present:
        updated = replace(
            updated, logical_attrs=replace(updated.logical_attrs, linear_role=linear_role),
            execution=replace(updated.execution, lowering=replace(updated.execution.lowering, linear_role=linear_role)),
        )
    if capture.present:
        updated = replace(updated, capture=capture)
    if qplan is not None and (qplan.act_quant_kind != ActivationQuant.NONE.value or qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}):
        is_grouped, is_weight_only = updated.semantic_kind == OpKind.GROUPED_GEMM.value, qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}
        out_dt = updated.logical_outputs[0].dtype if updated.logical_outputs else output_dtype
        q_contract = build_matrix_quant_contract(qplan, out_dt, m=m_dim, n=n_dim, k=k_dim, groups=0 if is_grouped else 1)
        if is_weight_only:
            w_sc_sh: tuple[int, ...] = ((n_dim, max(1, (k_dim + qplan.weight_block[1] - 1) // qplan.weight_block[1])) if qplan.weight_block else (n_dim,))
            q_contract = replace(q_contract, activation_scale_format=EMPTY_SLOT, scale_format=EMPTY_SLOT, weight_scale_format=Slot.of(out_dt), weight_scale_shape=Slot.of(w_sc_sh))
        mat_decl = updated.execution.matrix.value_or(MatrixExecutionDeclaration())
        if m_dim > 0 and n_dim > 0 and k_dim > 0 and not mat_decl.matrix_shape.present:
            mat_decl = replace(mat_decl, matrix_shape=Slot.of((m_dim, n_dim, k_dim)), b_transposed=Slot.of(not is_weight_only))
        ports_up = replace(updated.ports, layout_b=Slot.of("NZ")) if qplan.weight_layout == WeightLayout.NZ.value and not updated.ports.layout_b.present else updated.ports
        return replace(updated, quant=q_contract, ports=ports_up, logical_attrs=replace(updated.logical_attrs, weight_dtype=Slot.of(qplan.weight_dtype)), execution=replace(updated.execution, matrix=Slot.of(mat_decl)))
    if updated.semantic_kind in {OpKind.GEMM, OpKind.GROUPED_GEMM} and m_dim > 0 and n_dim > 0 and k_dim > 0:
        mat_decl = updated.execution.matrix.value_or(MatrixExecutionDeclaration())
        if not mat_decl.matrix_shape.present:
            updated = replace(updated, execution=replace(updated.execution, matrix=Slot.of(replace(mat_decl, matrix_shape=Slot.of((m_dim, n_dim, k_dim)), b_transposed=Slot.of(True)))))
    return updated


def _emit_linear_proj(
    emitter: SinglePassFfnEmitter,
    x: TensorValue,
    *,
    weight_shape: tuple[int, int],
    qplan: LinearQuantPlan,
    output_dtype: DTypeCode,
    name: str,
    control_deps: tuple[NodeId, ...] = (),
    matrix_deps: tuple[NodeId, ...] = (),
    stream: str = "",
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    proj_output_dtype: DTypeCode | None = None,
    category: FfnCategory | None = None,
    quant_category: FfnCategory | None = None,
    ffn_role: Slot[Literal["gate_up", "gate", "up", "activation", "down"]] = EMPTY_SLOT,
    linear_role: Slot[OpFamilyId] = EMPTY_SLOT,
    dense_situ_mx_quant_semantics: bool = False,
) -> TensorValue:
    def _finalize_linear(node: SsaOpSpec) -> SsaOpSpec:
        return _finalize_proj_node(
            node, qplan=qplan if (qplan.act_quant_kind != ActivationQuant.NONE.value or qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}) else None,
            output_dtype=output_dtype, category=category, ffn_role=ffn_role, linear_role=linear_role, capture=capture,
        )

    if qplan.act_quant_kind == ActivationQuant.NONE.value:
        eff_dt = x.dtype
        control_deps = (*control_deps, *matrix_deps)
        if qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}:
            return emitter.matmul(
                x, weight_shape=(weight_shape[1], weight_shape[0]), transpose_b=False,
                output_dtype=Slot.of(eff_dt), weight_dtype=Slot.of(qplan.weight_dtype),
                compute_dtype=Slot.of(eff_dt), control_deps=control_deps, name=name, stream=stream, capture=capture,
                configure=_finalize_linear,
            )
        return emitter.matmul(
            x, weight_shape=weight_shape, transpose_b=True, output_dtype=Slot.of(eff_dt),
            weight_dtype=Slot.of(eff_dt), compute_dtype=Slot.of(eff_dt), control_deps=control_deps,
            name=name, stream=stream, capture=capture, configure=_finalize_linear,
        )
    q_pair = _emit_quant_node(
        emitter, x, qplan=qplan, name=f"{name}_quant", stream=stream, control_deps=control_deps,
        capture=capture, category=quant_category, dense_situ_mx_semantics=dense_situ_mx_quant_semantics,
    )
    eff_out_dt = proj_output_dtype if proj_output_dtype is not None else output_dtype
    out = emitter.matmul(
        q_pair.payload, weight_shape=weight_shape, transpose_b=True, output_dtype=Slot.of(eff_out_dt),
        weight_dtype=Slot.of(qplan.weight_dtype), compute_dtype=Slot.of(qplan.quant_act_dtype),
        name=name, stream=stream, capture=capture, configure=_finalize_linear, control_deps=matrix_deps,
    )
    if eff_out_dt != output_dtype:
        cast_term = vector_cast("cast_out", "x", out.layout.shape, eff_out_dt, output_dtype)
        out = emitter.vector_ssa(
            (cast_term,), ((PortName("x"), out),),
            family=make_op_family("cast"), name=f"{name}.output_cast", stream=stream, capture=capture,
        )
    return out


def _emit_grouped_proj(
    emitter: SinglePassFfnEmitter,
    x: TensorValue,
    *,
    weight_shape: tuple[int, int, int],
    group_rows: tuple[int, ...],
    qplan: LinearQuantPlan,
    output_dtype: DTypeCode,
    name: str,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    skip_act_quant: bool = False,
    mc2_cap: int = 0,
    configure: _ConfigureOp | None = None,
) -> TensorValue:
    gl_enc = expert_group_encoding(qplan, mc2_cap, group_rows)
    eff_q = qplan if (qplan.act_quant_kind != ActivationQuant.NONE.value or qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}) else None
    comb_fin = _compose_specs(
        lambda n: _finalize_proj_node(n, qplan=eff_q, output_dtype=output_dtype, capture=capture),
        configure,
    )
    if qplan.act_quant_kind == ActivationQuant.NONE.value:
        eff_dt = x.dtype
        return emitter.grouped_matmul(
            x, weight_shape=weight_shape, group_rows=group_rows, transpose_b=True,
            weight_layout="NZ", group_list_encoding=gl_enc, output_dtype=Slot.of(eff_dt),
            weight_dtype=Slot.of(eff_dt), compute_dtype=Slot.of(eff_dt), name=name, capture=capture,
            configure=comb_fin,
        )
    if skip_act_quant:
        act_in = x
    else:
        def _mc2_q_fin(node: SsaOpSpec) -> SsaOpSpec:
            base_port = node.logical_outputs[0].name if node.logical_outputs else "output"
            ports: tuple[str, ...] = (
                (base_port, "payload", "out", "y", "activation_scales")
                if name == "expert_up" else (base_port, "payload", "out", "y")
            )
            return with_capacity_outputs(node, mc2_cap, expand_ports=frozenset(ports))

        q_fin: _ConfigureOp | None = _mc2_q_fin if mc2_cap > 0 else None
        act_in = _emit_quant_node(
            emitter, x, qplan=qplan, name=f"{name}_quant", capture=capture,
        ).payload if q_fin is None else emitter.dynamic_mx_quant(
            x, dtype=qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=f"{name}_quant",
            configure=_compose_specs(lambda n: _finalize_quant_node(n, qplan=qplan, capture=capture), q_fin),
        ).payload if qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value else emitter.dynamic_quant(
            x, dtype=qplan.quant_act_dtype, scale_dtype=qplan.scale_dtype.value,
            group=qplan.activation_group_size, name=f"{name}_quant",
            configure=_compose_specs(lambda n: _finalize_quant_node(n, qplan=qplan, capture=capture), q_fin),
        ).payload
    return emitter.grouped_matmul(
        act_in, weight_shape=weight_shape, group_rows=group_rows, transpose_b=True,
        weight_layout=qplan.weight_layout, group_list_encoding=gl_enc,
        output_dtype=Slot.of(output_dtype), weight_dtype=Slot.of(qplan.weight_dtype),
        compute_dtype=Slot.of(qplan.quant_act_dtype), name=name, capture=capture,
        configure=comb_fin,
    )


def _activation_semantics(activation: ActivationScalarSpec) -> NormPointwiseSemantics:
    return NormPointwiseSemantics("pointwise", EMPTY_SLOT, 0.0, False, False, "none", "none", EMPTY_SLOT, activation, EMPTY_SLOT)


def _emit_situ_eager_chain(
    emitter: SinglePassFfnEmitter,
    gate_up: TensorValue,
    local_inter: int,
    plan: LayerPlan,
    *,
    name: str,
    prefix: str,
    stream: str = "",
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    capacity_rows: int = 0,
    terminal_finalize: _ConfigureOp | None = None,
) -> TensorValue:
    """Emit the eager SiTU activation SSA chain (Cast/Divs/Tanh/Muls/Sigmoid/Mul/Cast)."""
    rows = max(gate_up.layout.shape[0], capacity_rows)
    gate_up_eff = (
        replace(gate_up, layout=TensorLayout.contiguous((rows, gate_up.layout.shape[1])))
        if rows > gate_up.layout.shape[0] else gate_up
    )
    src_dt, fp32 = gate_up.dtype, DTypeCode.FP32
    shape = (rows, local_inter)
    act = ActivationScalarSpec("situ", beta=float(plan.activation_situ_beta), linear_beta=plan.activation_situ_linear_beta)
    native_map: dict[str, tuple[str, str]] = {
        "convert": ("Cast", cann_symbols.Cast), "div": ("RealDiv", cann_symbols.Divs),
        "tanh": ("Tanh", cann_symbols.Tanh), "mul": ("Mul", cann_symbols.Mul), "sigmoid": ("Sigmoid", cann_symbols.Sigmoid),
    }
    pw = OpPointwiseContract(activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"))
    gate_narrow = emitter.narrow(gate_up_eff, axis=1, start=0, length=local_inter, shared_temporary=f"{prefix}.{name}.gate")
    up_narrow = emitter.narrow(gate_up_eff, axis=1, start=local_inter, length=local_inter, shared_temporary=f"{prefix}.{name}.up")
    values: dict[str, TensorValue] = {}
    last_val: TensorValue | None = None

    def emit(term: VectorTermBinding, *, terminal: bool = False) -> TensorValue:
        nonlocal last_val
        refs = tuple(arg for arg in term.operands if isinstance(arg, str))
        named_inputs = tuple((PortName(ref), values[ref]) for ref in refs)
        step_name = name if terminal else f"{name}.{term.result}"
        native, symbol = native_map[term.operation]
        if term.operation == ExpertOperation.MUL.value and len(refs) == 1:
            symbol = cann_symbols.Muls
        fam = make_op_family("cast" if term.operation == ExpertOperation.CONVERT.value else "elementwise")
        call = NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(native,))
        sem_fam = term.operation if term.operation in {ExpertOperation.SIGMOID, ExpertOperation.TANH} else ""
        in_dt = Slot.of(term.conversion.value.src_dtype) if term.conversion.present else EMPTY_SLOT
        ctrl_deps = (NodeId(last_val.producer),) if (last_val is not None and last_val.producer not in {val.producer for _, val in named_inputs}) else ()

        def _fin_step(node: SsaOpSpec) -> SsaOpSpec:
            low = replace(node.execution.lowering, semantic_family=Slot.of(OpFamilyId(sem_fam))) if sem_fam else node.execution.lowering
            q = replace(node.quant, input_dtype=in_dt) if in_dt.present else node.quant
            out_n = replace(node, quant=q, execution=replace(node.execution, pointwise=pw, lowering=low))
            if terminal and terminal_finalize is not None:
                return terminal_finalize(out_n)
            return out_n

        emitted = emitter.vector_ssa(
            (term,), named_inputs, name=step_name, family=fam, native_call=Slot.of(call),
            situ=Slot.of(act), compute_dtype=Slot.of(fp32), control_deps=ctrl_deps,
            stream=stream, capture=capture, configure=_fin_step,
        )
        values[term.result] = emitted
        last_val = emitted
        return emitted

    first_branch_val: TensorValue = gate_narrow
    for branch, branch_narrow in (("gate", gate_narrow), ("up", up_narrow)):
        slice_name = f"{name}.{branch}_slice"
        b_ref = emitter.new_builder()
        tv = b_ref.materialize_view(branch_narrow, name=slice_name, shared_temporary=f"{prefix}.{name}.{branch}")
        if last_val is not None:
            b_ref.add_control_dep(tv, last_val)
        if capture.present:
            b_ref.configure_node(tv, SsaNodeContractSpec(capture=capture))
        for node in b_ref.emit_logical_nodes(stream=stream):
            emitter.append_finalized(node)
        branch_src = tv
        if branch == MoeScope.GATE:
            first_branch_val = branch_src
        if src_dt != fp32:
            values[f"{branch}_in"] = branch_src
            emit(vector_cast(branch, f"{branch}_in", shape, src_dt, fp32))
        else:
            values[branch] = branch_src
            last_val = branch_src
    out_val: TensorValue = first_branch_val
    for term in situ_terms("gate", "up", shape, act):
        out_val = emit(term, terminal=(term.result == EpilogueResult.SITU_PRODUCT and src_dt == fp32))
    if src_dt != fp32:
        out_val = emit(vector_cast("cast_out", "situ_product", shape, fp32, src_dt), terminal=True)
    return out_val


def _emit_clipped_swiglu(
    emitter: SinglePassFfnEmitter, packed: TensorValue, width: int, activation: ActivationScalarSpec,
    *, name: str, stream: str, capture: Slot[PhysicalCaptureDeclaration], configure: _ConfigureOp,
) -> TensorValue:
    """Emit the two packed views and the ordered pointwise calls of unfused clipped SwiGLU."""
    shape, dtype = (packed.layout.shape[0], width), packed.dtype
    limit = activation.clamp_limit.value
    prefix = f"{emitter.ctx.prefix}.{name}"
    gate = emitter.narrow(packed, axis=1, start=0, length=width, shared_temporary=f"{prefix}.gate")
    up = emitter.narrow(packed, axis=1, start=width, length=width, shared_temporary=f"{prefix}.up")

    def emit(
        abi: str, kernel: str, terms: tuple[VectorTermBinding, ...],
        inputs: tuple[tuple[PortName, TensorValue], ...], *, after: tuple[NodeId, ...] = (), terminal: bool = False,
    ) -> TensorValue:
        result = terms[-1].result
        return emitter.vector_ssa(
            terms, inputs, name=name if terminal else f"{name}.{result}",
            output_bindings=((PortName(result), PortName("y")),) if terminal else (),
            native_call=Slot.of(NativeCallDeclaration(abi_id=Slot.of(abi), native_kinds=(kernel,))),
            stream=stream, capture=capture, control_deps=after, configure=configure if terminal else None,
        )

    gate_clamp = emit(
        cann_symbols.Clamp, "ClipByValueV2",
        (VectorTermBinding("gate_clamp", "binary", "min", ("gate", limit), shape, dtype),),
        ((PortName("gate"), gate),),
    )
    up_clamp = emit(
        cann_symbols.Clamp, "ClipByValueV2",
        (
            VectorTermBinding("up_clamp_lo", "binary", "max", ("up", -limit), shape, dtype),
            VectorTermBinding("up_clamp", "binary", "min", ("up_clamp_lo", limit), shape, dtype),
        ),
        ((PortName("up"), up),), after=(NodeId(gate_clamp.producer),),
    )
    scaled = emit(
        cann_symbols.Muls, "Muls",
        (VectorTermBinding("gate_muls", "binary", "mul", ("gate_clamp", activation.alpha), shape, dtype),),
        ((PortName("gate_clamp"), gate_clamp),), after=(NodeId(up_clamp.producer),),
    )
    sigmoid = emit(
        cann_symbols.Sigmoid, "Sigmoid",
        (VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate_muls",), shape, dtype),),
        ((PortName("gate_muls"), scaled),),
    )
    gated = emit(
        cann_symbols.Mul, "Mul",
        (VectorTermBinding("gate_mul", "binary", "mul", ("gate_clamp", "gate_sigmoid"), shape, dtype),),
        ((PortName("gate_clamp"), gate_clamp), (PortName("gate_sigmoid"), sigmoid)),
    )
    shifted = emit(
        cann_symbols.Adds, "Add",
        (VectorTermBinding("up_add", "binary", "add", ("up_clamp", activation.beta), shape, dtype),),
        ((PortName("up_clamp"), up_clamp),), after=(NodeId(gated.producer),),
    )
    return emit(
        cann_symbols.Mul, "Mul",
        (VectorTermBinding("prod_mul", "binary", "mul", ("gate_mul", "up_add"), shape, dtype),),
        ((PortName("gate_mul"), gated), (PortName("up_add"), shifted)), terminal=True,
    )


def _finalize_gated_act_node(
    node: SsaOpSpec,
    *,
    category: FfnCategory | None = None,
    ffn_role: Slot[Literal["gate_up", "gate", "up", "activation", "down"]] = EMPTY_SLOT,
    is_step5: bool = False,
    extra_finalize: _ConfigureOp | None = None,
) -> SsaOpSpec:
    updated = node
    if is_step5:
        updated = replace(
            updated, source_boundary="kernel",
            logical_attrs=replace(updated.logical_attrs, activation_kind=Slot.of("swiglustep")),
            execution=replace(updated.execution, pointwise=replace(updated.execution.pointwise, activation=Slot.of("swiglustep"))),
        )
    if category is not None or ffn_role.present:
        updated = replace(
            updated,
            execution=replace(
                updated.execution,
                moe=replace(
                    updated.execution.moe,
                    ffn_category=Slot.of(category) if category is not None else updated.execution.moe.ffn_category,
                    ffn_role=ffn_role if ffn_role.present else updated.execution.moe.ffn_role,
                ),
            ),
        )
    return extra_finalize(updated) if extra_finalize is not None else updated


def _emit_gated_activation(
    emitter: SinglePassFfnEmitter,
    gate_up: TensorValue,
    local_inter: int,
    plan: LayerPlan,
    *,
    name: str,
    is_shared: bool = False,
    fused_member: bool = False,
    stream: str = "",
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    fuse_situ: bool = False,
    capacity_rows: int = 0,
    category: FfnCategory | None = None,
    ffn_role: Slot[Literal["gate_up", "gate", "up", "activation", "down"]] = EMPTY_SLOT,
    configure: _ConfigureOp | None = None,
) -> TensorValue:
    """Emit merged gated activation (SwiGLU, Clipped/Step SwiGLU, GeGLU, or SiTU)."""
    out_shape, act = (gate_up.layout.shape[0], local_inter), plan.activation_kind
    limit = float(plan.swiglu_shared_limit if is_shared and plan.swiglu_shared_limit > 0.0 else plan.swiglu_limit)
    prefix = emitter.ctx.prefix
    def _finalize_base(node: SsaOpSpec) -> SsaOpSpec:
        return _finalize_gated_act_node(
            node, category=category, ffn_role=ffn_role, extra_finalize=configure,
        )

    if _uses_unfused_geglu(plan):
        eff_gate_up = (
            replace(gate_up, layout=TensorLayout.contiguous((capacity_rows, gate_up.layout.shape[1])))
            if capacity_rows > gate_up.layout.shape[0] else gate_up
        )
        gate_v = emitter.narrow(eff_gate_up, axis=1, start=0, length=local_inter, shared_temporary=f"{prefix}.{name}.gate")
        up_v = emitter.narrow(eff_gate_up, axis=1, start=local_inter, length=local_inter, shared_temporary=f"{prefix}.{name}.up")
        return _emit_split_gated_activation_ssa(emitter, gate_v, up_v, plan, name=name, stream=stream, capture=capture, configure=_finalize_base)
    if plan.uses_gelu:
        geglu_call = NativeCallDeclaration(
            native_kinds=("aclnnGeGlu",),
            outputs=(
                TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of(out_shape)),
                TensorGeometry(PortName("out_gelu"), Slot.of(gate_up.dtype), Slot.of(out_shape)),
            ),
        )
        return emitter.native_vector(
            ((PortName("self"), gate_up),), family=make_op_family("geglu"),
            native_call=Slot.of(geglu_call), semantics=Slot.of(_activation_semantics(ActivationScalarSpec("geglu"))),
            name=name, stream=stream, capture=capture, configure=_finalize_base,
        )[0]
    if act == FfnActivation.SITU:
        if fuse_situ:
            dt = gate_up.dtype
            item_b = dtype_bytes(dt.value)
            packed = gate_up.layout.shape
            src_port = TensorPortContract("x", "ND", dt, packed, packed, math.ceil(math.prod(packed) * item_b), math.ceil(math.prod(packed) * item_b))
            out_port = TensorPortContract("output", "ND", dt, out_shape, out_shape, math.ceil(math.prod(out_shape) * item_b), math.ceil(math.prod(out_shape) * item_b))
            situ_spec = ActivationScalarSpec("situ", beta=float(plan.activation_situ_beta), linear_beta=plan.activation_situ_linear_beta)
            situ_sem = situ_vector_semantics(src_port, out_port, situ_spec)
            pw_s = OpPointwiseContract(activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"))
            situ_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(dt), Slot.of(out_shape)),))

            def _fin_situ(node: SsaOpSpec) -> SsaOpSpec:
                return _finalize_base(replace(
                    node, semantics=Slot.of(situ_sem),
                    quant=replace(node.quant, compute_dtype=Slot.of(DTypeCode.FP32)),
                    execution=replace(node.execution, pointwise=pw_s),
                ))

            return emitter.native_vector(
                ((PortName("x"), gate_up),), family=make_op_family("situ"),
                output_dtype=Slot.of(dt), native_call=Slot.of(situ_call),
                name=name, stream=stream, capture=capture, configure=_fin_situ,
            )[0]
        return _emit_situ_eager_chain(
            emitter, gate_up, local_inter, plan, name=name, prefix=prefix,
            stream=stream, capture=capture, capacity_rows=capacity_rows, terminal_finalize=_finalize_base,
        )
    if act == FfnActivation.SWIGLUOAI or (act == FfnActivation.SILU and limit > 0.0):
        is_step5 = act == FfnActivation.SILU and math.isclose(limit, _STEP5_SWIGLU_LIMIT)
        spec = ActivationScalarSpec("clipped_swiglu", alpha=float(plan.swiglu_alpha), beta=float(plan.swiglu_beta), clamp_limit=Slot.of(limit))
        if (
            not is_step5 and not fused_member and min(out_shape) > 0
            and emitter.rctx.scenario.stack_policy_bundle.sp_norm.expands_clipped_swiglu
        ):
            return _emit_clipped_swiglu(
                emitter, gate_up, local_inter, spec, name=name, stream=stream, capture=capture, configure=_finalize_base,
            )
        clipped_call = (
            NativeCallDeclaration(outputs=(TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of(out_shape)),))
            if is_step5
            else NativeCallDeclaration(native_kinds=("aclnnClippedSwiglu",), outputs=(TensorGeometry(PortName("y"), Slot.of(gate_up.dtype), Slot.of(out_shape)),))
        )

        def _finalize_step(node: SsaOpSpec) -> SsaOpSpec:
            return _finalize_gated_act_node(
                node, category=category, ffn_role=ffn_role, is_step5=is_step5, extra_finalize=configure,
            )

        return emitter.native_vector(
            ((PortName("x"), gate_up),), family=make_op_family("swiglu"),
            native_call=Slot.of(clipped_call), semantics=Slot.of(_activation_semantics(spec)),
            name=name, stream=stream, capture=capture, configure=_finalize_step,
        )[0]
    swiglu_call = NativeCallDeclaration(native_kinds=("aclnnSwiGlu",), outputs=(TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of(out_shape)),))
    return emitter.native_vector(
        ((PortName("x"), gate_up),), family=make_op_family("swiglu"),
        native_call=Slot.of(swiglu_call), semantics=Slot.of(_activation_semantics(ActivationScalarSpec("swiglu"))),
        name=name, stream=stream, capture=capture, configure=_finalize_base,
    )[0]


def _build_swiglu_mx_quant_semantics(
    rows: int, width: int, act_dtype: DTypeCode, out_dtype: DTypeCode, producer_op_id: str,
) -> VectorSemantics:
    """Build exact SwiGLU + block-32 MXFP8 quantize ``VectorSemantics``."""
    in_sh, out_sh, sc_sh = (rows, 2 * width), (rows, width), (rows, max(1, width // 64), 2)
    in_b = round(rows * 2 * width * dtype_bytes(act_dtype.value))
    out_b = round(rows * width * dtype_bytes(out_dtype.value))
    sc_b = rows * max(1, width // 32)
    bits = round(dtype_bytes(act_dtype.value) * 8)
    gate_idx = BitAffineIndexMap(out_sh, 0, (2 * width * bits, bits), bits)
    up_idx = BitAffineIndexMap(out_sh, width * bits, (2 * width * bits, bits), bits)
    terms: tuple[VectorTermBinding, ...] = (
        VectorTermBinding("gate", "indexed_move", "slice", ("x",), out_sh, act_dtype, source_index=Slot.of(gate_idx)),
        VectorTermBinding("up", "indexed_move", "slice", ("x",), out_sh, act_dtype, source_index=Slot.of(up_idx)),
        vector_cast("gate_f32", "gate", out_sh, act_dtype, DTypeCode.FP32),
        vector_cast("up_f32", "up", out_sh, act_dtype, DTypeCode.FP32),
        VectorTermBinding("gate_sig", "unary", "sigmoid", ("gate_f32",), out_sh, DTypeCode.FP32),
        VectorTermBinding("gate_silu", "binary", "mul", ("gate_f32", "gate_sig"), out_sh, DTypeCode.FP32),
        VectorTermBinding("swiglu_product", "binary", "mul", ("gate_silu", "up_f32"), out_sh, DTypeCode.FP32),
        *mx_quant_terms("swiglu_product", out_sh, sc_sh, out_dtype, 32),
    )
    in_port = TensorPortContract("output", "ND", act_dtype, in_sh, in_sh, in_b, in_b, producer_op_id=producer_op_id, producer_port_name="output")
    pay_port = TensorPortContract("payload", "ND", out_dtype, out_sh, out_sh, out_b, out_b)
    sc_port = TensorPortContract("activation_scales", "ND", DTypeCode.FP8_E8M0, sc_sh, sc_sh, sc_b, sc_b)
    return VectorSemantics(
        inputs=((PortName("x"), in_port),), terms=terms,
        outputs=((PortName("mx_payload"), pay_port), (PortName("mx_scales"), sc_port)),
        independent_rows=rows,
    )


def _emit_fused_activation_quant_tail(
    emitter: SinglePassFfnEmitter, src: TensorValue, *,
    local_inter: int, act_dtype: DTypeCode, qplan: LinearQuantPlan,
    swi_name: str, q_name: str, recipe_act: Literal["swiglu", "situ"],
    stream: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    category: FfnCategory | None = None, build_tail_node: Callable[[SsaOpSpec, int, str, str], SsaOpSpec],
    configure: _ConfigureOp | None = None,
) -> TensorValue:
    """Emit a fused activation+quant tail node using explicit producer port wiring."""
    rows, prefix = src.layout.shape[0], emitter.ctx.prefix
    swi_id, q_id = f"{prefix}.{swi_name}", f"{prefix}.{q_name}"
    params = ffn_quant_params(qplan)
    builder = emitter.new_builder()
    outputs = builder.quantized_gate(src, width=local_inter, params=params, name=q_name)

    def gate_spec(spec: SsaOpSpec) -> SsaOpSpec:
        tail = _finalize_quant_node(spec, qplan=qplan, stream=stream, capture=capture, category=category)
        fusion = replace(tail.execution.fusion, fusion_semantic_ids=(swi_id, q_id), member_recipes=(recipe_act, "quantize"))
        quant = quant_output_contract(act_dtype, local_inter, tail.logical_outputs[1], params)
        base = replace(tail, quant=quant, execution=replace(tail.execution, fusion=fusion))
        return build_tail_node(base, rows, swi_id, q_id)

    for node in builder.emit_logical_nodes(configure=_compose_specs(gate_spec, configure)):
        emitter.append_finalized(node)
    return outputs.payload


def _emit_fused_swiglu_mx_quant(
    emitter: SinglePassFfnEmitter, up_val: TensorValue, *, local_inter: int, qplan: LinearQuantPlan,
    act_dtype: DTypeCode, swi_name: str, q_name: str, stream: str = "",
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, category: FfnCategory | None = None,
    configure: _ConfigureOp | None = None,
) -> TensorValue:
    """Emit compound ``_C_ascend.npu_swiglu_group_quant`` directly in single forward pass."""
    def _cfg(base: SsaOpSpec, rows: int, _swi: str, _q: str) -> SsaOpSpec:
        sem = _build_swiglu_mx_quant_semantics(rows, local_inter, act_dtype, qplan.quant_act_dtype, up_val.producer)
        sym = SymbolName("_C_ascend.npu_swiglu_group_quant")
        return replace(base, semantics=Slot.of(sem), execution=replace(base.execution, lowering=replace(base.execution.lowering, aclnn_symbol=Slot.of(sym), kernel=Slot.of(sym), native_kinds=(sym,))))

    return _emit_fused_activation_quant_tail(emitter, up_val, local_inter=local_inter, act_dtype=act_dtype, qplan=qplan, swi_name=swi_name, q_name=q_name, recipe_act="swiglu", stream=stream, capture=capture, category=category, build_tail_node=_cfg, configure=configure)


def _emit_fused_situ_mx(
    emitter: SinglePassFfnEmitter, gate_up: TensorValue, *, local_inter: int, plan: LayerPlan,
    qplan: LinearQuantPlan, swi_name: str, q_name: str, stream: str = "",
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, category: FfnCategory | None = None,
) -> TensorValue:
    """Emit compound ``SituMxQuant`` directly in single forward pass."""
    def _cfg(base: SsaOpSpec, rows: int, _swi: str, _q: str) -> SsaOpSpec:
        out_dt = base.logical_outputs[0].dtype if base.logical_outputs else DTypeCode.FP8_E4M3
        packed_p = TensorPortContract("packed", "ND", DTypeCode.BF16, (rows, 2 * local_inter), (rows, 2 * local_inter), rows * 2 * local_inter * 2, rows * 2 * local_inter * 2)
        pay_p = TensorPortContract("payload", "ND", out_dt, (rows, local_inter), (rows, local_inter), rows * local_inter, rows * local_inter)
        sc_p = TensorPortContract("activation_scales", "ND", DTypeCode.FP8_E8M0, (rows, local_inter // 64, 2), (rows, local_inter // 64, 2), rows * (local_inter // 32), rows * (local_inter // 32))
        vec = situ_vector_semantics(packed_p, pay_p, ActivationScalarSpec("situ", beta=float(plan.activation_situ_beta), linear_beta=plan.activation_situ_linear_beta), scales=Slot.of(sc_p), group_size=32)
        nat_call = NativeCallDeclaration(abi_id=Slot.of(_SITU_MX_ABI), native_kinds=("SituMxQuant",))
        return replace(
            base, semantics=Slot.of(vec), logical_attrs=replace(base.logical_attrs, native_kind=Slot.of(SymbolName("SituMxQuant"))),
            execution=replace(base.execution, pointwise=OpPointwiseContract(activation=Slot.of("situ")), lowering=replace(base.execution.lowering, native_kind=Slot.of(SymbolName("SituMxQuant")), native_implementation=Slot.of(nat_call))),
        )

    return _emit_fused_activation_quant_tail(emitter, gate_up, local_inter=local_inter, act_dtype=gate_up.dtype, qplan=qplan, swi_name=swi_name, q_name=q_name, recipe_act="situ", stream=stream, capture=capture, category=category, build_tail_node=_cfg)


def _emit_fused_dequant_situ(
    emitter: SinglePassFfnEmitter, gate_up: TensorValue, *, local_inter: int, act_dtype: DTypeCode,
    qplan: LinearQuantPlan, swi_name: str, q_name: str, stream: str = "",
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, category: FfnCategory | None = None,
) -> TensorValue:
    """Emit compound ``DequantSituQuant`` directly in single forward pass."""
    def _cfg(base: SsaOpSpec, rows: int, _swi: str, _q: str) -> SsaOpSpec:
        sym = cann_symbols.DequantSituQuant
        call = NativeCallDeclaration(abi_id=Slot.of(sym), native_kinds=("DequantSituQuant",), inputs=(TensorGeometry(PortName("x"), Slot.of(act_dtype), Slot.of((rows, 2 * local_inter))),), outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((rows, local_inter))), TensorGeometry(PortName("y_scale"), Slot.of(DTypeCode.FP32), Slot.of((rows,)))))
        return replace(
            base, semantic_kind="situ", semantics=EMPTY_SLOT, logical_attrs=replace(base.logical_attrs, native_kind=Slot.of(SymbolName("DequantSituQuant"))),
            execution=replace(base.execution, pointwise=OpPointwiseContract(activation=Slot.of("situ")), lowering=replace(base.execution.lowering, native_kind=Slot.of(SymbolName("DequantSituQuant")), aclnn_symbol=Slot.of(SymbolName(sym)), kernel=Slot.of(SymbolName(sym)), native_kinds=(SymbolName("DequantSituQuant"),), native_implementation=Slot.of(call))),
        )

    return _emit_fused_activation_quant_tail(emitter, gate_up, local_inter=local_inter, act_dtype=act_dtype, qplan=qplan, swi_name=swi_name, q_name=q_name, recipe_act="situ", stream=stream, capture=capture, category=category, build_tail_node=_cfg)


def _finalize_routed_expert_gemm(
    node: SsaOpSpec, *, ctx: LayerBuildContext, dispatch: MoeDispatchArtifacts,
    slot_kind: Literal["gate_up", "down"], top_k: int, capture: Slot[PhysicalCaptureDeclaration],
    expand_mc2_capacity: bool = False,
) -> SsaOpSpec:
    """Attach routed expert contract fields onto ``expert_up``, ``expert_down``, or fused ``expert_down_quant``."""
    rctx, eplb = ctx.replica_ctx, dispatch.eplb
    ep = rctx.scenario.parallel.ep
    force_eplb_ledger = dispatch.force_eplb_ledger
    mc2_cap = dispatch.mc2_bundle.capacity_rows if (dispatch.decision.mode == CommKind.MC2_STAGED.value and dispatch.mc2_bundle is not None) else 0
    valid_tokens = dispatch.partition.global_valid_tokens
    valid_tokens_slot = Slot.of(valid_tokens) if valid_tokens > 0 else EMPTY_SLOT
    lin_role = Slot.of(OpFamilyId("moe.expert.up" if slot_kind == MoeScope.GATE_UP.value else "moe.expert.down"))
    moe_patch = replace(
        node.execution.moe, ffn_category=Slot.of("routed_expert"), num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k),
        expert_slot_weight_kind=Slot.of(slot_kind), expected_active_experts=dispatch.expected_active_experts,
        routing_basis=Slot.of("probability_moments") if dispatch.expected_active_experts.present else node.execution.moe.routing_basis,
        routing_realization=EMPTY_SLOT if dispatch.expected_active_experts.present else (dispatch.ep_routing if ep > 1 else node.execution.moe.routing_realization),
        assignment_ledger=force_eplb_ledger if force_eplb_ledger.present else node.execution.moe.assignment_ledger,
        routing_valid_tokens=valid_tokens_slot if (valid_tokens_slot.present and node.semantic_kind == OpKind.GROUPED_GEMM.value) else node.execution.moe.routing_valid_tokens,
    )
    ports_up, ops_up, q_up = node.ports, node.execution.operands, node.quant
    mat_decl = node.execution.matrix.value_or(MatrixExecutionDeclaration())
    low_up = replace(node.execution.lowering, matrix_weight_bank_groups=Slot.of(eplb.local_physical_experts), linear_role=lin_role)
    attrs_up = replace(node.logical_attrs, linear_role=lin_role)
    if node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 and node.logical_inputs and len(node.logical_inputs[0].shape) >= 2:
        m_dim, n_dim, k_dim = node.logical_outputs[0].shape[0], node.logical_outputs[0].shape[-1], node.logical_inputs[0].shape[-1]
        if not mat_decl.matrix_shape.present:
            mat_decl = replace(mat_decl, matrix_shape=Slot.of((m_dim, n_dim, k_dim)), b_transposed=Slot.of(True))
    if q_up.weight_layout == Slot.of(WeightLayout.NZ.value) and not ports_up.layout_b.present:
        ports_up = replace(ports_up, layout_b=Slot.of("NZ"))
    disp_op_id = dispatch.dispatch_op_id
    if slot_kind == MoeScope.GATE_UP.value and dispatch.dispatch_quantized:
        prod = Slot.of(NodeId(dispatch.reorder_op_id or disp_op_id))
        ports_up = replace(ports_up, input_bindings=EMPTY_SLOT, activation_producer=prod, payload_producer=prod)
        ops_up = Slot.of(replace(ops_up.value_or(OperandExecutionDeclaration()), activation_scale_producer=prod))
        sc_sh = dispatch.mc2_bundle.scale_shape if dispatch.mc2_bundle is not None else dispatch.dispatch_scale_shape
        sc_b = dispatch.mc2_bundle.scale_bytes if dispatch.mc2_bundle is not None else dispatch.dispatch_scale_bytes
        if sc_b:
            q_up = replace(q_up, activation_scale_shape=Slot.of(sc_sh), activation_scale_bytes=Slot.of(float(sc_b)))
    if mc2_cap > 0 and node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 and mc2_cap > node.logical_outputs[0].shape[0]:
        out_sh, out_nm = node.logical_outputs[0].shape, node.logical_outputs[0].name
        in_k = node.logical_inputs[0].shape[-1] if node.logical_inputs and len(node.logical_inputs[0].shape) >= 2 else out_sh[-1]
        if expand_mc2_capacity:
            cap_sh, cap_b = (mc2_cap, out_sh[-1]), round(mc2_cap * out_sh[-1] * dtype_bytes(node.logical_outputs[0].dtype.value))
            cap_lay = TensorLayoutDeclaration(shape=Slot.of(cap_sh), storage_shape=Slot.of(cap_sh))
            t_outs = tuple(replace(geo, shape=Slot.of(cap_sh), layout=Slot.of(cap_lay), storage_bytes=Slot.of(cap_b)) if geo.port.value == out_nm else geo for geo in ports_up.tensor_outputs)
            ports_up, node = replace(ports_up, output_layout=Slot.of(cap_lay), tensor_outputs=t_outs), replace(node, logical_outputs=(replace(node.logical_outputs[0], shape=cap_sh, logical_bytes=cap_b), *node.logical_outputs[1:]))
        else:
            ports_up = with_capacity_outputs(replace(node, ports=ports_up), mc2_cap, expand_ports=frozenset({out_nm})).ports
        mat_sh = mat_decl.matrix_shape.value if mat_decl.matrix_shape.present else ()
        active_m = mat_sh[0] if mat_sh else out_sh[0]
        if not expand_mc2_capacity or mc2_cap > active_m:
            mat_decl = replace(mat_decl, matrix_capacity_rows=Slot.of(mc2_cap), matrix_input_capacity_shape=Slot.of((mc2_cap, in_k)) if in_k > 0 else mat_decl.matrix_input_capacity_shape, matrix_output_capacity_shape=Slot.of((mc2_cap, out_sh[-1])))
    data_deps_up, ctrl_deps_up = node.data_deps, node.control_deps
    if dispatch.decision.mode in {CommKind.MC2_STAGED, CommKind.ALLGATHER}:
        if disp_op_id not in data_deps_up:
            data_deps_up = (*data_deps_up, disp_op_id)
        ops_up = Slot.of(replace(ops_up.value_or(OperandExecutionDeclaration()), group_list_producer=Slot.of(NodeId(disp_op_id)), group_list_dtype=Slot.of(DTypeCode.INT64), group_list_shape=Slot.of((eplb.local_physical_experts,))))
    elif dispatch.expert_tokens_op_id and slot_kind == MoeScope.GATE_UP.value:
        if dispatch.expert_tokens_op_id not in ctrl_deps_up:
            ctrl_deps_up = (*ctrl_deps_up, dispatch.expert_tokens_op_id)
        ops_up = Slot.of(replace(ops_up.value_or(OperandExecutionDeclaration()), group_list_producer=Slot.of(NodeId(dispatch.expert_tokens_op_id)), group_list_dtype=Slot.of(DTypeCode.INT64), group_list_shape=Slot.of((eplb.local_physical_experts,))))
    return replace(node, data_deps=data_deps_up, control_deps=ctrl_deps_up, ports=ports_up, quant=q_up, logical_attrs=attrs_up, capture=capture if capture.present else node.capture, execution=replace(node.execution, lowering=low_up, moe=moe_patch, operands=ops_up, matrix=Slot.of(mat_decl)))


def _emit_fused_routed_grouped_quant(
    emitter: SinglePassFfnEmitter, expert_in: TensorValue, *, ctx: LayerBuildContext,
    dispatch: MoeDispatchArtifacts, group_rows: tuple[int, ...], routed_qplan: LinearQuantPlan,
    latent: int, local_expert_inter: int, top_k: int, epilogue_activation: Literal["swiglu", "situ"],
    situ_mx_fused: bool, routed_cap: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Emit compound ``GroupedMatmulSwigluQuant[V2]`` or ``GroupedMatmulSituQuant`` directly in single pass."""
    rctx, plan, prefix = ctx.replica_ctx, ctx.plan, ctx.prefix
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    up_id, swi_id, q_id = f"{prefix}.expert_up", f"{prefix}.expert_swiglu", f"{prefix}.expert_down_quant"
    routed_rows = expert_in.layout.shape[0]
    mc2_cap = dispatch.mc2_bundle.capacity_rows if (dispatch.decision.mode == CommKind.MC2_STAGED.value and dispatch.mc2_bundle is not None) else 0
    tail = ffn_quantized_epilogue(q_id, (routed_rows, local_expert_inter), rctx.act_dtype, routed_qplan)

    def _finalize_fused(node: SsaOpSpec) -> SsaOpSpec:
        routed = _finalize_routed_expert_gemm(node, ctx=ctx, dispatch=dispatch, slot_kind="gate_up", top_k=top_k, capture=routed_cap)
        gate_mat = routed.execution.matrix.value_or(MatrixExecutionDeclaration())
        cap_out = Slot.of((gate_mat.matrix_capacity_rows.value, local_expert_inter)) if gate_mat.matrix_capacity_rows.present else gate_mat.matrix_output_capacity_shape
        ports_fused = replace(
            routed.ports, primary_output=Slot.of(PortName(tail.outputs[0].name)),
            output_layout=EMPTY_SLOT, tensor_outputs=(), layout_b=Slot.of("NZ"),
        )
        if mc2_cap > routed_rows:
            sized = with_capacity_outputs(
                replace(routed, logical_outputs=tail.outputs, ports=ports_fused), mc2_cap,
                expand_ports=frozenset({tail.outputs[0].name}),
            ).ports
            payload_geo, scale_geo = sized.tensor_outputs
            ports_fused = replace(sized, tensor_outputs=(payload_geo, replace(scale_geo, layout=EMPTY_SLOT)))
        if situ_mx_fused:
            out_dt = tail.outputs[0].dtype
            packed_p = TensorPortContract("packed", "ND", DTypeCode.BF16, (routed_rows, 2 * local_expert_inter), (routed_rows, 2 * local_expert_inter), routed_rows * 2 * local_expert_inter * 2, routed_rows * 2 * local_expert_inter * 2, onchip_ub_resident=True)
            pay_p = TensorPortContract("payload", "ND", out_dt, (routed_rows, local_expert_inter), (routed_rows, local_expert_inter), routed_rows * local_expert_inter, routed_rows * local_expert_inter)
            sc_p = TensorPortContract("activation_scales", "ND", DTypeCode.FP8_E8M0, (routed_rows, local_expert_inter // 64, 2), (routed_rows, local_expert_inter // 64, 2), routed_rows * (local_expert_inter // 32), routed_rows * (local_expert_inter // 32))
            vec = situ_vector_semantics(packed_p, pay_p, ActivationScalarSpec("situ", beta=float(plan.activation_situ_beta), linear_beta=plan.activation_situ_linear_beta), scales=Slot.of(sc_p), group_size=32)
            mx_epi = MxQuantEpilogueParams(epilogue_activation="situ", epilogue_quant_dtype=out_dt, epilogue_scale_plane="e8m0_block1x32", act_mx_scaled=True, weight_mx_scaled=True, act_mx_padded=True, weight_mx_padded=True, weight_scale_dtype=DTypeCode.FP8_E8M0, weight_scale_group_size=32, activation_scale_group_size=32)
            nat_call = NativeCallDeclaration(abi_id=Slot.of(_GROUPED_SITU_MX_ABI), native_kinds=("GroupedMatmulSituQuant",))
            return replace(
                routed, logical_outputs=tail.outputs, semantics=Slot.of(vec), ports=ports_fused,
                quant=replace(routed.quant, output_format=tail.quant.output_format, output_dtype=Slot.of(out_dt), weight_layout=Slot.of("FRACTAL_NZ")),
                logical_attrs=replace(routed.logical_attrs, native_kind=Slot.of(SymbolName("GroupedMatmulSituQuant")), activation_kind=Slot.of("situ")),
                execution=replace(routed.execution, pointwise=OpPointwiseContract(activation=Slot.of("situ")), fusion=replace(routed.execution.fusion, fusion_semantic_ids=(up_id, swi_id, q_id), member_recipes=("grouped_gemm", "situ", "quantize")), lowering=replace(routed.execution.lowering, native_kind=Slot.of(SymbolName("GroupedMatmulSituQuant")), native_implementation=Slot.of(nat_call)), matrix=Slot.of(replace(gate_mat, variant=Slot.of("grouped_swiglu_quant"), mx_quant=Slot.of(mx_epi), matrix_output_capacity_shape=cap_out))),
            )
        if routed_qplan.is_mx:
            mx_epi = MxQuantEpilogueParams(epilogue_activation=epilogue_activation, epilogue_quant_dtype=routed_qplan.quant_act_dtype, epilogue_scale_plane="e8m0_block1x32", act_mx_scaled=True, weight_mx_scaled=True, weight_scale_dtype=DTypeCode.FP8_E8M0, weight_scale_group_size=32, activation_scale_group_size=32)
            impl_id: Literal["grouped_matmul_swiglu_quant", "grouped_matmul_swiglu_quant_v2"] = "grouped_matmul_swiglu_quant_v2"
        else:
            mx_epi = MxQuantEpilogueParams(epilogue_activation=epilogue_activation, epilogue_quant_dtype=routed_qplan.quant_act_dtype, epilogue_scale_plane="per_token_fp32")
            impl_id = "grouped_matmul_swiglu_quant_v2" if (routed_qplan.weight_dtype == DTypeCode.INT4 or moe_policy.routed_gmm_swiglu_v2_always) else "grouped_matmul_swiglu_quant"
        pw = OpPointwiseContract(activation=Slot.of("situ")) if epilogue_activation == FfnActivation.SITU.value else routed.execution.pointwise
        la = replace(routed.logical_attrs, activation_kind=Slot.of("situ")) if epilogue_activation == FfnActivation.SITU.value else routed.logical_attrs
        return replace(
            routed, logical_outputs=tail.outputs, ports=ports_fused,
            quant=replace(routed.quant, output_format=tail.quant.output_format, output_dtype=Slot.of(routed_qplan.quant_act_dtype), weight_layout=Slot.of("FRACTAL_NZ")),
            logical_attrs=la, execution=replace(routed.execution, pointwise=pw, fusion=replace(routed.execution.fusion, fusion_semantic_ids=(up_id, swi_id, q_id), member_recipes=("grouped_gemm", epilogue_activation, "quantize")), lowering=replace(routed.execution.lowering, implementation=Slot.of(impl_id)), matrix=Slot.of(replace(gate_mat, variant=Slot.of("grouped_swiglu_quant"), mx_quant=Slot.of(mx_epi), matrix_output_capacity_shape=cap_out))),
        )

    gl_enc = expert_group_encoding(routed_qplan, mc2_cap, group_rows)
    emitter.grouped_matmul(
        expert_in, weight_shape=(dispatch.eplb.local_physical_experts, 2 * local_expert_inter, latent),
        group_rows=group_rows, transpose_b=True, weight_layout=routed_qplan.weight_layout, group_list_encoding=gl_enc,
        output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(routed_qplan.weight_dtype), compute_dtype=Slot.of(routed_qplan.quant_act_dtype),
        name="expert_down_quant", capture=routed_cap, configure=_compose_specs(lambda n: _finalize_proj_node(n, qplan=routed_qplan, output_dtype=rctx.act_dtype, capture=routed_cap), _finalize_fused),
    )
    return tail.payload


def _emit_sandwich_router_selection(
    emitter: SinglePassFfnEmitter, logits: TensorValue, *, tokens: int, experts: int, top_k: int,
    capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue]:
    """Emit TopKV2 + masked softmax renorm chain (no ``MoeGatingTopK``)."""
    ids_shape, row_shape, onehot_shape = (tokens, top_k), (tokens, 1), (tokens, top_k, experts)

    def _nv(
        name: str, fam: str, kernel: str, ins: tuple[tuple[PortName, TensorValue], ...],
        dt: DTypeCode, shape: tuple[int, ...], reduce_axes: tuple[int, ...] = (),
    ) -> TensorValue:
        call = NativeCallDeclaration(native_kinds=(kernel,), outputs=(TensorGeometry(PortName("output"), Slot.of(dt), Slot.of(shape)),))
        return emitter.native_vector(ins, family=make_op_family(fam), output_dtype=Slot.of(dt), reduce_axes=reduce_axes, native_call=Slot.of(call), name=name, capture=capture)[0]

    fp32, logits_shape = DTypeCode.FP32, (tokens, experts)
    topk_call = NativeCallDeclaration(native_kinds=("TopKV2",), outputs=(
        TensorGeometry(PortName("values"), Slot.of(fp32), Slot.of(ids_shape)),
        TensorGeometry(PortName("ids"), Slot.of(DTypeCode.INT64), Slot.of(ids_shape)),
    ))
    _, ids_v = emitter.native_vector(((PortName("x"), logits),), family=make_op_family("topk"), output_dtype=Slot.of(fp32), native_call=Slot.of(topk_call), name="select_expert_logits", capture=capture)
    scores_v = _nv("router_softmax", "softmax", "SoftmaxV2", ((PortName("x"), logits),), fp32, logits_shape)
    off_v = _nv("router_mask_off", "fill", "Fill", (), DTypeCode.INT64, (1,))
    on_v = _nv("router_mask_on", "fill", "Fill", (), DTypeCode.INT64, (1,))
    onehot_v = _nv("router_onehot", "elementwise", "OneHot", ((PortName("ids"), ids_v), (PortName("on"), on_v), (PortName("off"), off_v)), DTypeCode.INT64, onehot_shape)
    mask_v = _nv("router_mask_sum", "reduce", "ReduceSum", ((PortName("x"), onehot_v),), DTypeCode.INT64, logits_shape, reduce_axes=(1,))
    mask_f_v = _nv("router_mask_cast", "cast", "Cast", ((PortName("x"), mask_v),), fp32, logits_shape)
    masked_v = _nv("router_mask_apply", "elementwise", "Mul", ((PortName("x1"), scores_v), (PortName("x2"), mask_f_v)), fp32, logits_shape)
    total_v = _nv("router_prob_sum", "reduce", "ReduceSum", ((PortName("x"), masked_v),), fp32, row_shape, reduce_axes=(1,))
    positive_v = _nv("router_prob_positive", "elementwise", "Greater", ((PortName("x"), total_v),), DTypeCode.BOOL, row_shape)
    one_v = _nv("router_prob_fallback", "fill", "Fill", (), fp32, (1,))
    divisor_v = _nv("router_prob_divisor", "elementwise", "SelectV2", ((PortName("cond"), positive_v), (PortName("x"), total_v), (PortName("y"), one_v)), fp32, row_shape)
    renorm_v = _nv("router_prob_divide", "elementwise", "RealDiv", ((PortName("x"), masked_v), (PortName("y"), divisor_v)), fp32, logits_shape)
    gathered_v = _nv("router_gather_weights", "elementwise", "GatherElements", ((PortName("x"), renorm_v), (PortName("ids"), ids_v)), fp32, ids_shape)
    scale_table_v = emitter.input("per_expert_scale", (experts,), DTypeCode.BF16)
    expert_scale_v = _nv("router_gather_expert_scale", "elementwise", "Index", ((PortName("x"), scale_table_v), (PortName("ids"), ids_v)), DTypeCode.BF16, ids_shape)
    scale_f_v = _nv("router_expert_scale_cast", "cast", "Cast", ((PortName("x"), expert_scale_v),), fp32, ids_shape)
    weights_v = _nv("router_scale_weights", "elementwise", "Mul", ((PortName("x1"), gathered_v), (PortName("x2"), scale_f_v)), fp32, ids_shape)
    ids_i32 = _nv("router_ids_cast", "cast", "Cast", ((PortName("x"), ids_v),), DTypeCode.INT32, ids_shape)
    return weights_v, ids_i32


def _uses_unfused_geglu(plan: LayerPlan) -> bool:
    """Return True when GeGLU lowers as decomposed ``Gelu`` + ``Mul``."""
    act = plan.activation_kind
    return act in {FfnActivation.GELU_PYTORCH_TANH, FfnActivation.GELU_TANH} or (act == FfnActivation.GELU and (bool(plan.has_sandwich_norm) or plan.ffn == LayerFfn.MOE))


def _unfused_gelu_terms(shape: tuple[int, ...], dtype: DTypeCode, *, tanh_approx: bool) -> tuple[VectorTermBinding, ...]:
    if not tanh_approx:
        return (
            VectorTermBinding("z", "binary", "mul", ("x", _GELU_EXACT_INV_SQRT2), shape, dtype),
            VectorTermBinding("z_sq", "binary", "mul", ("z", "z"), shape, dtype),
            VectorTermBinding("neg_z_sq", "unary", "neg", ("z_sq",), shape, dtype),
            VectorTermBinding("gauss", "unary", "exp", ("neg_z_sq",), shape, dtype),
            VectorTermBinding("erf_scaled", "binary", "mul", ("z", "gauss"), shape, dtype),
            VectorTermBinding("cdf", "binary", "add", ("erf_scaled", 1.0), shape, dtype),
            VectorTermBinding("half_x", "binary", "mul", ("x", 0.5), shape, dtype),
            VectorTermBinding("gelu", "binary", "mul", ("half_x", "cdf"), shape, dtype),
        )
    return (
        VectorTermBinding("x_sq", "binary", "mul", ("x", "x"), shape, dtype),
        VectorTermBinding("x_cube", "binary", "mul", ("x_sq", "x"), shape, dtype),
        VectorTermBinding("cubic", "binary", "mul", ("x_cube", _GELU_TANH_CUBIC_COEFF), shape, dtype),
        VectorTermBinding("inner", "binary", "add", ("x", "cubic"), shape, dtype),
        VectorTermBinding("arg", "binary", "mul", ("inner", _GELU_SIGMOID_SCALE), shape, dtype),
        VectorTermBinding("sig", "unary", "sigmoid", ("arg",), shape, dtype),
        VectorTermBinding("gelu", "binary", "mul", ("x", "sig"), shape, dtype),
    )


def _swiglu_split_terms(shape: tuple[int, ...], dtype: DTypeCode) -> tuple[VectorTermBinding, ...]:
    return (
        VectorTermBinding("sig", "unary", "sigmoid", ("g",), shape, dtype),
        VectorTermBinding("silu", "binary", "mul", ("g", "sig"), shape, dtype),
        VectorTermBinding("out", "binary", "mul", ("silu", "u"), shape, dtype),
    )


def _emit_split_gated_activation(
    builder: LogicalGraphBuilder, gate: TensorValue, up: TensorValue, plan: LayerPlan,
    *, name: str, stream: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> TensorValue:
    """Emit split-projection gated activation on ``LogicalGraphBuilder`` (public test/builder API)."""
    act, shape, dtype = plan.activation_kind, gate.layout.shape, gate.dtype
    if plan.uses_gelu:
        activated = builder.vector_ssa(
            _unfused_gelu_terms(shape, dtype, tanh_approx=act in {FfnActivation.GELU_TANH, FfnActivation.GELU_PYTORCH_TANH}),
            ((PortName("x"), gate),), family=make_op_family("gelu"), name=f"{name}_gelu", stream=stream, capture=capture,
        )
        return builder.vector_ssa(
            (VectorTermBinding("out", "binary", "mul", ("g", "u"), shape, dtype),),
            ((PortName("g"), activated), (PortName("u"), up)), family=make_op_family("mul"), name=name, stream=stream, capture=capture,
        )
    return builder.vector_ssa(
        _swiglu_split_terms(shape, dtype), ((PortName("g"), gate), (PortName("u"), up)),
        family=make_op_family("mul"), name=name, stream=stream, capture=capture,
    )


def _emit_split_gated_activation_ssa(
    emitter: SinglePassFfnEmitter, gate: TensorValue, up: TensorValue, plan: LayerPlan,
    *, name: str, stream: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    configure: _ConfigureOp | None = None,
) -> TensorValue:
    """Emit split-projection gated activation in single forward pass with finalized attributes."""
    act, shape, dtype = plan.activation_kind, gate.layout.shape, gate.dtype
    if plan.uses_gelu:
        activated = emitter.vector_ssa(
            _unfused_gelu_terms(shape, dtype, tanh_approx=act in {FfnActivation.GELU_TANH, FfnActivation.GELU_PYTORCH_TANH}),
            ((PortName("x"), gate),), family=make_op_family("gelu"), name=f"{name}_gelu", stream=stream, capture=capture,
        )
        return emitter.vector_ssa(
            (VectorTermBinding("out", "binary", "mul", ("g", "u"), shape, dtype),),
            ((PortName("g"), activated), (PortName("u"), up)),
            family=make_op_family("mul"), name=name, stream=stream, capture=capture, configure=configure,
        )
    return emitter.vector_ssa(
        _swiglu_split_terms(shape, dtype), ((PortName("g"), gate), (PortName("u"), up)),
        family=make_op_family("mul"), name=name, stream=stream, capture=capture, configure=configure,
    )


def _emit_post_act_down_proj(
    emitter: SinglePassFfnEmitter, act: TensorValue, *, hidden: int, local_inter: int,
    qplan: LinearQuantPlan, output_dtype: DTypeCode, skip_quant: bool, stream: str,
    capture: Slot[PhysicalCaptureDeclaration], category: FfnCategory, linear_role: OpFamilyId,
    matrix_deps: tuple[NodeId, ...] = (),
) -> TensorValue:
    if skip_quant:
        down_q = qplan if (qplan.act_quant_kind != ActivationQuant.NONE.value or qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}) else None
        return emitter.matmul(
            act, control_deps=matrix_deps, weight_shape=(hidden, local_inter), transpose_b=True, output_dtype=Slot.of(output_dtype),
            weight_dtype=Slot.of(qplan.weight_dtype), compute_dtype=Slot.of(qplan.quant_act_dtype),
            name="shared.down" if category == ProjectionRole.SHARED_EXPERT.value else "down", stream=stream, capture=capture,
            configure=lambda n: _finalize_proj_node(n, qplan=down_q, output_dtype=output_dtype, category=category, ffn_role=Slot.of("down"), linear_role=Slot.of(linear_role), capture=capture),
        )
    return _emit_linear_proj(
        emitter, act, matrix_deps=matrix_deps, weight_shape=(hidden, local_inter), qplan=qplan, output_dtype=output_dtype,
        name="shared.down" if category == ProjectionRole.SHARED_EXPERT.value else "down", stream=stream, capture=capture,
        category=category, ffn_role=Slot.of("down"), linear_role=Slot.of(linear_role), quant_category=category,
    )


def _build_dense_mlp_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, residual_in: TensorValue,
    explain: ExplainAccumulator, *, boundary: FfnBoundary, split_gate_up: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    rctx, plan = ctx.replica_ctx, ctx.plan
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    tp, hidden = rctx.scenario.parallel.tp, rctx.model.hidden_size
    local_inter = max(1, (plan.intermediate_size or rctx.model.intermediate_size) // tp)
    gate_up_qplan = resolve_ffn_quant_plan(rctx, plan, "dense_mlp.gate_up")
    down_qplan = resolve_ffn_quant_plan(rctx, plan, "dense_mlp.down")
    is_raw_eager = is_raw_eager_runtime(rctx) or not moe_policy.supports_optional_fusions
    use_split, act_low = split_gate_up or plan.ffn == LayerFfn.DENSE_SPLIT, plan.activation_kind
    fuse_dense_situ_mx = not use_split and act_low == FfnActivation.SITU and not is_raw_eager and moe_policy.shared_situ_fusion_flavor == SituFusion.MXFP8.value and down_qplan.is_mx and down_qplan.quant_act_dtype == DTypeCode.FP8_E4M3 and local_inter % 64 == 0
    fuse_dense_situ_int = not use_split and act_low == FfnActivation.SITU and not is_raw_eager and moe_policy.shared_situ_fusion_flavor == SituFusion.INT_DYNAMIC.value and down_qplan.linear_method in {LinearMethod.W8A8, LinearMethod.W4A8} and down_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value
    emitter = SinglePassFfnEmitter(ctx)
    # FC1 shards the residual. The column-parallel projection gathers only the
    # normalized branch, leaving the residual local for RS(down) on this rank.
    normed, post_residual, pre_norm_ctx = emit_ffn_pre_norm(
        emitter, ctx, hidden_in, residual_in, explain, boundary=boundary, primary_output=_PRIMARY_OUTPUT,
    )
    if boundary.pre_gather.present:
        gather_nodes, normed = boundary.pre_gather.value(normed)
        for node in gather_nodes:
            emitter.append_finalized(node)
    cap_decl = build_capture_declaration(rctx.step, normed.layout.shape[0], ctx.layer_idx)
    has_dense_local_tp = any(role.value == ProjectionRole.DENSE_MLP.value and width > 1 for role, width in rctx.runtime.parallel.linear_sharding.placements) or any(role in {ProjectionScope.DENSE_MLP, ProjectionScope.MLP, ProjectionScope.FFN} and width > 1 for role, width in rctx.scenario.parallel.linear_sharding)

    skip_down_quant = False
    if use_split:
        gate_val = _emit_linear_proj(emitter, normed, weight_shape=(local_inter, hidden), qplan=gate_up_qplan, output_dtype=rctx.act_dtype, name="dense_gate", capture=cap_decl, proj_output_dtype=resolve_proj_output_dtype(rctx, plan, "dense_mlp.gate"), category="dense_mlp", ffn_role=Slot.of("gate"))
        up_val = _emit_linear_proj(emitter, normed, weight_shape=(local_inter, hidden), qplan=gate_up_qplan, output_dtype=rctx.act_dtype, name="dense_up", capture=cap_decl, proj_output_dtype=resolve_proj_output_dtype(rctx, plan, "dense_mlp.up"), category="dense_mlp", ffn_role=Slot.of("up"))
        act = _emit_split_gated_activation_ssa(emitter, gate_val, up_val, plan, name="ffn_act", capture=cap_decl, configure=lambda n: _finalize_gated_act_node(n, category="dense_mlp", ffn_role=Slot.of("activation")))
    else:
        gate_up = _emit_linear_proj(emitter, normed, weight_shape=(2 * local_inter, hidden), qplan=gate_up_qplan, output_dtype=rctx.act_dtype, name="gate_up", capture=cap_decl, proj_output_dtype=resolve_proj_output_dtype(rctx, plan, "dense_mlp.gate_up"), category="dense_mlp", ffn_role=Slot.of("gate_up"), linear_role=Slot.of(OpFamilyId("dense_mlp.gate_up")), dense_situ_mx_quant_semantics=fuse_dense_situ_mx)
        act_name = "geglu" if plan.uses_gelu else ("situ" if act_low == FfnActivation.SITU else "swiglu")
        if fuse_dense_situ_mx and not has_dense_local_tp:
            act, skip_down_quant = _emit_fused_situ_mx(emitter, gate_up, local_inter=local_inter, plan=plan, qplan=down_qplan, swi_name=act_name, q_name="down_quant", capture=cap_decl), True
        elif fuse_dense_situ_int:
            act, skip_down_quant = _emit_fused_dequant_situ(emitter, gate_up, local_inter=local_inter, act_dtype=rctx.act_dtype, qplan=down_qplan, swi_name=act_name, q_name="down_quant", capture=cap_decl), True
        else:
            act = _emit_gated_activation(emitter, gate_up, local_inter, plan, name=act_name, capture=cap_decl, fuse_situ=fuse_dense_situ_mx, category="dense_mlp", ffn_role=Slot.of("activation"))

    down = _emit_post_act_down_proj(emitter, act, hidden=hidden, local_inter=local_inter, qplan=down_qplan, output_dtype=rctx.act_dtype, skip_quant=skip_down_quant, stream="", capture=cap_decl, category="dense_mlp", linear_role=OpFamilyId("dense_mlp.down"))
    residual_out = finish_ffn_residual(
        emitter, ctx, post_residual, down, explain, cap_decl, pre_norm_ctx, boundary=boundary, reduce_tp=tp > 1,
    )
    anchor_op = f"{ctx.prefix}.dense_gate" if use_split else f"{ctx.prefix}.gate_up"
    explain.add_node(f"op:{anchor_op}", "logical_op", f"L{ctx.layer_idx} Dense MLP ({'split' if use_split else 'merged'}, {gate_up_qplan.tag})", (("quant", gate_up_qplan.tag), ("activation", plan.ffn_activation)))
    explain.link("policy:parallel", f"op:{anchor_op}", "shards_intermediate")
    return tuple(emitter.nodes), residual_out


def _build_megamoe_contraction_members(
    ctx: LayerBuildContext, *, dplan: MoeDispatchPlan, routed_qplan: LinearQuantPlan,
    shared_qplan: LinearQuantPlan, local_expert_inter: int, local_shared_inter: int,
    top_k: int, capture: Slot[PhysicalCaptureDeclaration], latent_width: int | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Build finalized pre-contraction routed (and optional shared) member nodes for fused MegaMoE."""
    rctx, hidden = ctx.replica_ctx, ctx.replica_ctx.model.hidden_size
    eplb = dplan.eplb
    routed_w, routed_rows = (latent_width if latent_width is not None else hidden), sum(dplan.group_rows)
    me = SinglePassFfnEmitter(ctx)
    routed_in = me.input("routed_in", (routed_rows, routed_w), routed_qplan.quant_act_dtype)
    r_q_arg = routed_qplan if (routed_qplan.act_quant_kind != ActivationQuant.NONE.value or routed_qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}) else None

    def _fin_routed_member(slot_kind: Literal["gate_up", "down"]) -> _ConfigureOp:
        def _fn(node: SsaOpSpec) -> SsaOpSpec:
            base = _finalize_proj_node(node, qplan=r_q_arg, output_dtype=rctx.act_dtype, category="routed_expert", capture=capture)
            return replace(
                base,
                execution=replace(
                    base.execution,
                    moe=replace(
                        base.execution.moe, num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k),
                        routing_realization=dplan.ep_routing, expert_slot_weight_kind=Slot.of(slot_kind),
                    ),
                ),
            )
        return _fn

    e_up = me.grouped_matmul(
        routed_in, weight_shape=(eplb.local_physical_experts, 2 * local_expert_inter, routed_w),
        group_rows=dplan.group_rows, transpose_b=True, weight_layout=routed_qplan.weight_layout,
        output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(routed_qplan.weight_dtype),
        compute_dtype=Slot.of(routed_qplan.quant_act_dtype), name="expert_up", capture=capture,
        configure=_fin_routed_member("gate_up"),
    )
    e_act = _emit_gated_activation(
        me, e_up, local_expert_inter, ctx.plan, name="expert_swiglu", capture=capture, fused_member=True,
    )
    e_down_in = me.input("expert_act_q", (routed_rows, local_expert_inter), routed_qplan.quant_act_dtype)
    me.grouped_matmul(
        e_down_in if routed_qplan.act_quant_kind != ActivationQuant.NONE.value else e_act,
        weight_shape=(eplb.local_physical_experts, routed_w, local_expert_inter),
        group_rows=dplan.group_rows, transpose_b=True, weight_layout=routed_qplan.weight_layout,
        output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(routed_qplan.weight_dtype),
        compute_dtype=Slot.of(routed_qplan.quant_act_dtype), name="expert_down", capture=capture,
        configure=_fin_routed_member("down"),
    )
    if dplan.decision.fuse_shared_expert:
        sh_contract_q = replace(shared_qplan, quant_act_dtype=shared_qplan.weight_dtype) if shared_qplan.act_quant_kind != ActivationQuant.NONE.value else None
        sh_in = me.input("shared_in", (dplan.tokens, hidden), shared_qplan.quant_act_dtype)
        s_up = me.matmul(
            sh_in, weight_shape=(2 * local_shared_inter, hidden), transpose_b=True,
            output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(shared_qplan.weight_dtype),
            compute_dtype=Slot.of(shared_qplan.weight_dtype), name="shared.gate_up", capture=capture,
            configure=lambda n: _finalize_proj_node(n, qplan=sh_contract_q, output_dtype=rctx.act_dtype, category="shared_expert", capture=capture),
        )
        s_act = _emit_gated_activation(
            me, s_up, local_shared_inter, ctx.plan, name="shared.swiglu", is_shared=True, fused_member=True,
            capture=capture, category="shared_expert",
        )
        s_down_in = me.input("shared_act_q", (dplan.tokens, local_shared_inter), shared_qplan.quant_act_dtype)
        me.matmul(
            s_down_in if shared_qplan.act_quant_kind != ActivationQuant.NONE.value else s_act,
            weight_shape=(hidden, local_shared_inter), transpose_b=True,
            output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(shared_qplan.weight_dtype),
            compute_dtype=Slot.of(shared_qplan.weight_dtype), name="shared.down", capture=capture,
            configure=lambda n: _finalize_proj_node(n, qplan=sh_contract_q, output_dtype=rctx.act_dtype, category="shared_expert", capture=capture),
        )
    return tuple(me.nodes)


def _resolve_router_norm_type(plan: LayerPlan) -> Literal["softmax", "sigmoid", "noaux_tc", "sqrtsoftplus"]:
    if plan.router_noaux_tc:
        return "noaux_tc"
    mode = plan.router_kind
    if mode == RouterMode.SIGMOID:
        return "sigmoid"
    return "sqrtsoftplus" if mode in {RouterMode.SQRTSOFTPLUS, RouterMode.HASH} else "softmax"


def _strip_act_scale_binding(node: SsaOpSpec) -> tuple[OpPortContract, OperandExecutionDeclaration]:
    ports = replace(node.ports, layout_b=Slot.of("NZ"), input_bindings=Slot.of(tuple(b for b in node.ports.input_bindings.value_or(()) if b.port.value != "activation_scales")))
    ops = replace(node.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=EMPTY_SLOT, activation_scale_in_mte2=EMPTY_SLOT)
    return ports, ops


def _emit_dequant_swiglu_quant_op(
    emitter: SinglePassFfnEmitter, up_val: TensorValue, scale_val: TensorValue, *,
    in_ports: tuple[PortName, PortName], rows: int, local_inter: int,
    up_id: str, scale_producer: str, name: str, stream: str,
    capture: Slot[PhysicalCaptureDeclaration], alloc_rows: int = 0,
    grouped: Slot[GroupedMatrixParams] = EMPTY_SLOT,
    category: FfnCategory | None = None, ffn_role: Slot[Literal["gate_up", "gate", "up", "activation", "down"]] = EMPTY_SLOT,
) -> TensorValue:
    deq_call = NativeCallDeclaration(native_kinds=("DequantSwigluQuant",), outputs=(
        TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT8), Slot.of((rows, local_inter))),
        TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP32), Slot.of((rows,))),
    ))

    def _fin_deq(node: SsaOpSpec) -> SsaOpSpec:
        swi_outputs = (TensorSpec("output", (rows, local_inter), DTypeCode.INT8, rows * local_inter), TensorSpec("activation_scales", (rows,), DTypeCode.FP32, rows * _INT32_BYTES))
        banks = grouped.value.group_rows if grouped.present else ()
        scale_shape = (len(banks), 2 * local_inter) if banks else (2 * local_inter,)
        active_banks = sum(count > 0 for count in banks) if banks else 1
        swi_q = OpQuantContract(input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT8), input_dtype=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT8), weight_scale_format=Slot.of(DTypeCode.FP32), weight_scale_shape=Slot.of(scale_shape), weight_scale_bytes=Slot.of(float(active_banks * 2 * local_inter * _INT32_BYTES)), activation_scale_format=Slot.of(DTypeCode.FP32), activation_scale_shape=Slot.of((rows,)), activation_scale_bytes=Slot.of(float(rows * _INT32_BYTES)))
        swi_bindings = Slot.of((PortBindingRecord(NodeId(up_id), PortName("output")), PortBindingRecord(NodeId(scale_producer), PortName("activation_scales"))))
        swi_ops = replace(node.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=Slot.of(NodeId(scale_producer)))
        moe_u = replace(node.execution.moe, ffn_category=Slot.of(category) if category is not None else node.execution.moe.ffn_category, ffn_role=ffn_role if ffn_role.present else node.execution.moe.ffn_role)
        swi_node = replace(
            node, semantic_kind="dequant_swiglu_quant", source_boundary="kernel", logical_outputs=swi_outputs, quant=swi_q,
            ports=replace(node.ports, primary_output=Slot.of(PortName("output")), input_bindings=swi_bindings),
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(SymbolName("DequantSwigluQuant"))),
            execution=replace(node.execution, matrix=Slot.of(MatrixExecutionDeclaration(variant=Slot.of("dequant_swiglu_quant"), grouped=grouped)), operands=Slot.of(swi_ops), moe=moe_u, lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName("DequantSwigluQuant")), kernel=Slot.of(SymbolName("npu_dequant_swiglu_quant")), aclnn_symbol=EMPTY_SLOT, native_kinds=(), semantic_family=Slot.of(OpFamilyId("dequant_swiglu_quant")))),
        )
        return with_capacity_outputs(swi_node, alloc_rows, expand_ports=frozenset({"output", "out", "y"})) if alloc_rows > rows else swi_node

    return emitter.native_vector(((in_ports[0], up_val), (in_ports[1], scale_val)), family=make_op_family("dequant_swiglu_quant"), native_call=Slot.of(deq_call), name=name, stream=stream, capture=capture, configure=_fin_deq)[0]


def _bind_dequant_swiglu_down(node: SsaOpSpec, swi_id: str) -> SsaOpSpec:
    prod = Slot.of(NodeId(swi_id))
    dn_ops = replace(node.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=prod)
    dn_ports = replace(node.ports, activation_producer=prod, payload_producer=prod, input_bindings=Slot.of((PortBindingRecord(NodeId(swi_id), PortName("output")), PortBindingRecord(NodeId(swi_id), PortName("activation_scales")))))
    return replace(node, ports=dn_ports, execution=replace(node.execution, operands=Slot.of(dn_ops)))


@dataclass(frozen=True, slots=True)
class _RoutedActivation:
    value: TensorValue
    emit_down: Callable[[], TensorValue]


def _emit_routed_int32_experts(
    emitter: SinglePassFfnEmitter, dispatch: MoeDispatchArtifacts, *, ctx: LayerBuildContext,
    routed_qplan: LinearQuantPlan, latent: int, local_expert_inter: int, top_k: int,
    routed_cap: Slot[PhysicalCaptureDeclaration],
) -> _RoutedActivation:
    """Emit grouped INT32 ``expert_up`` -> ``DequantSwigluQuant`` -> ``expert_down`` in single forward pass."""
    rctx, eplb = ctx.replica_ctx, dispatch.eplb
    routed_rows = dispatch.expert_in.layout.shape[0]
    eff_group_rows = dispatch.group_rows or balanced_expert_rows(routed_rows, eplb.local_physical_experts)
    alloc_rows = dispatch.mc2_bundle.capacity_rows if dispatch.mc2_bundle is not None else routed_rows
    grp = GroupedMatrixParams(group_rows=eff_group_rows, allocated_rows=alloc_rows, group_list_type="count")
    if dispatch.dispatch_quantized and dispatch.dispatch_scale is not None:
        up_in, up_scale = dispatch.expert_in, dispatch.dispatch_scale
    else:
        up_q = _emit_quant_node(emitter, dispatch.expert_in, qplan=routed_qplan, name="expert_up_quant", capture=routed_cap)
        up_in, up_scale = up_q.payload, up_q.scale

    def _finalize_up_int32(node: SsaOpSpec) -> SsaOpSpec:
        routed = _finalize_routed_expert_gemm(node, ctx=ctx, dispatch=dispatch, slot_kind="gate_up", top_k=top_k, capture=routed_cap)
        up_q = replace(build_matrix_quant_contract(routed_qplan, DTypeCode.INT32, m=routed_rows, n=2 * local_expert_inter, k=latent, groups=0), activation_scale_format=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT, weight_scale_format=EMPTY_SLOT, weight_scale_bytes=EMPTY_SLOT, matrix_epilogue=EMPTY_SLOT)
        up_mat = MatrixExecutionDeclaration(
            dtype_c=Slot.of(DTypeCode.INT32), dtype_acc=Slot.of(DTypeCode.INT32), matrix_output_contract=Slot.of("int32_quant_matmul_without_epilogue"),
            backing=Slot.of(MatrixBackingDeclaration(weight_representation=Slot.of("int8_payload_without_matrix_scales"))),
            expert_rows=Slot.of(eff_group_rows), matrix_shape=Slot.of((routed_rows, 2 * local_expert_inter, latent)), b_transposed=Slot.of(True),
            grouped=Slot.of(grp), group_list_values=Slot.of(eff_group_rows),
            matrix_capacity_rows=Slot.of(alloc_rows) if alloc_rows > routed_rows else EMPTY_SLOT,
            matrix_input_capacity_shape=Slot.of((alloc_rows, latent)) if alloc_rows > routed_rows else EMPTY_SLOT,
            matrix_output_capacity_shape=Slot.of((alloc_rows, 2 * local_expert_inter)) if alloc_rows > routed_rows else EMPTY_SLOT,
        )
        up_ports, up_ops = _strip_act_scale_binding(routed)
        up_node = replace(routed, quant=up_q, ports=up_ports, logical_attrs=replace(routed.logical_attrs, weight_dtype=Slot.of(DTypeCode.INT8), linear_role=Slot.of(OpFamilyId("moe.expert.up"))), execution=replace(routed.execution, matrix=Slot.of(up_mat), operands=Slot.of(up_ops), moe=replace(routed.execution.moe, ffn_category=Slot.of("routed_expert"), expert_slot_weight_kind=Slot.of("gate_up"))))
        return with_capacity_outputs(up_node, alloc_rows, expand_ports=frozenset({up_node.logical_outputs[0].name})) if alloc_rows > routed_rows else up_node

    expert_up = emitter.grouped_matmul(up_in, weight_shape=(eplb.local_physical_experts, 2 * local_expert_inter, latent), group_rows=eff_group_rows, transpose_b=True, weight_layout="NZ", output_dtype=Slot.of(DTypeCode.INT32), weight_dtype=Slot.of(DTypeCode.INT8), compute_dtype=Slot.of(DTypeCode.INT8), name="expert_up", capture=routed_cap, configure=_finalize_up_int32)
    expert_act = _emit_dequant_swiglu_quant_op(emitter, expert_up, up_scale, in_ports=(PortName("x"), PortName("activation_scales")), rows=routed_rows, local_inter=local_expert_inter, up_id=f"{ctx.prefix}.expert_up", scale_producer=up_scale.producer, name="expert_swiglu", stream="", capture=routed_cap, alloc_rows=alloc_rows, grouped=Slot.of(grp))
    swi_id = expert_act.producer

    def _finalize_down_int32(node: SsaOpSpec) -> SsaOpSpec:
        routed = _finalize_proj_node(node, qplan=routed_qplan, output_dtype=rctx.act_dtype, capture=routed_cap)
        return _bind_dequant_swiglu_down(_finalize_routed_expert_gemm(routed, ctx=ctx, dispatch=dispatch, slot_kind="down", top_k=top_k, capture=routed_cap), swi_id)

    def emit_down() -> TensorValue:
        return emitter.grouped_matmul(expert_act, weight_shape=(eplb.local_physical_experts, latent, local_expert_inter), group_rows=dispatch.group_rows, transpose_b=True, weight_layout="NZ", output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(DTypeCode.INT8), compute_dtype=Slot.of(DTypeCode.INT8), name="expert_down", capture=routed_cap, configure=_finalize_down_int32)

    return _RoutedActivation(expert_act, emit_down)


def _emit_shared_gather(
    emitter: SinglePassFfnEmitter, normed: TensorValue, *, wait_id: Slot[NodeId],
    stream: str, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    return emitter.collective(
        normed, kind="allgather", axis="tp", group_size=emitter.rctx.scenario.parallel.tp, dim=0,
        control_deps=wait_id.entries, name="shared.sp_gather", stream=stream, capture=capture,
        configure=lambda n: replace(n, execution=replace(n.execution, moe=replace(n.execution.moe, ffn_category=Slot.of("shared_expert")))),
    )


def _emit_shared_sp_prefix(
    emitter: SinglePassFfnEmitter,
    shared_in: TensorValue,
    *,
    padding: Slot[ExplicitPaddingPlan],
    shared_wait_id: Slot[NodeId],
    shared_stream: str,
    cap_decl: Slot[PhysicalCaptureDeclaration],
    use_shared_sp: bool,
) -> tuple[TensorValue, tuple[NodeId, ...], Slot[PhysicalCaptureDeclaration], Slot[ExplicitPaddingPlan]]:
    if not use_shared_sp:
        return shared_in, shared_wait_id.entries, cap_decl, EMPTY_SLOT
    shared_sp_pad_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT
    if padding.present and padding.value.has_padding and padding.value.padded_extent == shared_in.layout.shape[0]:
        shared_in = emitter.materialize_view(
            emitter.narrow(shared_in, axis=0, start=0, length=padding.value.valid_extent),
            name="shared.sp_trim",
            configure=lambda n: replace(
                n, semantic_kind="barrier", semantics=EMPTY_SLOT, stream=shared_stream,
                ports=replace(n.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT, materialized=EMPTY_SLOT, affine_realizations=()),
                execution=replace(
                    n.execution,
                    lowering=replace(n.execution.lowering, launch_count=Slot.of(0)),
                    moe=replace(n.execution.moe, ffn_category=Slot.of("shared_expert")),
                ),
            ),
        )
        shared_sp_pad_plan = padding
    shared_cap = (
        Slot.of(replace(cap_decl.value, graph_active_query_rows=EMPTY_SLOT, graph_physical_query_rows=EMPTY_SLOT))
        if cap_decl.present else EMPTY_SLOT
    )
    return shared_in, (), shared_cap, shared_sp_pad_plan


def _emit_shared_int32_gate(
    emitter: SinglePassFfnEmitter, shared_in: TensorValue, *, ctx: LayerBuildContext,
    shared_up_qplan: LinearQuantPlan,
    local_shared_inter: int, hidden: int, shared_stream: str,
    shared_ctrl: tuple[NodeId, ...], shared_cap: Slot[PhysicalCaptureDeclaration],
    gate_deps: tuple[NodeId, ...],
) -> tuple[TensorValue, TensorValue]:
    gate_w = 2 * local_shared_inter
    w_sc_dt = shared_up_qplan.weight_scale_dtype.value if shared_up_qplan.weight_scale_dtype.present else DTypeCode.FP32
    w_sc_b = float(gate_w * dtype_bytes(w_sc_dt.value))
    sh_q_pair = _emit_quant_node(emitter, shared_in, qplan=shared_up_qplan, name="shared.gate_up_quant", stream=shared_stream, control_deps=shared_ctrl, capture=shared_cap, category="shared_expert")

    def _finalize_sh_up_int32(node: SsaOpSpec) -> SsaOpSpec:
        sh_rows = node.logical_outputs[0].shape[0] if node.logical_outputs else 1
        gate_q = replace(build_matrix_quant_contract(shared_up_qplan, DTypeCode.INT32, m=sh_rows, n=gate_w, k=hidden, groups=1), output_format=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT32), matrix_epilogue=EMPTY_SLOT, weight_scale_format=Slot.of(w_sc_dt), weight_scale_bytes=Slot.of(w_sc_b), weight_scale_shape=Slot.of((gate_w,)), weight_storage_format=EMPTY_SLOT, packed_weight_bytes=Slot.of(gate_w * hidden), activation_scale_shape=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT)
        gate_mat = MatrixExecutionDeclaration(dtype_c=Slot.of(DTypeCode.INT32), dtype_acc=Slot.of(DTypeCode.INT32), matrix_output_contract=Slot.of("int32_quant_matmul_without_epilogue"), backing=Slot.of(MatrixBackingDeclaration(dequant_weight_scale_format=Slot.of(DTypeCode.FP32))), matrix_shape=Slot.of((sh_rows, gate_w, hidden)), b_transposed=Slot.of(True))
        gate_ports, gate_ops = _strip_act_scale_binding(node)
        return replace(node, quant=gate_q, ports=gate_ports, logical_attrs=replace(node.logical_attrs, weight_dtype=Slot.of(DTypeCode.INT8), program_kind=Slot.of("matmul"), linear_role=Slot.of(OpFamilyId("moe.shared.gate_up"))), execution=replace(node.execution, matrix=Slot.of(gate_mat), operands=Slot.of(gate_ops), lowering=replace(node.execution.lowering, linear_role=Slot.of(OpFamilyId("moe.shared.gate_up"))), moe=replace(node.execution.moe, ffn_category=Slot.of("shared_expert"), ffn_role=Slot.of("gate_up"))))

    shared_up = emitter.matmul(
        sh_q_pair.payload, weight_shape=(gate_w, hidden), transpose_b=True,
        output_dtype=Slot.of(DTypeCode.INT32), weight_dtype=Slot.of(DTypeCode.INT8), compute_dtype=Slot.of(DTypeCode.INT8),
        name="shared.gate_up", stream=shared_stream, capture=shared_cap, configure=_finalize_sh_up_int32,
        control_deps=gate_deps,
    )
    return shared_up, sh_q_pair.scale


def _emit_shared_gate_and_sp_post(
    emitter: SinglePassFfnEmitter,
    shared_in: TensorValue,
    shared_down: TensorValue,
    *,
    ctx: LayerBuildContext,
    hidden: int,
    shared_stream: str,
    shared_ctrl: tuple[NodeId, ...],
    shared_cap: Slot[PhysicalCaptureDeclaration],
    cap_decl: Slot[PhysicalCaptureDeclaration],
    use_shared_sp: bool,
    physical_padding: bool,
    shared_sp_pad_plan: Slot[ExplicitPaddingPlan],
) -> TensorValue:
    rctx, plan = ctx.replica_ctx, ctx.plan
    par, ep, tp = rctx.scenario.parallel, rctx.scenario.parallel.ep, rctx.scenario.parallel.tp
    shared_out = shared_down
    if plan.shared_expert_gate:
        shared_gate_val = emitter.matmul(
            shared_in, weight_shape=(1, hidden), transpose_b=True,
            output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(rctx.act_dtype),
            compute_dtype=Slot.of(rctx.act_dtype), control_deps=shared_ctrl,
            name="shared_gate", stream=shared_stream, capture=shared_cap, router=True,
            configure=lambda n: replace(
                n, execution=replace(n.execution, moe=replace(n.execution.moe, ffn_category=Slot.of("shared_expert"))),
            ),
        )
        sig_call = NativeCallDeclaration(native_kinds=("Sigmoid",), outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of(shared_gate_val.layout.shape)),))
        shared_gate_sig = emitter.native_vector(
            ((PortName("x"), shared_gate_val),), family=make_op_family("sigmoid"),
            native_call=Slot.of(sig_call), name="shared_gate_sigmoid", stream=shared_stream, capture=shared_cap,
            configure=lambda n: replace(n, execution=replace(
                n.execution,
                lowering=replace(n.execution.lowering, aclnn_symbol=Slot.of(SymbolName(cann_symbols.Sigmoid))),
                moe=replace(n.execution.moe, ffn_category=Slot.of("shared_expert")),
            )),
        )[0]
        shared_out = emitter.vector_ssa(
            (VectorTermBinding("scaled", "binary", "mul", ("x", "gs"), shared_out.layout.shape, shared_out.dtype),),
            ((PortName("x"), shared_out), (PortName("gs"), shared_gate_sig)),
            family=make_op_family("mul"), name="shared_gate_apply", stream=shared_stream, capture=shared_cap,
            configure=lambda n: replace(
                n, ports=replace(n.ports, input_tensor_count=Slot.of(2)),
                execution=replace(n.execution, moe=replace(n.execution.moe, ffn_category=Slot.of("shared_expert"), ffn_role=Slot.of("shared_gate"))),
            ),
        )
    if use_shared_sp:
        if shared_sp_pad_plan.present:
            pad_sh = (shared_sp_pad_plan.value.padded_extent, hidden)

            def _shared_pad_contract(node: SsaOpSpec) -> SsaOpSpec:
                execution = replace(node.execution, moe=replace(node.execution.moe, ffn_category=Slot.of("shared_expert")))
                if not physical_padding:
                    return replace(node, execution=execution)
                return replace(
                    node, execution=execution,
                    ports=replace(node.ports, materialization_reason=Slot.of("physical_padding")),
                    logical_attrs=replace(node.logical_attrs, materialization_reason=Slot.of("physical_padding")),
                )

            pad_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.ConstantPadNd),
                native_kinds=("MemSet", "PadV3"),
                outputs=(TensorGeometry(PortName("y"), Slot.of(shared_out.dtype), Slot.of(pad_sh)),),
            )
            shared_out = emitter.native_vector(
                ((PortName("x"), shared_out),), family=make_op_family("pad"),
                native_call=Slot.of(pad_call), name="shared.sp_scatter.pad",
                stream=shared_stream, capture=shared_cap,
                configure=_shared_pad_contract,
            )[0]
        return emitter.collective(
            shared_out, kind="reduce_scatter", axis="tp", group_size=tp, dim=0,
            name="shared.sp_scatter", stream=shared_stream, capture=shared_cap,
            configure=lambda n: replace(n, execution=replace(n.execution, moe=replace(n.execution.moe, ffn_category=Slot.of("shared_expert")))),
        )
    if ep > 1 and tp > 1 and not par.shared_expert_dp:
        return emitter.collective(
            shared_out, kind="allreduce", axis="tp", group_size=tp,
            name="shared.allreduce", stream=shared_stream, capture=cap_decl,
            configure=lambda n: replace(n, execution=replace(n.execution, moe=replace(n.execution.moe, ffn_category=Slot.of("shared_expert")))),
        )
    return shared_out


@dataclass(frozen=True, slots=True)
class _SharedGate:
    gate_up: TensorValue
    activate: Callable[[], TensorValue]
    project: Callable[[TensorValue, tuple[NodeId, ...]], TensorValue]

    def complete(self) -> TensorValue:
        return self.project(self.activate(), ())


def _shared_activation_kind(
    ctx: LayerBuildContext, shared_up_qplan: LinearQuantPlan, shared_down_qplan: LinearQuantPlan,
    local_shared_inter: int,
) -> Literal["int32", "situ_mx", "situ_int", "swiglu_mx", "separate"]:
    rctx, plan = ctx.replica_ctx, ctx.plan
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    is_raw_eager = is_raw_eager_runtime(rctx) or not moe_policy.supports_optional_fusions
    act_low = plan.activation_kind
    if (
        not is_raw_eager
        and moe_policy.supports_shared_int32_dequant_swiglu
        and not (moe_policy.shared_int32_excludes_swigluoai and act_low == FfnActivation.SWIGLUOAI)
        and shared_up_qplan.linear_method == LinearMethod.W8A8.value
        and shared_up_qplan.weight_dtype == DTypeCode.INT8
        and shared_up_qplan.quant_act_dtype == DTypeCode.INT8
        and shared_up_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value
        and shared_down_qplan.linear_method == LinearMethod.W8A8.value
        and shared_down_qplan.weight_dtype == DTypeCode.INT8
        and shared_down_qplan.quant_act_dtype == DTypeCode.INT8
        and shared_down_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value
        and act_low in {FfnActivation.SILU, FfnActivation.SWIGLU, FfnActivation.SWIGLUOAI}
        and moe_policy.select_shared_swiglu_fused(moe_policy, local_shared_inter)
    ):
        return "int32"
    if (
        act_low == FfnActivation.SITU and not is_raw_eager
        and moe_policy.shared_situ_fusion_flavor == SituFusion.MXFP8.value
        and shared_down_qplan.is_mx and shared_down_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
        and local_shared_inter % 64 == 0
    ):
        return "situ_mx"
    if (
        act_low == FfnActivation.SITU and not is_raw_eager
        and moe_policy.shared_situ_fusion_flavor == SituFusion.INT_DYNAMIC.value
        and shared_down_qplan.linear_method in {LinearMethod.W8A8, LinearMethod.W4A8} and shared_down_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value
    ):
        return "situ_int"
    if (
        moe_policy.supports_mxfp_quant
        and shared_down_qplan.is_mx
        and shared_down_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
        and act_low in {FfnActivation.SILU, FfnActivation.SWIGLU}
        and plan.swiglu_shared_limit <= 0.0 and plan.swiglu_limit <= 0.0 and not is_raw_eager
        and (2 * local_shared_inter) % 128 == 0
    ):
        return "swiglu_mx"
    return "separate"


def _emit_shared_gate(
    emitter: SinglePassFfnEmitter,
    shared_input: TensorValue,
    *,
    ctx: LayerBuildContext,
    explain: ExplainAccumulator,
    use_shared_sp: bool,
    padding: Slot[ExplicitPaddingPlan],
    physical_padding: bool,
    parallel_norms: bool,
    gate_deps: tuple[NodeId, ...],
    shared_wait_id: Slot[NodeId],
    shared_stream: str,
    shared_up_qplan: LinearQuantPlan,
    shared_down_qplan: LinearQuantPlan,
    local_shared_inter: int,
    hidden: int,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> _SharedGate:
    """Issue the gate and retain typed inputs for the other two stream stages."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    kind = _shared_activation_kind(ctx, shared_up_qplan, shared_down_qplan, local_shared_inter)
    shared_in, shared_ctrl, shared_cap, shared_sp_pad_plan = _emit_shared_sp_prefix(
        emitter, shared_input, padding=padding, shared_wait_id=shared_wait_id,
        shared_stream=shared_stream, cap_decl=cap_decl, use_shared_sp=use_shared_sp,
    )
    scale: Slot[TensorValue] = EMPTY_SLOT
    if kind == EpilogueKind.INT32.value:
        shared_up, row_scale = _emit_shared_int32_gate(
            emitter, shared_in, ctx=ctx, shared_up_qplan=shared_up_qplan,
            local_shared_inter=local_shared_inter, hidden=hidden,
            shared_stream=shared_stream, shared_ctrl=shared_ctrl, shared_cap=shared_cap, gate_deps=gate_deps,
        )
        scale = Slot.of(row_scale)
    else:
        shared_up = _emit_linear_proj(
            emitter, shared_in, weight_shape=(2 * local_shared_inter, hidden), qplan=shared_up_qplan,
            output_dtype=rctx.act_dtype, name="shared.gate_up", control_deps=shared_ctrl, matrix_deps=gate_deps,
            stream=shared_stream, capture=shared_cap, category="shared_expert",
            quant_category="shared_expert", linear_role=Slot.of(OpFamilyId("moe.shared.gate_up")),
        )

    def activate() -> TensorValue:
        if scale.present:
            return _emit_dequant_swiglu_quant_op(
                emitter, shared_up, scale.value,
                in_ports=(PortName("accumulator"), PortName("input_row_scales")),
                rows=shared_up.layout.shape[0], local_inter=local_shared_inter,
                up_id=shared_up.producer, scale_producer=scale.value.producer,
                name="shared.swiglu", stream=shared_stream, capture=shared_cap,
                category="shared_expert", ffn_role=Slot.of("activation"),
            )
        if kind == EpilogueKind.SITU_MX.value:
            return _emit_fused_situ_mx(
                emitter, shared_up, local_inter=local_shared_inter, plan=plan, qplan=shared_down_qplan,
                swi_name="shared.swiglu", q_name="shared.down_quant",
                stream=shared_stream, capture=shared_cap, category="shared_expert",
            )
        elif kind == EpilogueKind.SITU_INT.value:
            return _emit_fused_dequant_situ(
                emitter, shared_up, local_inter=local_shared_inter, act_dtype=rctx.act_dtype,
                qplan=shared_down_qplan, swi_name="shared.swiglu", q_name="shared.down_quant",
                stream=shared_stream, capture=shared_cap, category="shared_expert",
            )
        elif kind == EpilogueKind.SWIGLU_MX.value:
            return _emit_fused_swiglu_mx_quant(
                emitter, shared_up, local_inter=local_shared_inter, qplan=shared_down_qplan,
                act_dtype=rctx.act_dtype, swi_name="shared.swiglu", q_name="shared.down_quant",
                stream=shared_stream, capture=shared_cap, category="shared_expert",
            )
        else:
            return _emit_gated_activation(
                emitter, shared_up, local_shared_inter, plan, name="shared.swiglu", is_shared=True,
                stream=shared_stream, capture=shared_cap, category="shared_expert",
            )

    def project(shared_act: TensorValue, after: tuple[NodeId, ...]) -> TensorValue:
        if scale.present:
            shared_down = emitter.matmul(
                shared_act, weight_shape=(hidden, local_shared_inter), transpose_b=True,
                output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(DTypeCode.INT8),
                compute_dtype=Slot.of(DTypeCode.INT8), name="shared.down", stream=shared_stream,
                capture=shared_cap, control_deps=after,
                configure=lambda n: _bind_dequant_swiglu_down(
                    _finalize_proj_node(
                        n, qplan=shared_down_qplan, output_dtype=rctx.act_dtype, category="shared_expert",
                        ffn_role=Slot.of("down"), linear_role=Slot.of(OpFamilyId("moe.shared.down")), capture=shared_cap,
                    ), shared_act.producer,
                ),
            )
        elif kind != EpilogueKind.SEPARATE.value:
            shared_down = _emit_post_act_down_proj(
                emitter, shared_act, hidden=hidden, local_inter=local_shared_inter,
                qplan=shared_down_qplan, output_dtype=rctx.act_dtype, skip_quant=True,
                stream=shared_stream, capture=shared_cap, category="shared_expert",
                linear_role=OpFamilyId("moe.shared.down"), matrix_deps=after,
            )
        else:
            shared_down = _emit_linear_proj(
                emitter, shared_act, weight_shape=(hidden, local_shared_inter), qplan=shared_down_qplan,
                output_dtype=rctx.act_dtype, name="shared.down", stream=shared_stream, capture=shared_cap,
                category="shared_expert", quant_category="shared_expert",
                linear_role=Slot.of(OpFamilyId("moe.shared.down")), matrix_deps=after,
            )
        shared_out = _emit_shared_gate_and_sp_post(
            emitter, shared_in, shared_down, ctx=ctx, hidden=hidden,
            shared_stream=shared_stream, shared_ctrl=shared_ctrl, shared_cap=shared_cap,
            cap_decl=cap_decl, use_shared_sp=use_shared_sp, physical_padding=physical_padding,
            shared_sp_pad_plan=shared_sp_pad_plan,
        )
        if parallel_norms:
            shared_out = emit_ffn_branch_norm(emitter, ctx, shared_out, explain, role="post_dense", stream=shared_stream)
        return shared_out

    return _SharedGate(shared_up, activate, project)


def _join_experts(
    emitter: SinglePassFfnEmitter, ctx: LayerBuildContext, routed_out: TensorValue, shared_out: TensorValue,
    *, use_mso: bool, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    rctx, plan = ctx.replica_ctx, ctx.plan
    join_wait_deps: tuple[NodeId, ...] = ()
    if use_mso:
        join_ev = EventId(f"{ctx.prefix}.mso_join")
        join_rec = emitter.record_event(
            join_ev, stream_id=StreamId("shared_expert"), peer_stream_id=Slot.of(StreamId("main")),
            control_deps=(NodeId(shared_out.producer),), name="mso_join_record",
        )
        join_wait_deps = (emitter.wait_event(
            join_ev, stream_id=StreamId("main"), peer_stream_id=Slot.of(StreamId("shared_expert")),
            control_deps=(join_rec, NodeId(routed_out.producer)), name="mso_join_wait",
        ),)
    muls_add = uses_moe_muls_add(rctx, plan)

    def _finalize_join(node: SsaOpSpec) -> SsaOpSpec:
        ex = replace(node.execution, moe=replace(node.execution.moe, ffn_role=Slot.of("shared_join")))
        la = node.logical_attrs
        if muls_add:
            sym_name = SymbolName("muls_add_kernel")
            sym = Slot.of(sym_name)
            ex = replace(ex, lowering=replace(ex.lowering, native_kind=sym, native_kinds=(sym_name,)))
            la = replace(la, native_kind=sym)
        return replace(node, ports=replace(node.ports, input_tensor_count=Slot.of(2)), logical_attrs=la, execution=ex)

    return emitter.vector_ssa(
        (VectorTermBinding("sum_out", "binary", "add", ("routed", "shared"), routed_out.layout.shape, routed_out.dtype),),
        ((PortName("routed"), routed_out), (PortName("shared"), shared_out)),
        family=make_op_family("add"), control_deps=join_wait_deps, name="join", capture=cap_decl,
        configure=_finalize_join,
    )


def _resolve_routed_fusion_modes(
    rctx: ReplicaBuildContext,
    plan: LayerPlan,
    routed_qplan: LinearQuantPlan,
    decision_mode: str,
    local_expert_inter: int,
) -> tuple[bool, bool, bool, bool, bool, bool, bool]:
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    rt_ctx = rctx.runtime
    is_raw_eager = is_raw_eager_runtime(rctx) or not moe_policy.supports_optional_fusions
    act_low = plan.activation_kind
    fuse_routed_situ_mx = (
        act_low == FfnActivation.SITU and not is_raw_eager
        and moe_policy.routed_situ_fusion_flavor == SituFusion.MXFP8.value
        and routed_qplan.is_mx and routed_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
    )
    fuse_routed_situ_w4a8 = (
        act_low == FfnActivation.SITU and not is_raw_eager
        and moe_policy.routed_situ_fusion_flavor == SituFusion.W4A8_DYNAMIC.value
        and routed_qplan.linear_method == LinearMethod.W4A8.value and routed_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value
    )
    allow_routed_fuse = act_low in {FfnActivation.SILU, FfnActivation.SWIGLU} and not is_raw_eager
    has_cann_ops_tf = rt_ctx.environment_declaration.package_state(AttentionProvider.CANN_OPS_TRANSFORMER.value) is not False
    not_mega_q = decision_mode != CommKind.MEGAMOE.value and routed_qplan.act_quant_kind != ActivationQuant.NONE.value
    can_fuse_gmm_swiglu = not_mega_q and (
        allow_routed_fuse and has_cann_ops_tf and (
            (moe_policy.supports_mxfp_quant and (routed_qplan.linear_method == LinearMethod.MX_FP8.value or (routed_qplan.linear_method == LinearMethod.W8A8.value and routed_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value)))
            or (moe_policy.supports_routed_gmm_swiglu_quant_w4a8 and routed_qplan.linear_method in {LinearMethod.W8A8, LinearMethod.W4A8} and routed_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value)
        )
    )
    can_fuse_gmm_situ_mx = not_mega_q and fuse_routed_situ_mx and (local_expert_inter % 64 == 0)
    can_fuse_gmm_situ_w4a8 = not_mega_q and fuse_routed_situ_w4a8
    can_fuse_swiglu_mx_pair = (
        not_mega_q and allow_routed_fuse and moe_policy.supports_mxfp_quant
        and routed_qplan.linear_method == LinearMethod.MX_FP4.value and routed_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
    )
    return (
        fuse_routed_situ_mx, fuse_routed_situ_w4a8,
        can_fuse_gmm_swiglu, can_fuse_gmm_situ_mx, can_fuse_gmm_situ_w4a8, can_fuse_swiglu_mx_pair,
        not_mega_q,
    )


def _routed_group_rows(dispatch: MoeDispatchArtifacts) -> tuple[int, ...]:
    """Only ordinary local routing may leave group sizes probabilistic."""
    eplb = dispatch.eplb
    if dispatch.decision.mode == CommKind.LOCAL.value and not eplb.force_eplb_active and not eplb.total_redundant_slots:
        return ()
    return dispatch.group_rows


def _with_grouped_membership(
    node: SsaOpSpec, membership: StructureMembership, *, attach: bool,
) -> SsaOpSpec:
    lower = node.execution.lowering
    if not attach or membership in lower.structure_subgraph_memberships:
        return node
    grouped = (*lower.structure_subgraph_memberships, membership)
    return replace(node, execution=replace(node.execution, lowering=replace(lower, structure_subgraph_memberships=grouped)))


def _emit_routed_unfused_or_gmm_quant(
    emitter: SinglePassFfnEmitter,
    dispatch: MoeDispatchArtifacts,
    *,
    ctx: LayerBuildContext,
    routed_qplan: LinearQuantPlan,
    latent: int,
    local_expert_inter: int,
    top_k: int,
    routed_cap: Slot[PhysicalCaptureDeclaration],
) -> _RoutedActivation:
    """Emit standard grouped up/act/down experts or fused ``GroupedMatmulSwigluQuant`` / ``npu_swiglu_group_quant``."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    decision, eplb = dispatch.decision, dispatch.eplb
    act_low = plan.activation_kind
    eff_grouped_rows = _routed_group_rows(dispatch)
    mc2_cap = dispatch.mc2_bundle.capacity_rows if (decision.mode == CommKind.MC2_STAGED.value and dispatch.mc2_bundle is not None) else 0
    (
        fuse_routed_situ_mx, fuse_routed_situ_w4a8,
        can_fuse_gmm_swiglu, can_fuse_gmm_situ_mx, can_fuse_gmm_situ_w4a8,
        can_fuse_swiglu_mx_pair, not_mega_q,
    ) = _resolve_routed_fusion_modes(rctx, plan, routed_qplan, decision.mode, local_expert_inter)

    if can_fuse_gmm_swiglu or can_fuse_gmm_situ_mx or can_fuse_gmm_situ_w4a8:
        epi_act: Literal["swiglu", "situ"] = "situ" if (can_fuse_gmm_situ_mx or can_fuse_gmm_situ_w4a8) else "swiglu"
        act_up_in = (
            dispatch.expert_in
            if dispatch.dispatch_quantized
            else _emit_quant_node(emitter, dispatch.expert_in, qplan=routed_qplan, name="expert_up_quant", capture=routed_cap).payload
        )
        down_act_in = _emit_fused_routed_grouped_quant(
            emitter, act_up_in, ctx=ctx, dispatch=dispatch,
            group_rows=eff_grouped_rows, routed_qplan=routed_qplan,
            latent=latent, local_expert_inter=local_expert_inter, top_k=top_k,
            epilogue_activation=epi_act, situ_mx_fused=can_fuse_gmm_situ_mx,
            routed_cap=routed_cap,
        )
        skip_down_quant = True
    else:
        grouped_mem = StructureMembership(
            key=f"{ctx.prefix}.grouped_gate_up_activation_quant",
            role=Slot.of("grouped_gate_up_activation_quant"),
        )
        attach_grouped_mem = not_mega_q and not can_fuse_swiglu_mx_pair
        expand_situ_up_cap = (
            decision.mode == CommKind.MC2_STAGED.value
            and dispatch.mc2_bundle is not None
            and (
                (act_low == FfnActivation.SITU and not (fuse_routed_situ_mx or fuse_routed_situ_w4a8) and routed_qplan.act_quant_kind == ActivationQuant.NONE.value)
                or _uses_unfused_geglu(plan)
            )
        )

        def _fin_up(node: SsaOpSpec) -> SsaOpSpec:
            out = _finalize_routed_expert_gemm(
                node, ctx=ctx, dispatch=dispatch, slot_kind="gate_up",
                top_k=top_k, capture=routed_cap, expand_mc2_capacity=expand_situ_up_cap,
            )
            return _with_grouped_membership(out, grouped_mem, attach=attach_grouped_mem)

        expert_up = _emit_grouped_proj(
            emitter, dispatch.expert_in,
            weight_shape=(eplb.local_physical_experts, 2 * local_expert_inter, latent),
            group_rows=eff_grouped_rows, qplan=routed_qplan, output_dtype=rctx.act_dtype,
            name="expert_up", capture=routed_cap, skip_act_quant=dispatch.dispatch_quantized,
            mc2_cap=mc2_cap, configure=_fin_up,
        )
        if can_fuse_swiglu_mx_pair:
            def _fin_swiglu_mx(node: SsaOpSpec) -> SsaOpSpec:
                if mc2_cap > 0 and node.logical_outputs and len(node.logical_outputs[0].shape) >= 1 and mc2_cap > node.logical_outputs[0].shape[0]:
                    prim_nm = node.logical_outputs[0].name
                    return with_capacity_outputs(node, mc2_cap, expand_ports=frozenset({prim_nm, "payload", "out", "y"}))
                return node

            down_act_in = _emit_fused_swiglu_mx_quant(
                emitter, expert_up, local_inter=local_expert_inter, qplan=routed_qplan,
                act_dtype=rctx.act_dtype, swi_name="expert_swiglu", q_name="expert_down_quant",
                capture=routed_cap, configure=_fin_swiglu_mx,
            )
            skip_down_quant = True
        else:
            situ_cap_rows = (
                mc2_cap
                if (
                    decision.mode == CommKind.MC2_STAGED.value
                    and mc2_cap > 0
                    and act_low == FfnActivation.SITU
                    and not (fuse_routed_situ_mx or fuse_routed_situ_w4a8)
                    and routed_qplan.act_quant_kind == ActivationQuant.NONE.value
                )
                else 0
            )
            geglu_cap_rows = (
                mc2_cap
                if (
                    decision.mode == CommKind.MC2_STAGED.value
                    and mc2_cap > expert_up.layout.shape[0]
                    and _uses_unfused_geglu(plan)
                )
                else 0
            )

            def _fin_act(node: SsaOpSpec) -> SsaOpSpec:
                out = _with_grouped_membership(node, grouped_mem, attach=attach_grouped_mem)
                if mc2_cap > 0 and out.logical_outputs and len(out.logical_outputs[0].shape) >= 1 and mc2_cap > out.logical_outputs[0].shape[0]:
                    prim_nm = out.logical_outputs[0].name
                    exp = frozenset({prim_nm, "out", "y"}) if out.semantic_kind == OpKind.DEQUANT_SWIGLU_QUANT.value else frozenset({prim_nm, "payload", "activation_scales", "out", "y"})
                    out = with_capacity_outputs(out, mc2_cap, expand_ports=exp)
                return out

            expert_act = _emit_gated_activation(
                emitter, expert_up, local_expert_inter, plan, name="expert_swiglu", capture=routed_cap,
                fuse_situ=(fuse_routed_situ_mx or fuse_routed_situ_w4a8),
                capacity_rows=situ_cap_rows or geglu_cap_rows, configure=_fin_act,
            )
            down_act_in = (
                replace(expert_act, layout=TensorLayout.contiguous((expert_up.layout.shape[0], local_expert_inter)))
                if expert_act.layout.shape[0] != expert_up.layout.shape[0] else expert_act
            )
            skip_down_quant = False

    expand_geglu_down = decision.mode == CommKind.MC2_STAGED.value and dispatch.mc2_bundle is not None and _uses_unfused_geglu(plan)
    def emit_down() -> TensorValue:
        return _emit_grouped_proj(
            emitter, down_act_in,
            weight_shape=(eplb.local_physical_experts, latent, local_expert_inter),
            group_rows=eff_grouped_rows, qplan=routed_qplan, output_dtype=rctx.act_dtype,
            name="expert_down", capture=routed_cap, skip_act_quant=skip_down_quant, mc2_cap=mc2_cap,
            configure=lambda n: _finalize_routed_expert_gemm(
                n, ctx=ctx, dispatch=dispatch, slot_kind="down",
                top_k=top_k, capture=routed_cap, expand_mc2_capacity=expand_geglu_down,
            ),
        )

    return _RoutedActivation(down_act_in, emit_down)


def _prepare_moe_tp_input(
    emitter: SinglePassFfnEmitter, x: TensorValue, *, name: str, split_tp: bool,
    local_rows: int, plan: SpmdPlan, cap_decl: Slot[PhysicalCaptureDeclaration],
    split_before_pad: bool = False,
) -> TensorValue:
    """Use the same EP allocation for the routed hidden states and router logits."""
    ctx = emitter.ctx
    if split_tp:
        nodes, value = emit_moe_tp_shard(
            ctx, x, name=name, local_rows=local_rows, plan=plan, split_before_pad=split_before_pad,
        )
    else:
        rows = x.layout.shape[0]
        if rows == local_rows:
            return x
        # FlashComm1 has already sharded the input. Only the capture bucket can add rows.
        padding = ExplicitPaddingPlan(0, rows, local_rows, local_rows - rows)
        builder = emitter.new_builder()
        shape = (local_rows, *x.layout.shape[1:])
        (value,) = builder.native_vector(
            ((PortName("x"), x),), family=make_op_family("tensor_materialization"),
            native_call=Slot.of(NativeCallDeclaration(
                outputs=(TensorGeometry(PortName("output"), Slot.of(x.dtype), Slot.of(shape)),),
            )), name=name, capture=cap_decl,
        )
        builder.configure_node(value, SsaNodeContractSpec(padding_plan=Slot.of(padding)))
        nodes = builder.emit_logical_nodes()
    for node in nodes:
        emitter.append_finalized(node)
    return value


def _emit_sp_router_prefix(
    emitter: SinglePassFfnEmitter,
    normed: TensorValue,
    *,
    ctx: LayerBuildContext,
    shared_input: TensorValue,
    use_mso: bool,
    pre_router_sp: bool,
    spmd_plan: SpmdPlan,
    local_sp_toks: int,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, Slot[NodeId]]:
    routed_normed = normed
    if pre_router_sp:
        routed_normed = _prepare_moe_tp_input(
            emitter, normed, name="moe_sp_shard", split_tp=True, local_rows=local_sp_toks,
            plan=spmd_plan, cap_decl=cap_decl,
        )
    shared_wait_id: Slot[NodeId] = EMPTY_SLOT
    if use_mso:
        fork_ev = EventId(f"{ctx.prefix}.mso_fork")
        fork_rec = emitter.record_event(
            fork_ev, stream_id=StreamId("main"), peer_stream_id=Slot.of(StreamId("shared_expert")),
            control_deps=(NodeId(shared_input.producer),), name="mso_fork_record",
        )
        fork_wait = emitter.wait_event(
            fork_ev, stream_id=StreamId("shared_expert"), peer_stream_id=Slot.of(StreamId("main")),
            control_deps=(fork_rec,), name="mso_fork_wait",
        )
        shared_wait_id = Slot.of(fork_wait)
    return routed_normed, shared_wait_id


def requires_unfused_gating(ctx: ReplicaBuildContext) -> bool:
    return "moe_gating" in ctx.runtime.kernels and ctx.runtime.kernels["moe_gating"] is False


def emit_unfused_gating(
    emitter: SinglePassFfnEmitter, gating_logits: TensorValue, *, plan: LayerPlan,
    gating_tokens: int, num_experts: int, top_k: int, r_out_dt: DTypeCode,
    is_hash_table: bool, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue]:
    topk_in = gating_logits
    if plan.router_noaux_tc and not is_hash_table:
        topk_in = emitter.native_vector(
            ((PortName("x"), gating_logits),), family=make_op_family("elementwise"), output_dtype=Slot.of(r_out_dt),
            name="router_correction_bias", capture=cap_decl,
            configure=lambda n: replace(n, semantic_kind="add", quant=replace(n.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt)), execution=replace(n.execution, moe=replace(n.execution.moe, correction_bias_elements=Slot.of(num_experts), correction_bias_bytes=Slot.of(num_experts * _INT32_BYTES)))),
        )[0]
    topk_call = NativeCallDeclaration(native_kinds=("TopKV2",), outputs=(TensorGeometry(PortName("values"), Slot.of(r_out_dt), Slot.of((gating_tokens, top_k))), TensorGeometry(PortName("ids"), Slot.of(DTypeCode.INT64), Slot.of((gating_tokens, top_k)))))
    routing_weights, ids_i64 = emitter.native_vector(((PortName("x"), topk_in),), family=make_op_family("topk"), output_dtype=Slot.of(r_out_dt), native_call=Slot.of(topk_call), name="topk", capture=cap_decl)
    ids_cast_call = NativeCallDeclaration(native_kinds=("Cast",), outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((gating_tokens, top_k))),))
    (routing_ids,) = emitter.native_vector(((PortName("x"), ids_i64),), family=make_op_family("cast"), output_dtype=Slot.of(DTypeCode.INT32), native_call=Slot.of(ids_cast_call), name="topk_ids_cast", capture=cap_decl)
    if plan.router_norm_topk:
        real_div_sym = Slot.of(SymbolName("RealDiv"))
        routing_weights = emitter.native_vector(
            ((PortName("x"), routing_weights),), family=make_op_family("elementwise"), output_dtype=Slot.of(r_out_dt),
            name="route_normalize", capture=cap_decl,
            configure=lambda n: replace(n, quant=replace(n.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt)), logical_attrs=replace(n.logical_attrs, native_kind=real_div_sym), execution=replace(n.execution, lowering=replace(n.execution.lowering, semantic_family=Slot.of(OpFamilyId("elementwise")), native_kind=real_div_sym), moe=replace(n.execution.moe, ffn_role=Slot.of("route_normalize")))),
        )[0]
    if not is_hash_table and float(plan.routed_scaling_factor) != 1.0:
        routing_weights = emitter.native_vector(
            ((PortName("x"), routing_weights),), family=make_op_family("elementwise"), output_dtype=Slot.of(r_out_dt),
            name="route_scale", capture=cap_decl,
            configure=lambda n: replace(n, semantic_kind="mul", quant=replace(n.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt)), execution=replace(n.execution, moe=replace(n.execution.moe, routed_scaling_factor=Slot.of(float(plan.routed_scaling_factor))))),
        )[0]
    return routing_weights, routing_ids


def _emit_moe_gating_stage(
    emitter: SinglePassFfnEmitter, gating_logits: TensorValue, *, ctx: LayerBuildContext,
    gating_tokens: int, num_experts: int, top_k: int, r_out_dt: DTypeCode,
    mc2_v3_direct: bool, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue]:
    rctx, plan = ctx.replica_ctx, ctx.plan
    group_count = plan.router_groups if plan.router_groups > 0 and num_experts % plan.router_groups == 0 else 1
    group_topk = max(1, min(group_count, plan.router_group_topk or 1))
    router_mode_low = plan.router_kind
    is_hash_router, is_hash_table = router_mode_low in {RouterMode.SQRTSOFTPLUS, RouterMode.HASH}, router_mode_low == RouterMode.HASH
    gating_abi_id = cann_symbols.MoeGatingTopKHash if is_hash_router else cann_symbols.MoeGatingTopK
    score_fn: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus" if is_hash_router else ("sigmoid" if router_mode_low == RouterMode.SIGMOID or plan.router_noaux_tc else "softmax")
    routing_spec = MoeRoutingKernelSpec(variant="moe_gating_topk_hash" if is_hash_router else "moe_gating_topk", tokens=gating_tokens, hidden_size=num_experts, num_experts=num_experts, top_k=top_k, group_count=group_count, group_topk=group_topk, norm_type=_resolve_router_norm_type(plan), has_correction_bias=plan.router_noaux_tc, selection_mode="hash" if is_hash_table else "score", dtype=DTypeCode.FP32, output_dtype=r_out_dt, renormalize=bool(plan.router_norm_topk and not is_hash_router), routed_scaling_factor=float(plan.routed_scaling_factor))
    if plan.has_sandwich_norm and plan.num_shared_experts > 0:
        return _emit_sandwich_router_selection(emitter, gating_logits, tokens=gating_tokens, experts=num_experts, top_k=top_k, capture=cap_decl)
    if requires_unfused_gating(rctx):
        return emit_unfused_gating(emitter, gating_logits, plan=plan, gating_tokens=gating_tokens, num_experts=num_experts, top_k=top_k, r_out_dt=r_out_dt, is_hash_table=is_hash_table, cap_decl=cap_decl)
    in_geos: list[TensorGeometry] = [TensorGeometry(PortName("x"), Slot.of(r_out_dt), Slot.of((gating_tokens, num_experts)), producer=Slot.of(NodeId(gating_logits.producer)))]
    if plan.router_noaux_tc:
        in_geos.append(TensorGeometry(PortName("bias"), Slot.of(r_out_dt), Slot.of((num_experts,))))
    if is_hash_table:
        in_geos.extend((TensorGeometry(PortName("input_ids"), Slot.of(DTypeCode.INT32), Slot.of((gating_tokens,))), TensorGeometry(PortName("tid2eid"), Slot.of(DTypeCode.INT32), Slot.of((rctx.model.vocab_size, top_k)))))
    out_geos = (TensorGeometry(PortName("y"), Slot.of(r_out_dt), Slot.of((gating_tokens, top_k))), TensorGeometry(PortName("expert_idx"), Slot.of(DTypeCode.INT32), Slot.of((gating_tokens, top_k))), TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of((gating_tokens, num_experts))))
    gating_call = NativeCallDeclaration(abi_id=Slot.of(gating_abi_id), caller=Slot.of("_C_ascend.moe_gating_top_k_hash" if is_hash_router else gating_abi_id), native_kinds=("MoeGatingTopKHash" if is_hash_router else "MoeGatingTopK",), inputs=tuple(in_geos), outputs=out_geos)

    def _finalize_gating(node: SsaOpSpec) -> SsaOpSpec:
        g_moe = replace(node.execution.moe, score_function=Slot.of(score_fn), selection_mode=Slot.of("hash" if is_hash_table else "score"), renorm=Slot.of(bool(plan.router_norm_topk and not is_hash_router)), noaux_tc=Slot.of(plan.router_noaux_tc), routed_scaling_factor=Slot.of(float(plan.routed_scaling_factor)), groups=Slot.of(group_count), group_topk=Slot.of(group_topk), top_k=Slot.of(top_k), num_experts=Slot.of(num_experts), correction_bias_elements=Slot.of(num_experts) if plan.router_noaux_tc else EMPTY_SLOT, correction_bias_bytes=Slot.of(num_experts * _INT32_BYTES) if plan.router_noaux_tc else EMPTY_SLOT)
        g_low = replace(node.execution.lowering, native_kind=Slot.of(SymbolName(gating_abi_id)), native_implementation=Slot.of(gating_call), native_call=Slot.of(gating_call))
        return replace(node, quant=replace(node.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt), topk_ids_dtype=Slot.of(DTypeCode.INT32), router_weight_dtype=Slot.of(r_out_dt)), logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(SymbolName(gating_abi_id))), execution=replace(node.execution, lowering=g_low, moe=g_moe))

    routing_outs = emitter.moe_routing(gating_logits, kind="moe_gating_topk", routing_spec=Slot.of(routing_spec), output_dtype=Slot.of(r_out_dt), output_width=Slot.of(top_k), extra_outputs=(out_geos[1], out_geos[2]), name="moe_gating_topk", capture=cap_decl, primary_output=PortName("weights") if mc2_v3_direct else _PRIMARY_OUTPUT, configure=_finalize_gating)
    return routing_outs[0], routing_outs[1]


def _emit_moe_router(
    emitter: SinglePassFfnEmitter,
    router_input: TensorValue,
    *,
    num_experts: int,
    input_dtype: DTypeCode,
    output_dtype: DTypeCode,
    direct_norm: bool,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Feed the selected input precision into both the router matrix and its operand contracts."""
    x = router_input
    bypass_cast = input_dtype != x.dtype and direct_norm and x.dtype in {DTypeCode.BF16, DTypeCode.FP16}
    if input_dtype != x.dtype and not bypass_cast:
        x = emitter.native_vector(
            ((PortName("x"), x),), family=make_op_family("cast"),
            output_dtype=Slot.of(input_dtype), name="router_cast", capture=cap_decl,
        )[0]
    rows, hidden = x.layout.shape

    def _finalize_router(node: SsaOpSpec) -> SsaOpSpec:
        matrix = replace(
            node.execution.matrix.value_or(MatrixExecutionDeclaration()),
            matrix_shape=Slot.of((rows, num_experts, hidden)), b_transposed=Slot.of(True),
        )
        quant = node.quant
        if bypass_cast:
            quant = replace(quant, activation_format=Slot.of(x.dtype), compute_format=Slot.of(x.dtype))
        return replace(node, quant=quant, execution=replace(node.execution, matrix=Slot.of(matrix)))

    return emitter.matmul(
        x, weight_shape=(num_experts, hidden), transpose_b=True, router=True,
        output_dtype=Slot.of(output_dtype), weight_dtype=Slot.of(x.dtype), compute_dtype=Slot.of(x.dtype),
        name="router", capture=cap_decl, configure=_finalize_router,
    )


def _emit_moe_gating(
    emitter: SinglePassFfnEmitter, routed_normed: TensorValue, router_logits: TensorValue, *,
    ctx: LayerBuildContext, dplan: MoeDispatchPlan, has_latent: bool, latent: int,
    latent_qplan: LinearQuantPlan, routed_qplan: LinearQuantPlan, num_experts: int, top_k: int,
    post_router_sp: bool, spmd_plan: SpmdPlan, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[MoeAllgatherSetup, TensorValue, TensorValue]:
    """Prepare routed values and logits for transport and gate selection."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    hidden = rctx.model.hidden_size
    mc2_v3_direct = dplan.decision.mode == CommKind.MC2_STAGED.value and moe_policy.mc2_staged_uses_v3
    routed_in = routed_normed
    if has_latent:
        routed_in = _emit_linear_proj(
            emitter, routed_normed, weight_shape=(latent, hidden), qplan=latent_qplan,
            output_dtype=rctx.act_dtype, name="latent_down", capture=cap_decl, category="routed_expert",
        )
        if plan.expert_latent_norm_position == ExpertNormPosition.PRE:
            latent_direct_mc2 = (
                mc2_v3_direct
                and not post_router_sp
                and dplan.partition.local_allocated_tokens == routed_in.layout.shape[0]
            )
            routed_in = emitter.norm(
                routed_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps),
                has_weight=True, name="latent_norm", capture=cap_decl,
                primary_output=_NORM_PAYLOAD if latent_direct_mc2 else _PRIMARY_OUTPUT,
            )
    if dplan.decision.mode not in {CommKind.ALLGATHER, CommKind.LOCAL}:
        split_first = dplan.decision.mode in {CommKind.MC2_STAGED, CommKind.MEGAMOE} and moe_policy.mc2_split_before_pad
        routed_in = _prepare_moe_tp_input(
            emitter, routed_in, name="moe_sp_input_view" if post_router_sp else "moe_input_pad",
            split_tp=post_router_sp, local_rows=dplan.tokens, plan=spmd_plan, cap_decl=cap_decl,
            split_before_pad=split_first,
        )
        router_logits = _prepare_moe_tp_input(
            emitter, router_logits, name="moe_sp_logits_view" if post_router_sp else "moe_logits_pad",
            split_tp=post_router_sp, local_rows=dplan.tokens, plan=spmd_plan, cap_decl=cap_decl,
            split_before_pad=split_first,
        )
    ag_setup = emit_moe_allgather_setup(
        ctx, emitter, routed_in, router_logits,
        dplan=dplan, routed_qplan=None if has_latent else routed_qplan,
        capture=cap_decl,
    )
    routing_weights, routing_ids = _emit_moe_gating_stage(
        emitter, ag_setup.gating_logits, ctx=ctx, gating_tokens=ag_setup.gating_tokens,
        num_experts=num_experts, top_k=top_k, r_out_dt=router_logits.dtype,
        mc2_v3_direct=mc2_v3_direct, cap_decl=cap_decl,
    )
    return ag_setup, routing_weights, routing_ids


def _dispatch_experts(
    emitter: SinglePassFfnEmitter, layer: MoeLayerPlan, ag_setup: MoeAllgatherSetup,
    routing_ids: TensorValue, routing_weights: TensorValue, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> MoeDispatchArtifacts:
    ctx, rctx = emitter.ctx, emitter.rctx
    dplan = layer.dispatch
    decision, routed_qplan = dplan.decision, layer.routed
    mega_q: Slot[OpQuantContract] = (
        Slot.of(megamoe_quant_contract(
            routed_qplan.weight_dtype, routed_qplan.quant_act_dtype,
            weight_format=routed_qplan.weight_dtype, input_format=rctx.act_dtype,
            output_format=rctx.act_dtype, weight_scale_format=scale_slot(routed_qplan),
            act_scale_format=scale_slot(routed_qplan),
        ))
        if decision.mode == CommKind.MEGAMOE.value else EMPTY_SLOT
    )
    mega_members = (
        _build_megamoe_contraction_members(
            ctx, dplan=dplan, routed_qplan=routed_qplan, shared_qplan=layer.shared_up,
            local_expert_inter=layer.local_expert_inter, local_shared_inter=layer.local_shared_inter,
            top_k=layer.top_k, capture=cap_decl, latent_width=layer.latent,
        )
        if decision.mode == CommKind.MEGAMOE.value else ()
    )
    mega_dispatch_dtype = (
        DTypeCode.MXFP8
        if routed_qplan.is_mx and routed_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
        else (DTypeCode.MXFP4 if routed_qplan.is_mx else routed_qplan.quant_act_dtype)
    )
    return emit_moe_dispatch(
        ctx, emitter, ag_setup.disp_in, routing_ids, routing_weights,
        dplan=dplan, local_expert_inter=layer.local_expert_inter,
        local_shared_inter=layer.local_shared_inter, top_k=layer.top_k,
        dispatch_dtype=mega_dispatch_dtype, capture=cap_decl,
        latent_width=layer.latent, routed_qplan=routed_qplan, ag_setup=ag_setup,
        megamoe_members=mega_members, routed_quant_contract=mega_q,
        num_shared_experts=ctx.plan.num_shared_experts,
    )

def _emit_expert_results(
    emitter: SinglePassFfnEmitter, layer: MoeLayerPlan, dispatch: MoeDispatchArtifacts,
    routing_weights: TensorValue, cap_decl: Slot[PhysicalCaptureDeclaration], *,
    pre_sp_tokens: int, staged_mso: bool, pending: Slot[_SharedGate], overlapped: Slot[TensorValue],
) -> tuple[TensorValue, Slot[TensorValue]]:
    """Complete routed experts and any pending shared work before the residual merge."""
    ctx, rctx = emitter.ctx, emitter.rctx
    plan, decision = ctx.plan, dispatch.decision
    hidden, latent = rctx.model.hidden_size, layer.latent
    routed_qplan, latent_qplan = layer.routed, layer.latent_quant
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    act_low = plan.activation_kind
    use_grouped_int32 = (
        dispatch.fused_output is None
        and moe_policy.supports_routed_int32_dequant_swiglu
        and routed_qplan.linear_method == LinearMethod.W8A8.value
        and act_low == FfnActivation.SWIGLUOAI
    )
    routed_cap = (
        Slot.of(replace(cap_decl.value, graph_active_query_rows=EMPTY_SLOT, graph_physical_query_rows=EMPTY_SLOT))
        if cap_decl.present else EMPTY_SLOT
    )
    if dispatch.fused_output is not None:
        routed_out = dispatch.fused_output
    else:
        emit_activation = _emit_routed_int32_experts if use_grouped_int32 else _emit_routed_unfused_or_gmm_quant
        routed = emit_activation(
            emitter, dispatch, ctx=ctx, routed_qplan=routed_qplan,
            latent=latent, local_expert_inter=layer.local_expert_inter, top_k=layer.top_k, routed_cap=routed_cap,
        )
        if staged_mso:
            gate = pending.value
            emitter.order_reads_after(gate.gate_up, routed.value)
            activated = gate.activate()
            expert_down = routed.emit_down()
            overlapped = Slot.of(gate.project(activated, (NodeId(expert_down.producer),)))
        else:
            expert_down = routed.emit_down()
        routed_out, _, _ = emit_moe_combine(
            ctx, emitter, expert_down, routing_weights, dispatch=dispatch,
            local_expert_inter=layer.local_expert_inter, top_k=layer.top_k, capture=cap_decl,
            latent_width=latent,
        )

    if layer.has_latent:
        fuse_latent_mx = (
            plan.expert_latent_norm_position == ExpertNormPosition.POST
            and moe_policy.supports_mxfp_quant
            and latent_qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value
            and not layer.raw_eager
            and rctx.model.norm_eps >= 0.0
        )
        if plan.expert_latent_norm_position == ExpertNormPosition.POST:
            if fuse_latent_mx:
                routed_out = emit_fused_latent_norm_mx_quant(
                    emitter, routed_out, eps=float(rctx.model.norm_eps),
                    qplan=latent_qplan, capture=cap_decl,
                )
            else:
                routed_out = emitter.norm(
                    routed_out, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps),
                    has_weight=True, name="latent_norm", capture=cap_decl,
                )
        if fuse_latent_mx:
            lat_q = latent_qplan if (latent_qplan.act_quant_kind != ActivationQuant.NONE.value or latent_qplan.linear_method in {LinearMethod.W8A16, LinearMethod.W4A16}) else None
            routed_out = emitter.matmul(
                routed_out, weight_shape=(hidden, latent), transpose_b=True,
                output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(latent_qplan.weight_dtype),
                compute_dtype=Slot.of(latent_qplan.quant_act_dtype), name="latent_up", capture=cap_decl,
                configure=lambda n: _finalize_proj_node(n, qplan=lat_q, output_dtype=rctx.act_dtype, category="routed_expert", capture=cap_decl),
            )
        else:
            routed_out = _emit_linear_proj(
                emitter, routed_out, weight_shape=(hidden, latent), qplan=latent_qplan,
                output_dtype=rctx.act_dtype, name="latent_up", capture=cap_decl, category="routed_expert",
            )

    if layer.moe_only_sp:
        gather_nodes, routed_out = emit_moe_tp_gather(
            ctx, routed_out, valid_rows=pre_sp_tokens, plan=layer.spmd,
        )
        for node in gather_nodes:
            emitter.append_finalized(node)
    elif decision.mode not in {CommKind.ALLGATHER, CommKind.LOCAL} and routed_out.layout.shape[0] > pre_sp_tokens:
        routed_out = emitter.materialize_view(
            emitter.narrow(routed_out, axis=0, start=0, length=pre_sp_tokens), name="moe_runner_trim",
        )

    return routed_out, overlapped


def _build_moe_ffn_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, residual_in: TensorValue, explain: ExplainAccumulator,
    *, boundary: FfnBoundary,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit routing, shared overlap and combine in dependency order."""
    rctx = ctx.replica_ctx
    par = rctx.scenario.parallel
    pre_sp_tokens = hidden_in.layout.shape[0]
    layer = plan_moe_layer(
        ctx, pre_sp_tokens, standard=boundary.mode == FfnBoundaryMode.STANDARD.value,
        superkernel=boundary.superkernel_moe,
    )
    dplan, spmd_plan = layer.dispatch, layer.spmd
    decision, eplb = dplan.decision, dplan.eplb
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    cap_decl = build_capture_declaration(rctx.step, rctx.active_tokens, ctx.layer_idx)
    emitter = SinglePassFfnEmitter(ctx)
    pre_norm_ctx: NormResidualContext | None
    if layer.parallel_norms:
        builder = emitter.new_builder()
        normed, expert_input, router_input, residual = emit_parallel_moe_inputs(
            builder, ctx, hidden_in, residual_in, explain,
        )
        for node in builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx):
            emitter.append_finalized(node)
        post_residual, pre_norm_ctx = Slot.of(residual), None
    else:
        normed, post_residual, pre_norm_ctx = emit_ffn_pre_norm(
            emitter, ctx, hidden_in, residual_in, explain, boundary=boundary,
            primary_output=_NORM_PAYLOAD if layer.direct_norm_payload else _PRIMARY_OUTPUT,
        )
        expert_input = router_input = normed

    routed_normed, shared_wait_id = _emit_sp_router_prefix(
        emitter, expert_input, ctx=ctx, shared_input=normed, use_mso=layer.use_mso, pre_router_sp=layer.pre_router_sp,
        spmd_plan=spmd_plan, local_sp_toks=dplan.tokens, cap_decl=cap_decl,
    )
    align_norm = layer.align_entry and (pre_norm_ctx is None or pre_norm_ctx.traits.residual_mode != ResidualKind.TGR.value)
    router_logits = _emit_moe_router(
        emitter, routed_normed if layer.pre_router_sp else router_input, num_experts=layer.num_experts,
        input_dtype=layer.router_cast.value_or(router_input.dtype), output_dtype=layer.router_output,
        direct_norm=align_norm and not layer.parallel_norms and not layer.pre_router_sp, cap_decl=cap_decl,
    )
    shared_stream = "shared_stream" if layer.use_mso else ""
    staged_mso = layer.use_mso and decision.mode == CommKind.MC2_STAGED.value and not moe_policy.mc2_staged_uses_v3
    shared_input = normed
    if align_norm and layer.use_shared_sp:
        shared_input = _emit_shared_gather(
            emitter, normed, wait_id=shared_wait_id, stream=shared_stream, capture=cap_decl,
        )
    ag_setup, routing_weights, routing_ids = _emit_moe_gating(
        emitter, routed_normed, router_logits, ctx=ctx, dplan=dplan, has_latent=layer.has_latent,
        latent=layer.latent, latent_qplan=layer.latent_quant, routed_qplan=layer.routed, num_experts=layer.num_experts,
        top_k=layer.top_k, post_router_sp=layer.post_router_sp, spmd_plan=spmd_plan, cap_decl=cap_decl,
    )


    def shared_gate() -> _SharedGate:
        source = shared_input
        if layer.use_shared_sp and not align_norm:
            source = _emit_shared_gather(
                emitter, normed, wait_id=shared_wait_id, stream=shared_stream, capture=cap_decl,
            )
        return _emit_shared_gate(
            emitter, source, ctx=ctx, explain=explain, use_shared_sp=layer.use_shared_sp, padding=spmd_plan.sp_padding,
            physical_padding=layer.align_entry, parallel_norms=layer.parallel_norms,
            gate_deps=(NodeId(router_logits.producer),) if staged_mso else (),
            shared_wait_id=shared_wait_id, shared_stream=shared_stream,
            shared_up_qplan=layer.shared_up, shared_down_qplan=layer.shared_down,
            local_shared_inter=layer.local_shared_inter, hidden=rctx.model.hidden_size, cap_decl=cap_decl,
        )

    # Issue shared work directly in stream order. Staged MC2 has three
    # release points, while ordinary MSO runs the whole branch at dispatch.
    pending: Slot[_SharedGate] = Slot.of(shared_gate()) if layer.use_mso else EMPTY_SLOT
    overlapped: Slot[TensorValue] = EMPTY_SLOT
    if pending.present and not staged_mso:
        overlapped = Slot.of(pending.value.complete())

    dispatch = _dispatch_experts(emitter, layer, ag_setup, routing_ids, routing_weights, cap_decl)
    routed_out, overlapped = _emit_expert_results(
        emitter, layer, dispatch, routing_weights, cap_decl, pre_sp_tokens=pre_sp_tokens,
        staged_mso=staged_mso, pending=pending, overlapped=overlapped,
    )
    combined_ffn, routed_reduced = routed_out, False
    if par.ep == 1 and par.etp > 1 and layer.separate_shared and par.shared_expert_dp:
        routed_out = emitter.collective(routed_out, kind="allreduce", axis="tp", group_size=par.tp, name="ffn_allreduce", capture=cap_decl)
        routed_reduced = True

    if layer.separate_shared:
        if layer.parallel_norms:
            routed_out = emit_ffn_branch_norm(emitter, ctx, routed_out, explain, role="post_experts")
        shared_out = overlapped.value if layer.use_mso else shared_gate().complete()
        combined_ffn = _join_experts(
            emitter, ctx, routed_out, shared_out, use_mso=layer.use_mso, cap_decl=cap_decl,
        )

    residual_out = finish_ffn_residual(
        emitter, ctx, post_residual, combined_ffn, explain, cap_decl, pre_norm_ctx,
        boundary=boundary, reduce_tp=par.ep == 1 and par.etp > 1 and not routed_reduced,
    )
    disp_op_id = dispatch.dispatch_op_id
    explain.add_node(
        f"op:{disp_op_id}", "logical_op",
        f"L{ctx.layer_idx} MoE dispatch ({decision.mode}, effective_mc2={decision.effective_fused_mc2})",
        (("mode", decision.mode), ("effective_fused_mc2", str(decision.effective_fused_mc2)), ("mso_active", str(layer.use_mso)), ("eplb_redundant", str(eplb.total_redundant_slots)), ("force_eplb", str(eplb.force_eplb_active))),
    )
    explain.link("policy:moe_comm", f"op:{disp_op_id}", "selects_moe_transport")
    if layer.use_mso:
        sh_op_id = pending.value.gate_up.producer
        explain.add_node(f"op:{sh_op_id}", "logical_op", f"L{ctx.layer_idx} MSO shared expert stream", (("stream", "shared_stream"),))
        explain.link("policy:moe_comm", f"op:{sh_op_id}", "schedules_mso_overlap")
    return tuple(emitter.nodes), residual_out


def build_ffn_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, residual_in: TensorValue,
    explain: ExplainAccumulator, *, split_dense_gate_up: bool = False, boundary: FfnBoundary = _STANDARD_BOUNDARY,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Dispatch cleanly to Dense MLP or MoE FFN strictly by ``LayerPlan.ffn`` (AG014-safe)."""
    if ctx.plan.uses_moe:
        return _build_moe_ffn_layer(ctx, hidden_in, residual_in, explain, boundary=boundary)
    return _build_dense_mlp_layer(
        ctx, hidden_in, residual_in, explain, boundary=boundary, split_gate_up=split_dense_gate_up,
    )
