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
[Invariants] Strictly L5; branches ONLY on ``effective_fused_mc2``; zero model-name branching (AG014).
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends detached explain nodes to ``ExplainAccumulator``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.quant import lookup_quant_recipe, projection_quant
from mindie_agent.sim.hub.lowering import project_logical_nodes
from mindie_agent.sim.hub.lowering.ssa_ops import situ_vector_semantics
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    CacheDtypeBinding,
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
from mindie_agent.sim.ir.tensor_geometry import ExplicitPaddingPlan, derive_divisible_padding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.moe_transport import reorder_overlapped_shared_logical
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
    mark_structural_control_nodes_zero_kernel,
    patch_node_in_list,
)
from .ffn_moe_comm import (
    EplbSlotGeometry,
    FfnQuantCategory,
    LinearQuantPlan,
    MoeDispatchArtifacts,
    balanced_expert_rows,
    build_matrix_quant_contract,
    emit_moe_combine,
    emit_moe_dispatch,
    is_raw_eager_runtime,
    megamoe_quant_contract,
    patch_moe_transport_nodes,
    resolve_eplb_slot_geometry,
    resolve_linear_quant_plan,
    resolve_moe_transport_decision,
    resolve_router_dtypes,
    scale_slot,
    uses_moe_muls_add,
)
from .norm_residual import (
    NormResidualContext,
    apply_norm_patches,
    emit_post_norm_residual,
    emit_pre_norm,
    make_norm_context,
)
from .spmd import plan_spmd_sharding

_GELU_EXACT_INV_SQRT2 = math.sqrt(0.5)
_GELU_TANH_CUBIC_COEFF = 0.044715
_GELU_SIGMOID_SCALE = 2.0 * math.sqrt(2.0 / math.pi)
_GELU_ACTIVATIONS = frozenset({"geglu", "gelu", "gelu_tanh", "gelu_pytorch_tanh"})
_DEFAULT_CACHE_ABI = CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none")
_GROUPED_SITU_MX_ABI = "_C_ascend.grouped_matmul_situ_quant_weight_nz"
_SITU_MX_ABI = "_C_ascend.situ_mx_quant"
_SHARED_SWIGLU_ALIGN = 64
_SHARED_SWIGLU_MIN_GATE = 128


def _resolve_ffn_quant_plan(
    rctx: ReplicaBuildContext, plan: LayerPlan, category: FfnQuantCategory,
) -> LinearQuantPlan:
    """Resolve FFN quant plan, matching W_REF explicit ``w8a8`` preset precedence over curated checkpoints."""
    arch = rctx.scenario.hardware.arch_family
    eff_cat: FfnQuantCategory = "dense_mlp" if category == "mlp" else category
    parent_cat = eff_cat.split(".", 1)[0]
    opt_method = rctx.scenario.quant.quant_method.strip().lower()
    explicit_opt = is_set(rctx.scenario.spec.opt.quant)
    has_ckpt = rctx.model.quant.present and any(k == "checkpoint" for k, _ in rctx.model.quant.value.source)
    if opt_method in {"w8a16", "w4a16"} and not is_set(rctx.scenario.spec.opt.quant_spec) and not has_ckpt:
        w_dt = DTypeCode.INT4 if opt_method == "w4a16" else DTypeCode.INT8
        wb: tuple[int, int] | tuple[()] = (1, 128) if opt_method == "w4a16" else ()
        return LinearQuantPlan(
            w_dt.value, w_dt, "none", rctx.act_dtype, Slot.of(rctx.act_dtype),
            "ND", "w4a16" if opt_method == "w4a16" else "w8a16", False, wb, 0,
            float(dtype_bytes(rctx.act_dtype.value)), "scale_offset", Slot.of(rctx.act_dtype),
        )
    case_q = rctx.bundle.case.model.quant
    if case_q.present and any(cat in {eff_cat, parent_cat} for cat, _ in case_q.value.category_overrides):
        cat_q = projection_quant(case_q.value, plan).for_category(eff_cat)
        if cat_q.weight_format.strip().lower() == "int4" and cat_q.activation_format.strip().lower() == "int8":
            raw_wb = cat_q.weight_block
            wb_ov: tuple[int, int] | tuple[()] = (raw_wb[0], raw_wb[1]) if (len(raw_wb) == 2 and raw_wb not in {(0, 0), (1, 1)}) else ()
            return LinearQuantPlan(
                "int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32),
                "NZ", "w4a8", False, wb_ov, 0, float(cat_q.execution_weight_scale_bytes() or 4.0),
            )
    if explicit_opt and not is_set(rctx.scenario.spec.opt.quant_spec) and not has_ckpt and opt_method == "w8a8":
        rec = lookup_quant_recipe("w8a8", native_dtype=rctx.act_dtype.value)
        if rec.found:
            layer_q = projection_quant(rec.value.spec, plan)
            excl = frozenset(layer_q.exclusions)
            if eff_cat not in excl and parent_cat not in excl:
                tl = rctx.bundle.case.runtime.tensor_layouts
                is_static = (
                    tl.get(f"static_act_quant.{eff_cat}") == "static_per_tensor"
                    or tl.get(f"static_act_quant.{parent_cat}") == "static_per_tensor"
                    or (parent_cat == "dense_mlp" and tl.get("static_act_quant.mlp") == "static_per_tensor")
                )
                cat_q = layer_q.for_category(eff_cat)
                s_fmt = cat_q.execution_weight_scale_format().strip().lower()
                meta_raw = cat_q.execution_int8_weight_metadata()
                meta: Literal["", "scale_only", "scale_offset"] = "scale_only" if meta_raw == "scale_only" else "scale_offset"
                sc_b = float(cat_q.execution_weight_scale_bytes() or 4.0)
                w_sc_dt: Slot[DTypeCode] = (
                    Slot.of(DTypeCode.BF16)
                    if arch in {"A3", "A5"} and s_fmt in {"bf16", "bfloat16"}
                    else EMPTY_SLOT
                )
                return LinearQuantPlan(
                    "int8", DTypeCode.INT8, "static_quant" if is_static else "dynamic_quant", DTypeCode.INT8,
                    Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, sc_b, meta, w_sc_dt,
                )
    return resolve_linear_quant_plan(rctx, plan, category)


def _resolve_proj_output_dtype(
    rctx: ReplicaBuildContext, plan: LayerPlan, category: str,
) -> DTypeCode:
    """Resolve explicit projection output_format override (e.g. W4A4 LAOS FP16 -> BF16 cast)."""
    opt_qspec = rctx.scenario.spec.opt.quant_spec
    qspec = None
    if is_set(opt_qspec):
        qspec = opt_qspec
    elif rctx.bundle.case.model.quant.present:
        qspec = rctx.bundle.case.model.quant.value
    elif rctx.model.quant.present:
        qspec = rctx.model.quant.value
    else:
        opt_method = rctx.scenario.quant.quant_method.strip().lower()
        if opt_method not in {"", "none", "auto"}:
            rec = lookup_quant_recipe(opt_method, native_dtype=rctx.act_dtype.value)
            if rec.found:
                qspec = rec.value.spec
    if qspec is None:
        return rctx.act_dtype
    layer_q = projection_quant(qspec, plan)
    out_fmt = layer_q.for_category(category).output_format.strip().lower()
    if not out_fmt and category == "dense_mlp.gate_up":
        out_fmt = layer_q.for_category("dense_mlp.gate").output_format.strip().lower()
    if out_fmt in {"fp16", "float16"}:
        return DTypeCode.FP16
    if out_fmt in {"bf16", "bfloat16"}:
        return DTypeCode.BF16
    return rctx.act_dtype


def _shared_swiglu_fused_width(revision: str, width: int) -> bool:
    """Apply the shipping shared-expert DequantSwigluQuant width alignment contract."""
    release, _, commit = revision.strip().lower().partition("+")[0].partition("@")
    rc1, _, rc1_commit = StackReleasePin.ASCEND_V0340RC1.value.partition("@")
    nightly, _, nightly_commit = StackReleasePin.ASCEND_NIGHTLY.value.partition("@")
    gate_width = 2 * width
    if gate_width % _SHARED_SWIGLU_ALIGN and (
        release in {rc1, rc1.removeprefix("v"), "rc1"}
        or commit.startswith(rc1_commit) or release.startswith(rc1_commit)
    ):
        raise ModelingError(
            f"NGP#17:dequant_swiglu_quant_v2_lastdim_alignment:{rc1}:"
            f"lastdim={gate_width}:requires_multiple_of_{_SHARED_SWIGLU_ALIGN}"
        )
    if release in {"nightly", nightly} or commit.startswith(nightly_commit) or release.startswith(nightly_commit):
        return gate_width >= _SHARED_SWIGLU_MIN_GATE and gate_width % _SHARED_SWIGLU_ALIGN == 0
    return True


def _hydrate_source_abi(node: LogicalOpNode) -> LogicalOpNode:
    proj = next(project_logical_nodes((node,), "decode", _DEFAULT_CACHE_ABI))
    return replace(node, logical_attrs=replace(node.logical_attrs, abi=proj.logical_attrs.abi))


@dataclass(frozen=True, slots=True)
class _QuantNodePatch:
    op_id: str
    stream: str
    control_deps: tuple[NodeId, ...]
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT
    is_static: bool = False
    is_block_quant: bool = False


def _emit_quant_for_proj(
    builder: LogicalGraphBuilder, x: TensorValue, *, qplan: LinearQuantPlan, name: str, prefix: str,
    quant_patches: list[_QuantNodePatch], stream: str = "", control_deps: tuple[NodeId, ...] = (),
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> TensorValue:
    if qplan.act_quant_kind == "none":
        return x
    q_name = f"{name}_quant"
    q_pair = (
        builder.dynamic_mx_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=q_name)
        if qplan.act_quant_kind == "dynamic_mx_quant"
        else builder.dynamic_quant(
            x, dtype=qplan.quant_act_dtype, scale_dtype=qplan.scale_dtype.value,
            group=qplan.activation_group_size, name=q_name,
        )
    )
    quant_patches.append(_QuantNodePatch(
        f"{prefix}.{q_name}", stream, control_deps, capture,
        is_static=(qplan.act_quant_kind == "static_quant"),
        is_block_quant=(not qplan.is_mx and qplan.act_quant_kind == "dynamic_quant" and qplan.activation_group_size > 0),
    ))
    return q_pair.payload


def _emit_linear_proj(
    builder: LogicalGraphBuilder, x: TensorValue, *, weight_shape: tuple[int, int], qplan: LinearQuantPlan,
    output_dtype: DTypeCode, name: str, prefix: str, quant_patches: list[_QuantNodePatch],
    matrix_quants: dict[str, LinearQuantPlan], control_deps: tuple[NodeId, ...] = (),
    stream: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    proj_output_dtype: DTypeCode | None = None,
) -> TensorValue:
    if qplan.act_quant_kind == "none":
        eff_dt = x.dtype
        if qplan.linear_method in {"w8a16", "w4a16"}:
            out = builder.matmul(
                x, weight_shape=(weight_shape[1], weight_shape[0]), transpose_b=False,
                output_dtype=Slot.of(eff_dt), weight_dtype=Slot.of(qplan.weight_dtype),
                compute_dtype=Slot.of(eff_dt), control_deps=control_deps, name=name, stream=stream, capture=capture,
            )
            matrix_quants[f"{prefix}.{name}"] = qplan
            return out
        return builder.matmul(x, weight_shape=weight_shape, transpose_b=True, output_dtype=Slot.of(eff_dt), weight_dtype=Slot.of(eff_dt), compute_dtype=Slot.of(eff_dt), control_deps=control_deps, name=name, stream=stream, capture=capture)
    act_in = _emit_quant_for_proj(builder, x, qplan=qplan, name=name, prefix=prefix, quant_patches=quant_patches, stream=stream, control_deps=control_deps, capture=capture)
    eff_out_dt = proj_output_dtype if proj_output_dtype is not None else output_dtype
    out = builder.matmul(act_in, weight_shape=weight_shape, transpose_b=True, output_dtype=Slot.of(eff_out_dt), weight_dtype=Slot.of(qplan.weight_dtype), compute_dtype=Slot.of(qplan.quant_act_dtype), name=name, stream=stream, capture=capture)
    matrix_quants[f"{prefix}.{name}"] = qplan
    if eff_out_dt != output_dtype:
        cast_term = vector_cast("cast_out", "x", out.layout.shape, eff_out_dt, output_dtype)
        out = builder.vector_ssa(
            (cast_term,), ((PortName("x"), out),),
            family=make_op_family("cast"), name=f"{name}.output_cast", stream=stream, capture=capture,
        )
    return out


def _emit_grouped_proj(
    builder: LogicalGraphBuilder, x: TensorValue, *, weight_shape: tuple[int, int, int],
    group_rows: tuple[int, ...], qplan: LinearQuantPlan, output_dtype: DTypeCode, name: str, prefix: str,
    quant_patches: list[_QuantNodePatch], matrix_quants: dict[str, LinearQuantPlan],
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, skip_act_quant: bool = False,
) -> TensorValue:
    gl_enc: Literal["none", "count"] = "count" if group_rows else "none"
    if qplan.act_quant_kind == "none":
        eff_dt = x.dtype
        return builder.grouped_matmul(x, weight_shape=weight_shape, group_rows=group_rows, transpose_b=True, weight_layout="NZ", group_list_encoding=gl_enc, output_dtype=Slot.of(eff_dt), weight_dtype=Slot.of(eff_dt), compute_dtype=Slot.of(eff_dt), name=name, capture=capture)
    act_in = x if skip_act_quant else _emit_quant_for_proj(builder, x, qplan=qplan, name=name, prefix=prefix, quant_patches=quant_patches, capture=capture)
    out = builder.grouped_matmul(act_in, weight_shape=weight_shape, group_rows=group_rows, transpose_b=True, weight_layout=qplan.weight_layout, group_list_encoding=gl_enc, output_dtype=Slot.of(output_dtype), weight_dtype=Slot.of(qplan.weight_dtype), compute_dtype=Slot.of(qplan.quant_act_dtype), name=name, capture=capture)
    matrix_quants[f"{prefix}.{name}"] = qplan
    return out


def _dedupe_strs(items: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def _patch_quant_and_category_nodes(
    nodes: list[LogicalOpNode], *, quant_patches: list[_QuantNodePatch],
    matrix_quants: dict[str, LinearQuantPlan], categories: dict[str, FfnCategory], output_dtype: DTypeCode,
) -> None:
    q_by_id = {p.op_id: p for p in quant_patches}
    for idx, node in enumerate(nodes):
        updated = node
        if (q_patch := q_by_id.get(node.op_id)) is not None:
            deps = _dedupe_strs((*updated.control_deps, *(d.value for d in q_patch.control_deps)))
            updated = replace(updated, stream=q_patch.stream or updated.stream, control_deps=deps, capture=q_patch.capture if q_patch.capture.present else updated.capture)
            if (
                updated.semantic_kind == "quantize"
                and not updated.execution.token_work.expected_rows.present
                and updated.logical_outputs
                and len(updated.logical_outputs[0].shape) >= 2
            ):
                q_rows = float(updated.logical_outputs[0].shape[0])
                updated = replace(
                    updated,
                    execution=replace(
                        updated.execution,
                        token_work=replace(updated.execution.token_work, expected_rows=Slot.of(q_rows)),
                    ),
                )
            if q_patch.is_static:
                aq_sym = Slot.of(SymbolName("AscendQuantV2"))
                updated = replace(
                    updated, source_boundary="kernel",
                    logical_outputs=updated.logical_outputs[:1],
                    ports=replace(updated.ports, tensor_outputs=updated.ports.tensor_outputs[:1]),
                    quant=replace(updated.quant, activation_scale_format=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT),
                    logical_attrs=replace(updated.logical_attrs, native_kind=aq_sym),
                    execution=replace(updated.execution, lowering=replace(updated.execution.lowering, native_kind=aq_sym)),
                )
            elif q_patch.is_block_quant:
                updated = replace(
                    updated,
                    logical_attrs=replace(updated.logical_attrs, native_kind=EMPTY_SLOT),
                    execution=replace(updated.execution, lowering=replace(updated.execution.lowering, native_kind=EMPTY_SLOT)),
                )
        m_dim = updated.logical_outputs[0].shape[0] if updated.logical_outputs and len(updated.logical_outputs[0].shape) >= 2 else 0
        n_dim = updated.logical_outputs[0].shape[-1] if updated.logical_outputs and len(updated.logical_outputs[0].shape) >= 2 else 0
        k_dim = updated.logical_inputs[0].shape[-1] if updated.logical_inputs and len(updated.logical_inputs[0].shape) >= 2 else 0
        if (cat := categories.get(node.op_id)) is not None:
            updated = replace(updated, execution=replace(updated.execution, moe=replace(updated.execution.moe, ffn_category=Slot.of(cat))))
        if (qplan := matrix_quants.get(node.op_id)) is not None:
            is_grouped = updated.semantic_kind == "grouped_gemm"
            out_dt = updated.logical_outputs[0].dtype if updated.logical_outputs else output_dtype
            is_weight_only = qplan.linear_method in {"w8a16", "w4a16"}
            q_contract = build_matrix_quant_contract(qplan, out_dt, m=m_dim, n=n_dim, k=k_dim, groups=0 if is_grouped else 1)
            if is_weight_only:
                w_sc_sh: tuple[int, ...] = (
                    (n_dim, max(1, (k_dim + qplan.weight_block[1] - 1) // qplan.weight_block[1]))
                    if qplan.weight_block else (n_dim,)
                )
                q_contract = replace(
                    q_contract, activation_scale_format=EMPTY_SLOT, scale_format=EMPTY_SLOT,
                    weight_scale_format=Slot.of(out_dt), weight_scale_shape=Slot.of(w_sc_sh),
                )
            mat_decl = updated.execution.matrix.value_or(MatrixExecutionDeclaration())
            if m_dim > 0 and n_dim > 0 and k_dim > 0 and not mat_decl.matrix_shape.present:
                mat_decl = replace(mat_decl, matrix_shape=Slot.of((m_dim, n_dim, k_dim)), b_transposed=Slot.of(not is_weight_only))
            ports_up = replace(updated.ports, layout_b=Slot.of("NZ")) if qplan.weight_layout == "NZ" and not updated.ports.layout_b.present else updated.ports
            updated = _hydrate_source_abi(replace(
                updated, quant=q_contract, ports=ports_up,
                logical_attrs=replace(updated.logical_attrs, weight_dtype=Slot.of(qplan.weight_dtype)),
                execution=replace(updated.execution, matrix=Slot.of(mat_decl)),
            ))
        elif updated.semantic_kind in {"gemm", "grouped_gemm"} and m_dim > 0 and n_dim > 0 and k_dim > 0:
            mat_decl = updated.execution.matrix.value_or(MatrixExecutionDeclaration())
            if not mat_decl.matrix_shape.present:
                updated = replace(updated, execution=replace(updated.execution, matrix=Slot.of(replace(mat_decl, matrix_shape=Slot.of((m_dim, n_dim, k_dim)), b_transposed=Slot.of(True)))))
        if updated is not node:
            nodes[idx] = updated


def _activation_semantics(activation: ActivationScalarSpec) -> NormPointwiseSemantics:
    return NormPointwiseSemantics("pointwise", EMPTY_SLOT, 0.0, False, False, "none", "none", EMPTY_SLOT, activation, EMPTY_SLOT)


@dataclass(frozen=True, slots=True)
class _SituStepPatch:
    op_id: str
    semantic_family: str
    src_dtype: Slot[DTypeCode]
    is_slice_view: bool = False
    stream: str = ""
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _SituFusedSemPatch:
    op_id: str
    semantics: VectorSemantics


def _emit_situ_eager_chain(
    builder: LogicalGraphBuilder, gate_up: TensorValue, local_inter: int, plan: LayerPlan, *,
    name: str, prefix: str, situ_patches: list[_SituStepPatch], stream: str = "",
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, capacity_rows: int = 0,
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
    gate_narrow = builder.narrow(gate_up_eff, axis=1, start=0, length=local_inter, shared_temporary=f"{prefix}.{name}.gate")
    up_narrow = builder.narrow(gate_up_eff, axis=1, start=local_inter, length=local_inter, shared_temporary=f"{prefix}.{name}.up")
    values: dict[str, TensorValue] = {}
    last_val: TensorValue | None = None

    def emit(term: VectorTermBinding, *, terminal: bool = False) -> TensorValue:
        nonlocal last_val
        refs = tuple(arg for arg in term.operands if isinstance(arg, str))
        named_inputs = tuple((PortName(ref), values[ref]) for ref in refs)
        step_name = name if terminal else f"{name}.{term.result}"
        native, symbol = native_map[term.operation]
        if term.operation == "mul" and len(refs) == 1:
            symbol = cann_symbols.Muls
        fam = make_op_family("cast" if term.operation == "convert" else "elementwise")
        call = NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(native,))
        emitted = builder.vector_ssa(
            (term,), named_inputs, name=step_name, family=fam, native_call=Slot.of(call),
            situ=Slot.of(act), compute_dtype=Slot.of(fp32), stream=stream, capture=capture,
        )
        if last_val is not None and last_val.producer not in {val.producer for _, val in named_inputs}:
            builder.add_control_dep(emitted, last_val)
        sem_fam = term.operation if term.operation in {"sigmoid", "tanh"} else ""
        in_dt = Slot.of(term.conversion.value.src_dtype) if term.conversion.present else EMPTY_SLOT
        situ_patches.append(_SituStepPatch(f"{prefix}.{step_name}", sem_fam, in_dt))
        values[term.result] = emitted
        last_val = emitted
        return emitted

    first_branch_val: TensorValue = gate_narrow
    for branch, branch_narrow in (("gate", gate_narrow), ("up", up_narrow)):
        slice_name = f"{name}.{branch}_slice"
        branch_src = builder.materialize_view(branch_narrow, name=slice_name)
        if last_val is not None:
            builder.add_control_dep(branch_src, last_val)
        situ_patches.append(_SituStepPatch(f"{prefix}.{slice_name}", "", EMPTY_SLOT, is_slice_view=True, stream=stream, capture=capture))
        if branch == "gate":
            first_branch_val = branch_src
        if src_dt != fp32:
            values[f"{branch}_in"] = branch_src
            emit(vector_cast(branch, f"{branch}_in", shape, src_dt, fp32))
        else:
            values[branch] = branch_src
            last_val = branch_src
    out_val: TensorValue = first_branch_val
    for term in situ_terms("gate", "up", shape, act):
        out_val = emit(term, terminal=(term.result == "situ_product" and src_dt == fp32))
    if src_dt != fp32:
        out_val = emit(vector_cast("cast_out", "situ_product", shape, fp32, src_dt), terminal=True)
    return out_val


def _patch_situ_step_nodes(
    nodes: list[LogicalOpNode], situ_patches: list[_SituStepPatch],
    fused_sems: list[_SituFusedSemPatch] | None = None,
) -> None:
    if fused_sems:
        sem_by_id = {p.op_id: p.semantics for p in fused_sems}
        pw_s = OpPointwiseContract(activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"))
        for idx, node in enumerate(nodes):
            if (sem := sem_by_id.get(node.op_id)) is not None:
                nodes[idx] = replace(
                    node, semantics=Slot.of(sem),
                    quant=replace(node.quant, compute_dtype=Slot.of(DTypeCode.FP32)),
                    execution=replace(node.execution, pointwise=pw_s),
                )
    if not situ_patches:
        return
    by_id = {p.op_id: p for p in situ_patches}
    pw = OpPointwiseContract(activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"))
    for idx, node in enumerate(nodes):
        if (sp := by_id.get(node.op_id)) is None:
            continue
        if sp.is_slice_view:
            nodes[idx] = replace(
                node,
                stream=sp.stream or node.stream,
                capture=sp.capture if sp.capture.present else node.capture,
            )
            continue
        low = replace(node.execution.lowering, semantic_family=Slot.of(OpFamilyId(sp.semantic_family))) if sp.semantic_family else node.execution.lowering
        q = replace(node.quant, input_dtype=sp.src_dtype) if sp.src_dtype.present else node.quant
        nodes[idx] = replace(node, quant=q, execution=replace(node.execution, pointwise=pw, lowering=low))


def _emit_gated_activation(
    builder: LogicalGraphBuilder, gate_up: TensorValue, local_inter: int, plan: LayerPlan, *,
    name: str, is_shared: bool = False, stream: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    prefix: str = "", situ_patches: list[_SituStepPatch] | None = None,
    situ_fused_sems: list[_SituFusedSemPatch] | None = None, fuse_situ: bool = False,
    capacity_rows: int = 0,
) -> TensorValue:
    """Emit merged gated activation (SwiGLU, Clipped SwiGLU, GeGLU, or SiTU)."""
    out_shape, act = (gate_up.layout.shape[0], local_inter), plan.ffn_activation.strip().lower()
    limit = float(plan.swiglu_shared_limit if is_shared and plan.swiglu_shared_limit > 0.0 else plan.swiglu_limit)
    if _uses_unfused_geglu(plan):
        eff_gate_up = (
            replace(gate_up, layout=TensorLayout.contiguous((capacity_rows, gate_up.layout.shape[1])))
            if capacity_rows > gate_up.layout.shape[0] else gate_up
        )
        gate_v = builder.narrow(eff_gate_up, axis=1, start=0, length=local_inter, shared_temporary=f"{prefix}.{name}.gate")
        up_v = builder.narrow(eff_gate_up, axis=1, start=local_inter, length=local_inter, shared_temporary=f"{prefix}.{name}.up")
        return _emit_split_gated_activation(builder, gate_v, up_v, plan, name=name, stream=stream, capture=capture)
    if act in _GELU_ACTIVATIONS:
        geglu_call = NativeCallDeclaration(native_kinds=("aclnnGeGlu",), outputs=(TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of(out_shape)), TensorGeometry(PortName("out_gelu"), Slot.of(gate_up.dtype), Slot.of(out_shape))))
        return builder.native_vector(((PortName("self"), gate_up),), family=make_op_family("geglu"), native_call=Slot.of(geglu_call), semantics=Slot.of(_activation_semantics(ActivationScalarSpec("geglu"))), name=name, stream=stream, capture=capture)[0]
    if act == "situ":
        if fuse_situ and situ_fused_sems is not None:
            dt = gate_up.dtype
            item_b = dtype_bytes(dt.value)
            packed = gate_up.layout.shape
            src_port = TensorPortContract("x", "ND", dt, packed, packed, math.ceil(math.prod(packed) * item_b), math.ceil(math.prod(packed) * item_b))
            out_port = TensorPortContract("output", "ND", dt, out_shape, out_shape, math.ceil(math.prod(out_shape) * item_b), math.ceil(math.prod(out_shape) * item_b))
            situ_spec = ActivationScalarSpec("situ", beta=float(plan.activation_situ_beta), linear_beta=plan.activation_situ_linear_beta)
            situ_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(dt), Slot.of(out_shape)),))
            out_val = builder.native_vector(
                ((PortName("x"), gate_up),), family=make_op_family("situ"),
                output_dtype=Slot.of(dt), native_call=Slot.of(situ_call),
                name=name, stream=stream, capture=capture,
            )[0]
            situ_fused_sems.append(_SituFusedSemPatch(f"{prefix}.{name}", situ_vector_semantics(src_port, out_port, situ_spec)))
            return out_val
        if situ_patches is not None:
            return _emit_situ_eager_chain(
                builder, gate_up, local_inter, plan, name=name, prefix=prefix,
                situ_patches=situ_patches, stream=stream, capture=capture, capacity_rows=capacity_rows,
            )
    if act == "swigluoai" or (act == "silu" and limit > 0.0):
        is_step5 = act == "silu" and math.isclose(limit, 7.0)
        clipped_call = (
            NativeCallDeclaration(outputs=(TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of(out_shape)),))
            if is_step5
            else NativeCallDeclaration(native_kinds=("aclnnClippedSwiglu",), outputs=(TensorGeometry(PortName("y"), Slot.of(gate_up.dtype), Slot.of(out_shape)),))
        )
        spec = ActivationScalarSpec("clipped_swiglu", alpha=float(plan.swiglu_alpha), beta=float(plan.swiglu_beta), clamp_limit=Slot.of(limit))
        return builder.native_vector(((PortName("x"), gate_up),), family=make_op_family("swiglu"), native_call=Slot.of(clipped_call), semantics=Slot.of(_activation_semantics(spec)), name=name, stream=stream, capture=capture)[0]
    swiglu_call = NativeCallDeclaration(native_kinds=("aclnnSwiGlu",), outputs=(TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of(out_shape)),))
    return builder.native_vector(((PortName("x"), gate_up),), family=make_op_family("swiglu"), native_call=Slot.of(swiglu_call), semantics=Slot.of(_activation_semantics(ActivationScalarSpec("swiglu"))), name=name, stream=stream, capture=capture)[0]


def _patch_step5_swiglu_nodes(nodes: list[LogicalOpNode], plan: LayerPlan) -> None:
    """Pin surviving Step-5 clamped SwiGLU nodes (limit==7.0, silu) to ``swiglustep``."""
    if plan.ffn_activation.strip().lower() != "silu":
        return
    for idx, node in enumerate(nodes):
        if node.semantic_kind != "swiglu":
            continue
        is_shared = ".shared." in node.op_id
        limit = float(plan.swiglu_shared_limit if is_shared and plan.swiglu_shared_limit > 0.0 else plan.swiglu_limit)
        if not math.isclose(limit, 7.0):
            continue
        nodes[idx] = replace(
            node, source_boundary="kernel",
            logical_attrs=replace(node.logical_attrs, activation_kind=Slot.of("swiglustep")),
            execution=replace(node.execution, pointwise=replace(node.execution.pointwise, activation=Slot.of("swiglustep"))),
        )


def _emit_sandwich_router_selection(
    builder: LogicalGraphBuilder, logits: TensorValue, *, tokens: int, experts: int, top_k: int,
    capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue]:
    """Mirror W_REF ``sandwich_router_selection_logical``: TopKV2 + masked softmax renorm chain (no ``MoeGatingTopK``)."""
    ids_shape, row_shape, onehot_shape = (tokens, top_k), (tokens, 1), (tokens, top_k, experts)

    def _nv(
        name: str, fam: str, kernel: str, ins: tuple[tuple[PortName, TensorValue], ...],
        dt: DTypeCode, shape: tuple[int, ...], reduce_axes: tuple[int, ...] = (),
    ) -> TensorValue:
        call = NativeCallDeclaration(native_kinds=(kernel,), outputs=(TensorGeometry(PortName("output"), Slot.of(dt), Slot.of(shape)),))
        return builder.native_vector(ins, family=make_op_family(fam), output_dtype=Slot.of(dt), reduce_axes=reduce_axes, native_call=Slot.of(call), name=name, capture=capture)[0]

    fp32, logits_shape = DTypeCode.FP32, (tokens, experts)
    topk_call = NativeCallDeclaration(native_kinds=("TopKV2",), outputs=(
        TensorGeometry(PortName("values"), Slot.of(fp32), Slot.of(ids_shape)),
        TensorGeometry(PortName("ids"), Slot.of(DTypeCode.INT64), Slot.of(ids_shape)),
    ))
    _, ids_v = builder.native_vector(((PortName("x"), logits),), family=make_op_family("topk"), output_dtype=Slot.of(fp32), native_call=Slot.of(topk_call), name="select_expert_logits", capture=capture)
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
    scale_table_v = builder.input("per_expert_scale", (experts,), DTypeCode.BF16)
    expert_scale_v = _nv("router_gather_expert_scale", "elementwise", "Index", ((PortName("x"), scale_table_v), (PortName("ids"), ids_v)), DTypeCode.BF16, ids_shape)
    scale_f_v = _nv("router_expert_scale_cast", "cast", "Cast", ((PortName("x"), expert_scale_v),), fp32, ids_shape)
    weights_v = _nv("router_scale_weights", "elementwise", "Mul", ((PortName("x1"), gathered_v), (PortName("x2"), scale_f_v)), fp32, ids_shape)
    ids_i32 = _nv("router_ids_cast", "cast", "Cast", ((PortName("x"), ids_v),), DTypeCode.INT32, ids_shape)
    return weights_v, ids_i32


def _uses_unfused_geglu(plan: LayerPlan) -> bool:
    """Mirror W_REF ``uses_unfused_geglu``: tanh GELU, or exact GELU on sandwich-norm / MoE layers, lowers as ``Gelu`` + ``Mul``."""
    act = plan.ffn_activation.strip().lower()
    return act in {"gelu_pytorch_tanh", "gelu_tanh"} or (act == "gelu" and (bool(plan.has_sandwich_norm) or plan.ffn == "moe"))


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


def _emit_split_gated_activation(
    builder: LogicalGraphBuilder, gate: TensorValue, up: TensorValue, plan: LayerPlan, *,
    name: str, stream: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> TensorValue:
    """Emit split-projection gated activation (GeGLU or SwiGLU over separate gate/up)."""
    act, shape, dtype = plan.ffn_activation.strip().lower(), gate.layout.shape, gate.dtype
    if act in _GELU_ACTIVATIONS:
        activated = builder.vector_ssa(terms=_unfused_gelu_terms(shape, dtype, tanh_approx=act in {"gelu_tanh", "gelu_pytorch_tanh"}), inputs=((PortName("x"), gate),), family=make_op_family("gelu"), name=f"{name}_gelu", stream=stream, capture=capture)
        return builder.vector_ssa(terms=(VectorTermBinding("out", "binary", "mul", ("g", "u"), shape, dtype),), inputs=((PortName("g"), activated), (PortName("u"), up)), family=make_op_family("mul"), name=name, stream=stream, capture=capture)
    return builder.vector_ssa(
        terms=(VectorTermBinding("sig", "unary", "sigmoid", ("g",), shape, dtype), VectorTermBinding("silu", "binary", "mul", ("g", "sig"), shape, dtype), VectorTermBinding("out", "binary", "mul", ("silu", "u"), shape, dtype)),
        inputs=((PortName("g"), gate), (PortName("u"), up)), family=make_op_family("mul"), name=name, stream=stream, capture=capture,
    )


def _emit_ffn_pre_norm(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, hidden_in: TensorValue,
    residual_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[TensorValue, TensorValue, NormResidualContext | None]:
    if ctx.plan.hyper_connections and ctx.plan.hc_lowrank > 0:
        pre_ctx = make_norm_context(builder, ctx, explain)
        tgr_state = residual_in
        if hidden_in.producer != residual_in.producer and not residual_in.producer.endswith(".attention.hc_post"):
            tgr_state = emit_post_norm_residual(pre_ctx, residual_in, hidden_in, layer_idx=ctx.layer_idx, role="attention", prefix=ctx.prefix)
        normed = emit_pre_norm(pre_ctx, tgr_state, layer_idx=ctx.layer_idx, role="ffn", prefix=ctx.prefix)
        return normed, pre_ctx.last_residual.value_or(tgr_state), pre_ctx
    if ctx.plan.residual_block_size > 0:
        pre_ctx = make_norm_context(builder, ctx, explain)
        normed = emit_pre_norm(pre_ctx, residual_in, layer_idx=ctx.layer_idx, role="ffn", prefix=ctx.prefix, residual=hidden_in)
        return normed, pre_ctx.last_residual.value_or(residual_in), pre_ctx
    norm2 = builder.norm(hidden_in, kind="add_rmsnorm", residual=residual_in, eps=Slot.of(ctx.replica_ctx.model.norm_eps), has_weight=True, name="norm2")
    return norm2.normed, norm2.residual.value, None


def _emit_ffn_post_residual(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, residual: TensorValue,
    ffn_out: TensorValue, explain: ExplainAccumulator, capture: Slot[PhysicalCaptureDeclaration],
    pre_norm_ctx: NormResidualContext | None = None,
) -> tuple[TensorValue, NormResidualContext | None]:
    norm_ctx = pre_norm_ctx if pre_norm_ctx is not None else make_norm_context(builder, ctx, explain)
    if norm_ctx.traits.residual_mode == "tgr" or (norm_ctx.traits.residual_mode != "hc" and (norm_ctx.traits.has_sandwich_norm or norm_ctx.traits.has_layer_scalar)):
        return emit_post_norm_residual(norm_ctx, residual, ffn_out, layer_idx=ctx.layer_idx, role="ffn", prefix=ctx.prefix), norm_ctx
    return builder.vector_ssa(terms=(VectorTermBinding("sum_out", "binary", "add", ("x", "res"), ffn_out.layout.shape, ffn_out.dtype),), inputs=((PortName("x"), ffn_out), (PortName("res"), residual)), family=make_op_family("add"), name="ffn_residual_add", capture=capture), None


def _apply_ffn_norm_patches(nodes: list[LogicalOpNode], pre_ctx: NormResidualContext | None, post_ctx: NormResidualContext | None) -> None:
    if pre_ctx is not None:
        apply_norm_patches(nodes, pre_ctx)
    if post_ctx is None:
        return
    if post_ctx is not pre_ctx:
        apply_norm_patches(nodes, post_ctx)
    for idx, node in enumerate(nodes):
        if node.op_id.endswith(".layer_scalar") and node.semantic_kind == "elementwise":
            nodes[idx] = replace(node, semantic_kind="mul")


def _build_dense_mlp_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, residual_in: TensorValue,
    explain: ExplainAccumulator, *, split_gate_up: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    rctx, plan = ctx.replica_ctx, ctx.plan
    tp, hidden = rctx.scenario.parallel.tp, rctx.model.hidden_size
    local_inter = max(1, (plan.intermediate_size or rctx.model.intermediate_size) // tp)
    gate_up_qplan = _resolve_ffn_quant_plan(rctx, plan, "dense_mlp.gate_up")
    down_qplan = _resolve_ffn_quant_plan(rctx, plan, "dense_mlp.down")
    arch = rctx.scenario.hardware.arch_family
    is_raw_eager = is_raw_eager_runtime(rctx)
    use_split = split_gate_up or plan.ffn == "dense_split"
    act_low = plan.ffn_activation.strip().lower()
    fuse_dense_situ_a5 = (
        not use_split and act_low == "situ" and not is_raw_eager and arch == "A5"
        and down_qplan.is_mx and down_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
        and local_inter % 64 == 0
    )
    fuse_dense_situ_a3 = (
        not use_split and act_low == "situ" and not is_raw_eager and arch in {"A2", "A3"}
        and down_qplan.linear_method in {"w8a8", "w4a8"} and down_qplan.act_quant_kind == "dynamic_quant"
    )
    if (
        tp > 1 and plan.residual_block_size > 0
        and hidden_in.producer.endswith(".sp_pre_ffn_allgather")
        and hidden_in.layout.shape[0] % tp != 0
    ):
        padded_m = ((hidden_in.layout.shape[0] + tp - 1) // tp) * tp
        padded_layout = TensorLayout.contiguous((padded_m, hidden_in.layout.shape[1]))
        if residual_in.producer == hidden_in.producer and residual_in.layout.shape == hidden_in.layout.shape:
            residual_in = replace(residual_in, layout=padded_layout)
        hidden_in = replace(hidden_in, layout=padded_layout)
    cap_decl = build_capture_declaration(rctx.step, rctx.active_tokens, ctx.layer_idx)
    builder = LogicalGraphBuilder(prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=rctx.role, stage=ctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent))
    quant_patches: list[_QuantNodePatch] = []
    matrix_quants: dict[str, LinearQuantPlan] = {}
    categories: dict[str, FfnCategory] = {}
    situ_patches: list[_SituStepPatch] = []
    situ_fused_sems: list[_SituFusedSemPatch] = []

    normed, post_residual, pre_norm_ctx = _emit_ffn_pre_norm(builder, ctx, hidden_in, residual_in, explain)
    if use_split:
        gate_out_dt = _resolve_proj_output_dtype(rctx, plan, "dense_mlp.gate")
        up_out_dt = _resolve_proj_output_dtype(rctx, plan, "dense_mlp.up")
        gate_val = _emit_linear_proj(builder, normed, weight_shape=(local_inter, hidden), qplan=gate_up_qplan, output_dtype=rctx.act_dtype, name="dense_gate", prefix=ctx.prefix, quant_patches=quant_patches, matrix_quants=matrix_quants, capture=cap_decl, proj_output_dtype=gate_out_dt)
        up_val = _emit_linear_proj(builder, normed, weight_shape=(local_inter, hidden), qplan=gate_up_qplan, output_dtype=rctx.act_dtype, name="dense_up", prefix=ctx.prefix, quant_patches=quant_patches, matrix_quants=matrix_quants, capture=cap_decl, proj_output_dtype=up_out_dt)
        act_name = "ffn_act"
        act = _emit_split_gated_activation(builder, gate_val, up_val, plan, name=act_name, capture=cap_decl)
        categories[f"{ctx.prefix}.dense_gate"] = categories[f"{ctx.prefix}.dense_up"] = "dense_mlp"
    else:
        gate_up_out_dt = _resolve_proj_output_dtype(rctx, plan, "dense_mlp.gate_up")
        gate_up = _emit_linear_proj(builder, normed, weight_shape=(2 * local_inter, hidden), qplan=gate_up_qplan, output_dtype=rctx.act_dtype, name="gate_up", prefix=ctx.prefix, quant_patches=quant_patches, matrix_quants=matrix_quants, capture=cap_decl, proj_output_dtype=gate_up_out_dt)
        act_name = "geglu" if act_low in _GELU_ACTIVATIONS else ("situ" if act_low == "situ" else "swiglu")
        act = _emit_gated_activation(
            builder, gate_up, local_inter, plan, name=act_name, capture=cap_decl,
            prefix=ctx.prefix, situ_patches=situ_patches, situ_fused_sems=situ_fused_sems,
            fuse_situ=(fuse_dense_situ_a5 or fuse_dense_situ_a3),
        )
        categories[f"{ctx.prefix}.gate_up"] = "dense_mlp"

    down = _emit_linear_proj(builder, act, weight_shape=(hidden, local_inter), qplan=down_qplan, output_dtype=rctx.act_dtype, name="down", prefix=ctx.prefix, quant_patches=quant_patches, matrix_quants=matrix_quants, capture=cap_decl)
    categories[f"{ctx.prefix}.down"] = "dense_mlp"
    ffn_out = builder.collective(down, kind="allreduce", axis="tp", group_size=tp, name="ffn_allreduce", capture=cap_decl) if tp > 1 else down
    residual_out, post_norm_ctx = _emit_ffn_post_residual(builder, ctx, post_residual, ffn_out, explain, cap_decl, pre_norm_ctx)
    nodes = list(builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx))
    _apply_ffn_norm_patches(nodes, pre_norm_ctx, post_norm_ctx)
    _patch_situ_step_nodes(nodes, situ_patches, situ_fused_sems)
    _patch_quant_and_category_nodes(nodes, quant_patches=quant_patches, matrix_quants=matrix_quants, categories=categories, output_dtype=rctx.act_dtype)
    if fuse_dense_situ_a5:
        gate_q_id = f"{ctx.prefix}.gate_up_quant"
        for idx, node in enumerate(nodes):
            if (
                node.op_id == gate_q_id and node.semantic_kind == "quantize"
                and not node.semantics.present and len(node.logical_outputs) >= 2
                and len(node.logical_outputs[0].shape) == 2 and node.logical_inputs
            ):
                rows_q, cols_q = node.logical_outputs[0].shape
                in_dt_q = node.logical_inputs[0].dtype
                out_dt_q = node.logical_outputs[0].dtype
                sc_spec = node.logical_outputs[1]
                prod_id = node.data_deps[0] if node.data_deps else ""
                in_p = TensorPortContract("x", "ND", in_dt_q, (rows_q, cols_q), (rows_q, cols_q), round(rows_q * cols_q * dtype_bytes(in_dt_q.value)), round(rows_q * cols_q * dtype_bytes(in_dt_q.value)), producer_op_id=prod_id, producer_port_name="output")
                pay_p = TensorPortContract("payload", "ND", out_dt_q, (rows_q, cols_q), (rows_q, cols_q), node.logical_outputs[0].logical_bytes, node.logical_outputs[0].logical_bytes)
                sc_p = TensorPortContract("activation_scales", "ND", sc_spec.dtype, sc_spec.shape, sc_spec.shape, sc_spec.logical_bytes, sc_spec.logical_bytes)
                q_terms = (
                    vector_cast("x_f32", "x", (rows_q, cols_q), in_dt_q, DTypeCode.FP32),
                    *mx_quant_terms("x_f32", (rows_q, cols_q), sc_spec.shape, out_dt_q, 32),
                )
                q_sem = VectorSemantics(((PortName("x"), in_p),), q_terms, ((PortName("mx_payload"), pay_p), (PortName("mx_scales"), sc_p)), independent_rows=rows_q)
                nodes[idx] = replace(node, semantics=Slot.of(q_sem))
                break
        has_dense_local_tp = any(
            role.value == "dense_mlp" and width > 1
            for role, width in rctx.bundle.case.runtime.parallel.linear_sharding.placements
        ) or any(
            role in {"dense_mlp", "mlp", "ffn"} and width > 1
            for role, width in rctx.scenario.parallel.linear_sharding
        )
        if not has_dense_local_tp:
            _fuse_a5_situ_mx_shared(nodes, swi_id=f"{ctx.prefix}.situ", q_id=f"{ctx.prefix}.down_quant", plan=plan, local_inter=local_inter)
    elif fuse_dense_situ_a3:
        _fuse_dequant_situ_pair(nodes, swi_id=f"{ctx.prefix}.situ", q_id=f"{ctx.prefix}.down_quant", act_dtype=rctx.act_dtype, local_inter=local_inter)
    _patch_step5_swiglu_nodes(nodes, plan)
    if not use_split:
        patch_node_in_list(nodes, f"{ctx.prefix}.gate_up", linear_role=Slot.of(OpFamilyId("dense_mlp.gate_up")), capture=cap_decl)
    patch_node_in_list(nodes, f"{ctx.prefix}.down", linear_role=Slot.of(OpFamilyId("dense_mlp.down")), capture=cap_decl)
    dense_role_map: dict[str, Literal["gate_up", "gate", "up", "activation", "down"]] = {
        f"{ctx.prefix}.{act_name}": "activation",
        f"{ctx.prefix}.down": "down",
    }
    if use_split:
        dense_role_map[f"{ctx.prefix}.dense_gate"] = "gate"
        dense_role_map[f"{ctx.prefix}.dense_up"] = "up"
    else:
        dense_role_map[f"{ctx.prefix}.gate_up"] = "gate_up"
    for idx, node in enumerate(nodes):
        if (d_role := dense_role_map.get(node.op_id)) is not None:
            nodes[idx] = replace(
                node,
                execution=replace(
                    node.execution,
                    moe=replace(
                        node.execution.moe,
                        ffn_role=Slot.of(d_role),
                        ffn_category=node.execution.moe.ffn_category if node.execution.moe.ffn_category.present else Slot.of("dense_mlp"),
                    ),
                ),
            )
    anchor_op = f"{ctx.prefix}.dense_gate" if use_split else f"{ctx.prefix}.gate_up"
    explain.add_node(f"op:{anchor_op}", "logical_op", f"L{ctx.layer_idx} Dense MLP ({'split' if use_split else 'merged'}, {gate_up_qplan.tag})", (("quant", gate_up_qplan.tag), ("activation", plan.ffn_activation)))
    explain.link("policy:parallel", f"op:{anchor_op}", "shards_intermediate")
    return tuple(nodes), residual_out


def _build_megamoe_contraction_members(
    ctx: LayerBuildContext, *, dispatch: MoeDispatchArtifacts, eplb: EplbSlotGeometry,
    routed_qplan: LinearQuantPlan, shared_qplan: LinearQuantPlan,
    local_expert_inter: int, local_shared_inter: int, top_k: int,
    capture: Slot[PhysicalCaptureDeclaration], latent_width: int | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Build pre-contraction routed (and optional shared) member nodes for fused MegaMoE."""
    rctx, hidden = ctx.replica_ctx, ctx.replica_ctx.model.hidden_size
    routed_w, routed_rows = (latent_width if latent_width is not None else hidden), sum(dispatch.group_rows)
    mb = LogicalGraphBuilder(prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=rctx.role, stage=ctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent))
    m_quants: dict[str, LinearQuantPlan] = {}
    cats: dict[str, FfnCategory] = {}
    routed_in = mb.input("routed_in", (routed_rows, routed_w), routed_qplan.quant_act_dtype)
    e_up = mb.grouped_matmul(routed_in, weight_shape=(eplb.local_physical_experts, 2 * local_expert_inter, routed_w), group_rows=dispatch.group_rows, transpose_b=True, weight_layout=routed_qplan.weight_layout, output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(routed_qplan.weight_dtype), compute_dtype=Slot.of(routed_qplan.quant_act_dtype), name="expert_up", capture=capture)
    e_act = _emit_gated_activation(mb, e_up, local_expert_inter, ctx.plan, name="expert_swiglu", capture=capture)
    e_down_in = mb.input("expert_act_q", (routed_rows, local_expert_inter), routed_qplan.quant_act_dtype)
    mb.grouped_matmul(e_down_in if routed_qplan.act_quant_kind != "none" else e_act, weight_shape=(eplb.local_physical_experts, routed_w, local_expert_inter), group_rows=dispatch.group_rows, transpose_b=True, weight_layout=routed_qplan.weight_layout, output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(routed_qplan.weight_dtype), compute_dtype=Slot.of(routed_qplan.quant_act_dtype), name="expert_down", capture=capture)
    if routed_qplan.act_quant_kind != "none":
        m_quants[f"{ctx.prefix}.expert_up"] = m_quants[f"{ctx.prefix}.expert_down"] = routed_qplan
    cats[f"{ctx.prefix}.expert_up"] = cats[f"{ctx.prefix}.expert_down"] = "routed_expert"
    if dispatch.decision.fuse_shared_expert:
        sh_in = mb.input("shared_in", (rctx.active_tokens, hidden), shared_qplan.quant_act_dtype)
        s_up = mb.matmul(
            sh_in, weight_shape=(2 * local_shared_inter, hidden), transpose_b=True,
            output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(shared_qplan.weight_dtype),
            compute_dtype=Slot.of(shared_qplan.weight_dtype), name="shared.gate_up", capture=capture,
        )
        s_act = _emit_gated_activation(mb, s_up, local_shared_inter, ctx.plan, name="shared.swiglu", is_shared=True, capture=capture)
        s_down_in = mb.input("shared_act_q", (rctx.active_tokens, local_shared_inter), shared_qplan.quant_act_dtype)
        mb.matmul(
            s_down_in if shared_qplan.act_quant_kind != "none" else s_act,
            weight_shape=(hidden, local_shared_inter), transpose_b=True,
            output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(shared_qplan.weight_dtype),
            compute_dtype=Slot.of(shared_qplan.weight_dtype), name="shared.down", capture=capture,
        )
        if shared_qplan.act_quant_kind != "none":
            sh_contract_q = replace(shared_qplan, quant_act_dtype=shared_qplan.weight_dtype)
            m_quants[f"{ctx.prefix}.shared.gate_up"] = m_quants[f"{ctx.prefix}.shared.down"] = sh_contract_q
        cats[f"{ctx.prefix}.shared.gate_up"] = cats[f"{ctx.prefix}.shared.swiglu"] = cats[f"{ctx.prefix}.shared.down"] = "shared_expert"
    members = list(mb.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx))
    _patch_quant_and_category_nodes(members, quant_patches=[], matrix_quants=m_quants, categories=cats, output_dtype=rctx.act_dtype)
    for idx, node in enumerate(members):
        if node.op_id in {f"{ctx.prefix}.expert_up", f"{ctx.prefix}.expert_down"}:
            slot_kind: Literal["gate_up", "down"] = "gate_up" if node.op_id.endswith(".expert_up") else "down"
            members[idx] = replace(
                node,
                execution=replace(
                    node.execution,
                    moe=replace(
                        node.execution.moe, num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k),
                        routing_realization=dispatch.ep_routing, expert_slot_weight_kind=Slot.of(slot_kind),
                    ),
                ),
            )
    return tuple(members)


def _resolve_router_norm_type(plan: LayerPlan) -> Literal["softmax", "sigmoid", "noaux_tc", "sqrtsoftplus"]:
    if plan.router_noaux_tc:
        return "noaux_tc"
    mode = plan.router_mode.strip().lower()
    if mode == "sigmoid":
        return "sigmoid"
    return "sqrtsoftplus" if mode in {"sqrtsoftplus", "hash"} else "softmax"


def _patch_grouped_int32_nodes(
    nodes: list[LogicalOpNode], *, prefix: str, dispatch: MoeDispatchArtifacts,
    eplb: EplbSlotGeometry, routed_qplan: LinearQuantPlan, local_expert_inter: int,
    routed_w: int, top_k: int, scale_producer: str,
) -> None:
    """Patch grouped INT32 ``expert_up``, ``DequantSwigluQuant`` ``expert_swiglu``, and ``expert_down``."""
    up_id, swi_id, down_id = f"{prefix}.expert_up", f"{prefix}.expert_swiglu", f"{prefix}.expert_down"
    routed_rows = dispatch.expert_in.layout.shape[0]
    eff_group_rows = dispatch.group_rows or balanced_expert_rows(routed_rows, eplb.local_physical_experts)
    alloc_rows = dispatch.mc2_bundle.capacity_rows if dispatch.mc2_bundle is not None else routed_rows
    grp = GroupedMatrixParams(group_rows=eff_group_rows, allocated_rows=alloc_rows, group_list_type="count")
    up_q = replace(
        build_matrix_quant_contract(routed_qplan, DTypeCode.INT32, m=routed_rows, n=2 * local_expert_inter, k=routed_w, groups=0),
        activation_scale_format=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
        weight_scale_format=EMPTY_SLOT, weight_scale_bytes=EMPTY_SLOT, matrix_epilogue=EMPTY_SLOT,
    )
    up_mat = MatrixExecutionDeclaration(
        dtype_c=Slot.of(DTypeCode.INT32), dtype_acc=Slot.of(DTypeCode.INT32),
        matrix_output_contract=Slot.of("int32_quant_matmul_without_epilogue"),
        backing=Slot.of(MatrixBackingDeclaration(weight_representation=Slot.of("int8_payload_without_matrix_scales"))),
        expert_rows=Slot.of(eff_group_rows), matrix_shape=Slot.of((routed_rows, 2 * local_expert_inter, routed_w)),
        b_transposed=Slot.of(True), grouped=Slot.of(grp), group_list_values=Slot.of(eff_group_rows),
        matrix_capacity_rows=Slot.of(alloc_rows) if alloc_rows > routed_rows else EMPTY_SLOT,
        matrix_input_capacity_shape=Slot.of((alloc_rows, routed_w)) if alloc_rows > routed_rows else EMPTY_SLOT,
        matrix_output_capacity_shape=Slot.of((alloc_rows, 2 * local_expert_inter)) if alloc_rows > routed_rows else EMPTY_SLOT,
    )
    swi_mat = MatrixExecutionDeclaration(
        variant=Slot.of("dequant_swiglu_quant"), expert_rows=Slot.of(eff_group_rows),
        matrix_shape=Slot.of((routed_rows, local_expert_inter, 2 * local_expert_inter)),
        grouped=Slot.of(grp), group_list_values=Slot.of(eff_group_rows),
        matrix_capacity_rows=Slot.of(alloc_rows) if alloc_rows > routed_rows else EMPTY_SLOT,
        matrix_input_capacity_shape=Slot.of((alloc_rows, 2 * local_expert_inter)) if alloc_rows > routed_rows else EMPTY_SLOT,
        matrix_output_capacity_shape=Slot.of((alloc_rows, local_expert_inter)) if alloc_rows > routed_rows else EMPTY_SLOT,
    )
    swi_q = OpQuantContract(
        input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT8),
        input_dtype=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT8),
        activation_scale_format=Slot.of(DTypeCode.FP32),
        activation_scale_shape=Slot.of((routed_rows,)), activation_scale_bytes=Slot.of(float(routed_rows * 4)),
    )
    swi_bindings = Slot.of((
        PortBindingRecord(NodeId(up_id), PortName("output")),
        PortBindingRecord(NodeId(scale_producer), PortName("activation_scales")),
    ))
    swi_outputs = (
        TensorSpec("output", (routed_rows, local_expert_inter), DTypeCode.INT8, routed_rows * local_expert_inter),
        TensorSpec("activation_scales", (routed_rows,), DTypeCode.FP32, routed_rows * 4),
    )
    for idx, node in enumerate(nodes):
        if node.op_id == up_id:
            nodes[idx] = replace(
                node, quant=up_q,
                logical_attrs=replace(node.logical_attrs, weight_dtype=Slot.of(routed_qplan.weight_dtype)),
                execution=replace(
                    node.execution, matrix=Slot.of(up_mat),
                    operands=Slot.of(OperandExecutionDeclaration(activation_scale_in_mte2=Slot.of(False))),
                    lowering=replace(node.execution.lowering, matrix_weight_bank_groups=Slot.of(eplb.local_physical_experts)),
                    moe=replace(node.execution.moe, expected_active_experts=EMPTY_SLOT),
                ),
            )
        elif node.op_id == swi_id:
            swi_ops = replace(
                node.execution.operands.value_or(OperandExecutionDeclaration()),
                activation_scale_producer=Slot.of(NodeId(scale_producer)),
                group_list_dtype=Slot.of(DTypeCode.INT64),
            )
            nodes[idx] = replace(
                node, semantic_kind="dequant_swiglu_quant", source_boundary="kernel",
                logical_outputs=swi_outputs, quant=swi_q,
                ports=replace(node.ports, primary_output=Slot.of(PortName("output")), input_bindings=swi_bindings),
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(SymbolName("DequantSwigluQuant"))),
                execution=replace(
                    node.execution, matrix=Slot.of(swi_mat), operands=Slot.of(swi_ops),
                    lowering=replace(
                        node.execution.lowering, native_kind=Slot.of(SymbolName("DequantSwigluQuant")),
                        kernel=Slot.of(SymbolName("npu_dequant_swiglu_quant")), aclnn_symbol=EMPTY_SLOT,
                        native_kinds=(), semantic_family=Slot.of(OpFamilyId("dequant_swiglu_quant")),
                        matrix_group_rows=eff_group_rows,
                    ),
                    moe=replace(
                        node.execution.moe, ffn_category=Slot.of("routed_expert"),
                        num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k),
                        routing_realization=dispatch.ep_routing,
                    ),
                ),
            )
        elif node.op_id == down_id:
            prod = Slot.of(NodeId(swi_id))
            dn_ops = replace(node.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=prod)
            dn_ports = replace(
                node.ports, activation_producer=prod, payload_producer=prod,
                input_bindings=Slot.of((
                    PortBindingRecord(NodeId(swi_id), PortName("output")),
                    PortBindingRecord(NodeId(swi_id), PortName("activation_scales")),
                )),
            )
            nodes[idx] = replace(node, ports=dn_ports, execution=replace(node.execution, operands=Slot.of(dn_ops)))


def _build_swiglu_mx_quant_semantics(
    rows: int, width: int, act_dtype: DTypeCode, out_dtype: DTypeCode, producer_op_id: str,
) -> VectorSemantics:
    """Build exact SwiGLU + block-32 MXFP8 quantize ``VectorSemantics``."""
    in_sh, out_sh, sc_sh = (rows, 2 * width), (rows, width), (rows, max(1, width // 64), 2)
    in_b, out_b, sc_b = round(rows * 2 * width * dtype_bytes(act_dtype.value)), round(rows * width * dtype_bytes(out_dtype.value)), rows * max(1, width // 32)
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


def _fuse_swiglu_mx_quant_pair(
    nodes: list[LogicalOpNode], *, up_id: str, swi_id: str, q_id: str,
    qplan: LinearQuantPlan, act_dtype: DTypeCode, local_inter: int,
) -> None:
    """Contract ``swiglu -> dynamic_mx_quant`` pair into ``_C_ascend.npu_swiglu_group_quant``."""
    by_id = {n.op_id: n for n in nodes}
    act, tail = by_id.get(swi_id), by_id.get(q_id)
    if act is None or tail is None:
        return
    rows = tail.logical_outputs[0].shape[0] if tail.logical_outputs else 1
    sem = _build_swiglu_mx_quant_semantics(rows, local_inter, act_dtype, qplan.quant_act_dtype, up_id)
    sym = SymbolName("_C_ascend.npu_swiglu_group_quant")
    fused_q = _hydrate_source_abi(replace(
        tail, data_deps=act.data_deps, logical_inputs=act.logical_inputs, input_producers=act.input_producers,
        semantics=Slot.of(sem),
        ports=replace(act.ports, primary_output=tail.ports.primary_output, output_layout=tail.ports.output_layout, tensor_outputs=tail.ports.tensor_outputs),
        execution=replace(
            tail.execution,
            fusion=replace(tail.execution.fusion, fusion_semantic_ids=(swi_id, q_id), member_recipes=("swiglu", "quantize")),
            lowering=replace(tail.execution.lowering, aclnn_symbol=Slot.of(sym), kernel=Slot.of(sym), native_kinds=(sym,)),
        ),
    ))
    nodes[:] = [fused_q if n.op_id == q_id else n for n in nodes if n.op_id != swi_id]


def _patch_shared_int32_nodes(
    nodes: list[LogicalOpNode], *, prefix: str, shared_qplan: LinearQuantPlan,
    local_shared_inter: int, hidden: int,
) -> None:
    """Patch shared-expert INT32 ``gate_up`` -> ``DequantSwigluQuant`` -> ``down`` SSA chain."""
    gate_id, q_id = f"{prefix}.shared.gate_up", f"{prefix}.shared.gate_up_quant"
    swi_id, down_id = f"{prefix}.shared.swiglu", f"{prefix}.shared.down"
    gate_w = 2 * local_shared_inter
    w_sc_dt = shared_qplan.weight_scale_dtype.value if shared_qplan.weight_scale_dtype.present else DTypeCode.FP32
    w_sc_b = float(gate_w * dtype_bytes(w_sc_dt.value))
    for idx, node in enumerate(nodes):
        if node.op_id == gate_id:
            sh_rows = node.logical_outputs[0].shape[0] if node.logical_outputs else 1
            gate_q = replace(
                build_matrix_quant_contract(shared_qplan, DTypeCode.INT32, m=sh_rows, n=gate_w, k=hidden, groups=1),
                output_format=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT32),
                matrix_epilogue=EMPTY_SLOT, weight_scale_format=Slot.of(w_sc_dt),
                weight_scale_bytes=Slot.of(w_sc_b), weight_scale_shape=Slot.of((gate_w,)),
                weight_storage_format=EMPTY_SLOT, packed_weight_bytes=Slot.of(gate_w * hidden),
                activation_scale_shape=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
            )
            gate_mat = MatrixExecutionDeclaration(
                dtype_c=Slot.of(DTypeCode.INT32), dtype_acc=Slot.of(DTypeCode.INT32),
                matrix_output_contract=Slot.of("int32_quant_matmul_without_epilogue"),
                backing=Slot.of(MatrixBackingDeclaration(dequant_weight_scale_format=Slot.of(DTypeCode.FP32))),
                matrix_shape=Slot.of((sh_rows, gate_w, hidden)), b_transposed=Slot.of(True),
            )
            gate_ports = replace(
                node.ports, layout_b=Slot.of("NZ"),
                input_bindings=Slot.of(tuple(b for b in node.ports.input_bindings.value_or(()) if b.port.value != "activation_scales")),
            )
            gate_ops = replace(
                node.execution.operands.value_or(OperandExecutionDeclaration()),
                activation_scale_producer=EMPTY_SLOT, activation_scale_in_mte2=EMPTY_SLOT,
            )
            nodes[idx] = _hydrate_source_abi(replace(
                node, quant=gate_q, ports=gate_ports,
                logical_attrs=replace(node.logical_attrs, weight_dtype=Slot.of(DTypeCode.INT8), program_kind=Slot.of("matmul")),
                execution=replace(
                    node.execution, matrix=Slot.of(gate_mat), operands=Slot.of(gate_ops),
                    moe=replace(node.execution.moe, ffn_category=Slot.of("shared_expert"), ffn_role=Slot.of("gate_up")),
                ),
            ))
        elif node.op_id == swi_id:
            sh_rows = node.logical_outputs[0].shape[0] if node.logical_outputs else 1
            swi_outputs = (
                TensorSpec("output", (sh_rows, local_shared_inter), DTypeCode.INT8, sh_rows * local_shared_inter),
                TensorSpec("activation_scales", (sh_rows,), DTypeCode.FP32, sh_rows * 4),
            )
            swi_q = OpQuantContract(
                input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT8),
                input_dtype=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT8),
                weight_scale_format=Slot.of(DTypeCode.FP32), weight_scale_bytes=Slot.of(float(gate_w * 4)),
                activation_scale_format=Slot.of(DTypeCode.FP32),
                activation_scale_shape=Slot.of((sh_rows,)), activation_scale_bytes=Slot.of(float(sh_rows * 4)),
            )
            swi_bindings = Slot.of((
                PortBindingRecord(NodeId(gate_id), PortName("output")),
                PortBindingRecord(NodeId(q_id), PortName("activation_scales")),
            ))
            swi_ops = replace(node.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=Slot.of(NodeId(q_id)))
            nodes[idx] = _hydrate_source_abi(replace(
                node, semantic_kind="dequant_swiglu_quant", source_boundary="kernel",
                logical_outputs=swi_outputs, quant=swi_q,
                ports=replace(node.ports, primary_output=Slot.of(PortName("output")), input_bindings=swi_bindings),
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(SymbolName("DequantSwigluQuant"))),
                execution=replace(
                    node.execution,
                    matrix=Slot.of(MatrixExecutionDeclaration(variant=Slot.of("dequant_swiglu_quant"))),
                    operands=Slot.of(swi_ops),
                    lowering=replace(
                        node.execution.lowering, native_kind=Slot.of(SymbolName("DequantSwigluQuant")),
                        kernel=Slot.of(SymbolName("npu_dequant_swiglu_quant")), aclnn_symbol=EMPTY_SLOT,
                        native_kinds=(), semantic_family=Slot.of(OpFamilyId("dequant_swiglu_quant")),
                    ),
                    moe=replace(node.execution.moe, ffn_category=Slot.of("shared_expert"), ffn_role=Slot.of("activation")),
                ),
            ))
        elif node.op_id == down_id:
            prod = Slot.of(NodeId(swi_id))
            dn_ops = replace(node.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=prod)
            dn_ports = replace(
                node.ports, activation_producer=prod, payload_producer=prod,
                input_bindings=Slot.of((
                    PortBindingRecord(NodeId(swi_id), PortName("output")),
                    PortBindingRecord(NodeId(swi_id), PortName("activation_scales")),
                )),
            )
            nodes[idx] = _hydrate_source_abi(replace(
                node, ports=dn_ports,
                execution=replace(
                    node.execution, operands=Slot.of(dn_ops),
                    moe=replace(node.execution.moe, ffn_category=Slot.of("shared_expert"), ffn_role=Slot.of("down")),
                ),
            ))


def _fuse_a5_latent_norm_mx_quant(
    nodes: list[LogicalOpNode], *, norm_id: str, q_id: str, eps: float,
) -> None:
    """Contract A5 post-latent ``rmsnorm -> dynamic_mx_quant`` into ``RmsNormDynamicMxQuant``."""
    by_id = {n.op_id: n for n in nodes}
    norm, tail = by_id.get(norm_id), by_id.get(q_id)
    if (
        norm is None or tail is None
        or norm.semantic_kind != "rmsnorm" or tail.semantic_kind != "quantize"
        or len(tail.logical_outputs) < 2 or not norm.logical_outputs
        or len(norm.logical_outputs[0].shape) != 2
        or norm.execution.pointwise.norm_weight_offset.value_or(0.0) != 0.0
    ):
        return
    payload_spec, scale_spec = tail.logical_outputs[0], tail.logical_outputs[1]
    (_, width), src_dt = norm.logical_outputs[0].shape, norm.logical_outputs[0].dtype
    fused_q = replace(
        tail.quant,
        source_dtype=Slot.of(src_dt), input_dtype=Slot.of(src_dt), norm_weight_dtype=Slot.of(src_dt),
    )
    low = replace(norm.execution.lowering, native_kind=Slot.of(SymbolName("RmsNormDynamicMxQuant")))
    pw = OpPointwiseContract(
        norm_type=Slot.of("rmsnorm"), norm_eps=Slot.of(eps), norm_weight_offset=Slot.of(0.0),
        norm_has_weight=Slot.of(True), norm_has_bias=Slot.of(False),
        hidden_size=Slot.of(width), reduction_width=Slot.of(width),
    )
    sem = Slot.of(NormPointwiseSemantics(
        "rmsnorm", Slot.of(eps), 0.0, True, False, "none", "none",
        EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT,
    ))
    t_outs = (
        TensorGeometry(PortName(payload_spec.name), Slot.of(payload_spec.dtype), Slot.of(payload_spec.shape)),
        TensorGeometry(PortName(scale_spec.name), Slot.of(scale_spec.dtype), Slot.of(scale_spec.shape)),
    )
    fused_norm = replace(
        norm, semantic_kind="rmsnorm_quant",
        logical_outputs=(payload_spec, scale_spec),
        quant=fused_q, semantics=sem,
        capture=tail.capture if tail.capture.present else norm.capture,
        ports=replace(norm.ports, primary_output=Slot.of(PortName(payload_spec.name)), tensor_outputs=t_outs),
        execution=replace(norm.execution, lowering=low, pointwise=pw),
    )
    out: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id == q_id:
            continue
        if node.op_id == norm_id:
            out.append(fused_norm)
            continue
        if q_id in node.data_deps or q_id in node.control_deps or any(p == q_id for _, p, _ in node.input_producers):
            deps = _dedupe_strs(tuple(norm_id if d == q_id else d for d in node.data_deps))
            cdeps = _dedupe_strs(tuple(norm_id if d == q_id else d for d in node.control_deps))
            prods = tuple((i, norm_id, pn) if p == q_id else (i, p, pn) for i, p, pn in node.input_producers)
            ports = node.ports
            if ports.input_bindings.present:
                ports = replace(ports, input_bindings=Slot.of(tuple(
                    replace(b, producer=NodeId(norm_id)) if b.producer.value == q_id else b
                    for b in ports.input_bindings.value
                )))
            if ports.activation_producer.present and ports.activation_producer.value.value == q_id:
                ports = replace(ports, activation_producer=Slot.of(NodeId(norm_id)))
            if ports.payload_producer.present and ports.payload_producer.value.value == q_id:
                ports = replace(ports, payload_producer=Slot.of(NodeId(norm_id)))
            ops = node.execution.operands
            if ops.present and ops.value.activation_scale_producer.present and ops.value.activation_scale_producer.value.value == q_id:
                ops = Slot.of(replace(ops.value, activation_scale_producer=Slot.of(NodeId(norm_id))))
            node = replace(
                node, data_deps=deps, control_deps=cdeps, input_producers=prods, ports=ports,
                execution=replace(node.execution, operands=ops),
            )
        out.append(node)
    nodes[:] = out


def _fuse_a5_situ_mx_routed(
    nodes: list[LogicalOpNode], *, prefix: str, plan: LayerPlan, local_expert_inter: int,
) -> None:
    """Contract A5 MXFP4 routed ``expert_up -> situ -> dynamic_mx_quant`` into ``GroupedMatmulSituQuant``."""
    up_id, swi_id, q_id = f"{prefix}.expert_up", f"{prefix}.expert_swiglu", f"{prefix}.expert_down_quant"
    by_id = {n.op_id: n for n in nodes}
    gate, act, tail = by_id.get(up_id), by_id.get(swi_id), by_id.get(q_id)
    if gate is None or act is None or tail is None or local_expert_inter % 64 != 0:
        return
    rows = tail.logical_outputs[0].shape[0] if tail.logical_outputs else 1
    out_dt = tail.logical_outputs[0].dtype if tail.logical_outputs else DTypeCode.FP8_E4M3
    w = local_expert_inter
    sc_sh = (rows, w // 64, 2)
    packed_p = TensorPortContract("packed", "ND", DTypeCode.BF16, (rows, 2 * w), (rows, 2 * w), rows * 2 * w * 2, rows * 2 * w * 2, onchip_ub_resident=True)
    pay_p = TensorPortContract("payload", "ND", out_dt, (rows, w), (rows, w), rows * w, rows * w)
    sc_p = TensorPortContract("activation_scales", "ND", DTypeCode.FP8_E8M0, sc_sh, sc_sh, rows * (w // 32), rows * (w // 32))
    situ_spec = ActivationScalarSpec("situ", beta=float(plan.activation_situ_beta), linear_beta=plan.activation_situ_linear_beta)
    vec = situ_vector_semantics(packed_p, pay_p, situ_spec, scales=Slot.of(sc_p), group_size=32)
    gate_mat = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    mx_epi = MxQuantEpilogueParams(
        epilogue_activation="situ", epilogue_quant_dtype=out_dt, epilogue_scale_plane="e8m0_block1x32",
        act_mx_scaled=True, weight_mx_scaled=True, act_mx_padded=True, weight_mx_padded=True,
        weight_scale_dtype=DTypeCode.FP8_E8M0, weight_scale_group_size=32, activation_scale_group_size=32,
    )
    cap_out = (
        Slot.of((gate_mat.matrix_capacity_rows.value, w))
        if gate_mat.matrix_capacity_rows.present else gate_mat.matrix_output_capacity_shape
    )
    fused_t_outs = tuple(
        replace(geo, layout=EMPTY_SLOT) if geo.port.value == "activation_scales" else geo
        for geo in tail.ports.tensor_outputs
    )
    nat_call = NativeCallDeclaration(abi_id=Slot.of(_GROUPED_SITU_MX_ABI), native_kinds=("GroupedMatmulSituQuant",))
    fused = _hydrate_source_abi(replace(
        gate, op_id=q_id, logical_outputs=tail.logical_outputs, semantics=Slot.of(vec),
        ports=replace(gate.ports, primary_output=tail.ports.primary_output, output_layout=tail.ports.output_layout, tensor_outputs=fused_t_outs, layout_b=Slot.of("NZ")),
        quant=replace(gate.quant, output_format=tail.quant.output_format, output_dtype=Slot.of(out_dt), weight_layout=Slot.of("FRACTAL_NZ")),
        logical_attrs=replace(gate.logical_attrs, native_kind=Slot.of(SymbolName("GroupedMatmulSituQuant")), activation_kind=Slot.of("situ")),
        execution=replace(
            gate.execution,
            pointwise=OpPointwiseContract(activation=Slot.of("situ")),
            fusion=replace(gate.execution.fusion, fusion_semantic_ids=(up_id, swi_id, q_id), member_recipes=("grouped_gemm", "situ", "quantize")),
            lowering=replace(
                gate.execution.lowering, native_kind=Slot.of(SymbolName("GroupedMatmulSituQuant")),
                native_implementation=Slot.of(nat_call),
            ),
            matrix=Slot.of(replace(gate_mat, variant=Slot.of("grouped_swiglu_quant"), mx_quant=Slot.of(mx_epi), matrix_output_capacity_shape=cap_out)),
        ),
    ))
    nodes[:] = [fused if n.op_id == q_id else n for n in nodes if n.op_id not in {up_id, swi_id}]


def _fuse_a5_situ_mx_shared(
    nodes: list[LogicalOpNode], *, swi_id: str, q_id: str, plan: LayerPlan, local_inter: int,
) -> None:
    """Contract A5 MXFP8 shared ``situ -> dynamic_mx_quant`` into ``SituMxQuant``."""
    by_id = {n.op_id: n for n in nodes}
    act, tail = by_id.get(swi_id), by_id.get(q_id)
    if act is None or tail is None or local_inter % 64 != 0:
        return
    rows = tail.logical_outputs[0].shape[0] if tail.logical_outputs else 1
    out_dt = tail.logical_outputs[0].dtype if tail.logical_outputs else DTypeCode.FP8_E4M3
    w = local_inter
    sc_sh = (rows, w // 64, 2)
    packed_p = TensorPortContract("packed", "ND", DTypeCode.BF16, (rows, 2 * w), (rows, 2 * w), rows * 2 * w * 2, rows * 2 * w * 2)
    pay_p = TensorPortContract("payload", "ND", out_dt, (rows, w), (rows, w), rows * w, rows * w)
    sc_p = TensorPortContract("activation_scales", "ND", DTypeCode.FP8_E8M0, sc_sh, sc_sh, rows * (w // 32), rows * (w // 32))
    situ_spec = ActivationScalarSpec("situ", beta=float(plan.activation_situ_beta), linear_beta=plan.activation_situ_linear_beta)
    vec = situ_vector_semantics(packed_p, pay_p, situ_spec, scales=Slot.of(sc_p), group_size=32)
    nat_call = NativeCallDeclaration(abi_id=Slot.of(_SITU_MX_ABI), native_kinds=("SituMxQuant",))
    fused = _hydrate_source_abi(replace(
        tail, data_deps=act.data_deps, control_deps=act.control_deps,
        logical_inputs=act.logical_inputs, input_producers=act.input_producers,
        semantics=Slot.of(vec),
        ports=replace(act.ports, primary_output=tail.ports.primary_output, output_layout=tail.ports.output_layout, tensor_outputs=tail.ports.tensor_outputs),
        logical_attrs=replace(tail.logical_attrs, native_kind=Slot.of(SymbolName("SituMxQuant"))),
        execution=replace(
            tail.execution,
            pointwise=OpPointwiseContract(activation=Slot.of("situ")),
            fusion=replace(tail.execution.fusion, fusion_semantic_ids=(swi_id, q_id), member_recipes=("situ", "quantize")),
            lowering=replace(
                tail.execution.lowering, native_kind=Slot.of(SymbolName("SituMxQuant")),
                native_implementation=Slot.of(nat_call),
            ),
        ),
    ))
    nodes[:] = [fused if n.op_id == q_id else n for n in nodes if n.op_id != swi_id]


def _fuse_dequant_situ_pair(
    nodes: list[LogicalOpNode], *, swi_id: str, q_id: str, act_dtype: DTypeCode, local_inter: int,
) -> None:
    """Contract ``situ -> dynamic_quant`` pair on A2/A3 shared experts into ``DequantSituQuant``."""
    by_id = {n.op_id: n for n in nodes}
    act, tail = by_id.get(swi_id), by_id.get(q_id)
    if act is None or tail is None:
        return
    rows = tail.logical_outputs[0].shape[0] if tail.logical_outputs else 1
    sym = cann_symbols.DequantSituQuant
    call = NativeCallDeclaration(
        abi_id=Slot.of(sym), native_kinds=("DequantSituQuant",),
        inputs=(TensorGeometry(PortName("x"), Slot.of(act_dtype), Slot.of((rows, 2 * local_inter))),),
        outputs=(
            TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((rows, local_inter))),
            TensorGeometry(PortName("y_scale"), Slot.of(DTypeCode.FP32), Slot.of((rows,))),
        ),
    )
    fused_q = _hydrate_source_abi(replace(
        tail, semantic_kind="situ", data_deps=act.data_deps, control_deps=act.control_deps,
        logical_inputs=act.logical_inputs, input_producers=act.input_producers,
        semantics=EMPTY_SLOT,
        ports=replace(act.ports, primary_output=tail.ports.primary_output, output_layout=tail.ports.output_layout, tensor_outputs=tail.ports.tensor_outputs),
        logical_attrs=replace(tail.logical_attrs, native_kind=Slot.of(SymbolName("DequantSituQuant"))),
        execution=replace(
            tail.execution,
            pointwise=OpPointwiseContract(activation=Slot.of("situ")),
            fusion=replace(tail.execution.fusion, fusion_semantic_ids=(swi_id, q_id), member_recipes=("situ", "quantize")),
            lowering=replace(
                tail.execution.lowering, native_kind=Slot.of(SymbolName("DequantSituQuant")),
                aclnn_symbol=Slot.of(SymbolName(sym)), kernel=Slot.of(SymbolName(sym)),
                native_kinds=(SymbolName("DequantSituQuant"),), native_implementation=Slot.of(call),
            ),
        ),
    ))
    nodes[:] = [fused_q if n.op_id == q_id else n for n in nodes if n.op_id != swi_id]


def _fuse_routed_expert_nodes(
    nodes: list[LogicalOpNode], *, prefix: str, routed_qplan: LinearQuantPlan,
    act_dtype: DTypeCode, local_expert_inter: int, mode: Literal["grouped_swiglu_quant", "swiglu_mx_quant"],
    epilogue_activation: Literal["swiglu", "situ"] = "swiglu", arch_family: str = "",
) -> None:
    """Contract routed gate_up/SwiGLU/quantize SSA chain into its shipping CANN kernel."""
    up_id, swi_id, q_id = f"{prefix}.expert_up", f"{prefix}.expert_swiglu", f"{prefix}.expert_down_quant"
    by_id = {n.op_id: n for n in nodes}
    gate, act, tail = by_id.get(up_id), by_id.get(swi_id), by_id.get(q_id)
    if gate is None or act is None or tail is None:
        return
    if mode == "grouped_swiglu_quant":
        gate_mat = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
        if routed_qplan.is_mx:
            mx_epi: Slot[MxQuantEpilogueParams] = Slot.of(MxQuantEpilogueParams(
                epilogue_activation=epilogue_activation, epilogue_quant_dtype=routed_qplan.quant_act_dtype,
                epilogue_scale_plane="e8m0_block1x32", act_mx_scaled=True, weight_mx_scaled=True,
                weight_scale_dtype=DTypeCode.FP8_E8M0, weight_scale_group_size=32, activation_scale_group_size=32,
            ))
            impl_id: Literal["grouped_matmul_swiglu_quant", "grouped_matmul_swiglu_quant_v2"] = "grouped_matmul_swiglu_quant_v2"
        else:
            mx_epi = Slot.of(MxQuantEpilogueParams(
                epilogue_activation=epilogue_activation, epilogue_quant_dtype=routed_qplan.quant_act_dtype,
                epilogue_scale_plane="per_token_fp32",
            ))
            impl_id = "grouped_matmul_swiglu_quant_v2" if (routed_qplan.weight_dtype == DTypeCode.INT4 or arch_family == "A5") else "grouped_matmul_swiglu_quant"
        cap_out = (
            Slot.of((gate_mat.matrix_capacity_rows.value, local_expert_inter))
            if gate_mat.matrix_capacity_rows.present else gate_mat.matrix_output_capacity_shape
        )
        fused_t_outs = tuple(
            replace(geo, layout=EMPTY_SLOT) if geo.port.value == "activation_scales" else geo
            for geo in tail.ports.tensor_outputs
        )
        pw = OpPointwiseContract(activation=Slot.of("situ")) if epilogue_activation == "situ" else gate.execution.pointwise
        la = replace(gate.logical_attrs, activation_kind=Slot.of("situ")) if epilogue_activation == "situ" else gate.logical_attrs
        fused = _hydrate_source_abi(replace(
            gate, op_id=q_id, logical_outputs=tail.logical_outputs,
            ports=replace(gate.ports, primary_output=tail.ports.primary_output, output_layout=tail.ports.output_layout, tensor_outputs=fused_t_outs, layout_b=Slot.of("NZ")),
            quant=replace(gate.quant, output_format=tail.quant.output_format, output_dtype=Slot.of(routed_qplan.quant_act_dtype), weight_layout=Slot.of("FRACTAL_NZ")),
            logical_attrs=la,
            execution=replace(
                gate.execution,
                pointwise=pw,
                fusion=replace(gate.execution.fusion, fusion_semantic_ids=(up_id, swi_id, q_id), member_recipes=("grouped_gemm", epilogue_activation, "quantize")),
                lowering=replace(gate.execution.lowering, implementation=Slot.of(impl_id)),
                matrix=Slot.of(replace(gate_mat, variant=Slot.of("grouped_swiglu_quant"), mx_quant=mx_epi, matrix_output_capacity_shape=cap_out)),
            ),
        ))
        nodes[:] = [fused if n.op_id == q_id else n for n in nodes if n.op_id not in {up_id, swi_id}]
        return
    _fuse_swiglu_mx_quant_pair(nodes, up_id=up_id, swi_id=swi_id, q_id=q_id, qplan=routed_qplan, act_dtype=act_dtype, local_inter=local_expert_inter)


def _attach_grouped_swiglu_membership(nodes: list[LogicalOpNode], prefix: str) -> None:
    """Attach ``grouped_gate_up_activation_quant`` membership for hub SwiGLU contraction."""
    mem = StructureMembership(key=f"{prefix}.grouped_gate_up_activation_quant", role=Slot.of("grouped_gate_up_activation_quant"))
    targets = {f"{prefix}.expert_up", f"{prefix}.expert_swiglu"}
    for idx, node in enumerate(nodes):
        if node.op_id in targets and mem not in node.execution.lowering.structure_subgraph_memberships:
            nodes[idx] = replace(
                node, execution=replace(node.execution, lowering=replace(node.execution.lowering, structure_subgraph_memberships=(*node.execution.lowering.structure_subgraph_memberships, mem))),
            )


def _patch_mc2_situ_capacity_up(nodes: list[LogicalOpNode], *, up_id: str, cap_r: int) -> None:
    """Expose MC2 staged grouped expert physical backing rows without altering active GMM work."""
    for idx, node in enumerate(nodes):
        if node.op_id == up_id and node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 and cap_r > node.logical_outputs[0].shape[0]:
            prim = node.logical_outputs[0]
            cap_sh = (cap_r, prim.shape[-1])
            cap_b = round(cap_r * prim.shape[-1] * dtype_bytes(prim.dtype.value))
            new_prim = replace(prim, shape=cap_sh, logical_bytes=cap_b)
            cap_lay = TensorLayoutDeclaration(shape=Slot.of(cap_sh), storage_shape=Slot.of(cap_sh))
            t_outs = tuple(
                replace(geo, shape=Slot.of(cap_sh), layout=Slot.of(cap_lay), storage_bytes=Slot.of(cap_b))
                if geo.port.value == prim.name else geo
                for geo in node.ports.tensor_outputs
            )
            mat = node.execution.matrix.value_or(MatrixExecutionDeclaration())
            mat_sh = mat.matrix_shape.value if mat.matrix_shape.present else ()
            active_m = mat_sh[0] if mat_sh else prim.shape[0]
            k_dim = (
                mat_sh[2] if len(mat_sh) >= 3
                else (node.logical_inputs[0].shape[-1] if node.logical_inputs and node.logical_inputs[0].shape else 0)
            )
            if cap_r > active_m:
                mat = replace(
                    mat,
                    matrix_capacity_rows=Slot.of(cap_r),
                    matrix_input_capacity_shape=(
                        Slot.of((cap_r, k_dim)) if k_dim > 0 else mat.matrix_input_capacity_shape
                    ),
                    matrix_output_capacity_shape=Slot.of(cap_sh),
                )
            nodes[idx] = replace(
                node, logical_outputs=(new_prim, *node.logical_outputs[1:]),
                ports=replace(node.ports, output_layout=Slot.of(cap_lay), tensor_outputs=t_outs),
                execution=replace(node.execution, matrix=Slot.of(mat)),
            )
            break


def _build_moe_ffn_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, residual_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """[Cohesive-Pipeline] Emit one MoE FFN layer: router, dispatch, routed/shared experts, combine, and fusions."""
    rctx = ctx.replica_ctx
    plan = ctx.plan
    par = rctx.scenario.parallel
    mc = rctx.scenario.moe_comm
    tp, ep = par.tp, par.ep
    tokens = rctx.active_tokens
    hidden = rctx.model.hidden_size
    latent = plan.expert_latent_size if plan.expert_latent_size > 0 else hidden
    has_latent = latent != hidden
    num_experts = plan.num_experts or rctx.model.num_experts
    top_k = plan.top_k or rctx.model.top_k or 1
    expert_inter = plan.moe_intermediate_size or rctx.model.moe_intermediate_size or plan.intermediate_size
    local_expert_inter = max(1, expert_inter // par.etp)
    has_shared = plan.num_shared_experts > 0 or plan.shared_intermediate_size > 0
    shared_inter = plan.shared_intermediate_size or (plan.num_shared_experts * expert_inter)
    local_shared_inter = max(1, shared_inter // (1 if par.shared_expert_dp else tp))

    eplb = resolve_eplb_slot_geometry(plan, par, rctx.replica, force_eplb_mode=mc.force_eplb_mode)
    routed_qplan = _resolve_ffn_quant_plan(rctx, plan, "routed_expert")
    shared_up_qplan = _resolve_ffn_quant_plan(rctx, plan, "shared_expert.gate_up")
    shared_down_qplan = _resolve_ffn_quant_plan(rctx, plan, "shared_expert.down")
    shared_qplan = shared_up_qplan
    latent_qplan = _resolve_ffn_quant_plan(rctx, plan, "latent_moe") if has_latent else routed_qplan
    decision = resolve_moe_transport_decision(
        ctx, eplb, routed_weight_tag=routed_qplan.tag,
        routed_is_mx=routed_qplan.is_mx, has_shared=has_shared,
        shared_qplan=(shared_up_qplan if has_shared and shared_up_qplan == shared_down_qplan else None),
        has_latent=has_latent, shared_inter_matches=(local_shared_inter == local_expert_inter),
    )
    emit_separate_shared = has_shared and not decision.fuse_shared_expert
    rt_ctx = rctx.bundle.case.runtime
    is_raw_eager = is_raw_eager_runtime(rctx)
    use_mso = mc.multistream_shared_expert and emit_separate_shared and rctx.role != "draft"

    cap_decl = build_capture_declaration(rctx.step, tokens, ctx.layer_idx)
    builder = LogicalGraphBuilder(
        prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=rctx.role,
        stage=ctx.stage, requests=rctx.request_ids, replica=rctx.replica,
        capture_intent=Slot.of(rctx.capture_intent),
    )
    quant_patches: list[_QuantNodePatch] = []
    matrix_quants: dict[str, LinearQuantPlan] = {}
    categories: dict[str, FfnCategory] = {}
    situ_patches: list[_SituStepPatch] = []
    situ_fused_sems: list[_SituFusedSemPatch] = []

    normed, post_residual, pre_norm_ctx = _emit_ffn_pre_norm(builder, ctx, hidden_in, residual_in, explain)
    norm2_node_id = NodeId(normed.producer)

    spmd_plan = plan_spmd_sharding(rctx.step)
    r_cast_dt, r_out_dt = resolve_router_dtypes(plan, rctx.model, rctx.act_dtype)
    moe_only_sp = (
        spmd_plan.flashcomm1_enabled and not spmd_plan.sp_enabled
        and tp > 1 and ep >= tp
        and decision.mode != "allgather" and not is_raw_eager
        and tokens > 0 and normed.layout.shape[0] == tokens
    )
    pre_router_sp = moe_only_sp and not emit_separate_shared and r_cast_dt is None
    post_router_sp = moe_only_sp and not pre_router_sp
    pre_sp_tokens = tokens
    local_sp_toks = max(1, (tokens + tp - 1) // tp) if moe_only_sp else tokens
    moe_sp_needs_pad = pre_router_sp and (pre_sp_tokens % tp != 0)
    routed_normed = normed
    if pre_router_sp:
        if moe_sp_needs_pad:
            pad_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.ConstantPadNd),
                native_kinds=("MemSet", "PadV3"),
                outputs=(TensorGeometry(PortName("y"), Slot.of(normed.dtype), Slot.of((local_sp_toks, hidden))),),
            )
            routed_normed = builder.native_vector(
                ((PortName("x"), normed),), family=make_op_family("pad"),
                native_call=Slot.of(pad_call), name="moe_sp_shard", capture=cap_decl,
            )[0]
        else:
            routed_normed = builder.materialize_view(
                replace(normed, layout=TensorLayout.contiguous((local_sp_toks, hidden))),
                name="moe_sp_shard",
            )
        tokens = local_sp_toks

    shared_stream = "shared_stream" if use_mso else ""
    shared_wait_id: Slot[NodeId] = EMPTY_SLOT
    if use_mso:
        fork_ev = EventId(f"{ctx.prefix}.mso_fork")
        fork_rec = builder.record_event(
            fork_ev, stream_id=StreamId("main"), peer_stream_id=Slot.of(StreamId("shared_expert")),
            control_deps=(norm2_node_id,), name="mso_fork_record",
        )
        fork_wait = builder.wait_event(
            fork_ev, stream_id=StreamId("shared_expert"), peer_stream_id=Slot.of(StreamId("main")),
            control_deps=(fork_rec,), name="mso_fork_wait",
        )
        shared_wait_id = Slot.of(fork_wait)

    r_in = routed_normed
    if r_cast_dt is not None and r_cast_dt != routed_normed.dtype:
        r_in = builder.native_vector(
            ((PortName("x"), routed_normed),), family=make_op_family("cast"),
            output_dtype=Slot.of(r_cast_dt), name="router_cast", capture=cap_decl,
        )[0]
    r_w_dt = r_cast_dt if r_cast_dt is not None else rctx.act_dtype
    router_tokens = tokens
    router_logits = builder.matmul(
        r_in, weight_shape=(num_experts, hidden), transpose_b=True,
        output_dtype=Slot.of(r_out_dt), weight_dtype=Slot.of(r_w_dt),
        compute_dtype=Slot.of(r_w_dt), name="router", capture=cap_decl,
    )

    routed_in = routed_normed
    if has_latent:
        routed_in = _emit_linear_proj(
            builder, routed_normed, weight_shape=(latent, hidden), qplan=latent_qplan,
            output_dtype=rctx.act_dtype, name="latent_down", prefix=ctx.prefix,
            quant_patches=quant_patches, matrix_quants=matrix_quants, capture=cap_decl,
        )
        categories[f"{ctx.prefix}.latent_down"] = "routed_expert"
        if plan.expert_latent_norm_position == "pre":
            routed_in = builder.norm(
                routed_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="latent_norm",
            ).normed

    if post_router_sp:
        routed_in = builder.materialize_view(
            replace(routed_in, layout=TensorLayout.contiguous((local_sp_toks, latent))),
            name="moe_sp_input_view",
        )
        router_logits = builder.materialize_view(
            replace(router_logits, layout=TensorLayout.contiguous((local_sp_toks, num_experts))),
            name="moe_sp_logits_view",
        )
        tokens = local_sp_toks

    ag_op_ids: tuple[str, ...] = ()
    gating_logits, gating_tokens, disp_in = router_logits, tokens, routed_in
    if decision.mode == "allgather":
        disp_in = builder.collective(routed_in, kind="allgather", axis="ep", group_size=ep, dim=0, name="moe_hidden_gather", capture=cap_decl)
        gating_logits = builder.collective(router_logits, kind="allgather", axis="ep", group_size=ep, dim=0, name="moe_logits_gather", capture=cap_decl)
        ag_op_ids = (f"{ctx.prefix}.moe_hidden_gather", f"{ctx.prefix}.moe_logits_gather")
        gating_tokens = tokens * ep

    group_count = plan.router_groups if plan.router_groups > 0 and num_experts % plan.router_groups == 0 else 1
    group_topk = max(1, min(group_count, plan.router_group_topk or 1))
    router_mode_low = plan.router_mode.strip().lower()
    is_hash_router = router_mode_low in {"sqrtsoftplus", "hash"}
    is_hash_table = router_mode_low == "hash"
    gating_abi_id = cann_symbols.MoeGatingTopKHash if is_hash_router else cann_symbols.MoeGatingTopK
    score_fn: Literal["softmax", "sigmoid", "sqrtsoftplus"] = (
        "sqrtsoftplus" if is_hash_router
        else ("sigmoid" if router_mode_low == "sigmoid" or plan.router_noaux_tc else "softmax")
    )
    routing_spec = MoeRoutingKernelSpec(
        variant="moe_gating_topk_hash" if is_hash_router else "moe_gating_topk",
        tokens=gating_tokens, hidden_size=num_experts,
        num_experts=num_experts, top_k=top_k, group_count=group_count, group_topk=group_topk,
        norm_type=_resolve_router_norm_type(plan), has_correction_bias=plan.router_noaux_tc,
        selection_mode="hash" if is_hash_table else "score",
        dtype=DTypeCode.FP32, output_dtype=r_out_dt,
        renormalize=bool(plan.router_norm_topk and not is_hash_router),
        routed_scaling_factor=float(plan.routed_scaling_factor),
    )
    unfused_router = rt_ctx.kernels.get("moe_gating") is False
    if plan.has_sandwich_norm and plan.num_shared_experts > 0:
        routing_weights, routing_ids = _emit_sandwich_router_selection(
            builder, gating_logits, tokens=gating_tokens, experts=num_experts, top_k=top_k, capture=cap_decl,
        )
    elif unfused_router:
        topk_in = gating_logits
        if plan.router_noaux_tc and not is_hash_table:
            topk_in = builder.native_vector(
                ((PortName("x"), gating_logits),),
                family=make_op_family("elementwise"),
                output_dtype=Slot.of(r_out_dt), name="router_correction_bias", capture=cap_decl,
            )[0]
        topk_call = NativeCallDeclaration(native_kinds=("TopKV2",), outputs=(
            TensorGeometry(PortName("values"), Slot.of(r_out_dt), Slot.of((gating_tokens, top_k))),
            TensorGeometry(PortName("ids"), Slot.of(DTypeCode.INT64), Slot.of((gating_tokens, top_k))),
        ))
        routing_weights, ids_i64 = builder.native_vector(
            ((PortName("x"), topk_in),), family=make_op_family("topk"),
            output_dtype=Slot.of(r_out_dt), native_call=Slot.of(topk_call),
            name="topk", capture=cap_decl,
        )
        ids_cast_call = NativeCallDeclaration(native_kinds=("Cast",), outputs=(
            TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((gating_tokens, top_k))),
        ))
        (routing_ids,) = builder.native_vector(
            ((PortName("x"), ids_i64),), family=make_op_family("cast"),
            output_dtype=Slot.of(DTypeCode.INT32), native_call=Slot.of(ids_cast_call),
            name="topk_ids_cast", capture=cap_decl,
        )
        if plan.router_norm_topk:
            routing_weights = builder.native_vector(
                ((PortName("x"), routing_weights),), family=make_op_family("elementwise"),
                output_dtype=Slot.of(r_out_dt), name="route_normalize", capture=cap_decl,
            )[0]
        if not is_hash_table and float(plan.routed_scaling_factor) != 1.0:
            routing_weights = builder.native_vector(
                ((PortName("x"), routing_weights),), family=make_op_family("elementwise"),
                output_dtype=Slot.of(r_out_dt), name="route_scale", capture=cap_decl,
            )[0]
    else:
        routing_outs = builder.moe_routing(
            gating_logits, kind="moe_gating_topk", routing_spec=Slot.of(routing_spec),
            output_dtype=Slot.of(r_out_dt), output_width=Slot.of(top_k),
            extra_outputs=(
                TensorGeometry(PortName("expert_idx"), Slot.of(DTypeCode.INT32), Slot.of((gating_tokens, top_k))),
                TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of((gating_tokens, num_experts))),
            ),
            name="moe_gating_topk", capture=cap_decl,
        )
        routing_weights, routing_ids = routing_outs[0], routing_outs[1]

    mega_dispatch_dtype = (
        DTypeCode.MXFP8
        if routed_qplan.is_mx and routed_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
        else (DTypeCode.MXFP4 if routed_qplan.is_mx else routed_qplan.quant_act_dtype)
    )
    dispatch = emit_moe_dispatch(
        ctx, builder, disp_in, routing_ids, routing_weights,
        decision=decision, eplb=eplb, local_expert_inter=local_expert_inter,
        local_shared_inter=local_shared_inter, top_k=top_k,
        dispatch_dtype=mega_dispatch_dtype, capture=cap_decl,
        latent_width=latent, routed_qplan=routed_qplan, allgather_op_ids=ag_op_ids,
    )

    act_low = plan.ffn_activation.strip().lower()
    arch = rctx.scenario.hardware.arch_family
    use_grouped_int32 = (
        dispatch.fused_output is None
        and arch in {"A2", "A3"}
        and routed_qplan.linear_method == "w8a8"
        and act_low == "swigluoai"
    )
    fuse_routed_situ_a5 = (
        act_low == "situ" and not is_raw_eager and arch == "A5"
        and routed_qplan.is_mx and routed_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
    )
    fuse_routed_situ_a3 = (
        act_low == "situ" and not is_raw_eager and arch == "A3"
        and routed_qplan.linear_method == "w4a8" and routed_qplan.act_quant_kind == "dynamic_quant"
    )
    local_unpack_spec: MoeRoutingKernelSpec | None = None
    unpermute_op_id = ""
    int32_scale_producer = ""
    routed_cap = (
        Slot.of(replace(cap_decl.value, graph_active_query_rows=EMPTY_SLOT, graph_physical_query_rows=EMPTY_SLOT))
        if cap_decl.present else EMPTY_SLOT
    )
    if dispatch.fused_output is not None:
        routed_out = dispatch.fused_output
    elif use_grouped_int32:
        routed_rows = dispatch.expert_in.layout.shape[0]
        eff_group_rows = dispatch.group_rows or balanced_expert_rows(routed_rows, eplb.local_physical_experts)
        if dispatch.dispatch_quantized and dispatch.dispatch_scale is not None:
            up_in, up_scale = dispatch.expert_in, dispatch.dispatch_scale
        else:
            up_q = builder.dynamic_quant(dispatch.expert_in, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name="expert_up_quant")
            quant_patches.append(_QuantNodePatch(f"{ctx.prefix}.expert_up_quant", "", (), routed_cap))
            up_in, up_scale = up_q.payload, up_q.scale
        int32_scale_producer = up_scale.producer
        expert_up = builder.grouped_matmul(
            up_in, weight_shape=(eplb.local_physical_experts, 2 * local_expert_inter, latent),
            group_rows=eff_group_rows, transpose_b=True, weight_layout="NZ",
            output_dtype=Slot.of(DTypeCode.INT32), weight_dtype=Slot.of(DTypeCode.INT8),
            compute_dtype=Slot.of(DTypeCode.INT8), name="expert_up", capture=routed_cap,
        )
        deq_call = NativeCallDeclaration(
            native_kinds=("DequantSwigluQuant",),
            outputs=(
                TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT8), Slot.of((routed_rows, local_expert_inter))),
                TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP32), Slot.of((routed_rows,))),
            ),
        )
        expert_act = builder.native_vector(
            ((PortName("x"), expert_up), (PortName("activation_scales"), up_scale)),
            family=make_op_family("dequant_swiglu_quant"), native_call=Slot.of(deq_call),
            name="expert_swiglu", capture=routed_cap,
        )[0]
        expert_down = builder.grouped_matmul(
            expert_act, weight_shape=(eplb.local_physical_experts, latent, local_expert_inter),
            group_rows=dispatch.group_rows, transpose_b=True, weight_layout="NZ",
            output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(DTypeCode.INT8),
            compute_dtype=Slot.of(DTypeCode.INT8), name="expert_down", capture=routed_cap,
        )
        matrix_quants[f"{ctx.prefix}.expert_down"] = routed_qplan
        routed_out, local_unpack_spec, unpermute_op_id = emit_moe_combine(
            ctx, builder, expert_down, routing_weights, dispatch=dispatch,
            local_expert_inter=local_expert_inter, top_k=top_k, capture=cap_decl, latent_width=latent,
            preserve_unpack_rows=moe_only_sp,
        )
    else:
        local_probabilistic = (
            decision.mode == "local"
            and not eplb.force_eplb_active
            and eplb.total_redundant_slots == 0
        )
        eff_grouped_rows = () if local_probabilistic else dispatch.group_rows
        expert_up = _emit_grouped_proj(
            builder, dispatch.expert_in,
            weight_shape=(eplb.local_physical_experts, 2 * local_expert_inter, latent),
            group_rows=eff_grouped_rows, qplan=routed_qplan, output_dtype=rctx.act_dtype,
            name="expert_up", prefix=ctx.prefix, quant_patches=quant_patches,
            matrix_quants=matrix_quants, capture=routed_cap, skip_act_quant=dispatch.dispatch_quantized,
        )
        situ_cap_rows = (
            dispatch.mc2_bundle.capacity_rows
            if (
                decision.mode == "mc2_staged"
                and dispatch.mc2_bundle is not None
                and act_low == "situ"
                and not (fuse_routed_situ_a5 or fuse_routed_situ_a3)
                and routed_qplan.act_quant_kind == "none"
            )
            else 0
        )
        geglu_cap_rows = (
            dispatch.mc2_bundle.capacity_rows
            if (
                decision.mode == "mc2_staged"
                and dispatch.mc2_bundle is not None
                and _uses_unfused_geglu(plan)
                and dispatch.mc2_bundle.capacity_rows > expert_up.layout.shape[0]
            )
            else 0
        )
        expert_act = _emit_gated_activation(
            builder, expert_up, local_expert_inter, plan, name="expert_swiglu", capture=routed_cap,
            prefix=ctx.prefix, situ_patches=situ_patches, situ_fused_sems=situ_fused_sems,
            fuse_situ=(fuse_routed_situ_a5 or fuse_routed_situ_a3),
            capacity_rows=situ_cap_rows or geglu_cap_rows,
        )
        down_act_in = (
            replace(expert_act, layout=TensorLayout.contiguous((expert_up.layout.shape[0], local_expert_inter)))
            if expert_act.layout.shape[0] != expert_up.layout.shape[0] else expert_act
        )
        expert_down = _emit_grouped_proj(
            builder, down_act_in,
            weight_shape=(eplb.local_physical_experts, latent, local_expert_inter),
            group_rows=eff_grouped_rows, qplan=routed_qplan, output_dtype=rctx.act_dtype,
            name="expert_down", prefix=ctx.prefix, quant_patches=quant_patches,
            matrix_quants=matrix_quants, capture=routed_cap,
        )
        routed_out, local_unpack_spec, unpermute_op_id = emit_moe_combine(
            ctx, builder, expert_down, routing_weights, dispatch=dispatch,
            local_expert_inter=local_expert_inter, top_k=top_k, capture=cap_decl, latent_width=latent,
            preserve_unpack_rows=moe_only_sp,
        )

    if has_latent:
        if plan.expert_latent_norm_position == "post":
            routed_out = builder.norm(routed_out, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="latent_norm").normed
        routed_out = _emit_linear_proj(builder, routed_out, weight_shape=(hidden, latent), qplan=latent_qplan, output_dtype=rctx.act_dtype, name="latent_up", prefix=ctx.prefix, quant_patches=quant_patches, matrix_quants=matrix_quants, capture=cap_decl)
        categories[f"{ctx.prefix}.latent_up"] = "routed_expert"

    if moe_only_sp:
        routed_out = builder.collective(
            routed_out, kind="allgather", axis="tp", group_size=tp, dim=0, name="moe_sp_gather", capture=cap_decl,
        )
        if routed_out.layout.shape[0] > pre_sp_tokens:
            routed_out = builder.materialize_view(
                replace(routed_out, layout=TensorLayout.contiguous((pre_sp_tokens, hidden))),
                name="moe_sp_trim",
            )
        tokens = pre_sp_tokens

    combined_ffn, routed_reduced = routed_out, False
    if ep == 1 and par.etp > 1 and emit_separate_shared and par.shared_expert_dp:
        routed_out = builder.collective(routed_out, kind="allreduce", axis="tp", group_size=tp, name="ffn_allreduce", capture=cap_decl)
        routed_reduced = True

    stack_rev = (
        str(rctx.scenario.spec.env.stack_pin)
        if is_set(rctx.scenario.spec.env.stack_pin)
        else rt_ctx.stack_context.stack_track
    )
    use_shared_int32_dequant = (
        emit_separate_shared and not is_raw_eager
        and arch in {"A2", "A3", "A5"}
        and not (arch == "A5" and act_low == "swigluoai")
        and shared_up_qplan.linear_method == "w8a8"
        and shared_up_qplan.weight_dtype == DTypeCode.INT8
        and shared_up_qplan.quant_act_dtype == DTypeCode.INT8
        and shared_up_qplan.act_quant_kind == "dynamic_quant"
        and shared_down_qplan.linear_method == "w8a8"
        and shared_down_qplan.weight_dtype == DTypeCode.INT8
        and shared_down_qplan.quant_act_dtype == DTypeCode.INT8
        and shared_down_qplan.act_quant_kind == "dynamic_quant"
        and act_low in {"silu", "swiglu", "swigluoai"}
        and _shared_swiglu_fused_width(stack_rev, local_shared_inter)
    )
    fuse_shared_situ_a5 = (
        emit_separate_shared and act_low == "situ" and not is_raw_eager and arch == "A5"
        and shared_down_qplan.is_mx and shared_down_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
        and local_shared_inter % 64 == 0
    )
    fuse_shared_situ_a3 = (
        emit_separate_shared and act_low == "situ" and not is_raw_eager and arch in {"A2", "A3"}
        and shared_down_qplan.linear_method in {"w8a8", "w4a8"} and shared_down_qplan.act_quant_kind == "dynamic_quant"
    )
    use_shared_sp = (
        emit_separate_shared and ep > 1 and tp > 1 and not par.shared_expert_dp
        and spmd_plan.sp_enabled and spmd_plan.tp_comm_mode == "flashcomm1_sp" and not is_raw_eager
    )
    join_wait_deps: tuple[NodeId, ...] = ()
    shared_cap = cap_decl
    shared_sp_pad_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT
    if emit_separate_shared:
        shared_ctrl = (shared_wait_id.value,) if shared_wait_id.present else ()
        shared_in = normed
        if use_shared_sp:
            shared_in = builder.collective(
                normed, kind="allgather", axis="tp", group_size=tp, dim=0,
                control_deps=shared_ctrl, name="shared.sp_gather", stream=shared_stream, capture=cap_decl,
            )
            categories[f"{ctx.prefix}.shared.sp_gather"] = "shared_expert"
            shared_ctrl = ()
            gathered_sh_rows = shared_in.layout.shape[0]
            valid_sh_rows = (
                spmd_plan.sp_padding.value.valid_extent
                if spmd_plan.sp_padding.present
                else gathered_sh_rows
            )
            if 0 < valid_sh_rows < gathered_sh_rows:
                cand_pad = derive_divisible_padding(valid_sh_rows, tp, axis=0)
                if cand_pad.padded_extent == gathered_sh_rows:
                    shared_in = builder.materialize_view(
                        replace(shared_in, layout=TensorLayout.contiguous((valid_sh_rows, hidden))),
                        name="shared.sp_trim",
                    )
                    categories[f"{ctx.prefix}.shared.sp_trim"] = "shared_expert"
                    shared_sp_pad_plan = Slot.of(cand_pad)
            shared_cap = (
                Slot.of(replace(cap_decl.value, graph_active_query_rows=EMPTY_SLOT, graph_physical_query_rows=EMPTY_SLOT))
                if cap_decl.present else EMPTY_SLOT
            )
        if use_shared_int32_dequant:
            sh_q_pair = builder.dynamic_quant(shared_in, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name="shared.gate_up_quant")
            quant_patches.append(_QuantNodePatch(f"{ctx.prefix}.shared.gate_up_quant", shared_stream, shared_ctrl, shared_cap))
            shared_up = builder.matmul(
                sh_q_pair.payload, weight_shape=(2 * local_shared_inter, hidden), transpose_b=True,
                output_dtype=Slot.of(DTypeCode.INT32), weight_dtype=Slot.of(DTypeCode.INT8),
                compute_dtype=Slot.of(DTypeCode.INT8), name="shared.gate_up", stream=shared_stream, capture=shared_cap,
            )
            sh_rows = shared_up.layout.shape[0]
            sh_deq_call = NativeCallDeclaration(
                native_kinds=("DequantSwigluQuant",),
                outputs=(
                    TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT8), Slot.of((sh_rows, local_shared_inter))),
                    TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP32), Slot.of((sh_rows,))),
                ),
            )
            shared_act = builder.native_vector(
                ((PortName("accumulator"), shared_up), (PortName("input_row_scales"), sh_q_pair.scale)),
                family=make_op_family("dequant_swiglu_quant"), native_call=Slot.of(sh_deq_call),
                name="shared.swiglu", stream=shared_stream, capture=shared_cap,
            )[0]
            shared_down = builder.matmul(
                shared_act, weight_shape=(hidden, local_shared_inter), transpose_b=True,
                output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(DTypeCode.INT8),
                compute_dtype=Slot.of(DTypeCode.INT8), name="shared.down", stream=shared_stream, capture=shared_cap,
            )
            matrix_quants[f"{ctx.prefix}.shared.down"] = shared_down_qplan
        else:
            shared_up = _emit_linear_proj(builder, shared_in, weight_shape=(2 * local_shared_inter, hidden), qplan=shared_up_qplan, output_dtype=rctx.act_dtype, name="shared.gate_up", prefix=ctx.prefix, quant_patches=quant_patches, matrix_quants=matrix_quants, control_deps=shared_ctrl, stream=shared_stream, capture=shared_cap)
            shared_act = _emit_gated_activation(
                builder, shared_up, local_shared_inter, plan, name="shared.swiglu", is_shared=True,
                stream=shared_stream, capture=shared_cap, prefix=ctx.prefix, situ_patches=situ_patches,
                situ_fused_sems=situ_fused_sems, fuse_situ=(fuse_shared_situ_a5 or fuse_shared_situ_a3),
            )
            shared_down = _emit_linear_proj(builder, shared_act, weight_shape=(hidden, local_shared_inter), qplan=shared_down_qplan, output_dtype=rctx.act_dtype, name="shared.down", prefix=ctx.prefix, quant_patches=quant_patches, matrix_quants=matrix_quants, stream=shared_stream, capture=shared_cap)
        for s_name in ("shared.gate_up_quant", "shared.gate_up", "shared.swiglu", "shared.down_quant", "shared.down"):
            categories[f"{ctx.prefix}.{s_name}"] = "shared_expert"
        shared_out = shared_down
        if plan.shared_expert_gate:
            shared_gate_val = builder.matmul(shared_in, weight_shape=(1, hidden), transpose_b=True, output_dtype=Slot.of(rctx.act_dtype), weight_dtype=Slot.of(rctx.act_dtype), compute_dtype=Slot.of(rctx.act_dtype), control_deps=shared_ctrl, name="shared_gate", stream=shared_stream, capture=shared_cap)
            sig_call = NativeCallDeclaration(native_kinds=("Sigmoid",), outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of(shared_gate_val.layout.shape)),))
            shared_gate_sig = builder.native_vector(((PortName("x"), shared_gate_val),), family=make_op_family("sigmoid"), native_call=Slot.of(sig_call), name="shared_gate_sigmoid", stream=shared_stream, capture=shared_cap)[0]
            shared_out = builder.vector_ssa(terms=(VectorTermBinding("scaled", "binary", "mul", ("x", "gs"), shared_out.layout.shape, shared_out.dtype),), inputs=((PortName("x"), shared_out), (PortName("gs"), shared_gate_sig)), family=make_op_family("mul"), name="shared_gate_apply", stream=shared_stream, capture=shared_cap)
            for sg_name in ("shared_gate", "shared_gate_sigmoid", "shared_gate_apply"):
                categories[f"{ctx.prefix}.{sg_name}"] = "shared_expert"
        if use_shared_sp:
            if shared_sp_pad_plan.present:
                pad_sh = (shared_sp_pad_plan.value.padded_extent, hidden)
                pad_call = NativeCallDeclaration(
                    abi_id=Slot.of(cann_symbols.ConstantPadNd),
                    native_kinds=("MemSet", "PadV3"),
                    outputs=(TensorGeometry(PortName("y"), Slot.of(shared_out.dtype), Slot.of(pad_sh)),),
                )
                shared_out = builder.native_vector(
                    ((PortName("x"), shared_out),), family=make_op_family("pad"),
                    native_call=Slot.of(pad_call), name="shared.sp_scatter.pad",
                    stream=shared_stream, capture=shared_cap,
                )[0]
                categories[f"{ctx.prefix}.shared.sp_scatter.pad"] = "shared_expert"
            shared_out = builder.collective(
                shared_out, kind="reduce_scatter", axis="tp", group_size=tp, dim=0,
                name="shared.sp_scatter", stream=shared_stream, capture=shared_cap,
            )
            categories[f"{ctx.prefix}.shared.sp_scatter"] = "shared_expert"
        elif ep > 1 and tp > 1 and not par.shared_expert_dp:
            shared_out = builder.collective(shared_out, kind="allreduce", axis="tp", group_size=tp, name="shared.allreduce", stream=shared_stream, capture=cap_decl)
            categories[f"{ctx.prefix}.shared.allreduce"] = "shared_expert"
        if use_mso:
            join_ev = EventId(f"{ctx.prefix}.mso_join")
            join_rec = builder.record_event(join_ev, stream_id=StreamId("shared_expert"), peer_stream_id=Slot.of(StreamId("main")), control_deps=(NodeId(shared_out.producer),), name="mso_join_record")
            join_wait_deps = (builder.wait_event(join_ev, stream_id=StreamId("main"), peer_stream_id=Slot.of(StreamId("shared_expert")), control_deps=(join_rec, NodeId(routed_out.producer)), name="mso_join_wait"),)
        combined_ffn = builder.vector_ssa(
            terms=(VectorTermBinding("sum_out", "binary", "add", ("routed", "shared"), routed_out.layout.shape, routed_out.dtype),),
            inputs=((PortName("routed"), routed_out), (PortName("shared"), shared_out)),
            family=make_op_family("add"), extra_deps=join_wait_deps, name="join", capture=cap_decl,
        )

    ffn_final = combined_ffn
    if ep == 1 and par.etp > 1 and not routed_reduced:
        ffn_final = builder.collective(
            combined_ffn, kind="allreduce", axis="tp", group_size=tp, name="ffn_allreduce", capture=cap_decl,
        )

    residual_out, post_norm_ctx = _emit_ffn_post_residual(builder, ctx, post_residual, ffn_final, explain, cap_decl, pre_norm_ctx)
    nodes = list(builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx))
    _apply_ffn_norm_patches(nodes, pre_norm_ctx, post_norm_ctx)
    _patch_situ_step_nodes(nodes, situ_patches, situ_fused_sems)
    mark_structural_control_nodes_zero_kernel(nodes)
    sp_view_ids = frozenset({
        *( () if moe_sp_needs_pad else (f"{ctx.prefix}.moe_sp_shard",) ),
        f"{ctx.prefix}.moe_sp_trim",
        f"{ctx.prefix}.moe_sp_input_view", f"{ctx.prefix}.moe_sp_logits_view",
        f"{ctx.prefix}.shared.sp_trim",
    })
    for idx, node in enumerate(nodes):
        if node.semantic_kind == "event" and node.stream:
            nodes[idx] = replace(node, stream="")
        elif node.op_id in sp_view_ids:
            nodes[idx] = replace(
                node, semantic_kind="barrier", semantics=EMPTY_SLOT,
                stream=shared_stream if node.op_id == f"{ctx.prefix}.shared.sp_trim" else node.stream,
                ports=replace(node.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT, materialized=EMPTY_SLOT, affine_realizations=()),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, launch_count=Slot.of(0))),
            )
    _patch_quant_and_category_nodes(
        nodes, quant_patches=quant_patches, matrix_quants=matrix_quants,
        categories=categories, output_dtype=rctx.act_dtype,
    )
    if (
        has_latent and plan.expert_latent_norm_position == "post"
        and latent_qplan.act_quant_kind == "dynamic_mx_quant"
        and arch == "A5" and not is_raw_eager
    ):
        _fuse_a5_latent_norm_mx_quant(
            nodes, norm_id=f"{ctx.prefix}.latent_norm", q_id=f"{ctx.prefix}.latent_up_quant",
            eps=float(rctx.model.norm_eps),
        )
    mega_q: Slot[OpQuantContract] = (
        Slot.of(megamoe_quant_contract(
            routed_qplan.weight_dtype, routed_qplan.quant_act_dtype,
            weight_format=routed_qplan.weight_dtype, input_format=rctx.act_dtype,
            output_format=rctx.act_dtype, weight_scale_format=scale_slot(routed_qplan),
            act_scale_format=scale_slot(routed_qplan),
        ))
        if decision.mode == "megamoe" else EMPTY_SLOT
    )
    mega_members = (
        _build_megamoe_contraction_members(
            ctx, dispatch=dispatch, eplb=eplb, routed_qplan=routed_qplan, shared_qplan=shared_qplan,
            local_expert_inter=local_expert_inter, local_shared_inter=local_shared_inter,
            top_k=top_k, capture=cap_decl, latent_width=latent,
        )
        if decision.mode == "megamoe" else ()
    )
    patch_moe_transport_nodes(
        nodes, ctx=ctx, dispatch=dispatch, routing_ids=routing_ids, local_unpack_spec=local_unpack_spec,
        unpermute_op_id=unpermute_op_id, top_k=top_k, num_shared_experts=plan.num_shared_experts,
        routed_quant_contract=mega_q, megamoe_members=mega_members,
    )
    if (
        decision.mode == "mc2_staged"
        and dispatch.mc2_bundle is not None
        and (
            (act_low == "situ" and not (fuse_routed_situ_a5 or fuse_routed_situ_a3) and routed_qplan.act_quant_kind == "none")
            or _uses_unfused_geglu(plan)
        )
    ):
        _patch_mc2_situ_capacity_up(nodes, up_id=f"{ctx.prefix}.expert_up", cap_r=dispatch.mc2_bundle.capacity_rows)
        if _uses_unfused_geglu(plan):
            _patch_mc2_situ_capacity_up(nodes, up_id=f"{ctx.prefix}.expert_down", cap_r=dispatch.mc2_bundle.capacity_rows)
    if moe_sp_needs_pad:
        sp_shard_id = f"{ctx.prefix}.moe_sp_shard"
        global_sp_rows = local_sp_toks * tp
        for idx, node in enumerate(nodes):
            if node.op_id == sp_shard_id and node.semantic_kind == "pad":
                target_lay = TensorLayoutDeclaration(
                    shape=Slot.of((local_sp_toks, hidden)),
                    storage_shape=Slot.of((global_sp_rows, hidden)),
                )
                nodes[idx] = replace(
                    node,
                    logical_attrs=replace(
                        node.logical_attrs,
                        materialization_reason=Slot.of("pad"),
                        root_storage_shape=Slot.of((global_sp_rows, hidden)),
                    ),
                    ports=replace(
                        node.ports,
                        materialization=Slot.of("right_padding_then_shard_view"),
                        materialization_reason=Slot.of("pad"),
                        target_layout=Slot.of(target_lay),
                    ),
                )
                break
    router_id, gating_id = f"{ctx.prefix}.router", f"{ctx.prefix}.moe_gating_topk"
    bias_route_id = f"{ctx.prefix}.router_correction_bias"
    norm_route_id, scale_route_id = f"{ctx.prefix}.route_normalize", f"{ctx.prefix}.route_scale"
    grouped_expert_ids = {f"{ctx.prefix}.expert_up", f"{ctx.prefix}.expert_down"}
    valid_tokens_slot = Slot.of(dispatch.partition.global_valid_tokens) if dispatch.partition.global_valid_tokens > 0 else EMPTY_SLOT
    for idx, node in enumerate(nodes):
        if node.op_id in grouped_expert_ids and node.semantic_kind == "grouped_gemm" and valid_tokens_slot.present:
            nodes[idx] = replace(
                node,
                execution=replace(
                    node.execution,
                    moe=replace(node.execution.moe, routing_valid_tokens=valid_tokens_slot),
                ),
            )
        elif node.op_id == router_id:
            r_mat = replace(
                node.execution.matrix.value_or(MatrixExecutionDeclaration()),
                matrix_shape=Slot.of((router_tokens, num_experts, hidden)), b_transposed=Slot.of(True),
            )
            nodes[idx] = _hydrate_source_abi(replace(
                node, semantic_kind="router",
                quant=replace(node.quant, linear_method=Slot.of("dense"), input_format=Slot.of(r_w_dt), output_format=Slot.of(r_out_dt), output_dtype=Slot.of(r_out_dt)),
                logical_attrs=replace(node.logical_attrs, program_kind=Slot.of("matmul"), linear_role=Slot.of(OpFamilyId("moe.router"))),
                execution=replace(node.execution, matrix=Slot.of(r_mat), lowering=replace(node.execution.lowering, semantic_family=Slot.of(OpFamilyId("router")))),
            ))
        elif node.op_id == gating_id:
            live_g_prod = node.data_deps[0] if node.data_deps else gating_logits.producer
            live_g_rows = (
                node.logical_inputs[0].shape[0]
                if node.logical_inputs and node.logical_inputs[0].shape
                else gating_tokens
            )
            live_in_geos: list[TensorGeometry] = [
                TensorGeometry(PortName("x"), Slot.of(r_out_dt), Slot.of((live_g_rows, num_experts)), producer=Slot.of(NodeId(live_g_prod))),
            ]
            if plan.router_noaux_tc:
                live_in_geos.append(TensorGeometry(PortName("bias"), Slot.of(r_out_dt), Slot.of((num_experts,))))
            if is_hash_table:
                live_in_geos.extend((
                    TensorGeometry(PortName("input_ids"), Slot.of(DTypeCode.INT32), Slot.of((live_g_rows,))),
                    TensorGeometry(PortName("tid2eid"), Slot.of(DTypeCode.INT32), Slot.of((rctx.model.vocab_size, top_k))),
                ))
            live_out_geos = (
                TensorGeometry(PortName("y"), Slot.of(r_out_dt), Slot.of((live_g_rows, top_k))),
                TensorGeometry(PortName("expert_idx"), Slot.of(DTypeCode.INT32), Slot.of((live_g_rows, top_k))),
                TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of((live_g_rows, num_experts))),
            )
            live_gating_call = NativeCallDeclaration(
                abi_id=Slot.of(gating_abi_id),
                caller=Slot.of("_C_ascend.moe_gating_top_k_hash" if is_hash_router else gating_abi_id),
                native_kinds=("MoeGatingTopKHash" if is_hash_router else "MoeGatingTopK",),
                inputs=tuple(live_in_geos),
                outputs=live_out_geos,
            )
            g_kernels = node.execution.kernels
            if g_kernels.present and g_kernels.value.routing.present and g_kernels.value.routing.value.tokens != live_g_rows:
                g_kernels = Slot.of(replace(g_kernels.value, routing=Slot.of(replace(g_kernels.value.routing.value, tokens=live_g_rows))))
            g_moe = replace(
                node.execution.moe, score_function=Slot.of(score_fn),
                selection_mode=Slot.of("hash" if is_hash_table else "score"),
                renorm=Slot.of(bool(plan.router_norm_topk and not is_hash_router)),
                noaux_tc=Slot.of(plan.router_noaux_tc), routed_scaling_factor=Slot.of(float(plan.routed_scaling_factor)),
                groups=Slot.of(group_count), group_topk=Slot.of(group_topk),
                top_k=Slot.of(top_k), num_experts=Slot.of(num_experts),
                correction_bias_elements=Slot.of(num_experts) if plan.router_noaux_tc else EMPTY_SLOT,
                correction_bias_bytes=Slot.of(num_experts * 4) if plan.router_noaux_tc else EMPTY_SLOT,
            )
            g_low = replace(
                node.execution.lowering,
                native_kind=Slot.of(SymbolName(gating_abi_id)),
                native_implementation=Slot.of(live_gating_call),
                native_call=Slot.of(live_gating_call),
            )
            nodes[idx] = replace(
                node,
                quant=replace(node.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt), topk_ids_dtype=Slot.of(DTypeCode.INT32), router_weight_dtype=Slot.of(r_out_dt)),
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(SymbolName(gating_abi_id))),
                execution=replace(node.execution, kernels=g_kernels, lowering=g_low, moe=g_moe),
            )
        elif node.op_id == bias_route_id:
            nodes[idx] = _hydrate_source_abi(replace(
                node, semantic_kind="add",
                quant=replace(node.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt)),
                execution=replace(
                    node.execution,
                    moe=replace(
                        node.execution.moe,
                        correction_bias_elements=Slot.of(num_experts),
                        correction_bias_bytes=Slot.of(num_experts * 4),
                    ),
                ),
            ))
        elif node.op_id == norm_route_id:
            real_div_sym = Slot.of(SymbolName("RealDiv"))
            nodes[idx] = _hydrate_source_abi(replace(
                node,
                quant=replace(node.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt)),
                logical_attrs=replace(node.logical_attrs, native_kind=real_div_sym),
                execution=replace(
                    node.execution,
                    lowering=replace(
                        node.execution.lowering,
                        semantic_family=Slot.of(OpFamilyId("elementwise")),
                        native_kind=real_div_sym,
                    ),
                    moe=replace(node.execution.moe, ffn_role=Slot.of("route_normalize")),
                ),
            ))
        elif node.op_id == scale_route_id:
            nodes[idx] = _hydrate_source_abi(replace(
                node, semantic_kind="mul",
                quant=replace(node.quant, input_format=Slot.of(r_out_dt), output_format=Slot.of(r_out_dt)),
                execution=replace(
                    node.execution,
                    moe=replace(node.execution.moe, routed_scaling_factor=Slot.of(float(plan.routed_scaling_factor))),
                ),
            ))
    if dispatch.fused_output is None:
        patch_node_in_list(nodes, f"{ctx.prefix}.expert_up", linear_role=Slot.of(OpFamilyId("moe.expert.up")), capture=routed_cap)
        patch_node_in_list(nodes, f"{ctx.prefix}.expert_down", linear_role=Slot.of(OpFamilyId("moe.expert.down")), capture=routed_cap)
    if use_grouped_int32:
        _patch_grouped_int32_nodes(
            nodes, prefix=ctx.prefix, dispatch=dispatch, eplb=eplb, routed_qplan=routed_qplan,
            local_expert_inter=local_expert_inter, routed_w=latent, top_k=top_k,
            scale_producer=int32_scale_producer,
        )
    elif dispatch.fused_output is None and routed_qplan.act_quant_kind != "none":
        _attach_grouped_swiglu_membership(nodes, ctx.prefix)
        allow_routed_fuse = act_low in {"silu", "swiglu"} and not is_raw_eager
        has_cann_ops_tf = rt_ctx.environment_declaration.package_state("cann_ops_transformer") is not False
        if allow_routed_fuse and has_cann_ops_tf and (
            (arch == "A5" and (routed_qplan.linear_method == "mx_fp8" or (routed_qplan.linear_method == "w8a8" and routed_qplan.act_quant_kind == "dynamic_quant")))
            or (arch in {"A2", "A3"} and routed_qplan.linear_method in {"w8a8", "w4a8"} and routed_qplan.act_quant_kind == "dynamic_quant")
        ):
            _fuse_routed_expert_nodes(nodes, prefix=ctx.prefix, routed_qplan=routed_qplan, act_dtype=rctx.act_dtype, local_expert_inter=local_expert_inter, mode="grouped_swiglu_quant", arch_family=arch)
        elif fuse_routed_situ_a5:
            _fuse_a5_situ_mx_routed(nodes, prefix=ctx.prefix, plan=plan, local_expert_inter=local_expert_inter)
        elif fuse_routed_situ_a3:
            _fuse_routed_expert_nodes(nodes, prefix=ctx.prefix, routed_qplan=routed_qplan, act_dtype=rctx.act_dtype, local_expert_inter=local_expert_inter, mode="grouped_swiglu_quant", epilogue_activation="situ", arch_family=arch)
        elif allow_routed_fuse and arch == "A5" and routed_qplan.linear_method == "mx_fp4" and routed_qplan.quant_act_dtype == DTypeCode.FP8_E4M3:
            _fuse_routed_expert_nodes(nodes, prefix=ctx.prefix, routed_qplan=routed_qplan, act_dtype=rctx.act_dtype, local_expert_inter=local_expert_inter, mode="swiglu_mx_quant", arch_family=arch)
    _patch_step5_swiglu_nodes(nodes, plan)
    if use_shared_int32_dequant:
        _patch_shared_int32_nodes(
            nodes, prefix=ctx.prefix, shared_qplan=shared_qplan,
            local_shared_inter=local_shared_inter, hidden=hidden,
        )
    elif fuse_shared_situ_a5:
        _fuse_a5_situ_mx_shared(
            nodes, swi_id=f"{ctx.prefix}.shared.swiglu", q_id=f"{ctx.prefix}.shared.down_quant",
            plan=plan, local_inter=local_shared_inter,
        )
    elif fuse_shared_situ_a3:
        _fuse_dequant_situ_pair(
            nodes, swi_id=f"{ctx.prefix}.shared.swiglu", q_id=f"{ctx.prefix}.shared.down_quant",
            act_dtype=rctx.act_dtype, local_inter=local_shared_inter,
        )
    elif (
        emit_separate_shared and arch == "A5" and shared_down_qplan.is_mx
        and shared_down_qplan.quant_act_dtype == DTypeCode.FP8_E4M3 and act_low in {"silu", "swiglu"}
        and plan.swiglu_shared_limit <= 0.0 and plan.swiglu_limit <= 0.0 and not is_raw_eager
        and (2 * local_shared_inter) % 128 == 0
    ):
        _fuse_swiglu_mx_quant_pair(
            nodes, up_id=f"{ctx.prefix}.shared.gate_up", swi_id=f"{ctx.prefix}.shared.swiglu",
            q_id=f"{ctx.prefix}.shared.down_quant", qplan=shared_down_qplan, act_dtype=rctx.act_dtype,
            local_inter=local_shared_inter,
        )
    if emit_separate_shared:
        patch_node_in_list(nodes, f"{ctx.prefix}.shared.gate_up", linear_role=Slot.of(OpFamilyId("moe.shared.gate_up")), capture=shared_cap)
        patch_node_in_list(nodes, f"{ctx.prefix}.shared.down", linear_role=Slot.of(OpFamilyId("moe.shared.down")), capture=shared_cap)
        sg_id, sig_id, app_id, add_id = f"{ctx.prefix}.shared_gate", f"{ctx.prefix}.shared_gate_sigmoid", f"{ctx.prefix}.shared_gate_apply", f"{ctx.prefix}.join"
        muls_add = uses_moe_muls_add(rctx, plan)
        for idx, node in enumerate(nodes):
            if node.op_id == sg_id:
                nodes[idx] = _hydrate_source_abi(replace(
                    node, semantic_kind="router", quant=replace(node.quant, linear_method=Slot.of("dense"), output_format=Slot.of(rctx.act_dtype)),
                    logical_attrs=replace(node.logical_attrs, program_kind=Slot.of("matmul"), linear_role=Slot.of(OpFamilyId("moe.router"))),
                    execution=replace(node.execution, lowering=replace(node.execution.lowering, semantic_family=Slot.of(OpFamilyId("router")))),
                ))
            elif node.op_id == sig_id:
                nodes[idx] = replace(node, execution=replace(node.execution, lowering=replace(node.execution.lowering, aclnn_symbol=Slot.of(SymbolName(cann_symbols.Sigmoid)))))
            elif node.op_id == app_id:
                nodes[idx] = replace(node, ports=replace(node.ports, input_tensor_count=Slot.of(2)), execution=replace(node.execution, moe=replace(node.execution.moe, ffn_role=Slot.of("shared_gate"))))
            elif node.op_id == add_id:
                ex = replace(node.execution, moe=replace(node.execution.moe, ffn_role=Slot.of("shared_join")))
                la = node.logical_attrs
                if muls_add:
                    sym_name = SymbolName("muls_add_kernel")
                    sym = Slot.of(sym_name)
                    ex = replace(ex, lowering=replace(ex.lowering, native_kind=sym, native_kinds=(sym_name,)))
                    la = replace(la, native_kind=sym)
                nodes[idx] = replace(node, ports=replace(node.ports, input_tensor_count=Slot.of(2)), logical_attrs=la, execution=ex)

    disp_op_id = dispatch.dispatch_op_id
    explain.add_node(
        f"op:{disp_op_id}", "logical_op",
        f"L{ctx.layer_idx} MoE dispatch ({decision.mode}, effective_mc2={decision.effective_fused_mc2})",
        (("mode", decision.mode), ("effective_fused_mc2", str(decision.effective_fused_mc2)), ("mso_active", str(use_mso)), ("eplb_redundant", str(eplb.total_redundant_slots)), ("force_eplb", str(eplb.force_eplb_active))),
    )
    explain.link("policy:moe_comm", f"op:{disp_op_id}", "selects_moe_transport")
    if use_mso:
        staged_pfx = ctx.prefix if (decision.mode == "mc2_staged" and rctx.scenario.hardware.arch_family != "A5") else ""
        nodes = list(reorder_overlapped_shared_logical(nodes, staged_prefix=staged_pfx))
        sh_op_id = f"{ctx.prefix}.shared.gate_up"
        explain.add_node(f"op:{sh_op_id}", "logical_op", f"L{ctx.layer_idx} MSO shared expert stream", (("stream", "shared_stream"),))
        explain.link("policy:moe_comm", f"op:{sh_op_id}", "schedules_mso_overlap")
    return tuple(nodes), residual_out


def build_ffn_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, residual_in: TensorValue,
    explain: ExplainAccumulator, *, split_dense_gate_up: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Dispatch cleanly to Dense MLP or MoE FFN strictly by ``LayerPlan.ffn`` (AG014-safe)."""
    if ctx.plan.ffn == "moe" or ctx.plan.num_experts > 0:
        return _build_moe_ffn_layer(ctx, hidden_in, residual_in, explain)
    return _build_dense_mlp_layer(ctx, hidden_in, residual_in, explain, split_gate_up=split_dense_gate_up)
