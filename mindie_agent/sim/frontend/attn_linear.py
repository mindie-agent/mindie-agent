# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical clean-sheet L5 linear/recurrent attention micro-capsule (GDN, KDA, CausalConv1d).

[Role] Emit typed SSA ``LogicalOpNode`` graphs for GDN, KDA, and CausalConv1d with
  four-layer ``conv_state``/``ssm_state`` geometry and transactional verify rollback.
[Invariants] Strictly L5; zero model-name branching (AG014); never self-certifies
  obligations; zero hand-emitted copy ops (AG023); zero parallel shape fields (AG025).
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends detached explain nodes to ``ExplainAccumulator``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal, TypeVar

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import (
    curated_default_rows,
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.quant import lookup_quant_recipe, projection_quant
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName, parse_stack_revision
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    GdnParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
    gdn_gate_work,
    int8_dequant_ops_per_output,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    PortFourLayerGeometry,
    StateHandleId,
    TransactionId,
)
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    PackedProjectionSlice,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
    MatrixEpilogueContract,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import StateObligationPlane
from mindie_agent.sim.ir.op_enums import TensorLayout as OpTensorLayout
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpRecurrentContract,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    TritonLaunchDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    NormPointwiseSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import (
    AbiPhysicalViewGeom,
    AccessModeKind,
    AllocatedStorageGeom,
    FourLayerTensorGeometry,
    LogicalTensorGeom,
    StepAccessFootprint,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    bit_affine_index_map,
)
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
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
    resolve_dtype_code,
)
from .norm_residual import NormResidualContext, apply_norm_patches, emit_pre_norm, make_norm_context
from .speculation import emit_recurrent_with_verify_transaction, should_emit_verify_rollback

_T = TypeVar("_T")
_GDN_DEFAULT_CHUNK, _KDA_DEFAULT_CHUNK, _GDN_L2_NORM_OPS = 64, 64, 5
_KDA_VERIFY_KERNEL, _KDA_PREFILL_ABI, _KDA_DECODE_ABI = "_kda_recoverssm_verify_kernel", "fla_npu_stable.npu_chunk_kda_fwd", "RecurrentKda"
_GDN_CHUNK_KKT_ABI, _GDN_SOLVE_TRIL_ABI = "chunk_scaled_dot_kkt_fwd_kernel", "merge_16x16_to_64x64_inverse_kernel"
_GDN_WY_ABI, _GDN_CHUNK_H_ABI, _GDN_CHUNK_O_ABI = "recompute_w_u_fwd_kernel", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "chunk_fwd_kernel_o"
_GDN_GATED_NORM_ABI, _KDA_GATED_NORM_ABI, _GDN_GATING_ABI = "_layer_norm_fwd_1pass_kernel_npu", "layer_norm_gated_fwd_kernel", "fused_gdn_gating_kernel"
_KDA_WRITE_OUTPUT_TILE_BYTES, _KDA_WRITE_OUTPUT_ABI = 16384, "_write_output"
_GDN_PREPARE_ABI, _GDN_INTERLEAVED_SPLIT_ABI = "fused_gdn_prepare_kernel", "fused_qkvzba_split_reshape_cat"
_FLOAT_FORMATS = frozenset({"bf16", "fp16", "fp32", "bfloat16", "float16", "float32"})
_CURATED_MATCHABLE_QUANTS = frozenset({
    "w8a8", "w8a8_dynamic", "w8a8_mxfp8", "mxfp8",
    "w4a4_mxfp4", "mxfp4", "w4a8_dynamic", "w4a8", "w4a8_mxfp",
})
_GDN_FLA_HEAD_DIM = 128
_GDN_FLA_PINS = frozenset({
    StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY, StackReleasePin.ASCEND_QWEN4_PREVIEW,
})
_GDN_FLA_TRACKS = frozenset({"rc1", "nightly", StackReleasePin.ASCEND_QWEN4_PREVIEW.value})
_GDN_RAW_RULE_SUFFIXES: Mapping[str, frozenset[str]] = {
    "gdn.qkvz": frozenset({"in_proj_qkvz", "in_proj_qkv", "in_proj_z"}),
    "gdn.beta_alpha": frozenset({"in_proj_ba", "in_proj_b", "in_proj_a"}),
    "gdn.o": frozenset({"out_proj"}),
}


@dataclass(frozen=True, slots=True)
class _LinearLayerDims:
    tokens: int
    hidden: int
    is_prefill: bool
    verify_rollback: bool
    local_k_heads: int
    local_v_heads: int
    dk: int
    dv: int
    q_width: int
    k_width: int
    v_width: int
    qkv_width: int
    local_conv_width: int
    kernel_width: int
    history_slots: int
    active_seqs: int
    pool_slots: int
    conv_dtype: DTypeCode
    ssm_dtype: DTypeCode
    gamma_offset: float


def _resolve_linear_dims(ctx: LayerBuildContext, *, default_heads: int, include_pcp: bool) -> _LinearLayerDims:
    rctx, plan = ctx.replica_ctx, ctx.plan
    tp = rctx.scenario.parallel.tp
    shards = max(1, tp * rctx.scenario.parallel.pcp) if include_pcp else max(1, tp)
    key_heads = plan.linear_key_heads or plan.linear_heads or default_heads
    val_heads = plan.linear_value_heads or plan.linear_heads or key_heads
    dk = plan.linear_key_head_dim or plan.linear_head_dim or 128
    dv = plan.linear_head_dim or dk
    local_k_heads, local_v_heads = max(1, key_heads // shards), max(1, val_heads // shards)
    q_width, k_width, v_width = local_k_heads * dk, local_k_heads * dk, local_v_heads * dv
    qkv_width = q_width + k_width + v_width
    local_conv_width = (max(qkv_width, plan.conv_width // shards) if not include_pcp and plan.conv_width >= shards and key_heads >= shards else qkv_width )
    kernel_width = plan.conv_kernel or 4
    active_seqs = max(1, len(rctx.views))
    return _LinearLayerDims(
        tokens=rctx.active_tokens, hidden=rctx.model.hidden_size, is_prefill=rctx.step.phase == "prefill",
        verify_rollback=should_emit_verify_rollback(ctx), local_k_heads=local_k_heads, local_v_heads=local_v_heads,
        dk=dk, dv=dv, q_width=q_width, k_width=k_width, v_width=v_width, qkv_width=qkv_width,
        local_conv_width=local_conv_width, kernel_width=kernel_width, history_slots=max(1, kernel_width - 1),
        active_seqs=active_seqs, pool_slots=max(rctx.scenario.capacity.max_num_seqs, active_seqs, 1),
        conv_dtype=resolve_dtype_code(plan.conv_state_dtype, rctx.act_dtype),
        ssm_dtype=resolve_dtype_code(plan.recurrent_state_dtype, DTypeCode.FP32),
        gamma_offset=1.0 if plan.norm_unit_offset else 0.0,
    )


def _new_layer_builder(ctx: LayerBuildContext) -> LogicalGraphBuilder:
    rctx = ctx.replica_ctx
    return LogicalGraphBuilder(prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=rctx.role, stage=ctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent), )


def _declare_ssm_state(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, dims: _LinearLayerDims,
) -> tuple[StateHandleId, BufferName, FourLayerTensorGeometry]:
    rctx = ctx.replica_ctx
    state_id = StateHandleId(f"{ctx.prefix}.ssm")
    builder.declare_state(state_id, "ssm", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    pool = BufferName(f"{ctx.prefix}.ssm_state_pool")
    geom = recurrent_state_four_layer_geometry(
        q_lens=rctx.q_lens, context_lens=rctx.context_lens, pool_slots=dims.pool_slots,
        local_heads=dims.local_v_heads, dk=dims.dk, dv=dims.dv,
        dtype=dims.ssm_dtype, phase=rctx.step.phase, pool_id=Slot.of(pool), state_v_first=True,
    )
    return state_id, pool, geom


def _split_conv_qkv_views(
    builder: LogicalGraphBuilder, conv_out: TensorValue, dims: _LinearLayerDims, prefix: str,
    affine_view_patches: list[_KdaAffineViewPatch] | None = None,
) -> tuple[TensorValue, TensorValue, TensorValue]:
    q_v = builder.materialize_view(builder.narrow(conv_out, axis=1, start=0, length=dims.q_width), name=f"{prefix}_q_view")
    k_v = builder.materialize_view(builder.narrow(conv_out, axis=1, start=dims.q_width, length=dims.k_width), name=f"{prefix}_k_view")
    v_v = builder.materialize_view(builder.narrow(conv_out, axis=1, start=dims.q_width + dims.k_width, length=dims.v_width), name=f"{prefix}_v_view")
    if affine_view_patches is not None:
        for view in (q_v, k_v, v_v):
            affine_view_patches.append(_KdaAffineViewPatch(view.producer, accepts_strided=True))
    return q_v, k_v, v_v


def _tg(name: str, dtype: DTypeCode, shape: tuple[int, ...]) -> TensorGeometry:
    return TensorGeometry(PortName(name), Slot.of(dtype), Slot.of(shape))


def _dedup_tuple(items: tuple[_T, ...]) -> tuple[_T, ...]:
    seen: set[_T] = set()
    out: list[_T] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _build_state_pool_geometry(
    *, q_lens: tuple[int, ...], context_lens: tuple[int, ...], pool_slots: int,
    per_slot_dims: tuple[int, ...], dtype: DTypeCode, phase: str, pool_id: Slot[BufferName],
) -> FourLayerTensorGeometry:
    """Build orthogonal four-layer state geometry decoupling full pool from active step slots."""
    active_seqs = max(1, len(q_lens))
    pool_dims, active_dims = (max(pool_slots, active_seqs), *per_slot_dims), (active_seqs, *per_slot_dims)
    access_mode: AccessModeKind = "read_write" if (phase != "prefill" or any(c > 0 for c in context_lens)) else "write"
    return FourLayerTensorGeometry(
        logical=LogicalTensorGeom(dims=active_dims, dtype=dtype, valid_tokens=Slot.of(active_seqs)),
        allocated_storage=AllocatedStorageGeom(pool_dims=pool_dims, dtype=dtype, layout="ND", storage_scope="recurrent_state_pool", pool_id=pool_id),
        abi_physical_view=AbiPhysicalViewGeom(view_dims=pool_dims, dtype=dtype, layout="ND", aliases_full_pool=True),
        step_access_footprint=StepAccessFootprint(
            accessed_dims=active_dims, dtype=dtype, access_mode=access_mode, indexing_kind="recurrent_slot_table",
            active_tokens=sum(q_lens), per_sequence_tokens=q_lens, read_write_passes=2 if access_mode == "read_write" else 1,
        ),
    )


def conv_state_four_layer_geometry(
    *, q_lens: tuple[int, ...], context_lens: tuple[int, ...], pool_slots: int,
    history_slots: int, channels: int, dtype: DTypeCode, phase: str, pool_id: Slot[BufferName] = EMPTY_SLOT,
) -> FourLayerTensorGeometry:
    """Build orthogonal four-layer geometry separating full conv state pool from active slots."""
    return _build_state_pool_geometry(q_lens=q_lens, context_lens=context_lens, pool_slots=pool_slots, per_slot_dims=(max(1, history_slots), max(1, channels)), dtype=dtype, phase=phase, pool_id=pool_id, )


def recurrent_state_four_layer_geometry(
    *, q_lens: tuple[int, ...], context_lens: tuple[int, ...], pool_slots: int,
    local_heads: int, dk: int, dv: int, dtype: DTypeCode, phase: str,
    pool_id: Slot[BufferName] = EMPTY_SLOT, state_v_first: bool = True,
) -> FourLayerTensorGeometry:
    """Build orthogonal four-layer geometry separating full SSM state pool from active slots."""
    head_dims = (dv, dk) if state_v_first else (dk, dv)
    return _build_state_pool_geometry(q_lens=q_lens, context_lens=context_lens, pool_slots=pool_slots, per_slot_dims=(local_heads, *head_dims), dtype=dtype, phase=phase, pool_id=pool_id, )


def _accepted_tokens_for_verify(ctx: LayerBuildContext) -> int:
    rctx = ctx.replica_ctx
    sp = rctx.scenario.speculation
    accepted_per_seq = max(0, min(sp.proposal_tokens, round(sp.expected_acceptance_length - 1.0)))
    return sum(v.draft_accepted_tokens if v.draft_acceptance_resolved else accepted_per_seq for v in rctx.views)


def _patch_recurrent_contracts(
    nodes: list[LogicalOpNode], op_id: str, *,
    recurrent_kind: Literal["gdn", "kda"] | None = None,
    state_obligation_planes: tuple[StateObligationPlane, ...] = (),
    state_dtype: Slot[DTypeCode] = EMPTY_SLOT, kernel_width: Slot[int] = EMPTY_SLOT,
    state_history_slots: Slot[int] = EMPTY_SLOT, state_rows: Slot[int] = EMPTY_SLOT,
    heads: Slot[int] = EMPTY_SLOT, key_heads: Slot[int] = EMPTY_SLOT,
    dk: Slot[int] = EMPTY_SLOT, dv: Slot[int] = EMPTY_SLOT,
    chunk: Slot[int] = EMPTY_SLOT, chunks: Slot[int] = EMPTY_SLOT,
    lengths: tuple[int, ...] = (), packed_gdn_prefill: bool = False,
    packed_gdn_decode: bool = False, fla_call: Slot[NativeCallDeclaration] = EMPTY_SLOT,
    recover_ssm: bool = False, native_kind: Slot[SymbolName] = EMPTY_SLOT,
    kernel: Slot[SymbolName] = EMPTY_SLOT,
    extra_port_geometries: tuple[PortFourLayerGeometry, ...] = (),
    extra_control_deps: tuple[str, ...] = (), capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> None:
    """Patch typed recurrent execution, quant, geometry, and obligation contracts by exact ``op_id``."""
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        attrs, ex, quant, ports = node.logical_attrs, node.execution, node.quant, node.ports
        rec, attn, low = ex.recurrent, ex.attention, ex.lowering
        kdecl, kdecl_changed = (ex.kernels.value if ex.kernels.present else KernelExecutionDeclarations()), False
        if state_obligation_planes:
            attrs = replace(attrs, state_obligation_planes=state_obligation_planes)
        rec = replace(
            rec, recurrent_attention_kind=Slot.of(recurrent_kind) if recurrent_kind is not None else rec.recurrent_attention_kind,
            kernel_width=kernel_width if kernel_width.present else rec.kernel_width,
            state_history_slots=state_history_slots if state_history_slots.present else rec.state_history_slots,
            state_rows=state_rows if state_rows.present else rec.state_rows,
            dk=dk if dk.present else rec.dk, dv=dv if dv.present else rec.dv,
            chunk=chunk if chunk.present else rec.chunk, chunks=chunks if chunks.present else rec.chunks,
            recover_ssm=Slot.of(True) if recover_ssm else rec.recover_ssm,
        )
        attn = replace(attn, heads=heads if heads.present else attn.heads, sequence_tokens=lengths if lengths else attn.sequence_tokens)
        if native_kind.present:
            low = replace(low, native_kind=native_kind)
        if kernel.present:
            low = replace(low, kernel=kernel)
        if fla_call.present:
            call = fla_call.value
            out_port = call.outputs[0]
            state_port = next((p for p in call.inputs if p.port == PortName("state")), None)
            t_outs = (out_port, state_port) if state_port is not None else (out_port,)
            ports = replace(
                ports, primary_output=Slot.of(out_port.port),
                output_layout=Slot.of(TensorLayoutDeclaration(shape=out_port.shape)),
                tensor_outputs=t_outs, affine_realizations=(),
            )
        if lengths or key_heads.present or packed_gdn_prefill or packed_gdn_decode:
            kdecl = replace(
                kdecl,
                lengths=Slot.of(lengths) if lengths else kdecl.lengths,
                sequence_lengths=Slot.of(lengths) if packed_gdn_decode and lengths else kdecl.sequence_lengths,
                key_heads=key_heads if key_heads.present else kdecl.key_heads,
                packed_gdn_prefill_inputs=Slot.of(True) if packed_gdn_prefill else kdecl.packed_gdn_prefill_inputs,
                packed_gdn_decode_inputs=Slot.of(True) if packed_gdn_decode else kdecl.packed_gdn_decode_inputs,
            )
            kdecl_changed = True
        if state_dtype.present:
            quant = replace(quant, state_dtype=state_dtype)
        new_ex = replace(ex, recurrent=rec, attention=attn, lowering=low, kernels=Slot.of(kdecl) if kdecl_changed else ex.kernels)
        nodes[idx] = replace(node, logical_attrs=attrs, ports=ports, execution=new_ex, quant=quant, port_geometries=(*node.port_geometries, *extra_port_geometries) if extra_port_geometries else node.port_geometries, control_deps=_dedup_tuple((*node.control_deps, *extra_control_deps)) if extra_control_deps else node.control_deps, capture=capture if capture.present else node.capture)
        return


def _patch_short_conv_node(
    nodes: list[LogicalOpNode], ctx: LayerBuildContext, dims: _LinearLayerDims, capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    _patch_recurrent_contracts(
        nodes, f"{ctx.prefix}.short_convolution", state_obligation_planes=("conv",),
        state_dtype=Slot.of(dims.conv_dtype), kernel_width=Slot.of(dims.kernel_width),
        state_history_slots=Slot.of(dims.history_slots), state_rows=Slot.of(dims.active_seqs),
        lengths=ctx.replica_ctx.q_lens, capture=capture,
    )


@dataclass(frozen=True, slots=True)
class _LinearQuantPlan:
    weight_dtype: DTypeCode
    act_quant_kind: Literal["none", "dynamic_quant", "dynamic_mx_quant"]
    quant_act_dtype: DTypeCode
    act_scale_dtype: Slot[DTypeCode]
    weight_scale_dtype: Slot[DTypeCode]
    weight_layout: OpTensorLayout
    linear_method: Literal["dense", "w8a8", "w4a8", "fp8", "mx_fp8", "mx_fp4"]
    int8_meta: Literal["scale_only", "scale_offset"] = "scale_only"


def _linear_quant_from_token(token: str, *, act_dtype: DTypeCode, arch: str) -> _LinearQuantPlan:
    k = token.strip().lower().replace("-", "_")
    e8 = Slot.of(DTypeCode.FP8_E8M0)
    f32 = Slot.of(DTypeCode.FP32)
    if k in {"mxfp8", "mx_fp8", "w8a8_mxfp8", "w8a8_mxfp"} and arch == "A5":
        return _LinearQuantPlan(DTypeCode.FP8_E4M3, "dynamic_mx_quant", DTypeCode.FP8_E4M3, e8, e8, "NZ", "mx_fp8")
    if k == "w4a4_mxfp4" and arch == "A5":
        return _LinearQuantPlan(DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP4_E2M1, e8, e8, "ND", "mx_fp4")
    if k in {"mxfp4", "mx_fp4", "fp4_e2m1", "fp4", "w4a8_mxfp4", "w4a8_mxfp"} and arch == "A5":
        return _LinearQuantPlan(DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP8_E4M3, e8, e8, "NZ", "mx_fp4")
    if k in {"w4a8", "w4a8_dynamic"}:
        return _LinearQuantPlan(DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, f32, f32, "NZ", "w4a8")
    if k in {"w8a8", "w8a8_dynamic", "w8a8_static", "int8"}:
        return _LinearQuantPlan(DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, f32, Slot.of(act_dtype), "ND", "w8a8")
    if k in {"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_dynamic", "hf_fp8_block"} and arch == "A5":
        return _LinearQuantPlan(DTypeCode.FP8_E4M3, "dynamic_quant", DTypeCode.FP8_E4M3, f32, f32, "NZ", "fp8")
    return _LinearQuantPlan(act_dtype, "none", act_dtype, EMPTY_SLOT, EMPTY_SLOT, "ND", "dense")


def _linear_quant_from_qspec(qspec: QuantSpec, plan: LayerPlan, category: str, *, act_dtype: DTypeCode, arch: str) -> _LinearQuantPlan:
    lq = projection_quant(qspec, plan)
    cq, wf = lq.for_category(category), lq.format_for(category).strip().lower()
    if wf in _FLOAT_FORMATS:
        return _linear_quant_from_token(act_dtype.value, act_dtype=act_dtype, arch=arch)
    af, sf = cq.activation_format.strip().lower(), cq.execution_weight_scale_format().strip().lower()
    if wf in {"mxfp4", "mx_fp4", "fp4_e2m1", "fp4"}:
        if arch != "A5":
            return _linear_quant_from_token(act_dtype.value, act_dtype=act_dtype, arch=arch)
        ad = DTypeCode.FP4_E2M1 if af in {"fp4_e2m1", "mxfp4", "mx_fp4", "fp4"} else DTypeCode.FP8_E4M3
        e8 = Slot.of(DTypeCode.FP8_E8M0)
        return _LinearQuantPlan(DTypeCode.FP4_E2M1, "dynamic_mx_quant", ad, e8, e8, "ND" if ad == DTypeCode.FP4_E2M1 else "NZ", "mx_fp4")
    if wf in {"mxfp8", "mx_fp8"} or (wf in {"fp8", "fp8_e4m3", "fp8_e4m3fn"} and sf in {"e8m0", "fp8_e8m0", "ue8m0"}):
        return _linear_quant_from_token("mxfp8", act_dtype=act_dtype, arch=arch)
    if wf in {"int8", "w8a8"} and af in {"int8", "w8a8", ""}:
        meta: Literal["scale_only", "scale_offset"] = "scale_only" if cq.execution_int8_weight_metadata() == "scale_only" else "scale_offset"
        ws = DTypeCode.FP16 if sf in {"fp16", "float16"} else (DTypeCode.FP32 if sf in {"fp32", "float32"} else act_dtype)
        return _LinearQuantPlan(DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), Slot.of(ws), "ND", "w8a8", meta)
    if wf in {"int4", "w4a8"} and af in {"int8", "w4a8"}:
        return _linear_quant_from_token("w4a8", act_dtype=act_dtype, arch=arch)
    if wf in {"fp8", "fp8_e4m3", "fp8_e4m3fn"} and af in {"fp8", "fp8_e4m3", "fp8_e4m3fn", ""}:
        return _linear_quant_from_token("fp8", act_dtype=act_dtype, arch=arch)
    return _linear_quant_from_token(act_dtype.value, act_dtype=act_dtype, arch=arch)


def _curated_matches_explicit_quant(qmap: CheckpointQuantMap, raw_q_str: str, *, declared_preset: str) -> bool:
    mqt = qmap.model_quant_type.strip().lower()
    tags = frozenset(r.raw_tag.strip().lower() for r in qmap.rules if r.raw_tag.strip().lower() not in {"", "float"})
    if not tags:
        return False
    if raw_q_str in {"w8a8", "w8a8_dynamic"}:
        return mqt == "w8a8_dynamic" and tags <= {"w8a8_dynamic"}
    if raw_q_str in {"w8a8_mxfp8", "mxfp8"}:
        return mqt == "w8a8_mxfp8" and tags <= {"w8a8_mxfp8"}
    if raw_q_str in {"w4a4_mxfp4", "mxfp4"}:
        return mqt == "w4a4_mxfp4" and "w4a4_mxfp4" in tags and tags <= {"w4a4_mxfp4", "w8a8_mxfp8"}
    if raw_q_str in {"w4a8_dynamic", "w4a8"}:
        return (
            "w4a8_dynamic" in tags
            and not (tags & {"w4a8_mxfp", "w8a8_mxfp8", "w4a4_mxfp4"})
            and (
                mqt in {"w4a8_dynamic", "w4a8"}
                or declared_preset in {"w4a8_dynamic", "w4a8"}
                or "w4a8" in qmap.provenance.checkpoint_id.lower()
            )
        )
    if raw_q_str == "w4a8_mxfp":
        return (mqt == "w4a8_mxfp" or declared_preset == "w4a8_mxfp") and any("mxfp" in t or "w4a8" in t for t in tags)
    return False


def _match_curated_quant_map(model_name: str, raw_q_str: str, *, hw_family: str) -> Slot[CheckpointQuantMap]:
    canon_low, raw_low, hw_low = model_name.strip().lower(), raw_q_str.strip().lower(), hw_family.strip().lower()
    if not canon_low or raw_low not in _CURATED_MATCHABLE_QUANTS:
        return EMPTY_SLOT
    rows = [
        (hardware.strip().lower(), repo, preset.strip().lower(), opts)
        for model, hardware, repo, preset, opts in curated_default_rows()
        if model.strip().lower() == canon_low
    ]
    if not rows:
        return EMPTY_SLOT
    ordered = [r for r in rows if r[0] == hw_low] + [r for r in rows if r[0] != hw_low]
    seen: set[str] = set()
    for _, repo, preset, opts in ordered:
        cands: list[tuple[str, str]] = [(repo, preset)]
        for key in ("w8a8_repo_id", "w4a8_repo_id"):
            alt_repo = opts.get(key)
            if isinstance(alt_repo, str) and alt_repo:
                cands.append((alt_repo, ""))
        raw_alts = opts.get("alternatives")
        if isinstance(raw_alts, (list, tuple)):
            for alt_repo in raw_alts:
                if isinstance(alt_repo, str) and alt_repo:
                    cands.append((alt_repo, ""))
        for cand_repo, decl_preset in cands:
            if cand_repo in seen:
                continue
            seen.add(cand_repo)
            qmap = lookup_curated_checkpoint(cand_repo)
            if qmap.present and _curated_matches_explicit_quant(qmap.value, raw_low, declared_preset=decl_preset):
                return qmap
    return EMPTY_SLOT


def _linear_quant_from_qmap_raw(
    qmap: CheckpointQuantMap, category: str, *, act_dtype: DTypeCode, arch: str,
) -> _LinearQuantPlan | None:
    """Resolve GDN projection quant directly from ``linear_attn.<proj>`` rules to avoid scalar-param FLOAT pollution."""
    suffixes = _GDN_RAW_RULE_SUFFIXES.get(category)
    if suffixes is None:
        return None
    tags = {
        rule.raw_tag.strip().lower()
        for rule in qmap.rules
        if ".linear_attn." in rule.pattern
        and "mtp" not in rule.pattern.lower()
        and rule.pattern.rsplit(".linear_attn.", 1)[1] in suffixes
        and rule.raw_tag.strip()
    }
    if len(tags) != 1:
        return None
    (tag,) = tags
    tok = act_dtype.value if tag == "float" else tag
    return _linear_quant_from_token(tok, act_dtype=act_dtype, arch=arch)


def _linear_quant_from_checkpoint_spec(
    qspec: QuantSpec, plan: LayerPlan, category: str, *, act_dtype: DTypeCode, arch: str,
) -> _LinearQuantPlan:
    ckpt_id = next((v for k, v in qspec.source if k == "checkpoint" and v), "")
    if ckpt_id and category in _GDN_RAW_RULE_SUFFIXES:
        qmap = lookup_curated_checkpoint(ckpt_id)
        if qmap.present and (raw_plan := _linear_quant_from_qmap_raw(qmap.value, category, act_dtype=act_dtype, arch=arch)) is not None:
            return raw_plan
    return _linear_quant_from_qspec(qspec, plan, category, act_dtype=act_dtype, arch=arch)


def _has_explicit_category_rule(qspec: QuantSpec, plan: LayerPlan, category: str) -> bool:
    parent = category.split(".", 1)[0]
    if category in qspec.exclusions or parent in qspec.exclusions:
        return True
    if any(str(k) in {category, parent} for k, _ in qspec.category_overrides):
        return True
    return projection_quant(qspec, plan).format_for(category).strip().lower() != qspec.weight_format.strip().lower()


def _has_checkpoint_or_leaf_rule(qspec: QuantSpec, category: str) -> bool:
    if any(k == "checkpoint" for k, _ in qspec.source):
        return True
    if category in qspec.exclusions:
        return True
    return any(str(k) == category for k, _ in qspec.category_overrides)


def _has_explicit_preset_source(qspec: QuantSpec) -> bool:
    return any(k == "recipe_source" and v == "explicit_preset" for k, v in qspec.source)


def _resolve_linear_quant(rctx: ReplicaBuildContext, plan: LayerPlan, category: str) -> _LinearQuantPlan:
    arch, opt = rctx.scenario.hardware.arch_family, rctx.scenario.quant.quant_method.strip().lower()
    model_q = rctx.scenario.model_spec.quant
    explicit_opt = (
        is_set(rctx.scenario.spec.opt.quant)
        or is_set(rctx.scenario.spec.opt.quant_spec)
        or (model_q.present and _has_explicit_preset_source(model_q.value))
    )
    if explicit_opt and opt in _FLOAT_FORMATS:
        return _linear_quant_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, arch=arch)
    if model_q.present and _has_checkpoint_or_leaf_rule(model_q.value, category):
        return _linear_quant_from_checkpoint_spec(model_q.value, plan, category, act_dtype=rctx.act_dtype, arch=arch)
    if not explicit_opt and (spec_curated := lookup_curated_checkpoint(rctx.scenario.spec.model)).present:
        if (raw_plan := _linear_quant_from_qmap_raw(spec_curated.value, category, act_dtype=rctx.act_dtype, arch=arch)) is not None:
            return raw_plan
        return _linear_quant_from_qspec(quant_spec_from_checkpoint_map(spec_curated.value), plan, category, act_dtype=rctx.act_dtype, arch=arch)
    if explicit_opt and opt not in {"", "none", "auto"}:
        curated = _match_curated_quant_map(rctx.model.name, opt, hw_family=arch)
        if curated.present:
            if (raw_plan := _linear_quant_from_qmap_raw(curated.value, category, act_dtype=rctx.act_dtype, arch=arch)) is not None:
                return raw_plan
            return _linear_quant_from_qspec(quant_spec_from_checkpoint_map(curated.value), plan, category, act_dtype=rctx.act_dtype, arch=arch)
    if model_q.present and _has_explicit_category_rule(model_q.value, plan, category):
        return _linear_quant_from_qspec(model_q.value, plan, category, act_dtype=rctx.act_dtype, arch=arch)
    if rctx.model.quant.present:
        return _linear_quant_from_checkpoint_spec(rctx.model.quant.value, plan, category, act_dtype=rctx.act_dtype, arch=arch)
    if explicit_opt and opt not in {"", "none", "auto"}:
        rec = lookup_quant_recipe(opt, native_dtype=rctx.act_dtype.value)
        return _linear_quant_from_qspec(rec.value.spec, plan, category, act_dtype=rctx.act_dtype, arch=arch) if rec.found else _linear_quant_from_token(opt, act_dtype=rctx.act_dtype, arch=arch)
    return _linear_quant_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, arch=arch)


def _build_linear_quant_contract(qplan: _LinearQuantPlan, output_dtype: DTypeCode, rows: int, cols: int) -> OpQuantContract:
    sig = f"{qplan.linear_method}:{qplan.quant_act_dtype.value}x{qplan.weight_dtype.value}->{output_dtype.value}"
    epilogue: Slot[MatrixEpilogueContract] = EMPTY_SLOT
    int8_meta: Slot[Literal["scale_only", "scale_offset"]] = EMPTY_SLOT
    if qplan.linear_method == "w8a8" and output_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
        int8_meta = Slot.of(qplan.int8_meta)
        ws = qplan.weight_scale_dtype.value if qplan.weight_scale_dtype.present else output_dtype
        epilogue = Slot.of(MatrixEpilogueContract(float(rows * 4), float(cols * (1 if qplan.int8_meta == "scale_only" else 2) * dtype_bytes(ws.value)), int8_dequant_ops_per_output(output_dtype.value)))
    return OpQuantContract(weight_dtype=Slot.of(qplan.weight_dtype), weight_format=Slot.of(qplan.weight_dtype), input_format=Slot.of(qplan.quant_act_dtype), output_format=Slot.of(output_dtype), compute_dtype=Slot.of(qplan.quant_act_dtype), compute_format=Slot.of(qplan.quant_act_dtype), weight_scale_format=qplan.weight_scale_dtype, activation_scale_format=qplan.act_scale_dtype, weight_layout=Slot.of(qplan.weight_layout), linear_method=Slot.of(qplan.linear_method), precision_abi_signature=Slot.of(sig), int8_weight_metadata=int8_meta, matrix_epilogue=epilogue)


def _emit_quant_matmul(
    builder: LogicalGraphBuilder, x: TensorValue, *, weight_shape: tuple[int, int], qplan: _LinearQuantPlan | None,
    output_dtype: DTypeCode, name: str, prefix: str, capture: Slot[PhysicalCaptureDeclaration],
    quant_op_ids: list[str] | None, matrix_quants: dict[str, tuple[_LinearQuantPlan, int, int]] | None,
    accepts_strided: bool = False, stream: str = "", control_deps: tuple[NodeId, ...] = (), quant_name: str = "",
) -> TensorValue:
    if qplan is None or qplan.act_quant_kind == "none":
        return builder.matmul(
            x, weight_shape=weight_shape, transpose_b=True, accepts_strided=accepts_strided,
            control_deps=control_deps, name=name, stream=stream, capture=capture,
        )
    q_name = quant_name or f"{name}_quant"
    q_pair = (
        builder.dynamic_mx_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, accepts_strided=accepts_strided, name=q_name)
        if qplan.act_quant_kind == "dynamic_mx_quant"
        else builder.dynamic_quant(x, dtype=qplan.quant_act_dtype, scale_dtype=qplan.act_scale_dtype.value, accepts_strided=accepts_strided, name=q_name)
    )
    if quant_op_ids is not None:
        quant_op_ids.append(f"{prefix}.{q_name}")
    out = builder.matmul(
        q_pair.payload, weight_shape=weight_shape, transpose_b=True, output_dtype=Slot.of(output_dtype),
        weight_dtype=Slot.of(qplan.weight_dtype), compute_dtype=Slot.of(qplan.quant_act_dtype),
        control_deps=control_deps, name=name, stream=stream, capture=capture,
    )
    if matrix_quants is not None:
        matrix_quants[f"{prefix}.{name}"] = (qplan, x.layout.shape[0], weight_shape[0])
    return out


def _patch_linear_quant_nodes(
    nodes: list[LogicalOpNode], quant_op_ids: list[str], matrix_quants: Mapping[str, tuple[_LinearQuantPlan, int, int]],
    output_dtype: DTypeCode, capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    if not quant_op_ids and not matrix_quants:
        return
    q_set = frozenset(quant_op_ids)
    for idx, node in enumerate(nodes):
        if node.op_id in q_set and capture.present:
            nodes[idx] = replace(node, capture=capture)
        elif (mq := matrix_quants.get(node.op_id)) is not None:
            qplan, rows, cols = mq
            nodes[idx] = replace(node, quant=_build_linear_quant_contract(qplan, output_dtype, rows, cols), logical_attrs=replace(node.logical_attrs, weight_dtype=Slot.of(qplan.weight_dtype)))


def _normalize_matmul_affine_ports(nodes: list[LogicalOpNode]) -> None:
    """Resolve matmul activation realizations in-place so ``x`` stays ordered before ``weight``."""
    for idx, node in enumerate(nodes):
        if node.semantic_kind != "gemm" or not node.ports.affine_realizations:
            continue
        bound_names = {
            p.port.value
            for p in node.ports.tensor_inputs
            if p.producer.present and p.producer_port.present
        }
        changed = False
        reals: list[AffinePortRealization] = []
        for real in node.ports.affine_realizations:
            if real.operand_port and real.port_name in bound_names:
                reals.append(replace(real, operand_port=""))
                changed = True
            else:
                reals.append(real)
        if changed:
            nodes[idx] = replace(node, ports=replace(node.ports, affine_realizations=tuple(reals)))


def _build_gdn_fla_call(
    rctx: ReplicaBuildContext, dims: _LinearLayerDims, conv_out: TensorValue,
    a_log_id: str, dt_bias_id: str,
) -> Slot[NativeCallDeclaration]:
    """Build pinned Ascend FLA ``RecurrentGatedDeltaRuleV2`` 3D + strided packed-QKV call."""
    rt = rctx.bundle.case.runtime
    if (
        dims.is_prefill or dims.verify_rollback
        or rt.stack_impl.strip().lower() in {"raw_eager", "raw-eager"}
        or dims.dk != _GDN_FLA_HEAD_DIM or dims.dv != _GDN_FLA_HEAD_DIM
        or rctx.act_dtype is not DTypeCode.BF16
    ):
        return EMPTY_SLOT
    track = rctx.scenario.stack_profile.track.strip().lower()
    pin_ok = track in _GDN_FLA_TRACKS or (bool(rt.stack_version) and parse_stack_revision(rt.stack_version) in _GDN_FLA_PINS)
    if not pin_ok:
        return EMPTY_SLOT
    conv_pid = Slot.of(NodeId(conv_out.producer))
    conv_port = Slot.of(PortName(str(conv_out.output) if conv_out.producer else "output"))
    conv_sh = (dims.tokens, dims.local_conv_width)
    conv_elems = dims.tokens * dims.local_conv_width

    def _packed_qkv(port_name: str, heads: int, dim: int, offset: int) -> TensorGeometry:
        sh = (dims.tokens, heads, dim)
        lay = TensorLayoutDeclaration(
            shape=Slot.of(sh), strides=(dims.local_conv_width, dim, 1),
            storage_shape=Slot.of(conv_sh), offset=offset, storage_elements=Slot.of(conv_elems),
        )
        return TensorGeometry(
            PortName(port_name), Slot.of(DTypeCode.BF16), Slot.of(sh),
            layout=Slot.of(lay), producer=conv_pid, producer_port=conv_port,
        )

    state_span = max(dims.tokens, max((v.state_slot.value for v in rctx.views if v.state_slot.present), default=-1) + 1)
    batch = len(rctx.q_lens)
    q_geo = _packed_qkv("query", dims.local_k_heads, dims.dk, 0)
    k_geo = _packed_qkv("key", dims.local_k_heads, dims.dk, dims.q_width)
    v_geo = _packed_qkv("value", dims.local_v_heads, dims.dv, dims.q_width + dims.k_width)
    beta_geo = _tg("beta", DTypeCode.BF16, (dims.tokens, dims.local_v_heads))
    state_geo = _tg("state", dims.ssm_dtype, (state_span, dims.local_v_heads, dims.dk, dims.dv))
    lengths_geo = _tg("actual_seq_lengths", DTypeCode.INT32, (batch + 1,))
    indices_geo = _tg("ssm_state_indices", DTypeCode.INT32, (dims.tokens,))
    g_geo = _tg("g", DTypeCode.BF16, (dims.tokens, dims.local_v_heads))
    accepted = (_tg("num_accepted_tokens", DTypeCode.INT32, (batch,)),) if any(q > 1 for q in rctx.q_lens) else ()
    weights = (
        TensorGeometry(PortName("A_log"), Slot.of(DTypeCode.FP32), Slot.of((dims.local_v_heads,)), producer=Slot.of(NodeId(a_log_id))),
        TensorGeometry(PortName("dt_bias"), Slot.of(DTypeCode.FP32), Slot.of((dims.local_v_heads,)), producer=Slot.of(NodeId(dt_bias_id))),
    )
    out_geo = _tg("out", DTypeCode.BF16, (dims.tokens, dims.local_v_heads, dims.dv))
    return Slot.of(NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.RecurrentGatedDeltaRuleV2), implementation=Slot.of("ascend_gdn_decode"),
        batch=Slot.of(batch), query_rows=Slot.of(dims.tokens),
        inputs=(q_geo, k_geo, v_geo, beta_geo, state_geo, lengths_geo, indices_geo, g_geo, *accepted, *weights),
        outputs=(out_geo,),
    ))


def _patch_gdn_decode_param_views(nodes: list[LogicalOpNode], prefix: str) -> None:
    targets = {f"{prefix}.gdn_A_log": "gdn_A_log", f"{prefix}.gdn_dt_bias": "gdn_dt_bias"}
    for idx, node in enumerate(nodes):
        if (stem := targets.get(node.op_id)) is not None:
            ports = OpPortContract(primary_output=Slot.of(PortName(stem)), materialization=Slot.of("view"), source_input=Slot.of(PortName("model_parameter")), materialized=Slot.of(True))
            low = replace(node.execution.lowering, launch_count=Slot.of(0))
            nodes[idx] = replace(node, semantic_kind="view", ports=ports, execution=replace(node.execution, lowering=low))


def _emit_linear_pre_norm(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, hidden_in: TensorValue, dims: _LinearLayerDims, explain: ExplainAccumulator,
) -> tuple[TensorValue, NormResidualContext | None]:
    if ctx.plan.residual_block_size > 0:
        return hidden_in, None
    if ctx.plan.hyper_connections and ctx.plan.hc_lowrank > 0:
        norm_ctx = make_norm_context(builder, ctx, explain)
        return emit_pre_norm(norm_ctx, hidden_in, layer_idx=ctx.layer_idx, role="attention", prefix=ctx.prefix), norm_ctx
    return builder.norm(hidden_in, kind="rmsnorm", eps=Slot.of(ctx.replica_ctx.model.norm_eps), gamma_offset=dims.gamma_offset, has_weight=True, name="norm1").normed, None


def _patch_gated_output_norm_node(
    nodes: list[LogicalOpNode], op_id: str, *, recurrent_kind: Literal["gdn", "kda"],
    dv: int, eps: float, norm_abi: str, capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    sym = SymbolName(norm_abi)
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        low = replace(node.execution.lowering, abi_id=EMPTY_SLOT, implementation=EMPTY_SLOT, native_kind=EMPTY_SLOT, native_kinds=(sym, SymbolName("FusedRMSNormGated")))
        pw = OpPointwiseContract(norm_type=Slot.of("rmsnorm"), norm_has_weight=Slot.of(True), norm_has_bias=Slot.of(False), reduction_width=Slot.of(dv), gate_present=Slot.of(True), norm_eps=Slot.of(eps))
        ex = replace(node.execution, lowering=low, recurrent=OpRecurrentContract(recurrent_attention_kind=Slot.of(recurrent_kind)), pointwise=pw)
        nodes[idx] = replace(node, semantic_kind="gated_rmsnorm", execution=ex, capture=capture if capture.present else node.capture)
        return


def _patch_gdn_gating_node(
    nodes: list[LogicalOpNode], op_id: str, dims: _LinearLayerDims, dt: DTypeCode, capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    gate_sh = (dims.tokens, dims.local_v_heads)
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        in_ports = (_tg("beta", dt, gate_sh), _tg("alpha", dt, gate_sh))
        ports = replace(node.ports, tensor_inputs=in_ports, outputs=(PortName("fp32_decay"), PortName("bf16_beta")), tensor_outputs=())
        l_outs = (replace(node.logical_outputs[0], name="output", dtype=dt),)
        low = replace(node.execution.lowering, native_kind=Slot.of(SymbolName(_GDN_GATING_ABI)))
        nodes[idx] = replace(node, logical_outputs=l_outs, ports=ports, execution=replace(node.execution, lowering=low), capture=capture if capture.present else node.capture)
        return


def _patch_gdn_head_first_node(
    nodes: list[LogicalOpNode], op_id: str, src_layout: TensorLayout, delta_gates_id: str, capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    bns_shape = src_layout.shape
    tgt_layout = TensorLayout.contiguous(bns_shape)
    nbytes = round(tgt_layout.elements * dtype_bytes(DTypeCode.FP32.value))
    src_decl = Slot.of(TensorLayoutDeclaration(
        shape=Slot.of(bns_shape), strides=src_layout.strides, offset=src_layout.offset,
        storage_shape=Slot.of(src_layout.storage_shape),
    ))
    tgt_decl = Slot.of(TensorLayoutDeclaration(
        shape=Slot.of(bns_shape), strides=tgt_layout.strides, offset=0, storage_shape=Slot.of(bns_shape),
    ))
    rw = ResourceWorkTerms(
        aiv_ops=0.0, mte2_aiv_bytes=float(nbytes), mte3_bytes=float(nbytes),
        hbm_read_bytes=float(nbytes), hbm_write_bytes=float(nbytes),
    )
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        ports = OpPortContract(
            source_layout=src_decl,
            target_layout=tgt_decl,
            source_output=Slot.of(PortName("fp32_decay")),
            input_bindings=Slot.of((PortBindingRecord(NodeId(delta_gates_id), PortName("fp32_decay")),)),
            source_views=(TensorGeometry(PortName("fp32_decay"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(bns_shape), layout=src_decl),),
            tensor_outputs=(TensorGeometry(PortName("0"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(bns_shape), layout=tgt_decl),),
            materialization_reason=Slot.of("fla_BSN_to_BNS"),
        )
        quant = OpQuantContract(input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32))
        low = replace(node.execution.lowering, implementation=Slot.of("g_head_first"), resource_work=Slot.of(rw))
        l_outs = (replace(node.logical_outputs[0], name="0", shape=bns_shape, dtype=DTypeCode.FP32, logical_bytes=nbytes),)
        nodes[idx] = replace(
            node, quant_role="tensor_copy", logical_outputs=l_outs, ports=ports, quant=quant,
            execution=replace(node.execution, lowering=low),
            capture=capture if capture.present else node.capture,
        )
        return


def _emit_gated_output_projection(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, dims: _LinearLayerDims, scan_out: TensorValue, gate_tensor: TensorValue, *,
    gate_port: str, norm_abi: str, out_proj_name: str, capture: Slot[PhysicalCaptureDeclaration],
    out_qplan: _LinearQuantPlan | None = None, quant_op_ids: list[str] | None = None,
    matrix_quants: dict[str, tuple[_LinearQuantPlan, int, int]] | None = None,
) -> TensorValue:
    """Emit fused gated RMSNorm Triton kernel -> output proj -> optional TP allreduce."""
    rctx, dt = ctx.replica_ctx, ctx.replica_ctx.act_dtype
    head_sh = (dims.tokens * dims.local_v_heads, dims.dv)
    scan_heads = builder.reshape(scan_out, head_sh)
    gate_heads = builder.reshape(gate_tensor, head_sh) if gate_tensor.layout.is_contiguous else gate_tensor
    norm_call = NativeCallDeclaration(inputs=(_tg("x", dt, head_sh), _tg(gate_port, dt, head_sh)), outputs=(_tg("out", dt, head_sh),), native_kinds=(norm_abi, "FusedRMSNormGated"))
    norm_sem = NormPointwiseSemantics("gated_rmsnorm", Slot.of(rctx.model.norm_eps), 0.0, True, False, "none", "norm_before_gate", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT)
    (gated_heads,) = builder.native_vector(((PortName("x"), scan_heads), (PortName(gate_port), gate_heads)), family=make_op_family("gated_rmsnorm"), output_dtype=Slot.of(dt), native_call=Slot.of(norm_call), semantics=Slot.of(norm_sem), accepts_strided=True, name="linear_output_norm_gate", capture=capture)
    gated_2d = builder.reshape(gated_heads, (dims.tokens, dims.v_width))
    proj_out = _emit_quant_matmul(builder, gated_2d, weight_shape=(rctx.model.hidden_size, dims.v_width), qplan=out_qplan, output_dtype=dt, name=out_proj_name, prefix=ctx.prefix, capture=capture, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
    return builder.collective(proj_out, kind="allreduce", axis="tp", group_size=rctx.scenario.parallel.tp, name="attn_allreduce", capture=capture) if rctx.scenario.parallel.tp > 1 else proj_out


def _record_linear_explain(explain: ExplainAccumulator, ctx: LayerBuildContext, *, op_id: str, label: str, attrs: tuple[tuple[str, str], ...], mechanism: str) -> None:
    explain.add_node(f"op:{op_id}", "logical_op", label, attrs)
    explain.link("policy:model_structure", f"op:{op_id}", "emits_recurrent_attention")
    explain.link("policy:parallel", f"op:{op_id}", "shards_heads")
    if ctx.replica_ctx.scenario.parallel.tp > 1:
        ar_id = f"{ctx.prefix}.attn_allreduce"
        explain.add_node(f"op:{ar_id}", "logical_op", f"L{ctx.layer_idx} TP allreduce ({mechanism})")
        explain.link("policy:parallel", f"op:{ar_id}", "requires_tp_reduction")


def emit_causal_conv1d(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, primary_input: TensorValue, *,
    channels: int, kernel_width: int, conv_dtype: DTypeCode, capture: Slot[PhysicalCaptureDeclaration],
    verify_rollback: bool, extra_inputs: tuple[tuple[PortName, TensorValue], ...] = (),
    extra_outputs: tuple[TensorGeometry, ...] = (),
) -> tuple[tuple[TensorValue, ...], NodeId | None]:
    """Emit CausalConv1d (Prefill ``causal_conv1d_fn`` vs Decode ``causal_conv1d_update``).

    Explicitly separates full resident ``conv_state`` slot pool geometry from
    active per-step slot reads/writes via ``ir/tensor_geometry.py`` and manages
    in-place state versioning (+ optional verify rollback transaction).
    """
    rctx = ctx.replica_ctx
    is_prefill = rctx.step.phase == "prefill"
    active_seqs = max(1, len(rctx.views))
    pool_slots = max(rctx.scenario.capacity.max_num_seqs, active_seqs, 1)
    history_slots = max(1, kernel_width - 1)
    conv_state_id = StateHandleId(f"{ctx.prefix}.conv")
    builder.declare_state(conv_state_id, "conv", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    conv_pool = BufferName(f"{ctx.prefix}.conv_state_pool")
    conv_geom = conv_state_four_layer_geometry(q_lens=rctx.q_lens, context_lens=rctx.context_lens, pool_slots=pool_slots, history_slots=history_slots, channels=channels, dtype=conv_dtype, phase=rctx.step.phase, pool_id=Slot.of(conv_pool), )

    conv_ctrl_deps: tuple[NodeId, ...] = ()
    conv_tx_id: TransactionId | None = None
    if verify_rollback:
        conv_tx_id = TransactionId(f"{ctx.prefix}.mtp_verify_conv_tx")
        begin_deps = (NodeId(primary_input.producer),) if primary_input.producer else ()
        conv_ctrl_deps = (builder.begin_state_transaction(conv_tx_id, conv_state_id, control_deps=begin_deps, name="conv_tx_begin"), )
        conv_alias = builder.advance_state_alias(conv_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(conv_pool), transaction_id=Slot.of(conv_tx_id), )
    else:
        conv_alias = builder.advance_state_alias(conv_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(conv_pool), )

    conv_variant: Literal["causal_conv_prefill", "causal_conv_update"] = ("causal_conv_prefill" if is_prefill else "causal_conv_update" )
    conv_spec = RecurrentKernelSpec(
        variant=conv_variant, lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=conv_dtype,
        has_initial_state=tuple((not is_prefill) or (c > 0) for c in rctx.context_lens),
        causal_conv=Slot.of(CausalConvParams(
            channels=channels, kernel_width=kernel_width, mode="varlen" if is_prefill else "incremental",
            has_bias=False, activation="silu", write_state=True, state_history_slots=history_slots,
            state_rows=active_seqs, seq_lengths=rctx.q_lens, rolling_update=not is_prefill,
        )),
    )
    tokens = rctx.active_tokens
    use_fn_abi = is_prefill and rctx.scenario.hardware.arch_family != "A5"
    abi_sym = cann_symbols.CausalConv1dFn if use_fn_abi else cann_symbols.CausalConv1d
    x_g = _tg("x", rctx.act_dtype, (tokens, channels))
    w_g = _tg("weight", rctx.act_dtype, (kernel_width, channels))
    s_g = _tg("conv_states", conv_dtype, (active_seqs, history_slots, channels))
    y_g = _tg("y", rctx.act_dtype, (tokens, channels))
    native_call = Slot.of(NativeCallDeclaration(abi_id=Slot.of(abi_sym), inputs=(x_g, w_g) if use_fn_abi else (x_g, w_g, s_g), outputs=(y_g,), native_kinds=(abi_sym,), ))

    conv_outs = builder.recurrent(
        primary_input, kind="short_convolution", recurrent_spec=Slot.of(conv_spec),
        family=Slot.of(make_op_family("causal_conv1d_fn" if is_prefill else "short_convolution")),
        extra_inputs=extra_inputs, extra_outputs=extra_outputs, native_call=native_call,
        port_geometries=(PortFourLayerGeometry(PortName("conv_state"), "inout", conv_geom),),
        state_aliases=(conv_alias,), control_deps=conv_ctrl_deps, accepts_strided=True,
        name="short_convolution", capture=capture,
    )
    conv_rollback_id: NodeId | None = None
    if verify_rollback and conv_tx_id is not None:
        conv_rollback_id = builder.rollback_state_transaction(conv_tx_id, conv_state_id, accepted_tokens=Slot.of(_accepted_tokens_for_verify(ctx)), control_deps=(NodeId(conv_outs[0].producer),), name="conv_tx_rollback", )
    return conv_outs, conv_rollback_id


def _emit_gdn_a3_chunked_prefill(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, dims: _LinearLayerDims,
    q_in: TensorValue, k_in: TensorValue, v_in: TensorValue, delta_gates: TensorValue, *,
    ssm_state_id: StateHandleId, ssm_pool: BufferName, ssm_geom: FourLayerTensorGeometry,
    gdn_params: GdnParams, capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, int]:
    """Emit canonical 5-stage FLA/Triton chunked GDN prefill for A3 FP32 state."""
    rctx = ctx.replica_ctx
    dt, tokens, hk, hv, dk, dv = rctx.act_dtype, dims.tokens, dims.local_k_heads, dims.local_v_heads, dims.dk, dims.dv
    chunk = _GDN_DEFAULT_CHUNK
    chunks = sum(ceil(q / chunk) for q in rctx.q_lens)
    ssm_alias = builder.advance_state_alias(ssm_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(ssm_pool), )
    gdn_spec = RecurrentKernelSpec(variant="gdn_prefill_chunk64", lengths=rctx.q_lens, dtype=dt, state_dtype=dims.ssm_dtype, has_initial_state=tuple(c > 0 for c in rctx.context_lens), gdn=Slot.of(gdn_params), )
    qk_s, hv_s, th_s, sc_s, st_s = (tokens, hk, dk), (tokens, hv, dv), (tokens, hv), (tokens, hv, chunk), (hv, dk, dv)
    kkt = builder.recurrent(
        k_in, kind="recurrent_vector", recurrent_spec=Slot.of(gdn_spec),
        family=Slot.of(make_op_family("recurrent_local")), output_dtype=Slot.of(DTypeCode.FP32),
        extra_inputs=((PortName("beta"), delta_gates),),
        native_call=Slot.of(NativeCallDeclaration(abi_id=Slot.of(_GDN_CHUNK_KKT_ABI), inputs=(_tg("k", dt, qk_s), _tg("beta", dt, th_s), _tg("g_cumsum", DTypeCode.FP32, th_s)), outputs=(_tg("a", DTypeCode.FP32, sc_s),), native_kinds=(_GDN_CHUNK_KKT_ABI,), )),
        accepts_strided=True, name="chunk_products", capture=capture,
    )[0]
    tril = builder.recurrent(
        kkt, kind="recurrent_vector", recurrent_spec=Slot.of(gdn_spec),
        family=Slot.of(make_op_family("triangular_solve")), output_dtype=Slot.of(dt),
        native_call=Slot.of(NativeCallDeclaration(abi_id=Slot.of(_GDN_SOLVE_TRIL_ABI), inputs=(_tg("a", DTypeCode.FP32, sc_s), _tg("ad", DTypeCode.FP32, (tokens, hv, 16))), outputs=(_tg("ai", dt, sc_s),), native_kinds=(_GDN_SOLVE_TRIL_ABI,), )),
        accepts_strided=True, name="triangular_solve", capture=capture,
    )[0]
    wy = builder.recurrent(
        tril, kind="recurrent_vector", recurrent_spec=Slot.of(gdn_spec),
        family=Slot.of(make_op_family("recurrent_local")), output_dtype=Slot.of(dt),
        extra_inputs=((PortName("k"), k_in), (PortName("v"), v_in), (PortName("beta"), delta_gates)),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(_GDN_WY_ABI),
            inputs=(_tg("k", dt, qk_s), _tg("v", dt, hv_s), _tg("beta", dt, th_s), _tg("a", dt, sc_s), _tg("g", DTypeCode.FP32, th_s)),
            outputs=(_tg("w", dt, (tokens, hv, dk)), _tg("u", dt, hv_s)), native_kinds=(_GDN_WY_ABI,),
        )),
        accepts_strided=True, name="wy_transform", capture=capture,
    )[0]
    scan = builder.recurrent(
        wy, kind="recurrent_scan", recurrent_spec=Slot.of(gdn_spec),
        family=Slot.of(make_op_family("gdn_state")), output_dtype=Slot.of(dt),
        extra_inputs=((PortName("k"), k_in), (PortName("v"), v_in)),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(_GDN_CHUNK_H_ABI),
            inputs=(_tg("k", dt, qk_s), _tg("v", dt, hv_s), _tg("w", dt, (tokens, hv, dk)), _tg("g", DTypeCode.FP32, th_s), _tg("h0", dims.ssm_dtype, st_s)),
            outputs=(_tg("h", dt, (chunks, *st_s)), _tg("v_new", dt, hv_s), _tg("ht", dims.ssm_dtype, st_s)),
            native_kinds=(_GDN_CHUNK_H_ABI,),
        )),
        port_geometries=(PortFourLayerGeometry(PortName("ssm_state"), "inout", ssm_geom),),
        state_aliases=(ssm_alias,), accepts_strided=True, name="gdn", capture=capture,
    )[0]
    out = builder.recurrent(
        v_in, kind="recurrent_vector", recurrent_spec=Slot.of(gdn_spec),
        family=Slot.of(make_op_family("gdn_output")), output_dtype=Slot.of(dt),
        extra_inputs=((PortName("q"), q_in), (PortName("k"), k_in), (PortName("h"), scan)),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(_GDN_CHUNK_O_ABI),
            inputs=(_tg("q", dt, qk_s), _tg("k", dt, qk_s), _tg("v", dt, hv_s), _tg("h", dt, (chunks, *st_s)), _tg("g", DTypeCode.FP32, th_s)),
            outputs=(_tg("o", dt, hv_s),), native_kinds=(_GDN_CHUNK_O_ABI,),
        )),
        accepts_strided=True, name="gdn_output", capture=capture,
    )[0]
    return out, chunks


def _emit_kda_verify_transaction(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, dims: _LinearLayerDims,
    q_in: TensorValue, k_in: TensorValue, v_in: TensorValue, *,
    ssm_state_id: StateHandleId, ssm_pool_id: BufferName, ssm_geom: FourLayerTensorGeometry,
    kda_params: KdaParams, extra_control_deps: tuple[NodeId, ...],
    capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator,
) -> TensorValue:
    """Emit transactional KDA recurrent verify scan + rollback + executable ``recover_ssm``."""
    rctx, dt = ctx.replica_ctx, ctx.replica_ctx.act_dtype
    accepted_total = _accepted_tokens_for_verify(ctx)
    tx_id = TransactionId(f"{ctx.prefix}.mtp_verify_ssm_tx")
    begin_deps = _dedup_tuple((*(NodeId(t.producer) for t in (q_in, k_in, v_in) if t.producer), *extra_control_deps) )
    begin_id = builder.begin_state_transaction(tx_id, ssm_state_id, control_deps=begin_deps, name="ssm_tx_begin")
    ssm_alias = builder.advance_state_alias(ssm_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(ssm_pool_id), transaction_id=Slot.of(tx_id), )
    q_abi = _tg("q", dt, (dims.tokens, kda_params.key_heads, kda_params.dk))
    k_abi = _tg("k", dt, (dims.tokens, kda_params.key_heads, kda_params.dk))
    v_abi = _tg("v", dt, (dims.tokens, kda_params.heads, kda_params.dv))
    out_abi = _tg("out", dt, (dims.tokens, kda_params.heads, kda_params.dv))
    decode_spec = RecurrentKernelSpec(variant="kda_recurrent_decode", lengths=rctx.q_lens, dtype=dt, state_dtype=dims.ssm_dtype, has_initial_state=(True,) * len(rctx.views), kda=Slot.of(kda_params), )
    kda_out = builder.recurrent(
        q_in, kind="recurrent_scan", recurrent_spec=Slot.of(decode_spec),
        family=Slot.of(make_op_family("kda")), extra_inputs=((PortName("k"), k_in), (PortName("v"), v_in)),
        native_call=Slot.of(NativeCallDeclaration(abi_id=Slot.of(_KDA_DECODE_ABI), inputs=(q_abi, k_abi, v_abi), outputs=(out_abi,), native_kinds=(_KDA_DECODE_ABI,), )),
        port_geometries=(PortFourLayerGeometry(PortName("ssm_state"), "inout", ssm_geom),),
        state_aliases=(ssm_alias,), control_deps=(begin_id,), accepts_strided=True,
        name="recurrent_scan0", capture=capture,
    )[0]
    rollback_id = builder.rollback_state_transaction(tx_id, ssm_state_id, accepted_tokens=Slot.of(accepted_total), control_deps=(NodeId(kda_out.producer),), name="ssm_tx_rollback", )
    state_bytes_per_seq = kda_params.heads * kda_params.dk * kda_params.dv * (4 if dims.ssm_dtype is DTypeCode.FP32 else 2)
    stride = max(max(rctx.q_lens, default=1), rctx.step.verify_width)
    recover_spec = RecurrentKernelSpec(
        variant="recover_ssm_verify", lengths=rctx.q_lens, dtype=dt,
        state_dtype=dims.ssm_dtype, has_initial_state=(True,) * len(rctx.views), kda=Slot.of(kda_params),
        recover_ssm=Slot.of(RecoverSsmParams(max_num_seqs=dims.pool_slots, mamba_block_size=0, record_bytes_per_token=max(1, state_bytes_per_seq // max(1, stride)), record_dtype=dt, kg_dtype=dt, single_checkpoint=True, )),
    )
    verify_call = NativeCallDeclaration(
        abi_id=Slot.of(_KDA_VERIFY_KERNEL),
        inputs=(
            q_abi, k_abi, v_abi,
            _tg("raw_g", DTypeCode.FP32, (dims.tokens, kda_params.key_heads, kda_params.dk)),
            _tg("raw_beta", dt, (dims.tokens, kda_params.heads)),
            _tg("state", dims.ssm_dtype, (dims.active_seqs, kda_params.heads, kda_params.dv, kda_params.dk)),
        ),
        outputs=(out_abi,), native_kinds=(_KDA_VERIFY_KERNEL,),
    )
    recovered = builder.recurrent(
        kda_out, kind="recover_ssm", recurrent_spec=Slot.of(recover_spec),
        output_ports=(PortName("out"),), family=Slot.of(make_op_family("recover_ssm")),
        native_call=Slot.of(verify_call), control_deps=(rollback_id,), name="recover_ssm", capture=capture,
    )[0]
    explain.add_node(f"op:{ctx.prefix}.recover_ssm", "logical_op", f"L{ctx.layer_idx} KDA verify SSM rollback", (("transaction_id", tx_id.value), ("accepted_tokens", str(accepted_total))), )
    explain.link("policy:speculation", f"op:{ctx.prefix}.recover_ssm", "requires_ssm_rollback")
    return recovered


def _ascend_fused_gdn_prepare(rctx: ReplicaBuildContext) -> bool:
    """Return True when Ascend nightly activates ``fused_gdn_prepare_kernel`` on A3/A5."""
    rt = rctx.bundle.case.runtime
    if rt.stack_impl.strip().lower() in {"raw_eager", "raw-eager"}:
        return False
    if rctx.scenario.hardware.arch_family not in {"A3", "A5"}:
        return False
    if rctx.scenario.stack_profile.track.strip().lower() == "nightly":
        return True
    return bool(rt.stack_version and parse_stack_revision(rt.stack_version) == StackReleasePin.ASCEND_NIGHTLY)


def _emit_gdn_prepare_split(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, dims: _LinearLayerDims,
    gdn_qkvz: TensorValue, gdn_ba: TensorValue, capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[str | None, bool, TensorValue, TensorValue, TensorValue, TensorValue]:
    """Emit ``fused_gdn_prepare_kernel`` or interleaved QKVZBA split when active."""
    rctx, plan, dt = ctx.replica_ctx, ctx.plan, ctx.replica_ctx.act_dtype
    interleaved = plan.gdn_layout == "interleaved" and not dims.is_prefill
    prepare = (
        dims.tokens > 1 and plan.gdn_layout == "standard"
        and dims.local_conv_width > 0 and dims.v_width > 0
        and dt in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}
        and _ascend_fused_gdn_prepare(rctx)
    )
    if not (prepare or interleaved):
        return (
            None, False,
            builder.narrow(gdn_qkvz, axis=1, start=0, length=dims.qkv_width),
            builder.narrow(gdn_qkvz, axis=1, start=dims.qkv_width, length=dims.v_width),
            builder.narrow(gdn_ba, axis=1, start=0, length=dims.local_v_heads),
            builder.narrow(gdn_ba, axis=1, start=dims.local_v_heads, length=dims.local_v_heads),
        )
    split_name = _GDN_INTERLEAVED_SPLIT_ABI if interleaved else "fused_gdn_prepare"
    native_sym = _GDN_INTERLEAVED_SPLIT_ABI if interleaved else _GDN_PREPARE_ABI
    out_geoms = (
        _tg("mixed_qkv", dt, (dims.tokens, dims.local_conv_width)),
        _tg("z", dt, (dims.tokens, dims.v_width)),
        _tg("beta", dt, (dims.tokens, dims.local_v_heads)),
        _tg("alpha", dt, (dims.tokens, dims.local_v_heads)),
    )
    in_geoms = (
        _tg("mixed_qkvz", dt, gdn_qkvz.layout.shape),
        _tg("mixed_ba", dt, gdn_ba.layout.shape),
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(native_sym), inputs=in_geoms, outputs=out_geoms, native_kinds=(native_sym,),
    )
    qkv_out, z_out, beta_out, alpha_out = builder.native_vector(
        ((PortName("mixed_qkvz"), gdn_qkvz), (PortName("mixed_ba"), gdn_ba)),
        family=make_op_family("tensor_copy"), output_dtype=Slot.of(dt),
        native_call=Slot.of(call), accepts_strided=True, name=split_name, capture=capture,
    )
    return f"{ctx.prefix}.{split_name}", interleaved, qkv_out, z_out, beta_out, alpha_out


def _patch_gdn_prepare_node(
    nodes: list[LogicalOpNode], op_id: str, dims: _LinearLayerDims, dt: DTypeCode, *,
    interleaved: bool, capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    native_sym = _GDN_INTERLEAVED_SPLIT_ABI if interleaved else _GDN_PREPARE_ABI
    widths = (dims.local_conv_width, dims.v_width, dims.local_v_heads, dims.local_v_heads)
    names = ("mixed_qkv", "z", "beta", "alpha")
    item = dtype_bytes(dt.value)
    elems = dims.tokens * sum(widths)
    nbytes = float(elems * item)
    out_geoms = tuple(
        TensorGeometry(
            PortName(name), dtype=Slot.of(dt), shape=Slot.of((dims.tokens, w)),
            storage_bytes=Slot.of(int(dims.tokens * w * item)),
        )
        for name, w in zip(names, widths, strict=True)
    )
    rw = ResourceWorkTerms(aiv_ops=float(elems), mte2_aiv_bytes=nbytes, mte3_bytes=nbytes, hbm_read_bytes=nbytes, hbm_write_bytes=nbytes)
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        low = replace(
            node.execution.lowering, native_kind=Slot.of(SymbolName(native_sym)),
            resource_work=Slot.of(rw),
        )
        kdecl = Slot.of(KernelExecutionDeclarations(interleaved_qkvzba=Slot.of(True))) if interleaved else node.execution.kernels
        ports = replace(node.ports, output_count=Slot.of(len(names)), tensor_outputs=out_geoms)
        quant = OpQuantContract(input_format=Slot.of(dt), output_format=Slot.of(dt))
        nodes[idx] = replace(
            node, quant_role="tensor_copy", source_boundary="" if interleaved else "kernel",
            ports=ports, quant=quant,
            execution=replace(node.execution, lowering=low, kernels=kdecl),
            capture=capture if capture.present else node.capture,
        )
        return


def _use_kda_mixed_projection(
    rctx: ReplicaBuildContext, plan: LayerPlan, dims: _LinearLayerDims,
    q_q: _LinearQuantPlan, k_q: _LinearQuantPlan, v_q: _LinearQuantPlan,
    b_q: _LinearQuantPlan, fa_q: _LinearQuantPlan, fb_q: _LinearQuantPlan, g_q: _LinearQuantPlan,
) -> bool:
    """Return True when KDA activates dual-stream quantized QKV + dense BF16 BFG overlap."""
    if not plan.packed_input_projection or plan.gate_rank > 0:
        return False
    if rctx.act_dtype is not DTypeCode.BF16:
        return False
    if dims.local_k_heads != dims.local_v_heads or dims.dk != dims.dv:
        return False
    if rctx.bundle.case.runtime.stack_impl.strip().lower() in {"raw_eager", "raw-eager"}:
        return False
    if not (q_q == k_q == v_q and q_q.act_quant_kind != "none"):
        return False
    return all(q.act_quant_kind == "none" for q in (b_q, fa_q, fb_q, g_q))


@dataclass(frozen=True, slots=True)
class _KdaPackedPatch:
    op_id: str
    linear_role: str
    slices: tuple[PackedProjectionSlice, ...] = ()
    control_edge_preds: tuple[str, ...] = ()
    projection_schedule: Literal["", "quant_parallel_bfg_then_qkv_parallel_beta", "serial", "parallel", "fused"] = ""


@dataclass(frozen=True, slots=True)
class _KdaAffineViewPatch:
    op_id: str
    accepts_strided: bool = False
    materialize_as_strided: bool = False
    stream: str = ""
    control_deps: tuple[str, ...] = ()


def _patch_kda_packed_nodes(
    nodes: list[LogicalOpNode], patches: list[_KdaPackedPatch], capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    by_id = {p.op_id: p for p in patches}
    for idx, node in enumerate(nodes):
        if (spec := by_id.get(node.op_id)) is None:
            continue
        ports = node.ports
        if spec.slices:
            ports = replace(ports, packed_projection_slices=spec.slices)
        if spec.control_edge_preds:
            existing_ce = ports.control_edges.value_or(())
            added = tuple(ControlEdgeRecord(NodeId(dep)) for dep in spec.control_edge_preds)
            ports = replace(ports, control_edges=Slot.of((*existing_ce, *added)))
        ex = node.execution
        if spec.projection_schedule:
            kdecl = ex.kernels.value if ex.kernels.present else KernelExecutionDeclarations()
            ex = replace(ex, kernels=Slot.of(replace(kdecl, projection_schedule=Slot.of(spec.projection_schedule))))
        new_node = replace(
            node, ports=ports, execution=ex,
            logical_attrs=replace(node.logical_attrs, linear_role=Slot.of(OpFamilyId(spec.linear_role))),
            capture=capture if capture.present else node.capture,
        )
        if spec.control_edge_preds:
            new_node = replace(new_node, control_deps=_dedup_tuple((*new_node.control_deps, *spec.control_edge_preds)))
        nodes[idx] = new_node


def _patch_kda_affine_views(
    nodes: list[LogicalOpNode], patches: list[_KdaAffineViewPatch], capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    by_id = {p.op_id: p for p in patches}
    for idx, node in enumerate(nodes):
        if (spec := by_id.get(node.op_id)) is None:
            continue
        reals = tuple(
            replace(r, accepts_strided=spec.accepts_strided, materialize_as_strided=spec.materialize_as_strided)
            for r in node.ports.affine_realizations
        )
        new_ctrl = _dedup_tuple((*node.control_deps, *spec.control_deps)) if spec.control_deps else node.control_deps
        nodes[idx] = replace(
            node, ports=replace(node.ports, affine_realizations=reals),
            stream=spec.stream or node.stream, control_deps=new_ctrl,
            capture=capture if capture.present else node.capture,
        )


def _patch_kda_beta_sigmoid(
    nodes: list[LogicalOpNode], op_id: str, beta_src: TensorValue, *,
    is_slice: bool, stream: str, control_deps: tuple[str, ...], capture: Slot[PhysicalCaptureDeclaration],
) -> None:
    src_map = Slot.of(bit_affine_index_map(beta_src.layout, beta_src.dtype)) if is_slice and beta_src.layout.elements > 0 else EMPTY_SLOT
    in_port = str(beta_src.output) if beta_src.producer else "output"
    real = AffinePortRealization(
        port_name=in_port, source=src_map, required_dtype=DTypeCode.FP32, accepts_strided=False,
    )
    fp32 = Slot.of(DTypeCode.FP32)
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        fp32_bytes = int(round(beta_src.layout.elements * dtype_bytes(DTypeCode.FP32.value)))
        sem = node.semantics
        if sem.present and isinstance(vsem := sem.value, VectorSemantics) and vsem.inputs:
            p0_name, p0_c = vsem.inputs[0]
            new_p0 = replace(p0_c, dtype=DTypeCode.FP32, payload_bytes=fp32_bytes, physical_bytes=fp32_bytes)
            sem = Slot.of(replace(vsem, inputs=((p0_name, new_p0), *vsem.inputs[1:])))
        new_ctrl = _dedup_tuple((*node.control_deps, *control_deps)) if control_deps else node.control_deps
        nodes[idx] = replace(
            node,
            ports=replace(node.ports, affine_realizations=(real,)),
            quant=OpQuantContract(input_format=fp32, output_format=fp32),
            semantics=sem, stream=stream or node.stream, control_deps=new_ctrl,
            capture=capture if capture.present else node.capture,
        )
        return


def _emit_kda_beta_sigmoid(
    builder: LogicalGraphBuilder, beta_src: TensorValue, *,
    stream: str, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    in_port = PortName(str(beta_src.output) if beta_src.producer else "output")
    return builder.vector_ssa(
        terms=(VectorTermBinding("beta", "unary", "sigmoid", (in_port.value,), beta_src.layout.shape, DTypeCode.FP32),),
        inputs=((in_port, beta_src),), family=make_op_family("sigmoid"),
        accepts_strided=True, stream=stream, name="linear_beta_sigmoid", capture=capture,
    )


def build_gdn_attention_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Build one canonical Gated DeltaNet (stock GDN & hybrid GDN) layer."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    dims = _resolve_linear_dims(ctx, default_heads=16, include_pcp=False)
    cap_decl = build_capture_declaration(rctx.step, dims.tokens, ctx.layer_idx)
    builder = _new_layer_builder(ctx)

    normed, norm_ctx = _emit_linear_pre_norm(builder, ctx, hidden_in, dims, explain)
    quant_op_ids: list[str] = []
    matrix_quants: dict[str, tuple[_LinearQuantPlan, int, int]] = {}
    gdn_view_patches: list[_KdaAffineViewPatch] = []
    qkvz_q = _resolve_linear_quant(rctx, plan, "gdn.qkvz")
    ba_q = _resolve_linear_quant(rctx, plan, "gdn.beta_alpha")
    o_q = _resolve_linear_quant(rctx, plan, "gdn.o")
    gdn_qkvz = _emit_quant_matmul(builder, normed, weight_shape=(dims.qkv_width + dims.v_width, dims.hidden), qplan=qkvz_q, output_dtype=rctx.act_dtype, name="gdn_qkvz", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
    gdn_ba = _emit_quant_matmul(builder, normed, weight_shape=(2 * dims.local_v_heads, dims.hidden), qplan=ba_q, output_dtype=rctx.act_dtype, name="gdn_ba", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
    prep_op_id, prep_interleaved, qkv_slice, z_slice, beta_in, alpha_in = _emit_gdn_prepare_split(
        builder, ctx, dims, gdn_qkvz, gdn_ba, cap_decl,
    )

    conv_outs, conv_rollback_id = emit_causal_conv1d(builder, ctx, qkv_slice, channels=dims.local_conv_width, kernel_width=dims.kernel_width, conv_dtype=dims.conv_dtype, capture=cap_decl, verify_rollback=dims.verify_rollback, )
    conv_out = conv_outs[0]
    fused_decode_gdn = not dims.is_prefill and not dims.verify_rollback
    delta_gates: TensorValue | None = None
    g_head_first_patch: tuple[str, TensorLayout] | None = None
    gdn_ctrl_deps: tuple[NodeId, ...] = ()
    fla_call: Slot[NativeCallDeclaration] = EMPTY_SLOT
    if fused_decode_gdn:
        p_sh = (dims.local_v_heads,)
        a_log_v = builder.native_vector((), family=make_op_family("view"), output_dtype=Slot.of(DTypeCode.FP32), native_call=Slot.of(NativeCallDeclaration(outputs=(_tg("gdn_A_log", DTypeCode.FP32, p_sh),))), name="gdn_A_log")[0]
        dt_bias_v = builder.native_vector((), family=make_op_family("view"), output_dtype=Slot.of(DTypeCode.FP32), native_call=Slot.of(NativeCallDeclaration(outputs=(_tg("gdn_dt_bias", DTypeCode.FP32, p_sh),))), name="gdn_dt_bias")[0]
        gdn_ctrl_deps = (NodeId(a_log_v.producer), NodeId(dt_bias_v.producer))
        fla_call = _build_gdn_fla_call(rctx, dims, conv_out, a_log_v.producer, dt_bias_v.producer)
    else:
        delta_gates = builder.recurrent(beta_in, kind="gdn_gating", family=Slot.of(make_op_family("gdn_gating")), extra_inputs=((PortName("alpha"), alpha_in),), output_ports=(PortName("output"),), accepts_strided=True, name="delta_gates", capture=cap_decl)[0]
        if (
            dims.is_prefill
            and not dims.verify_rollback
            and rctx.scenario.hardware.arch_family == "A5"
            and rctx.scenario.parallel.pcp == 1
            and dims.ssm_dtype is DTypeCode.FP32
            and rctx.act_dtype is DTypeCode.BF16
        ):
            g_bns = builder.permute(builder.reshape(delta_gates, (1, dims.tokens, dims.local_v_heads)), (0, 2, 1))
            if not g_bns.layout.is_contiguous:
                g_hf = builder.native_vector(
                    ((PortName("fp32_decay"), g_bns),),
                    family=make_op_family("tensor_copy"),
                    output_dtype=Slot.of(DTypeCode.FP32),
                    output_layout=Slot.of(TensorLayout.contiguous(g_bns.layout.shape)),
                    accepts_strided=True,
                    name="g_head_first",
                    capture=cap_decl,
                )[0]
                g_head_first_patch = (g_hf.producer, g_bns.layout)
                gdn_ctrl_deps = (*gdn_ctrl_deps, NodeId(g_hf.producer))

    ssm_state_id, ssm_pool, ssm_geom = _declare_ssm_state(builder, ctx, dims)
    gdn_params = GdnParams(
        hq=dims.local_k_heads, hk=dims.local_k_heads, hv=dims.local_v_heads,
        dk=dims.dk, dv=dims.dv, chunk_size=_GDN_DEFAULT_CHUNK, bt=_GDN_DEFAULT_CHUNK,
        use_initial_state=(not dims.is_prefill) or any(c > 0 for c in rctx.context_lens),
        output_final_state=True, qkvz_ba_reshape=(plan.gdn_layout == "interleaved"),
    )
    q_input, k_input, v_input = _split_conv_qkv_views(builder, conv_out, dims, "gdn", gdn_view_patches)
    gdn_extra = ((PortName("q"), q_input), (PortName("k"), k_input), (PortName("beta"), beta_in if fused_decode_gdn else (delta_gates if delta_gates is not None else beta_in)))
    decomposed_a3_prefill = (dims.is_prefill and rctx.scenario.hardware.arch_family == "A3" and dims.ssm_dtype is DTypeCode.FP32 )
    prefill_chunks = sum(ceil(q / _GDN_DEFAULT_CHUNK) for q in rctx.q_lens) if dims.is_prefill else 0

    if dims.verify_rollback:
        gdn_out = emit_recurrent_with_verify_transaction(builder, ctx, v_input, ssm_state_id=ssm_state_id, ssm_pool_id=ssm_pool, gdn_params=gdn_params, state_dtype=dims.ssm_dtype, extra_inputs=gdn_extra, explain=explain, )
    elif decomposed_a3_prefill:
        assert delta_gates is not None
        gdn_out, prefill_chunks = _emit_gdn_a3_chunked_prefill(builder, ctx, dims, q_input, k_input, v_input, delta_gates, ssm_state_id=ssm_state_id, ssm_pool=ssm_pool, ssm_geom=ssm_geom, gdn_params=gdn_params, capture=cap_decl, )
    else:
        ssm_alias = builder.advance_state_alias(ssm_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(ssm_pool), )
        gdn_variant: Literal["gdn_prefill_chunk64", "gdn_decode"] = ("gdn_prefill_chunk64" if dims.is_prefill else "gdn_decode" )
        fused_norm = dims.tokens * 2 * (dims.v_width if fla_call.present else dims.q_width) * _GDN_L2_NORM_OPS if gdn_variant == "gdn_decode" else 0
        fused_gate = int(sum(gdn_gate_work(dims.tokens * dims.local_v_heads, "bf16", "bf16", "bf16"))) if gdn_variant == "gdn_decode" else 0
        gdn_spec = RecurrentKernelSpec(
            variant=gdn_variant, lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=dims.ssm_dtype,
            has_initial_state=tuple((not dims.is_prefill) or (c > 0) for c in rctx.context_lens),
            gdn=Slot.of(gdn_params), fused_qk_l2norm_ops=fused_norm, fused_gdn_gate_ops=fused_gate,
            gdn_launch_lengths=rctx.q_lens if fla_call.present else (),
        )
        gdn_out = builder.recurrent(
            v_input, kind="linear_attention", recurrent_spec=Slot.of(gdn_spec),
            family=Slot.of(make_op_family("gdn")), extra_inputs=gdn_extra,
            output_ports=(PortName("out"),) if fla_call.present else (PortName("output"),),
            native_call=fla_call,
            port_geometries=(PortFourLayerGeometry(PortName("ssm_state"), "inout", ssm_geom),),
            state_aliases=(ssm_alias,), control_deps=gdn_ctrl_deps, accepts_strided=True, name="gdn", capture=cap_decl,
        )[0]

    attn_final = _emit_gated_output_projection(builder, ctx, dims, gdn_out, z_slice, gate_port="z", norm_abi=_GDN_GATED_NORM_ABI, out_proj_name="gdn_o", capture=cap_decl, out_qplan=o_q, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)

    nodes = list(builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx))
    if norm_ctx is not None:
        apply_norm_patches(nodes, norm_ctx)
    _patch_linear_quant_nodes(nodes, quant_op_ids, matrix_quants, rctx.act_dtype, cap_decl)
    _patch_kda_affine_views(nodes, gdn_view_patches, cap_decl)
    _normalize_matmul_affine_ports(nodes)
    if prep_op_id is not None:
        _patch_gdn_prepare_node(nodes, prep_op_id, dims, rctx.act_dtype, interleaved=prep_interleaved, capture=cap_decl)
    if fused_decode_gdn:
        _patch_gdn_decode_param_views(nodes, ctx.prefix)
    else:
        _patch_gdn_gating_node(nodes, f"{ctx.prefix}.delta_gates", dims, rctx.act_dtype, cap_decl)
        if g_head_first_patch is not None:
            _patch_gdn_head_first_node(nodes, g_head_first_patch[0], g_head_first_patch[1], f"{ctx.prefix}.delta_gates", cap_decl)
    _patch_gated_output_norm_node(nodes, f"{ctx.prefix}.linear_output_norm_gate", recurrent_kind="gdn", dv=dims.dv, eps=rctx.model.norm_eps, norm_abi=_GDN_GATED_NORM_ABI, capture=cap_decl)
    mark_structural_control_nodes_zero_kernel(nodes)
    for op_name, role_name in (("gdn_qkvz", "gdn.qkvz"), ("gdn_ba", "gdn.beta_alpha"), ("gdn_o", "gdn.o")):
        patch_node_in_list(nodes, f"{ctx.prefix}.{op_name}", linear_role=Slot.of(OpFamilyId(role_name)), capture=cap_decl)
    _patch_short_conv_node(nodes, ctx, dims, cap_decl)
    if dims.verify_rollback and conv_rollback_id is not None:
        _patch_recurrent_contracts(nodes, f"{ctx.prefix}.ssm_tx_begin", extra_control_deps=(conv_rollback_id.value,))
    gdn_native_kind = (
        Slot.of(SymbolName(_GDN_CHUNK_H_ABI)) if decomposed_a3_prefill
        else Slot.of(SymbolName(cann_symbols.RecurrentGatedDeltaRuleV2)) if fla_call.present
        else EMPTY_SLOT
    )
    _patch_recurrent_contracts(
        nodes, f"{ctx.prefix}.gdn", recurrent_kind="gdn", state_obligation_planes=("ssm",),
        state_dtype=Slot.of(dims.ssm_dtype), heads=Slot.of(dims.local_v_heads), key_heads=Slot.of(dims.local_k_heads),
        dk=Slot.of(dims.dk), dv=Slot.of(dims.dv),
        chunk=Slot.of(_GDN_DEFAULT_CHUNK) if dims.is_prefill else EMPTY_SLOT,
        chunks=Slot.of(prefill_chunks) if dims.is_prefill else EMPTY_SLOT,
        lengths=rctx.q_lens, packed_gdn_prefill=dims.is_prefill and not decomposed_a3_prefill,
        packed_gdn_decode=fla_call.present, fla_call=fla_call, native_kind=gdn_native_kind,
        extra_port_geometries=((PortFourLayerGeometry(PortName("ssm_state"), "inout", ssm_geom),) if dims.verify_rollback else () ),
        capture=cap_decl,
    )
    if decomposed_a3_prefill:
        for stage_name, sym in (("chunk_products", _GDN_CHUNK_KKT_ABI), ("triangular_solve", _GDN_SOLVE_TRIL_ABI), ("wy_transform", _GDN_WY_ABI), ("gdn_output", _GDN_CHUNK_O_ABI), ):
            _patch_recurrent_contracts(
                nodes, f"{ctx.prefix}.{stage_name}", recurrent_kind="gdn", state_dtype=Slot.of(dims.ssm_dtype),
                heads=Slot.of(dims.local_v_heads), key_heads=Slot.of(dims.local_k_heads),
                dk=Slot.of(dims.dk), dv=Slot.of(dims.dv), chunk=Slot.of(_GDN_DEFAULT_CHUNK),
                chunks=Slot.of(prefill_chunks), lengths=rctx.q_lens,
                native_kind=Slot.of(SymbolName(sym)), capture=cap_decl,
            )

    _record_linear_explain(
        explain, ctx, op_id=f"{ctx.prefix}.gdn",
        label=f"L{ctx.layer_idx} GDN {'prefill chunk' if dims.is_prefill else 'recurrent'} scan",
        attrs=(
            ("mechanism", "gdn"), ("gdn_layout", plan.gdn_layout), ("local_k_heads", str(dims.local_k_heads)),
            ("local_v_heads", str(dims.local_v_heads)), ("pool_slots", str(dims.pool_slots)),
            ("active_seqs", str(dims.active_seqs)), ("verify_rollback", str(dims.verify_rollback)),
        ),
        mechanism="gdn",
    )
    return tuple(nodes), attn_final


def build_kda_attention_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Build one canonical Kimi Delta Attention (KDA) layer with independent state geometry."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    dims = _resolve_linear_dims(ctx, default_heads=32, include_pcp=True)
    decay_width = dims.local_v_heads * dims.dk
    cap_decl = build_capture_declaration(rctx.step, dims.tokens, ctx.layer_idx)
    builder = _new_layer_builder(ctx)

    normed, norm_ctx = _emit_linear_pre_norm(builder, ctx, hidden_in, dims, explain)
    quant_op_ids: list[str] = []
    matrix_quants: dict[str, tuple[_LinearQuantPlan, int, int]] = {}
    packed_patches: list[_KdaPackedPatch] = []
    affine_view_patches: list[_KdaAffineViewPatch] = []
    beta_sig_patch: tuple[TensorValue, bool, str, tuple[str, ...]] | None = None

    q_q = _resolve_linear_quant(rctx, plan, "kda.q")
    k_q = _resolve_linear_quant(rctx, plan, "kda.k")
    v_q = _resolve_linear_quant(rctx, plan, "kda.v")
    b_q = _resolve_linear_quant(rctx, plan, "kda.b")
    fa_q = _resolve_linear_quant(rctx, plan, "kda.f_a")
    fb_q = _resolve_linear_quant(rctx, plan, "kda.f_b")
    gate_role_key = "g_a" if plan.gate_rank > 0 else "g"
    gate_width = plan.gate_rank if plan.gate_rank > 0 else dims.v_width
    g_q = _resolve_linear_quant(rctx, plan, f"kda.{gate_role_key}")
    recover_ssm_verify = (
        (not dims.is_prefill)
        and rctx.scenario.speculation.recover_ssm
        and any(v.verify_query_len > 1 for v in rctx.views)
    )
    use_beta_sigmoid = plan.kda_beta_in_kernel or dims.verify_rollback or recover_ssm_verify
    mixed_kda = _use_kda_mixed_projection(rctx, plan, dims, q_q, k_q, v_q, b_q, fa_q, fb_q, g_q)
    accepts_strided_mm = rctx.scenario.hardware.arch_family == "A5"

    if mixed_kda:
        bfg_width = dims.local_v_heads + decay_width + dims.v_width
        bfg_out = builder.matmul(
            normed, weight_shape=(bfg_width, dims.hidden), transpose_b=True,
            name="linear_bfg", stream="kda_bfg", capture=cap_decl,
        )
        bfg_slices = (
            PackedProjectionSlice(PortName("b"), IntSpan(0, dims.tokens), IntSpan(0, dims.local_v_heads)),
            PackedProjectionSlice(PortName("f"), IntSpan(0, dims.tokens), IntSpan(dims.local_v_heads, dims.local_v_heads + decay_width)),
            PackedProjectionSlice(PortName("g"), IntSpan(0, dims.tokens), IntSpan(dims.local_v_heads + decay_width, bfg_width)),
        )
        packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.linear_bfg", "kda.b", slices=bfg_slices))

        packed_qkv = _emit_quant_matmul(
            builder, normed, weight_shape=(dims.local_conv_width, dims.hidden), qplan=q_q,
            output_dtype=rctx.act_dtype, name="linear_qkv", prefix=ctx.prefix, capture=cap_decl,
            quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
            control_deps=(NodeId(bfg_out.producer),), quant_name="linear_qkv.quantize",
        )
        qkv_quant_id = f"{ctx.prefix}.linear_qkv.quantize"
        qkv_slices = (
            PackedProjectionSlice(PortName("q"), IntSpan(0, dims.tokens), IntSpan(0, dims.q_width)),
            PackedProjectionSlice(PortName("k"), IntSpan(0, dims.tokens), IntSpan(dims.q_width, dims.q_width + dims.k_width)),
            PackedProjectionSlice(PortName("v"), IntSpan(0, dims.tokens), IntSpan(dims.q_width + dims.k_width, dims.local_conv_width)),
        )
        packed_patches.append(_KdaPackedPatch(
            f"{ctx.prefix}.linear_qkv", "kda.q", slices=qkv_slices,
            control_edge_preds=(bfg_out.producer,),
            projection_schedule="quant_parallel_bfg_then_qkv_parallel_beta",
        ))

        b_view = builder.narrow(bfg_out, axis=1, start=0, length=dims.local_v_heads)
        if not use_beta_sigmoid:
            beta_ready = _emit_kda_beta_sigmoid(builder, b_view, stream="kda_bfg", capture=cap_decl)
            beta_sig_patch = (b_view, True, "kda_bfg", (qkv_quant_id,))
        else:
            beta_ready = b_view

        f_view = builder.narrow(bfg_out, axis=1, start=dims.local_v_heads, length=decay_width)
        f_4d = builder.reshape(f_view, (1, dims.tokens, dims.local_v_heads, dims.dk))
        decay_ready = builder.materialize_view(f_4d, name="kda_decay_contiguous")
        decay_ctrls = (beta_ready.producer, qkv_quant_id) if not use_beta_sigmoid else (qkv_quant_id,)
        affine_view_patches.append(_KdaAffineViewPatch(
            decay_ready.producer, accepts_strided=False, materialize_as_strided=True,
            stream="kda_bfg", control_deps=decay_ctrls,
        ))
        kda_gate = builder.narrow(bfg_out, axis=1, start=dims.local_v_heads + decay_width, length=dims.v_width)

        conv_outs, conv_rollback_id = emit_causal_conv1d(
            builder, ctx, packed_qkv, channels=dims.local_conv_width, kernel_width=dims.kernel_width,
            conv_dtype=dims.conv_dtype, capture=cap_decl, verify_rollback=dims.verify_rollback,
        )
        q_conv, k_conv, v_conv = _split_conv_qkv_views(builder, conv_outs[0], dims, "kda", affine_view_patches)
        gate_dep = decay_ready
    elif plan.packed_input_projection:
        role_specs: tuple[tuple[str, str, int, str, _LinearQuantPlan], ...] = (
            ("q", "kda_q", dims.q_width, "kda.q", q_q),
            ("k", "kda_k", dims.k_width, "kda.k", k_q),
            ("v", "kda_v", dims.v_width, "kda.v", v_q),
            ("b", "kda_b", dims.local_v_heads, "kda.b", b_q),
            ("f_a", "kda_f_a", dims.dk, "kda.f_a", fa_q),
            (gate_role_key, "kda_g_a" if plan.gate_rank > 0 else "kda_g", gate_width, f"kda.{gate_role_key}", g_q),
        )
        group_order: list[_LinearQuantPlan] = []
        group_map: dict[_LinearQuantPlan, list[tuple[str, str, int, str, _LinearQuantPlan]]] = {}
        for item in role_specs:
            if item[4] not in group_map:
                group_map[item[4]] = []
                group_order.append(item[4])
            group_map[item[4]].append(item)

        role_views: dict[str, tuple[TensorValue, bool]] = {}
        qkv_packed_src: TensorValue | None = None
        for grp_q in group_order:
            grp = group_map[grp_q]
            if len(grp) == 1:
                r_key, op_stem, width, cat, r_q = grp[0]
                out_v = _emit_quant_matmul(
                    builder, normed, weight_shape=(width, dims.hidden), qplan=r_q,
                    output_dtype=rctx.act_dtype, name=op_stem, prefix=ctx.prefix, capture=cap_decl,
                    quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
                )
                packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.{op_stem}", cat))
                role_views[r_key] = (out_v, False)
            else:
                grp_keys = tuple(it[0] for it in grp)
                if len(group_order) == 1:
                    pack_name = "linear_qkvbfg_a"
                elif grp_keys == ("q", "k", "v"):
                    pack_name = "linear_qkv"
                else:
                    pack_name = "linear_qkvbfg_a." + "".join(grp_keys)
                total_w = sum(it[2] for it in grp)
                pack_out = _emit_quant_matmul(
                    builder, normed, weight_shape=(total_w, dims.hidden), qplan=grp_q,
                    output_dtype=rctx.act_dtype, name=pack_name, prefix=ctx.prefix, capture=cap_decl,
                    quant_op_ids=quant_op_ids, matrix_quants=matrix_quants,
                )
                slices_list: list[PackedProjectionSlice] = []
                col_off = 0
                for r_key, _, width, _, _ in grp:
                    slices_list.append(PackedProjectionSlice(PortName(r_key), IntSpan(0, dims.tokens), IntSpan(col_off, col_off + width)))
                    role_views[r_key] = (builder.narrow(pack_out, axis=1, start=col_off, length=width), True)
                    col_off += width
                packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.{pack_name}", grp[0][3], slices=tuple(slices_list)))
                if grp_keys[:3] == ("q", "k", "v"):
                    qkv_packed_src = pack_out if total_w == dims.local_conv_width else builder.narrow(pack_out, axis=1, start=0, length=dims.local_conv_width)

        g_in, g_is_slice = role_views[gate_role_key]
        if plan.gate_rank > 0:
            if g_is_slice:
                g_in = builder.materialize_view(g_in, name="kda_gate_a_slice")
                affine_view_patches.append(_KdaAffineViewPatch(g_in.producer, accepts_strided=accepts_strided_mm))
            kda_gate = _emit_quant_matmul(
                builder, g_in, weight_shape=(dims.v_width, plan.gate_rank),
                qplan=_resolve_linear_quant(rctx, plan, "kda.g_b"), output_dtype=rctx.act_dtype,
                name="kda_g_b", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids,
                matrix_quants=matrix_quants, accepts_strided=accepts_strided_mm,
            )
            packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.kda_g_b", "kda.g_b"))
        else:
            if g_is_slice:
                g_in = builder.materialize_view(g_in, name="kda_output_gate_slice")
                affine_view_patches.append(_KdaAffineViewPatch(g_in.producer, accepts_strided=False, materialize_as_strided=True))
            kda_gate = g_in

        fa_in, fa_is_slice = role_views["f_a"]
        if fa_is_slice:
            fa_in = builder.materialize_view(fa_in, name="kda_decay_a_slice")
            affine_view_patches.append(_KdaAffineViewPatch(fa_in.producer, accepts_strided=accepts_strided_mm))
        kda_f_b = _emit_quant_matmul(
            builder, fa_in, weight_shape=(decay_width, dims.dk), qplan=fb_q,
            output_dtype=rctx.act_dtype, name="kda_f_b", prefix=ctx.prefix, capture=cap_decl,
            quant_op_ids=quant_op_ids, matrix_quants=matrix_quants, accepts_strided=accepts_strided_mm,
        )
        packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.kda_f_b", "kda.f_b"))

        qkv_in: TensorValue | None = None
        if qkv_packed_src is not None:
            if qkv_packed_src.layout.storage_shape != qkv_packed_src.layout.shape:
                qkv_in = builder.materialize_view(qkv_packed_src, name="kda_qkv_slice")
                affine_view_patches.append(_KdaAffineViewPatch(qkv_in.producer, accepts_strided=False))
            else:
                qkv_in = qkv_packed_src

        b_in, b_is_slice = role_views["b"]
        if not use_beta_sigmoid:
            beta_ready = _emit_kda_beta_sigmoid(builder, b_in, stream="", capture=cap_decl)
            beta_sig_patch = (b_in, b_is_slice, "", ())
        elif not dims.is_prefill and not dims.verify_rollback and b_is_slice:
            beta_ready = builder.materialize_view(b_in, name="kda_beta_slice")
            affine_view_patches.append(_KdaAffineViewPatch(beta_ready.producer, accepts_strided=False))
        else:
            beta_ready = b_in

        if qkv_in is not None:
            conv_outs, conv_rollback_id = emit_causal_conv1d(
                builder, ctx, qkv_in, channels=dims.local_conv_width, kernel_width=dims.kernel_width,
                conv_dtype=dims.conv_dtype, capture=cap_decl, verify_rollback=dims.verify_rollback,
            )
            q_conv, k_conv, v_conv = _split_conv_qkv_views(builder, conv_outs[0], dims, "kda", affine_view_patches)
        else:
            q_in, k_in, v_in = role_views["q"][0], role_views["k"][0], role_views["v"][0]
            conv_outs, conv_rollback_id = emit_causal_conv1d(
                builder, ctx, q_in, channels=dims.local_conv_width, kernel_width=dims.kernel_width,
                conv_dtype=dims.conv_dtype, capture=cap_decl, verify_rollback=dims.verify_rollback,
                extra_inputs=((PortName("k"), k_in), (PortName("v"), v_in)),
                extra_outputs=(_tg("k_conv", rctx.act_dtype, (dims.tokens, dims.k_width)), _tg("v_conv", rctx.act_dtype, (dims.tokens, dims.v_width))),
            )
            q_conv, k_conv, v_conv = conv_outs
        gate_dep = kda_f_b
    else:
        q_proj = _emit_quant_matmul(builder, normed, weight_shape=(dims.q_width, dims.hidden), qplan=q_q, output_dtype=rctx.act_dtype, name="kda_q", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        k_proj = _emit_quant_matmul(builder, normed, weight_shape=(dims.k_width, dims.hidden), qplan=k_q, output_dtype=rctx.act_dtype, name="kda_k", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        v_proj = _emit_quant_matmul(builder, normed, weight_shape=(dims.v_width, dims.hidden), qplan=v_q, output_dtype=rctx.act_dtype, name="kda_v", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        conv_outs, conv_rollback_id = emit_causal_conv1d(
            builder, ctx, q_proj, channels=dims.local_conv_width, kernel_width=dims.kernel_width,
            conv_dtype=dims.conv_dtype, capture=cap_decl, verify_rollback=dims.verify_rollback,
            extra_inputs=((PortName("k"), k_proj), (PortName("v"), v_proj)),
            extra_outputs=(_tg("k_conv", rctx.act_dtype, (dims.tokens, dims.k_width)), _tg("v_conv", rctx.act_dtype, (dims.tokens, dims.v_width))),
        )
        q_conv, k_conv, v_conv = conv_outs
        kda_b = _emit_quant_matmul(builder, normed, weight_shape=(dims.local_v_heads, dims.hidden), qplan=b_q, output_dtype=rctx.act_dtype, name="kda_b", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        kda_f_a = _emit_quant_matmul(builder, normed, weight_shape=(dims.dk, dims.hidden), qplan=fa_q, output_dtype=rctx.act_dtype, name="kda_f_a", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        kda_f_b = _emit_quant_matmul(builder, kda_f_a, weight_shape=(decay_width, dims.dk), qplan=fb_q, output_dtype=rctx.act_dtype, name="kda_f_b", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
        for op_name, role_name in (("kda_q", "kda.q"), ("kda_k", "kda.k"), ("kda_v", "kda.v"), ("kda_b", "kda.b"), ("kda_f_a", "kda.f_a"), ("kda_f_b", "kda.f_b")):
            packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.{op_name}", role_name))
        if plan.gate_rank > 0:
            kda_g_a = _emit_quant_matmul(builder, normed, weight_shape=(plan.gate_rank, dims.hidden), qplan=g_q, output_dtype=rctx.act_dtype, name="kda_g_a", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
            kda_gate = _emit_quant_matmul(builder, kda_g_a, weight_shape=(dims.v_width, plan.gate_rank), qplan=_resolve_linear_quant(rctx, plan, "kda.g_b"), output_dtype=rctx.act_dtype, name="kda_g_b", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
            packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.kda_g_a", "kda.g_a"))
            packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.kda_g_b", "kda.g_b"))
        else:
            kda_gate = _emit_quant_matmul(builder, normed, weight_shape=(dims.v_width, dims.hidden), qplan=g_q, output_dtype=rctx.act_dtype, name="kda_g", prefix=ctx.prefix, capture=cap_decl, quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
            packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.kda_g", "kda.g"))
        if not use_beta_sigmoid:
            beta_ready = _emit_kda_beta_sigmoid(builder, kda_b, stream="", capture=cap_decl)
            beta_sig_patch = (kda_b, False, "", ())
        else:
            beta_ready = kda_b
        gate_dep = kda_f_b

    if dims.is_prefill and not mixed_kda:
        gate_dep = builder.vector_ssa(terms=(VectorTermBinding("decay", "unary", "sigmoid", ("f",), gate_dep.layout.shape, gate_dep.dtype),), inputs=((PortName("f"), gate_dep),), family=make_op_family("sigmoid"), name="delta_gates", capture=cap_decl, )

    ssm_state_id, ssm_pool, ssm_geom = _declare_ssm_state(builder, ctx, dims)
    kda_params = KdaParams(
        heads=dims.local_v_heads, key_heads=dims.local_k_heads, dk=dims.dk, dv=dims.dv,
        chunk_size=_KDA_DEFAULT_CHUNK, caller_variant="generic", safe_gate=plan.kda_gate_lower_bound.present,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid=use_beta_sigmoid,
        has_a_log=True, has_dt_bias=True,
        has_initial_state=(not dims.is_prefill) or any(c > 0 for c in rctx.context_lens),
        inplace_final_state=not dims.verify_rollback, state_v_first=True, gate_dtype=DTypeCode.FP32,
        beta_dtype=rctx.act_dtype if use_beta_sigmoid else DTypeCode.FP32,
    )
    scan_ctrl_deps: list[NodeId] = [NodeId(beta_ready.producer), NodeId(gate_dep.producer)]
    if conv_rollback_id is not None:
        scan_ctrl_deps.append(conv_rollback_id)

    if dims.verify_rollback:
        kda_out_3d = _emit_kda_verify_transaction(
            builder, ctx, dims, q_conv, k_conv, v_conv,
            ssm_state_id=ssm_state_id, ssm_pool_id=ssm_pool, ssm_geom=ssm_geom,
            kda_params=kda_params, extra_control_deps=tuple(scan_ctrl_deps), capture=cap_decl, explain=explain,
        )
    else:
        ssm_alias = builder.advance_state_alias(ssm_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(ssm_pool), )
        kda_variant: Literal["kda_chunk_prefill", "kda_recurrent_decode"] = ("kda_chunk_prefill" if dims.is_prefill else "kda_recurrent_decode" )
        kda_abi_id = _KDA_PREFILL_ABI if dims.is_prefill else _KDA_DECODE_ABI
        kda_spec = RecurrentKernelSpec(variant=kda_variant, lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=dims.ssm_dtype, has_initial_state=tuple((not dims.is_prefill) or (c > 0) for c in rctx.context_lens), kda=Slot.of(kda_params), )
        kda_out_3d = builder.recurrent(
            q_conv, kind="recurrent_scan", recurrent_spec=Slot.of(kda_spec),
            family=Slot.of(make_op_family("kda")), extra_inputs=((PortName("k"), k_conv), (PortName("v"), v_conv)),
            native_call=Slot.of(NativeCallDeclaration(
                abi_id=Slot.of(kda_abi_id),
                inputs=(_tg("q", rctx.act_dtype, (dims.tokens, dims.local_k_heads, dims.dk)), _tg("k", rctx.act_dtype, (dims.tokens, dims.local_k_heads, dims.dk)), _tg("v", rctx.act_dtype, (dims.tokens, dims.local_v_heads, dims.dv)), ),
                outputs=(_tg("out", rctx.act_dtype, (dims.tokens, dims.local_v_heads, dims.dv)),),
                native_kinds=(kda_abi_id,),
            )),
            port_geometries=(PortFourLayerGeometry(PortName("ssm_state"), "inout", ssm_geom),),
            state_aliases=(ssm_alias,), control_deps=tuple(scan_ctrl_deps),
            accepts_strided=True, name="recurrent_scan0", capture=cap_decl,
        )[0]

    emit_writeback = bool(plan.kda_output_writeback and not dims.is_prefill and not dims.verify_rollback and all(q == 1 for q in rctx.q_lens))
    kda_wb_id: str | None = None
    if emit_writeback:
        out_3d_sh, ends_sh = (dims.tokens, dims.local_v_heads, dims.dv), (len(rctx.views) + 1,)
        wb_call = NativeCallDeclaration(
            abi_id=Slot.of(_KDA_WRITE_OUTPUT_ABI), native_kinds=(_KDA_WRITE_OUTPUT_ABI,),
            inputs=(TensorGeometry(PortName("source"), Slot.of(DTypeCode.BF16), Slot.of(out_3d_sh), producer=Slot.of(NodeId(kda_out_3d.producer))), TensorGeometry(PortName("query_ends"), Slot.of(DTypeCode.INT32), Slot.of(ends_sh)), ),
            outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(out_3d_sh)),),
        )
        kda_out_3d = builder.native_vector(((PortName("source"), kda_out_3d),), family=make_op_family("elementwise"), output_dtype=Slot.of(DTypeCode.BF16), native_call=Slot.of(wb_call), name="recurrent_write_output", capture=cap_decl, )[0]
        kda_wb_id = kda_out_3d.producer

    attn_final = _emit_gated_output_projection(builder, ctx, dims, kda_out_3d, kda_gate, gate_port="g", norm_abi=_KDA_GATED_NORM_ABI, out_proj_name="kda_o", capture=cap_decl, out_qplan=_resolve_linear_quant(rctx, plan, "kda.o"), quant_op_ids=quant_op_ids, matrix_quants=matrix_quants)
    packed_patches.append(_KdaPackedPatch(f"{ctx.prefix}.kda_o", "kda.o"))

    nodes = list(builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx))
    if norm_ctx is not None:
        apply_norm_patches(nodes, norm_ctx)
    _patch_linear_quant_nodes(nodes, quant_op_ids, matrix_quants, rctx.act_dtype, cap_decl)
    _patch_kda_packed_nodes(nodes, packed_patches, cap_decl)
    _patch_kda_affine_views(nodes, affine_view_patches, cap_decl)
    _normalize_matmul_affine_ports(nodes)
    if beta_sig_patch is not None:
        b_src, b_sl, b_str, b_ctrls = beta_sig_patch
        _patch_kda_beta_sigmoid(
            nodes, f"{ctx.prefix}.linear_beta_sigmoid", b_src,
            is_slice=b_sl, stream=b_str, control_deps=b_ctrls, capture=cap_decl,
        )
    _patch_gated_output_norm_node(nodes, f"{ctx.prefix}.linear_output_norm_gate", recurrent_kind="kda", dv=dims.dv, eps=rctx.model.norm_eps, norm_abi=_KDA_GATED_NORM_ABI, capture=cap_decl)
    if kda_wb_id is not None:
        out_3d_sh, ends_sh = (dims.tokens, dims.local_v_heads, dims.dv), (len(rctx.views) + 1,)
        out_b, ends_b = dims.tokens * dims.local_v_heads * dims.dv * 2, (len(rctx.views) + 1) * 4
        rpp = max(1, _KDA_WRITE_OUTPUT_TILE_BYTES // max(1, dims.local_v_heads * dims.dv * 2))
        src_p = TensorPortContract(port_name="source", dtype=DTypeCode.BF16, storage_format="ND", logical_shape=out_3d_sh, physical_shape=out_3d_sh, payload_bytes=out_b, physical_bytes=out_b)
        end_p = TensorPortContract(port_name="query_ends", dtype=DTypeCode.INT32, storage_format="ND", logical_shape=ends_sh, physical_shape=ends_sh, payload_bytes=ends_b, physical_bytes=ends_b)
        out_p = TensorPortContract(port_name="output", dtype=DTypeCode.BF16, storage_format="ND", logical_shape=out_3d_sh, physical_shape=out_3d_sh, payload_bytes=out_b, physical_bytes=out_b)
        wb_sem = VectorSemantics(
            inputs=((PortName("source"), src_p), (PortName("query_ends"), end_p)),
            terms=(VectorTermBinding("output", "indexed_move", "scatter", ("source", "query_ends"), out_3d_sh, DTypeCode.BF16),),
            outputs=((PortName("output"), out_p),), independent_rows=dims.tokens,
        )
        for idx, node in enumerate(nodes):
            if node.op_id == kda_wb_id:
                wb_in = (TensorGeometry(PortName("source"), Slot.of(DTypeCode.BF16), Slot.of(out_3d_sh), producer=Slot.of(NodeId(node.data_deps[0]))), TensorGeometry(PortName("query_ends"), Slot.of(DTypeCode.INT32), Slot.of(ends_sh)), )
                wb_out = (TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(out_3d_sh)),)
                wb_nc = NativeCallDeclaration(abi_id=Slot.of(_KDA_WRITE_OUTPUT_ABI), native_kinds=(_KDA_WRITE_OUTPUT_ABI,), inputs=wb_in, outputs=wb_out)
                nodes[idx] = replace(
                    node, ports=OpPortContract(tensor_inputs=wb_in, tensor_outputs=wb_out), semantics=Slot.of(wb_sem),
                    execution=OpExecutionContract(
                        lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(_KDA_WRITE_OUTPUT_ABI)), implementation=Slot.of(_KDA_WRITE_OUTPUT_ABI), native_implementation=Slot.of(wb_nc)),
                        kernels=Slot.of(KernelExecutionDeclarations(triton=Slot.of(TritonLaunchDeclaration(rows_per_program=Slot.of(rpp))))),
                    ),
                )
                break
    mark_structural_control_nodes_zero_kernel(nodes)
    _patch_short_conv_node(nodes, ctx, dims, cap_decl)
    _patch_recurrent_contracts(
        nodes, f"{ctx.prefix}.recurrent_scan0", recurrent_kind="kda", state_obligation_planes=("ssm",),
        state_dtype=Slot.of(dims.ssm_dtype), heads=Slot.of(dims.local_v_heads), key_heads=Slot.of(dims.local_k_heads),
        dk=Slot.of(dims.dk), dv=Slot.of(dims.dv),
        chunk=Slot.of(_KDA_DEFAULT_CHUNK) if dims.is_prefill else EMPTY_SLOT,
        chunks=Slot.of(sum(ceil(q / _KDA_DEFAULT_CHUNK) for q in rctx.q_lens)) if dims.is_prefill else EMPTY_SLOT,
        lengths=rctx.q_lens, capture=cap_decl,
    )
    if dims.verify_rollback:
        _patch_recurrent_contracts(
            nodes, f"{ctx.prefix}.recover_ssm", recurrent_kind="kda", state_dtype=Slot.of(dims.ssm_dtype),
            heads=Slot.of(dims.local_v_heads), key_heads=Slot.of(dims.local_k_heads),
            dk=Slot.of(dims.dk), dv=Slot.of(dims.dv), lengths=rctx.q_lens, recover_ssm=True,
            kernel=Slot.of(SymbolName(_KDA_VERIFY_KERNEL)), capture=cap_decl,
        )

    _record_linear_explain(
        explain, ctx, op_id=f"{ctx.prefix}.recurrent_scan0",
        label=f"L{ctx.layer_idx} KDA {'prefill chunk' if dims.is_prefill else 'recurrent'} scan",
        attrs=(
            ("mechanism", "kda"), ("packed_input_projection", str(plan.packed_input_projection)),
            ("mixed_projection", str(mixed_kda)),
            ("gate_rank", str(plan.gate_rank)), ("kda_beta_in_kernel", str(plan.kda_beta_in_kernel)),
            ("local_k_heads", str(dims.local_k_heads)), ("local_v_heads", str(dims.local_v_heads)),
            ("pool_slots", str(dims.pool_slots)), ("active_seqs", str(dims.active_seqs)),
            ("verify_rollback", str(dims.verify_rollback)),
        ),
        mechanism="kda",
    )
    return tuple(nodes), attn_final


def build_linear_attention_layer(
    ctx: LayerBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Dispatch linear/recurrent attention layer construction by structural ``LayerPlan.attention``."""
    if ctx.plan.attention == "kda":
        return build_kda_attention_layer(ctx, hidden_in, explain)
    return build_gdn_attention_layer(ctx, hidden_in, explain)


__all__ = ["build_gdn_attention_layer", "build_kda_attention_layer", "build_linear_attention_layer", "conv_state_four_layer_geometry", "emit_causal_conv1d", "recurrent_state_four_layer_geometry"]
