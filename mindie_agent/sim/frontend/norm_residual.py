# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Normalization, activation quantization and residual boundaries for the L5 frontend.

[Role] Emit typed SSA ``LogicalOpNode`` graphs strictly from structural traits for
  RMSNorm, fused AddRmsNorm/AddRmsNormQuant, Gemma unit-offset norms and external
  ``gamma_shift`` (``GAMMA_SOURCE``), sandwich/QK/V norms, HC, TGR, AttnRes and the FFN residual path.
[Invariants] Strictly L5 (no L6/L7 imports); zero model-name branching (AG014);
  zero hand-emitted Slice/ViewCopy/TensorMove (AG023); zero self-certified obligations.
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends only to caller-owned builder and explain accumulators.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import ceil, prod
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.implementation_evidence import GAMMA_SOURCE
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.graph_rewriter import (
    MlaLayerGeometryHint,
    NormTraitsHint,
    canonicalize_norm_residual_graph_ir,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttnResParams,
    HyperConnKernelSpec,
    MhcParams,
    TextGatedResidualParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpQuantContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeProgramExecution,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    CastConversionSpec,
    NormPointwiseSemantics,
    RoundingMode,
    SaturationMode,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.params import QuantPair
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaNodeContractSpec,
    SsaOpSpec,
    build_affine_realization,
)
from mindie_agent.sim.resolve.contracts import (
    NATIVE_UNIT_OFFSET,
    UnitOffsetNormAction,
    UnitOffsetNormContext,
)
from mindie_agent.sim.resolve.scenario import ResolvedScenario
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    NormalizationFacts,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
    tensor_bytes,
)
from .ffn_moe_comm import LinearQuantPlan, SinglePassFfnEmitter, ffn_quantized_epilogue
from .modes import (
    CompressorKind,
    ExecutionRole,
    FfnBoundaryMode,
    NormAction,
    NormPosition,
    NormScope,
    ResidualKind,
)
from .quantization import DtypeAlias, QuantPreset

NormRole: TypeAlias = Literal[
    "attention", "ffn", "final", "post_attention", "post_ffn", "post_dense",
    "pre_experts", "post_experts", "router", "qk", "v",
]
ResidualMode: TypeAlias = Literal["plain", "hc", "tgr", "attn_res"]
QuantActivationKind: TypeAlias = Literal[
    "none", "static_int8", "dynamic_int8", "dynamic_fp8", "dynamic_mxfp8", "dynamic_mxfp4",
]

_SANDWICH_MIN_NORMS, _MX_GROUP_SIZE, _MX_SCALE_PACK, _FP8_BLOCK_GROUP = 4, 32, 2, 128
_HC_STREAM_BIAS, _HC_TILE_ALIGN, _QK_STAT_COLS = 2, 16, 2
_GEMMA_NORM_SYMBOL = cann_symbols.GemmaRmsNorm.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_ATTN_RES_NATIVE_KIND, _ATTN_RES_ABI_ID, _ATTN_RES_IMPL = "AttnResFwd", "attn_res_fwd", "ascend_attn_res_prefix"
_GEMMA_RMS_SOURCE_CLASS: Slot[op_enums.RmsNormSourceClass] = Slot.of("GemmaRMSNorm")
_STATIC_QUANT_SYMBOL = Slot.of(SymbolName("AscendQuantV2"))
_NORM_OUTPUT = PortName("output")
_ROLE_TO_NORM_STEM: Mapping[NormRole, str] = {
    "attention": "norm1", "ffn": "norm2", "final": "final_norm",
    "post_attention": "post_attn_norm", "post_ffn": "post_ffn_norm",
    "post_dense": "post_dense_norm", "pre_experts": "pre_experts_norm",
    "post_experts": "post_experts_norm", "router": "router_norm",
    "qk": "qk_norm", "v": "v_norm",
}
_ROLE_TO_BLOCK: Mapping[NormRole, str] = {
    "attention": "attention", "post_attention": "attention", "qk": "attention", "v": "attention",
    "ffn": "ffn", "post_ffn": "ffn", "post_dense": "ffn",
    "pre_experts": "ffn", "post_experts": "ffn", "router": "ffn", "final": "final",
}
_ROLE_TO_STRUCTURE_BLOCK: Mapping[str, op_enums.StructureBlock] = {
    "attention": "attention", "post_attention": "attention", "qk": "attention", "v": "attention",
    "ffn": "ffn", "post_ffn": "ffn", "post_dense": "ffn",
    "pre_experts": "ffn", "post_experts": "ffn", "router": "ffn", "final": "head",
}


@dataclass(frozen=True, slots=True)
class QuantActivationPolicy:
    """Explicit activation quantization policy decoupled from checkpoint weight names."""

    kind: QuantActivationKind = "none"
    payload_dtype: DTypeCode = DTypeCode.BF16
    scale_dtype: DTypeCode = DTypeCode.FP32
    group_size: int = 0
    pack: int = 1

    @property
    def enabled(self) -> bool:
        return self.kind != QuantPreset.NONE.value

    @classmethod
    def disabled(cls) -> QuantActivationPolicy: return cls()
    @classmethod
    def static_int8(cls) -> QuantActivationPolicy: return cls("static_int8", DTypeCode.INT8, DTypeCode.FP32, 0, 1)
    @classmethod
    def dynamic_int8(cls) -> QuantActivationPolicy: return cls("dynamic_int8", DTypeCode.INT8, DTypeCode.FP32, 0, 1)
    @classmethod
    def dynamic_fp8(cls, group_size: int = _FP8_BLOCK_GROUP) -> QuantActivationPolicy: return cls("dynamic_fp8", DTypeCode.FP8_E4M3, DTypeCode.FP32, group_size, 1)
    @classmethod
    def dynamic_mxfp8(cls) -> QuantActivationPolicy: return cls("dynamic_mxfp8", DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, _MX_GROUP_SIZE, _MX_SCALE_PACK)
    @classmethod
    def dynamic_mxfp4(cls) -> QuantActivationPolicy: return cls("dynamic_mxfp4", DTypeCode.FP4_E2M1, DTypeCode.FP8_E8M0, _MX_GROUP_SIZE, _MX_SCALE_PACK)


@dataclass(frozen=True, slots=True)
class NormTraits:
    """Orthogonal normalization and residual structure derived from ``LayerPlan`` and ``ModelSpec``."""

    eps: float
    gamma_offset: float
    standalone_gemma_rmsnorm: bool
    has_sandwich_norm: bool
    has_layer_scalar: bool
    has_v_norm: bool
    qk_norm: bool
    qk_norm_full_hidden: bool
    fp32_residual: bool
    residual_mode: ResidualMode
    hc_mult: int
    hc_lowrank: int
    hc_sinkhorn_iters: int
    hc_final_collapse: str
    residual_block_size: int = 0

    @property
    def is_gemma_unit_offset(self) -> bool:
        return self.gamma_offset == 1.0


@dataclass(frozen=True, slots=True)
class HyperConnBranchState:
    """Carried residual-branch handle linking ``HcPre``/``TGR`` pre-mix to ``HcPost``/combine."""

    mode: Literal["hc", "tgr"]
    residual_stream: TensorValue
    aux_handle: TensorValue
    hc_mult: int
    hc_lowrank: int


@dataclass(slots=True)
class NormResidualContext:
    """Mutable builder-scoped context shared across norm, quant, and residual emitters."""

    builder: LogicalGraphBuilder
    layer_ctx: LayerBuildContext
    explain: ExplainAccumulator
    quant_policy: QuantActivationPolicy
    traits: NormTraits
    branch_states: dict[str, HyperConnBranchState] = field(default_factory=dict)
    last_residual: Slot[TensorValue] = EMPTY_SLOT
    last_quant_pair: Slot[QuantPair] = EMPTY_SLOT
    qk_local_stats: Slot[TensorValue] = EMPTY_SLOT
    qk_stats_ready: Slot[TensorValue] = EMPTY_SLOT


def resolve_norm_traits(plan: LayerPlan, model: ModelSpec) -> NormTraits:
    """Derive orthogonal normalization & residual traits without model-name checks (AG014)."""
    nf = NormalizationFacts.from_model(model)
    gamma_offset = 1.0 if plan.norm_unit_offset else nf.weight_offset
    standalone_gemma = nf.standalone_gemma
    has_sandwich = bool(plan.has_sandwich_norm) or nf.norms_per_layer >= _SANDWICH_MIN_NORMS
    hc_mult = max(1, plan.hc_mult) if plan.hyper_connections else 1
    hc_lowrank = plan.hc_lowrank if plan.hyper_connections else 0
    residual_mode: ResidualMode = (
        "tgr" if plan.hyper_connections and hc_lowrank > 0
        else "hc" if plan.hyper_connections and hc_mult > 1
        else "attn_res" if plan.residual_block_size > 0
        else "plain"
    )
    return NormTraits(
        eps=model.norm_eps, gamma_offset=gamma_offset, standalone_gemma_rmsnorm=standalone_gemma,
        has_sandwich_norm=has_sandwich, has_layer_scalar=nf.layer_scalar,
        has_v_norm=bool(plan.v_norm) or nf.v_norm, qk_norm=bool(plan.qk_norm),
        qk_norm_full_hidden=bool(plan.qk_norm and model.fact_qk_norm_scope == NormScope.FULL_HIDDEN),
        fp32_residual=nf.fp32_residual, residual_mode=residual_mode,
        hc_mult=hc_mult, hc_lowrank=hc_lowrank, hc_sinkhorn_iters=plan.hc_sinkhorn_iters,
        hc_final_collapse=plan.hc_final_collapse, residual_block_size=plan.residual_block_size,
    )


def resolve_quant_activation_policy(scenario: ResolvedScenario) -> QuantActivationPolicy:
    """Resolve active activation quantization policy purely from ``ResolvedScenario.quant``."""
    method = scenario.quant.quant_method.strip().lower()
    return QuantActivationPolicy.static_int8() if method in {QuantPreset.W8A8_STATIC, QuantPreset.STATIC_INT8, QuantPreset.W8A8S} else (
        QuantActivationPolicy.dynamic_int8() if method in {QuantPreset.W8A8, QuantPreset.W8A8_DYNAMIC, DTypeCode.INT8, QuantPreset.W4A8} else
        QuantActivationPolicy.dynamic_fp8() if method in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN, QuantPreset.W8A8_FP8} else
        QuantActivationPolicy.dynamic_mxfp8() if method in {QuantPreset.MXFP8, QuantPreset.W8A8_MXFP8} else
        QuantActivationPolicy.dynamic_mxfp4() if method in {QuantPreset.MXFP4, QuantPreset.W4A4, QuantPreset.W4A4_MXFP4} else
        QuantActivationPolicy.disabled()
    )


def make_norm_context(
    builder: LogicalGraphBuilder, layer_ctx: LayerBuildContext, explain: ExplainAccumulator, *,
    quant_policy: QuantActivationPolicy | None = None,
) -> NormResidualContext:
    """Construct a builder-bound ``NormResidualContext`` for one layer or boundary."""
    rctx = layer_ctx.replica_ctx
    traits = resolve_norm_traits(layer_ctx.plan, rctx.model)
    policy = quant_policy if quant_policy is not None else resolve_quant_activation_policy(rctx.scenario)
    return NormResidualContext(builder=builder, layer_ctx=layer_ctx, explain=explain, quant_policy=policy, traits=traits)


def _full_op_id(prefix: str, stem: str) -> str:
    return f"{prefix}.{stem}" if prefix else stem


def _native_out(dtype: DTypeCode, shape: tuple[int, ...], *, kinds: tuple[str, ...] = ()) -> Slot[NativeCallDeclaration]:
    return Slot.of(NativeCallDeclaration(native_kinds=kinds, outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of(shape)),)))


def _explain_op(
    ctx: NormResidualContext, op_id: str, label: str, relation: str,
    payload: tuple[tuple[str, str], ...] = (), *, policy_node: str = "policy:model_structure",
) -> None:
    ctx.explain.add_node(f"op:{op_id}", "logical_op", label, payload)
    ctx.explain.link(policy_node, f"op:{op_id}", relation)


def _gemma_native_call(shape: tuple[int, ...], dtype: DTypeCode) -> NativeCallDeclaration:
    width = shape[-1]
    rstd_shape = (*shape[:-1], 1) if len(shape) > 1 else (1,)
    sh_slot, dt = Slot.of(shape), Slot.of(dtype)
    return NativeCallDeclaration(abi_id=Slot.of(cann_symbols.GemmaRmsNorm), native_kinds=(_GEMMA_NORM_SYMBOL,), inputs=(TensorGeometry(PortName("x"), dt, sh_slot), TensorGeometry(PortName("gamma"), dt, Slot.of((width,)))), outputs=(TensorGeometry(PortName("y"), dt, sh_slot), TensorGeometry(PortName("rstd"), Slot.of(DTypeCode.FP32), Slot.of(rstd_shape))))


def _mx_scale_shape(rows: int, width: int) -> tuple[int, int, int]:
    padded = ((ceil(width / _MX_GROUP_SIZE) + 1) // 2) * 2
    return (rows, padded // 2, 2)


def _norm_pw(eps: float, width: int, *, gamma_offset: float, has_weight: bool) -> OpPointwiseContract:
    return OpPointwiseContract(norm_type=Slot.of("rmsnorm"), norm_eps=Slot.of(eps), norm_weight_offset=Slot.of(gamma_offset), norm_has_weight=Slot.of(has_weight), norm_has_bias=Slot.of(False), hidden_size=Slot.of(width), reduction_width=Slot.of(width))


def _offset_action(
    ctx: NormResidualContext, *, role: NormRole, has_residual: bool, dimensions: int,
) -> UnitOffsetNormAction:
    traits = ctx.traits
    if not traits.is_gemma_unit_offset:
        return "preserve_offset"
    if dimensions != 2:
        return NATIVE_UNIT_OFFSET
    policy = ctx.layer_ctx.replica_ctx.scenario.stack_policy_bundle.sp_norm
    return policy.select_unit_offset_action(policy, UnitOffsetNormContext(
        has_residual=has_residual,
        is_layer0_first_attn=ctx.layer_ctx.layer_idx == 0 and role == NormPosition.ATTENTION.value,
        is_gemma_native=not has_residual and role != NormPosition.FINAL.value,
        standalone_gemma_rmsnorm=traits.standalone_gemma_rmsnorm,
        fp32_residual=traits.fp32_residual,
    ))


def emit_gamma_shift(
    ctx: NormResidualContext, width: int, dtype: DTypeCode, *, stem: str, prefix: str,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    structure_block: Slot[op_enums.StructureBlock] = EMPTY_SLOT,
    after: Slot[NodeId] = EMPTY_SLOT,
) -> tuple[str, TensorSpec]:
    """Emit caller-side ``aclnnAdds(gamma, 1.0)`` node tagged with ``GAMMA_SOURCE`` for static-gamma."""
    shift_stem, op_id = f"{stem}.gamma_shift", _full_op_id(prefix, f"{stem}.gamma_shift")
    (shift_val,) = ctx.builder.native_vector(
        ((PortName("x"), ctx.builder.input("x", (width,), dtype)),),
        family=make_op_family("elementwise"),
        output_dtype=Slot.of(dtype),
        output_layout=Slot.of(TensorLayout.contiguous((width,))),
        name=shift_stem,
        capture=capture,
    )
    if after.present:
        ctx.builder.add_control_dep(shift_val, after.value)
    gamma_spec = TensorSpec("gamma", (width,), dtype, tensor_bytes((width,), dtype))
    num_fmt = Slot.of(op_enums.parse_numeric_format(dtype.value))
    ctx.builder.configure_node(
        shift_val,
        SsaNodeContractSpec(
            lowering=Slot.of(
                OpLoweringContract(
                    native_source=Slot.of(GAMMA_SOURCE),
                    semantic_family=Slot.of(OpFamilyId("elementwise")),
                    structure_block=structure_block,
                ),
            ),
            quant_override=Slot.of(OpQuantContract(input_format=num_fmt, output_format=num_fmt, weight_offset=Slot.of(1.0))),
            outputs_override=(gamma_spec,),
            ports_override=Slot.of(EMPTY_OP_PORT_CONTRACT),
            capture=capture,
            clear_inputs=True,
        ),
    )
    return op_id, gamma_spec


def _configure_norm_node(
    ctx: NormResidualContext, target: TensorValue, shape: tuple[int, ...], dtype: DTypeCode, *,
    has_weight: bool = True, gamma_offset: float | None = None, record_reduction_width: bool = False,
    gamma_shift_edge: tuple[str, TensorSpec] | None = None, has_residual: bool = False,
    native_unit: bool = False,
    affine_realizations: tuple[AffinePortRealization, ...] = (),
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    structure_block: Slot[op_enums.StructureBlock] = EMPTY_SLOT,
) -> None:
    if not shape:
        return
    traits, offset = ctx.traits, ctx.traits.gamma_offset if gamma_offset is None else gamma_offset
    width = shape[-1]
    if gamma_shift_edge is not None:
        shift_id, shift_spec = gamma_shift_edge
        ctx.builder.configure_node(
            target,
            SsaNodeContractSpec(
                lowering=Slot.of(
                    OpLoweringContract(
                        native_kind=Slot.of(SymbolName("AddRmsNorm")) if has_residual else EMPTY_SLOT,
                        structure_block=structure_block,
                    ),
                ),
                pointwise_override=Slot.of(_norm_pw(traits.eps, width, gamma_offset=0.0, has_weight=True)),
                quant=Slot.of(OpQuantContract(norm_weight_dtype=Slot.of(dtype))),
                extra_inputs=((shift_spec, shift_id, shift_spec.name),),
                ports=Slot.of(OpPortContract(affine_realizations=affine_realizations)) if affine_realizations else EMPTY_SLOT,
                clear_gamma_offset=True,
                capture=capture,
            ),
        )
        return
    use_gemma = native_unit and has_weight and offset == 1.0 and not has_residual
    # The adjacent residual add may be contracted only after all consumers
    # are known. Carry the original gamma geometry across that decision.
    shifted_weight = has_weight and offset != 0.0
    if not shifted_weight and not record_reduction_width and not affine_realizations and not capture.present and not structure_block.present:
        return
    pw = _norm_pw(traits.eps, width, gamma_offset=offset, has_weight=has_weight)
    ports_patch = Slot.of(OpPortContract(affine_realizations=affine_realizations)) if affine_realizations else EMPTY_SLOT
    if use_gemma:
        ctx.builder.configure_node(
            target,
            SsaNodeContractSpec(
                lowering=Slot.of(
                    OpLoweringContract(
                        native_kind=Slot.of(SymbolName(_GEMMA_NORM_SYMBOL)),
                        native_implementation=Slot.of(_gemma_native_call(shape, dtype)),
                        rms_norm_source_class=_GEMMA_RMS_SOURCE_CLASS,
                        structure_block=structure_block,
                    ),
                ),
                pointwise_override=Slot.of(pw),
                quant=Slot.of(OpQuantContract(norm_weight_dtype=Slot.of(dtype))),
                ports=ports_patch,
                capture=capture,
            ),
        )
    elif shifted_weight or record_reduction_width or affine_realizations:
        ctx.builder.configure_node(
            target,
            SsaNodeContractSpec(
                lowering=Slot.of(
                    OpLoweringContract(
                        native_kind=Slot.of(SymbolName("RmsNorm")) if affine_realizations else EMPTY_SLOT,
                        structure_block=structure_block,
                    ),
                ),
                pointwise_override=Slot.of(pw),
                quant=Slot.of(OpQuantContract(norm_weight_dtype=Slot.of(dtype))) if shifted_weight else EMPTY_SLOT,
                ports=ports_patch,
                capture=capture,
            ),
        )
    else:
        ctx.builder.configure_node(
            target,
            SsaNodeContractSpec(
                lowering=Slot.of(OpLoweringContract(structure_block=structure_block)) if structure_block.present else EMPTY_SLOT,
                capture=capture,
            ),
        )


def _emit_fused_norm_quant(
    ctx: NormResidualContext, x: TensorValue, *, residual: TensorValue | None,
    stem: str, prefix: str, policy: QuantActivationPolicy,
    role: NormRole | None = None,
) -> TensorValue:
    """Emit fused ``AddRmsNormQuant`` or ``RmsNormQuant`` (static/dynamic INT8, FP8, MXFP)."""
    if not policy.enabled:
        raise ModelingError("fused_norm_quant_requires_enabled_policy")
    traits, shape = ctx.traits, x.layout.shape
    rows, width, has_res = (prod(shape[:-1]) if len(shape) > 1 else 1), shape[-1], residual is not None
    norm_res = ctx.builder.norm(x, kind="add_rmsnorm" if has_res else "rmsnorm", residual=residual, eps=Slot.of(traits.eps), gamma_offset=traits.gamma_offset, has_weight=True, output_dtype=Slot.of(policy.payload_dtype), primary_output=PortName("payload"), name=stem)
    if norm_res.residual.present:
        ctx.last_residual = norm_res.residual
    scale_shape: tuple[int, ...]
    if policy.kind in {QuantPreset.DYNAMIC_MXFP8, QuantPreset.DYNAMIC_MXFP4}:
        group_size, scale_shape, native_name = _MX_GROUP_SIZE, _mx_scale_shape(rows, width), ("AddRmsNormDynamicMxQuant" if has_res else "RmsNormDynamicMxQuant")
    elif policy.kind == QuantPreset.DYNAMIC_FP8.value:
        group_size = policy.group_size or _FP8_BLOCK_GROUP
        scale_shape, native_name = (rows, ceil(width / group_size)), ("AddRmsNormDynamicQuant" if has_res else "RmsNormDynamicQuant")
    elif policy.kind == QuantPreset.STATIC_INT8.value:
        group_size, scale_shape, native_name = width, (width,), ("AddRmsNormQuant" if has_res else "RmsNormQuant")
    else:
        group_size, scale_shape, native_name = width, (rows,), ("AddRmsNormDynamicQuant" if has_res else "RmsNormDynamicQuant")
    sem_kind: op_enums.KernelFamily = "add_rmsnorm_quant" if has_res else "rmsnorm_quant"
    scale_bytes, op_id = tensor_bytes(scale_shape, policy.scale_dtype), _full_op_id(prefix, stem)
    scale_spec = TensorSpec("activation_scales", scale_shape, policy.scale_dtype, scale_bytes)
    q_contract = OpQuantContract(source_dtype=Slot.of(x.dtype), input_dtype=Slot.of(x.dtype), output_dtype=Slot.of(policy.payload_dtype), input_format=Slot.of(op_enums.parse_numeric_format(x.dtype.value)), output_format=Slot.of(op_enums.parse_numeric_format(policy.payload_dtype.value)), activation_group_size=Slot.of(group_size), activation_scale_shape=Slot.of(scale_shape), activation_scale_format=Slot.of(op_enums.parse_scale_format(policy.scale_dtype.value)), activation_scale_bytes=Slot.of(float(scale_bytes)), norm_weight_dtype=Slot.of(x.dtype))
    pw = _norm_pw(traits.eps, width, gamma_offset=traits.gamma_offset, has_weight=True)
    blk_slot = Slot.of(_ROLE_TO_STRUCTURE_BLOCK[role]) if role is not None else EMPTY_SLOT
    sem = Slot.of(NormPointwiseSemantics("add_rmsnorm" if has_res else "rmsnorm", Slot.of(traits.eps), traits.gamma_offset, True, False, "pre_add_emit_both" if has_res else "none", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT))
    ctx.builder.configure_node(
        norm_res.normed,
        SsaNodeContractSpec(
            semantic_kind=Slot.of(sem_kind),
            lowering=Slot.of(OpLoweringContract(native_kind=Slot.of(SymbolName(native_name)), structure_block=blk_slot)),
            pointwise_override=Slot.of(pw),
            quant_override=Slot.of(q_contract),
            extra_outputs=(scale_spec,),
            ports=Slot.of(OpPortContract(primary_output=Slot.of(PortName("payload")))),
            semantics=sem,
        ),
    )
    scale_val, payload_val = TensorValue(norm_res.normed.producer, policy.scale_dtype, TensorLayout.contiguous(scale_shape), "activation_scales", layout_kind="ND"), norm_res.normed
    ctx.last_quant_pair = Slot.of(QuantPair(payload=payload_val, scale=scale_val))
    _explain_op(ctx, op_id, f"L{ctx.layer_ctx.layer_idx} fused {sem_kind} ({policy.kind})", "fuses_norm_quant", (("quant_kind", policy.kind), ("payload_dtype", policy.payload_dtype.value)))
    return payload_val


def _ensure_hc_stream(builder: LogicalGraphBuilder, x: TensorValue, *, hidden: int, hc_mult: int, block: str) -> TensorValue:
    """Broadcast a single-stream ``(T, H)`` input to ``(T, hc_mult * H)`` if not yet expanded."""
    tokens, target_dim = x.layout.shape[0], hc_mult * hidden
    if x.layout.shape[-1] == target_dim:
        return x
    if x.layout.shape[-1] != hidden:
        raise ModelingError(f"hc_stream_width_mismatch:got={x.layout.shape[-1]}:expected={hidden}_or_{target_dim}")
    term = VectorTermBinding("hc_expanded", "broadcast", "expand", ("x",), (tokens, target_dim), x.dtype)
    return builder.vector_ssa(terms=(term,), inputs=((PortName("x"), x),), family=make_op_family("copy"), name=f"{block}.hc_stream_expand")


def _emit_hc_pre(ctx: NormResidualContext, x: TensorValue, *, layer_idx: int, role: NormRole, prefix: str) -> TensorValue:
    """Emit Hyper-Connections ``HcPre`` multi-stream mixing before branch normalization."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    hidden, hc, tokens = rctx.model.hidden_size, traits.hc_mult, x.layout.shape[0]
    block, cap = _ROLE_TO_BLOCK[role], build_capture_declaration(rctx.step, tokens, layer_idx)
    stream_in = _ensure_hc_stream(builder, x, hidden=hidden, hc_mult=hc, block=block)
    hc_dim, mixed, mhc_fam = hc * hidden, (_HC_STREAM_BIAS + hc) * hc, make_op_family("mhc")
    mhc_params = MhcParams(hc_mult=hc, n_mix=mixed, sinkhorn_iters=traits.hc_sinkhorn_iters)
    cast_conv = CastConversionSpec(stream_in.dtype, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
    cast_term = VectorTermBinding("fp32_stream", "cast", "convert", ("x",), (tokens, hc_dim), stream_in.dtype, result_dtype=Slot.of(DTypeCode.FP32), conversion=Slot.of(cast_conv))
    values_fp32 = builder.vector_ssa(terms=(cast_term,), inputs=((PortName("x"), stream_in),), family=make_op_family("cast"), name=f"{block}.hc_values_fp32", capture=cap)
    builder.configure_node(values_fp32, SsaNodeContractSpec(pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("values_fp32")))))
    project = builder.matmul(values_fp32, weight_shape=(mixed, hc_dim), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name=f"{block}.hc_project", capture=cap)
    (inv_rms,) = builder.native_vector(((PortName("x"), values_fp32),), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_out(DTypeCode.FP32, (tokens, 1)), name=f"{block}.hc_inv_rms", capture=cap)
    builder.configure_node(inv_rms, SsaNodeContractSpec(pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("inverse_rms"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden)))))
    (affine,) = builder.native_vector(((PortName("x"), project), (PortName("inv_rms"), inv_rms)), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_out(DTypeCode.FP32, (tokens, mixed)), name=f"{block}.hc_affine", capture=cap)
    builder.configure_node(affine, SsaNodeContractSpec(pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("affine"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden)))))
    sinkhorn = builder.native_vector(
        ((PortName("x"), affine),), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_out(DTypeCode.FP32, (tokens, hc)),
        extra_outputs=(TensorGeometry(PortName("post"), Slot.of(DTypeCode.FP32), Slot.of((tokens, hc))), TensorGeometry(PortName("comb"), Slot.of(DTypeCode.FP32), Slot.of((tokens, hc, hc)))),
        name=f"{block}.hc_sinkhorn", capture=cap,
    )[0]
    builder.configure_node(
        sinkhorn,
        SsaNodeContractSpec(
            pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("sinkhorn"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))),
            hyper_conn=Slot.of(HyperConnKernelSpec(variant="mhc_sinkhorn", tokens=tokens, hidden_size=hidden, dtype=DTypeCode.FP32, mhc=Slot.of(mhc_params))),
        ),
    )
    (mixed_branch,) = builder.native_vector(((PortName("x"), stream_in), (PortName("weights"), sinkhorn)), family=mhc_fam, output_dtype=Slot.of(stream_in.dtype), native_call=_native_out(stream_in.dtype, (tokens, hidden)), name=f"{block}.hc_mix", capture=cap)
    mix_id = _full_op_id(prefix, f"{block}.hc_mix")
    builder.configure_node(
        mixed_branch,
        SsaNodeContractSpec(
            pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("pre_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))),
            hyper_conn=Slot.of(HyperConnKernelSpec(variant="mhc_pre_mix", tokens=tokens, hidden_size=hidden, dtype=stream_in.dtype, mhc=Slot.of(mhc_params))),
        ),
    )
    ctx.branch_states[role] = HyperConnBranchState("hc", stream_in, sinkhorn, hc, 0)
    _explain_op(ctx, mix_id, f"L{layer_idx} HC pre-mix ({block}, mult={hc})", "emits_hc_pre", (("hc_mult", str(hc)), ("sinkhorn_iters", str(traits.hc_sinkhorn_iters))))
    return mixed_branch


def _emit_tgr_pre(ctx: NormResidualContext, x: TensorValue, *, layer_idx: int, role: NormRole, prefix: str) -> TensorValue:
    """Emit Token-wise / Text Gated Residual (``TGR``) low-rank multi-stream pre-mix."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    hidden, hc, lr, tokens = rctx.model.hidden_size, traits.hc_mult, traits.hc_lowrank, x.layout.shape[0]
    block, cap = _ROLE_TO_BLOCK[role], build_capture_declaration(rctx.step, tokens, layer_idx)
    hc_dim = hc * hidden
    if x.layout.shape[-1] not in {hidden, hc_dim}:
        raise ModelingError(f"hc_stream_width_mismatch:got={x.layout.shape[-1]}:expected={hidden}_or_{hc_dim}")
    hc_norm_raw = builder.norm(x, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=1.0, has_weight=True, name=f"{block}.hc_norm").normed
    hc_norm = replace(hc_norm_raw, layout=TensorLayout.contiguous((tokens, hc_dim)))
    down_width = lr + hc
    padded_down = ceil(down_width / _HC_TILE_ALIGN) * _HC_TILE_ALIGN
    hc_down = builder.matmul(hc_norm, weight_shape=(padded_down, hc_dim), transpose_b=True, semantic_n=Slot.of(down_width), tile_alignment=_HC_TILE_ALIGN, name=f"{block}.hc_down_inject", capture=cap)
    lr_slice = builder.narrow(hc_down, axis=1, start=0, length=lr)
    (hc_silu,) = builder.native_vector(((PortName("x"), lr_slice),), family=make_op_family("activation"), output_dtype=Slot.of(hc_down.dtype), native_call=_native_out(hc_down.dtype, (tokens, lr)), name=f"{block}.hc_silu", capture=cap)
    hc_up = builder.matmul(hc_silu, weight_shape=(hc_dim, lr), transpose_b=True, name=f"{block}.hc_up", capture=cap)
    (mixed_branch,) = builder.native_vector(((PortName("norm"), hc_norm), (PortName("up"), hc_up)), family=make_op_family("mhc"), output_dtype=Slot.of(x.dtype), native_call=_native_out(x.dtype, (tokens, hidden)), name=f"{block}.hc_gate_mix", capture=cap)
    norm_id, down_id = _full_op_id(prefix, f"{block}.hc_norm"), _full_op_id(prefix, f"{block}.hc_down_inject")
    silu_id, up_id, mix_id = _full_op_id(prefix, f"{block}.hc_silu"), _full_op_id(prefix, f"{block}.hc_up"), _full_op_id(prefix, f"{block}.hc_gate_mix")
    block_tag: Literal["attention", "ffn"] = "attention" if role == NormPosition.ATTENTION.value else "ffn"
    group = StructureMembership(
        key=_full_op_id(prefix, f"{block}.hc_pre"), role=Slot.of("hc_pre"), block=Slot.of(block_tag),
        member_ids=(NodeId(norm_id), NodeId(down_id), NodeId(silu_id), NodeId(up_id), NodeId(mix_id)),
    )
    group_low = Slot.of(OpLoweringContract(structure_subgraphs=(group,)))
    tgr_params = TextGatedResidualParams(hc_mult=hc, d_dim=hc_dim, rank=lr, has_gate=True, has_gamma=True)
    hc_out_spec = TensorSpec("output", (tokens, hc_dim), x.dtype, tensor_bytes((tokens, hc_dim), x.dtype))
    builder.configure_node(
        hc_norm_raw,
        SsaNodeContractSpec(
            lowering=group_low,
            pointwise_override=Slot.of(replace(_norm_pw(traits.eps, hidden, gamma_offset=1.0, has_weight=True), hc_mult=Slot.of(hc))),
            outputs_override=(hc_out_spec,),
            ports_override=Slot.of(EMPTY_OP_PORT_CONTRACT),
            capture=cap,
        ),
    )
    builder.configure_node(hc_down, SsaNodeContractSpec(lowering=group_low, pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_down_inject")))))
    builder.configure_node(hc_silu, SsaNodeContractSpec(lowering=group_low, pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_silu")))))
    builder.configure_node(hc_up, SsaNodeContractSpec(lowering=group_low, pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_up")))))
    builder.configure_node(
        mixed_branch,
        SsaNodeContractSpec(
            lowering=group_low,
            pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("gate_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))),
            hyper_conn=Slot.of(HyperConnKernelSpec(variant="text_gated_residual", tokens=tokens, hidden_size=hidden, dtype=x.dtype, text_gated=Slot.of(tgr_params))),
        ),
    )
    ctx.branch_states[role] = HyperConnBranchState("tgr", x, hc_down, hc, lr)
    _explain_op(ctx, mix_id, f"L{layer_idx} TGR pre-mix ({block}, mult={hc}, rank={lr})", "emits_tgr_pre", (("hc_mult", str(hc)), ("hc_lowrank", str(lr))))
    return mixed_branch


def _emit_attn_res_pre(ctx: NormResidualContext, x: TensorValue, *, layer_idx: int, role: NormRole, prefix: str, residual: TensorValue | None = None) -> TensorValue:
    """Emit native ``AttnResFwd`` prefix mix (binds ``attn_res_*``/``mlp_res_*``/``output_attn_res_*``)."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    tokens, hidden, block = x.layout.shape[0], rctx.model.hidden_size, _ROLE_TO_BLOCK[role]
    cap, res_blk = build_capture_declaration(rctx.step, tokens, layer_idx), max(1, traits.residual_block_size)
    bank_cap = max(1, ceil(max(1, len(rctx.model.layer_plans)) / res_blk))
    valid_blocks, dt, out_shape = (bank_cap if role == NormPosition.FINAL.value else min(bank_cap, (layer_idx // res_blk) + 1)), Slot.of(x.dtype), (tokens, hidden)
    ins = [TensorGeometry(PortName("prefix_sum"), dt, Slot.of(out_shape), producer=Slot.of(NodeId(x.producer)), producer_port=Slot.of(PortName(str(x.output))))]
    named_in: list[tuple[PortName, TensorValue]] = [(PortName("prefix_sum"), x)]
    if residual is not None:
        ins.append(TensorGeometry(PortName("addend"), dt, Slot.of(out_shape), producer=Slot.of(NodeId(residual.producer)), producer_port=Slot.of(PortName(str(residual.output)))))
        named_in.append((PortName("addend"), residual))
    ins.extend((TensorGeometry(PortName("block_residual"), dt, Slot.of((tokens, bank_cap, hidden))), TensorGeometry(PortName("proj_weight"), dt, Slot.of((1, hidden))), TensorGeometry(PortName("norm_weight"), dt, Slot.of((hidden,)))))
    if role != NormPosition.FINAL.value:
        ins.append(TensorGeometry(PortName("output_norm_weight"), dt, Slot.of((hidden,))))
    outs = tuple(TensorGeometry(PortName(p), dt, Slot.of(out_shape)) for p in ("hidden_states", "prefix_out", "materialized"))
    call, stem = NativeCallDeclaration(abi_id=Slot.of(_ATTN_RES_ABI_ID), implementation=Slot.of(_ATTN_RES_IMPL), inputs=tuple(ins), outputs=outs, native_kinds=(_ATTN_RES_NATIVE_KIND,)), f"{block}.attn_res_fwd"
    ar_outs = builder.native_vector(tuple(named_in), family=make_op_family("attn_res_prefix"), output_dtype=dt, native_call=Slot.of(call), name=stem, capture=cap)
    mixed, op_id = ar_outs[0], _full_op_id(prefix, stem)
    if residual is not None:
        ctx.last_residual = Slot.of(ar_outs[1] if len(ar_outs) > 1 else mixed)
    ar_params = AttnResParams(bank_cap, valid_blocks, hidden * bank_cap, fuse_add=residual is not None, output_norm=role != NormPosition.FINAL.value, fused_chain=True, save_materialized=role != NormPosition.FINAL.value)
    builder.configure_node(
        mixed,
        SsaNodeContractSpec(
            lowering=Slot.of(
                OpLoweringContract(
                    native_kind=Slot.of(SymbolName(_ATTN_RES_NATIVE_KIND)),
                    implementation=Slot.of(_ATTN_RES_IMPL),
                    native_implementation=Slot.of(call),
                ),
            ),
            source_boundary=Slot.of("kernel"),
            ports_override=Slot.of(OpPortContract(tensor_inputs=tuple(ins), tensor_outputs=outs, primary_output=Slot.of(PortName("hidden_states")))),
            hyper_conn=Slot.of(HyperConnKernelSpec(variant="attn_res_prefix", tokens=tokens, hidden_size=hidden, dtype=x.dtype, attn_res=Slot.of(ar_params))),
        ),
    )
    _explain_op(ctx, op_id, f"L{layer_idx} AttnResFwd ({block})", "emits_attn_res", (("bank_capacity", str(bank_cap)),))
    return mixed


def emit_tgr_head(
    builder: LogicalGraphBuilder, ctx: ReplicaBuildContext, x: TensorValue, *,
    hc_mult: int, lowrank: int, prefix: str = "",
) -> TensorValue:
    """Normalize each stream, apply the low-rank SiLU gate, and mix to a single hidden state."""
    tokens, width, hidden = x.layout.shape[0], x.layout.shape[-1], ctx.model.hidden_size
    cap = build_capture_declaration(ctx.step, tokens, -1)
    norm = builder.norm(
        x, kind="rmsnorm", eps=Slot.of(ctx.model.norm_eps), gamma_offset=1.0,
        has_weight=True, name="final.hc_head_norm",
    ).normed
    down = builder.matmul(norm, weight_shape=(lowrank, width), transpose_b=True, name="final.hc_head_down", capture=cap)
    (silu,) = builder.native_vector(
        ((PortName("x"), down),), family=make_op_family("activation"), output_dtype=Slot.of(down.dtype),
        native_call=_native_out(down.dtype, down.layout.shape),
        name="final.hc_head_silu", capture=cap,
    )
    up = builder.matmul(silu, weight_shape=(width, lowrank), transpose_b=True, name="final.hc_head_up", capture=cap)
    (mix,) = builder.native_vector(
        ((PortName("norm"), norm), (PortName("up"), up)), family=make_op_family("mhc"), output_dtype=Slot.of(x.dtype),
        native_call=_native_out(x.dtype, (tokens, hidden)),
        name="final.hc_head_mix", capture=cap,
    )
    group = StructureMembership(
        key=f"{prefix}.final.hc_pre" if prefix else "final.hc_pre", role=Slot.of("hc_pre"), block=Slot.of("head"),
        member_ids=tuple(NodeId(value.producer) for value in (norm, down, silu, up, mix)),
    )
    lowering = Slot.of(OpLoweringContract(structure_subgraphs=(group,)))
    for value, pointwise in (
        (norm, OpPointwiseContract(hc_mult=Slot.of(hc_mult), hidden_size=Slot.of(hidden), reduction_width=Slot.of(hidden))),
        (down, OpPointwiseContract(hc_role=Slot.of("lowrank_head_down"))),
        (silu, OpPointwiseContract(hc_role=Slot.of("lowrank_silu"))),
        (up, OpPointwiseContract(hc_role=Slot.of("lowrank_head_up"))),
        (mix, OpPointwiseContract(hc_role=Slot.of("gate_mix"), hc_mult=Slot.of(hc_mult), hidden_size=Slot.of(hidden))),
    ):
        builder.configure_node(value, SsaNodeContractSpec(lowering=lowering, pointwise=Slot.of(pointwise), capture=cap))
    return mix


def emit_mhc_head(
    builder: LogicalGraphBuilder, ctx: ReplicaBuildContext, x: TensorValue, *, hc_mult: int,
) -> TensorValue:
    """Emit a learned mHC collapse with FP32 weights on the first input of the mix."""
    tokens, hidden = x.layout.shape[0], ctx.model.hidden_size
    cap = build_capture_declaration(ctx.step, tokens, -1)
    fp32 = Slot.of(DTypeCode.FP32)
    proj = builder.matmul(
        x, weight_shape=(hc_mult, x.layout.shape[-1]), transpose_b=True,
        output_dtype=fp32, weight_dtype=fp32, compute_dtype=fp32, name="hc_head_proj", capture=cap,
    )
    weights = builder.vector_ssa(
        (VectorTermBinding("head_sig", "unary", "sigmoid", ("x",), proj.layout.shape, DTypeCode.FP32),),
        ((PortName("x"), proj),), family=make_op_family("sigmoid"), name="hc_head_sigmoid", capture=cap,
    )
    (mix,) = builder.native_vector(
        ((PortName("weights"), weights), (PortName("x"), x)), family=make_op_family("mhc"),
        output_dtype=Slot.of(x.dtype),
        native_call=_native_out(x.dtype, (tokens, hidden)),
        name="hc_head_mix", capture=cap,
    )
    builder.configure_node(proj, SsaNodeContractSpec(pointwise=Slot.of(OpPointwiseContract(hc_mult=Slot.of(hc_mult)))))
    builder.configure_node(weights, SsaNodeContractSpec(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("final_collapse_sigmoid")))))
    builder.configure_node(
        mix,
        SsaNodeContractSpec(pointwise=Slot.of(OpPointwiseContract(
            hc_role=Slot.of("final_collapse_mix"), hc_mult=Slot.of(hc_mult), hidden_size=Slot.of(hidden),
        ))),
    )
    return mix


def _emit_hc_final_collapse(ctx: NormResidualContext, x: TensorValue, *, prefix: str) -> TensorValue:
    """Emit HC/TGR multi-stream final collapse head (binds ``hc_head_*`` + ``final_norm``)."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    stream = _ensure_hc_stream(
        builder, x, hidden=rctx.model.hidden_size, hc_mult=traits.hc_mult, block="final",
    )
    if traits.residual_mode == ResidualKind.TGR.value:
        return emit_tgr_head(builder, rctx, stream, hc_mult=traits.hc_mult, lowrank=traits.hc_lowrank, prefix=prefix)
    collapsed = emit_mhc_head(builder, rctx, stream, hc_mult=traits.hc_mult)
    return emit_scalar_norm(ctx, collapsed, stem="final_norm", prefix=prefix, residual=None, role="final")


def emit_scalar_norm(
    ctx: NormResidualContext, x: TensorValue, *, stem: str, prefix: str, residual: TensorValue | None,
    role: NormRole, primary_output: PortName = _NORM_OUTPUT,
) -> TensorValue:
    """Select the standalone or residual norm before publishing either result."""
    layer, traits, builder = ctx.layer_ctx, ctx.traits, ctx.builder
    cap = build_capture_declaration(layer.replica_ctx.step, x.layout.shape[0], layer.layer_idx)
    block = Slot.of(_ROLE_TO_STRUCTURE_BLOCK[role])
    if residual is not None and (traits.standalone_gemma_rmsnorm or traits.has_sandwich_norm):
        if x.layout.shape != residual.layout.shape:
            raise ModelingError(f"standalone_residual_shape_mismatch:{x.layout.shape}:{residual.layout.shape}")
        x = builder.vector_ssa(
            (VectorTermBinding("sum", "binary", "add", ("x", "res"), x.layout.shape, residual.dtype),),
            ((PortName("x"), x), (PortName("res"), residual)),
            family=make_op_family("add"), name=f"{stem}.res_add", capture=cap,
        )
        ctx.last_residual = Slot.of(x)
        residual = None
    has_res = residual is not None
    action = _offset_action(ctx, role=role, has_residual=has_res, dimensions=len(x.layout.shape))
    shift = emit_gamma_shift(
        ctx, x.layout.shape[-1], x.dtype, stem=stem, prefix=prefix, capture=cap, structure_block=block,
    ) if action == NormAction.GAMMA_SHIFT.value else None
    offset = 0.0 if shift is not None else traits.gamma_offset
    res = builder.norm(
        x, kind="add_rmsnorm" if has_res else "rmsnorm", residual=residual,
        eps=Slot.of(traits.eps), gamma_offset=offset, name=stem, primary_output=primary_output,
    )
    if has_res:
        ctx.last_residual = res.residual
    _configure_norm_node(
        ctx, res.normed, x.layout.shape, x.dtype, gamma_offset=offset, gamma_shift_edge=shift,
        has_residual=has_res, native_unit=action == NATIVE_UNIT_OFFSET, capture=cap, structure_block=block,
    )
    return res.normed


def emit_pre_norm(
    ctx: NormResidualContext, x: TensorValue, *, layer_idx: int, role: NormRole, prefix: str,
    residual: TensorValue | None = None, fuse_quant: bool = False,
) -> TensorValue:
    """Emit trait-driven pre-branch normalization (RMSNorm, GemmaRmsNorm, AddRmsNorm[Quant], HC/TGR/AttnRes)."""
    traits = ctx.traits
    if role == NormPosition.FINAL.value and traits.residual_mode in {ResidualKind.HC, ResidualKind.TGR}:
        return _emit_hc_final_collapse(ctx, x, prefix=prefix)
    if role in {NormPosition.ATTENTION, NormPosition.FFN, NormPosition.FINAL} and traits.residual_mode == ResidualKind.ATTN_RES.value:
        mixed = _emit_attn_res_pre(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix, residual=residual)
        if role == NormPosition.FINAL.value:
            return emit_scalar_norm(ctx, mixed, stem="final_norm", prefix=prefix, residual=None, role="final")
        return emit_quant_activation(ctx, mixed, layer_idx=layer_idx, role=role, prefix=prefix).payload if fuse_quant and ctx.quant_policy.enabled else mixed
    if role in {NormPosition.ATTENTION, NormPosition.FFN} and traits.residual_mode == ResidualKind.TGR.value:
        if role == NormPosition.ATTENTION.value and ctx.layer_ctx.pre_attn_tgr_emitted:
            return emit_quant_activation(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix).payload if fuse_quant and ctx.quant_policy.enabled else x
        mixed = _emit_tgr_pre(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix)
        return emit_quant_activation(ctx, mixed, layer_idx=layer_idx, role=role, prefix=prefix).payload if fuse_quant and ctx.quant_policy.enabled else mixed

    norm_in = _emit_hc_pre(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix) if role in {NormPosition.ATTENTION, NormPosition.FFN} and traits.residual_mode == ResidualKind.HC.value else x
    eff_res = None if role in {NormPosition.ATTENTION, NormPosition.FFN} and traits.residual_mode == ResidualKind.HC.value else residual
    stem = "pre_ffn_norm" if role == NormPosition.FFN.value and traits.has_sandwich_norm else _ROLE_TO_NORM_STEM[role]
    if fuse_quant and ctx.quant_policy.enabled:
        return _emit_fused_norm_quant(ctx, norm_in, residual=eff_res, stem=stem, prefix=prefix, policy=ctx.quant_policy, role=role)

    normed = emit_scalar_norm(ctx, norm_in, stem=stem, prefix=prefix, residual=eff_res, role=role)
    op_id = _full_op_id(prefix, stem)
    if eff_res is not None and not (traits.standalone_gemma_rmsnorm or traits.has_sandwich_norm):
        _explain_op(ctx, op_id, f"L{layer_idx} fused AddRmsNorm ({role})", "emits_add_rmsnorm", (("gamma_offset", str(traits.gamma_offset)),))
    else:
        action = _offset_action(ctx, role=role, has_residual=False, dimensions=len(norm_in.layout.shape))
        label = "GemmaRmsNorm" if action == NATIVE_UNIT_OFFSET else "RMSNorm"
        _explain_op(ctx, op_id, f"L{layer_idx} {label} ({role})", "emits_pre_norm", (("gamma_offset", str(traits.gamma_offset)), ("role", role)))
    return normed


def emit_post_norm_residual(
    ctx: NormResidualContext, residual: TensorValue, branch_out: TensorValue, *,
    layer_idx: int, role: NormRole, prefix: str, fuse_next_norm: bool = False, fuse_next_quant: bool = False,
    aux_handle: TensorValue | None = None,
) -> TensorValue:
    """Emit post-branch normalization and residual merge (plain, AddRmsNorm[Quant], Sandwich, HC, TGR)."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    tokens, hidden = branch_out.layout.shape[0], rctx.model.hidden_size
    block, cap = _ROLE_TO_BLOCK[role], build_capture_declaration(rctx.step, tokens, layer_idx)
    if role in {NormPosition.ATTENTION, NormPosition.FFN} and traits.residual_mode in {ResidualKind.HC, ResidualKind.TGR}:
        eff_aux = aux_handle
        if role in ctx.branch_states:
            state = ctx.branch_states[role]
            hc, res_stream = state.hc_mult, state.residual_stream
            if eff_aux is None:
                eff_aux = state.aux_handle
        else:
            hc = traits.hc_mult
            res_stream = residual if traits.residual_mode == ResidualKind.TGR.value else _ensure_hc_stream(
                builder, residual, hidden=hidden, hc_mult=hc, block=block,
            )
        hc_inputs: list[tuple[PortName, TensorValue]] = [(PortName("x"), branch_out), (PortName("residual"), res_stream)]
        if eff_aux is not None:
            hc_inputs.append((PortName("aux"), eff_aux))
        (merged_stream,) = builder.native_vector(tuple(hc_inputs), family=make_op_family("mhc"), output_dtype=Slot.of(branch_out.dtype), native_call=_native_out(branch_out.dtype, (tokens, hc * hidden)), name=f"{block}.hc_post", accepts_strided=True, capture=cap)
        post_id = _full_op_id(prefix, f"{block}.hc_post")
        hc_role_name: Literal["post_mix", "combine"] = "combine" if traits.residual_mode == ResidualKind.TGR.value else "post_mix"
        mhc_params = MhcParams(hc_mult=hc, n_mix=(_HC_STREAM_BIAS + hc) * hc)
        post_block: Literal["attention", "ffn"] = "attention" if role == NormPosition.ATTENTION.value else "ffn"
        post_group = StructureMembership(
            key=_full_op_id(prefix, f"{block}.hc_post_group"), role=Slot.of("hc_post"), block=Slot.of(post_block),
            member_ids=(NodeId(post_id),),
        )
        builder.configure_node(
            merged_stream,
            SsaNodeContractSpec(
                lowering=Slot.of(OpLoweringContract(structure_subgraphs=(post_group,))),
                pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of(hc_role_name), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))),
                hyper_conn=Slot.of(HyperConnKernelSpec(variant="mhc_post_mix", tokens=tokens, hidden_size=hidden, dtype=branch_out.dtype, mhc=Slot.of(mhc_params))),
            ),
        )
        ctx.last_residual = Slot.of(merged_stream)
        _explain_op(ctx, post_id, f"L{layer_idx} {'TGR combine' if traits.residual_mode == ResidualKind.TGR.value else 'HC post-mix'} ({block})", "emits_hc_post", (("hc_mult", str(hc)), ("mode", traits.residual_mode)))
        return merged_stream

    addend = branch_out
    if traits.has_sandwich_norm and role in {NormPosition.ATTENTION, NormPosition.FFN, NormPosition.POST_ATTENTION, NormPosition.POST_FFN}:
        post_stem = "post_attn_norm" if role in {NormPosition.ATTENTION, NormPosition.POST_ATTENTION} else "post_ffn_norm"
        post_role: NormRole = "post_attention" if role in {NormPosition.ATTENTION, NormPosition.POST_ATTENTION} else "post_ffn"
        addend = emit_scalar_norm(ctx, branch_out, stem=post_stem, prefix=prefix, residual=None, role=post_role)
        _explain_op(ctx, _full_op_id(prefix, post_stem), f"L{layer_idx} sandwich {post_stem}", "emits_sandwich_post_norm", (("gamma_offset", str(traits.gamma_offset)),))

    if fuse_next_norm and not traits.has_sandwich_norm:
        next_role: NormRole = "ffn" if role == NormPosition.ATTENTION.value else "final"
        return emit_pre_norm(ctx, addend, layer_idx=layer_idx, role=next_role, prefix=prefix, residual=residual, fuse_quant=fuse_next_quant)

    merged = builder.vector_ssa(
        terms=(VectorTermBinding("sum_out", "binary", "add", ("x", "res"), addend.layout.shape, addend.dtype),),
        inputs=((PortName("x"), addend), (PortName("res"), residual)), family=make_op_family("add"), name=f"{block}_residual_add", capture=cap,
    )
    if traits.has_layer_scalar and role in {NormPosition.FFN, NormPosition.POST_FFN}:
        merged = builder.vector_ssa(
            terms=(VectorTermBinding("scaled_out", "binary", "mul", ("x", 1.0), merged.layout.shape, merged.dtype),),
            inputs=((PortName("x"), merged),), family=make_op_family("mul"), name="layer_scalar", capture=cap,
        )
        builder.configure_node(merged, SsaNodeContractSpec(lowering=Slot.of(OpLoweringContract(native_kind=Slot.of(SymbolName("Mul"))))))
    ctx.last_residual = Slot.of(merged)
    return merged


def _slice_realization(view: TensorValue | None, *, port_name: str, suffix: str, prefix: str) -> tuple[AffinePortRealization, ...]:
    if view is None or view.layout.elements <= 0 or not view.layout.storage_shape:
        return ()
    real = build_affine_realization(view, PortName(port_name), shared_temporary=_full_op_id(prefix, f"{suffix}_slice"))
    return (replace(real, intent="slice"),)


def emit_v_norm(
    ctx: NormResidualContext, v_3d: TensorValue, *, layer_idx: int, prefix: str, slice_view: TensorValue | None = None,
) -> TensorValue:
    """Emit weightless V-Norm with optional explicit 2D slice realization (Gemma-4 contract)."""
    v_out = ctx.builder.norm(v_3d, kind="rmsnorm", eps=Slot.of(ctx.traits.eps), gamma_offset=0.0, has_weight=False, name="v_norm", accepts_strided=True).normed
    v_op_id = _full_op_id(prefix, "v_norm")
    v_reals = _slice_realization(slice_view, port_name="value", suffix="v", prefix=prefix)
    _configure_norm_node(ctx, v_out, v_3d.layout.shape, v_3d.dtype, has_weight=False, gamma_offset=0.0, record_reduction_width=True, affine_realizations=v_reals, structure_block=Slot.of("attention"))
    _explain_op(ctx, v_op_id, f"L{layer_idx} weightless V-Norm", "emits_v_norm", (("v_head_dim", str(v_3d.layout.shape[-1])),))
    return v_out


def emit_qk_norm(
    ctx: NormResidualContext, q_3d: TensorValue, k_3d: TensorValue | None, *,
    layer_idx: int, prefix: str, v_3d: TensorValue | None = None, qkv_packed: TensorValue | None = None,
    shared_kv: bool = False, emit_v_norm_op: bool = True, fuse_full_hidden_into_rope: bool = False,
    qkv_slice_views: Mapping[str, TensorValue] | None = None,
) -> tuple[TensorValue, TensorValue | None, TensorValue | None]:
    """Emit per-head or full-hidden QK-Norm and optional weightless V-Norm strictly from traits."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    tokens, tp = q_3d.layout.shape[0], rctx.scenario.parallel.tp
    cap = build_capture_declaration(rctx.step, tokens, layer_idx)
    q_out, k_out, v_out = q_3d, k_3d, v_3d

    if traits.qk_norm:
        stats_ready: TensorValue | None = None
        if traits.qk_norm_full_hidden and k_3d is not None and not shared_kv:
            stats_sym, v_shape = "_split_qkv_and_compute_local_qk_var_kernel", (v_3d.layout.shape if v_3d is not None else k_3d.layout.shape)
            stats_outs = builder.native_vector(((PortName("x"), qkv_packed if qkv_packed is not None else q_3d),), family=make_op_family("elementwise"), output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_out(DTypeCode.FP32, (tokens, _QK_STAT_COLS), kinds=(stats_sym,)), extra_outputs=(TensorGeometry(PortName("query"), Slot.of(q_3d.dtype), Slot.of(q_3d.layout.shape)), TensorGeometry(PortName("key"), Slot.of(k_3d.dtype), Slot.of(k_3d.layout.shape)), TensorGeometry(PortName("value"), Slot.of(k_3d.dtype), Slot.of(v_shape))), name="qk_local_stats", accepts_strided=True, capture=cap)
            local_stats, stats_id = stats_outs[0], _full_op_id(prefix, "qk_local_stats")
            builder.configure_node(local_stats, SsaNodeContractSpec(lowering=Slot.of(OpLoweringContract(native_kind=Slot.of(SymbolName(stats_sym)), kernel=Slot.of(SymbolName(stats_sym)), structure_block=Slot.of("attention")))))
            stats_ready = builder.collective(local_stats, kind="allreduce", axis="tp", group_size=tp, name="qk_stats_allreduce", capture=cap) if tp > 1 else local_stats
            ctx.qk_local_stats, ctx.qk_stats_ready = Slot.of(local_stats), Slot.of(stats_ready)
            _explain_op(ctx, stats_id, f"L{layer_idx} full-hidden QK-Norm stats (tp={tp})", "reduces_full_hidden_qk_var", (("qk_norm_scope", "full_hidden"), ("tp", str(tp))), policy_node="policy:parallel")
            if fuse_full_hidden_into_rope:
                return stats_outs[1], stats_outs[2], stats_outs[3] if v_3d is not None else None
        action = _offset_action(ctx, role="qk", has_residual=False, dimensions=len(q_3d.layout.shape))
        ext_shift = action == NormAction.GAMMA_SHIFT.value
        eff_off, q_op_id = (0.0 if ext_shift else traits.gamma_offset), _full_op_id(prefix, "q_norm")
        targets: list[tuple[str, str, str, TensorValue]] = [("q_norm", "query", "q", q_3d)] + ([("k_norm", "key", "k", k_3d)] if k_3d is not None and not shared_kv else [])
        normed_map: dict[str, TensorValue] = {}
        attn_blk: Slot[op_enums.StructureBlock] = Slot.of("attention")
        for stem, port_name, sfx, src in targets:
            shift = emit_gamma_shift(ctx, src.layout.shape[-1], src.dtype, stem=stem, prefix=prefix, capture=cap, structure_block=attn_blk) if ext_shift else None
            out_v = builder.norm(src, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=eff_off, has_weight=True, name=stem, accepts_strided=True).normed
            reals = _slice_realization(qkv_slice_views[port_name] if qkv_slice_views and port_name in qkv_slice_views else None, port_name=port_name, suffix=sfx, prefix=prefix)
            _configure_norm_node(ctx, out_v, src.layout.shape, src.dtype, native_unit=action == NATIVE_UNIT_OFFSET, gamma_offset=eff_off, record_reduction_width=True, gamma_shift_edge=shift, affine_realizations=reals, capture=cap, structure_block=attn_blk)
            if stats_ready is not None:
                builder.add_control_dep(out_v, stats_ready)
            normed_map[stem] = out_v
        q_out = normed_map["q_norm"]
        if "k_norm" in normed_map:
            k_out = normed_map["k_norm"]
        _explain_op(ctx, q_op_id, f"L{layer_idx} {'full-hidden' if stats_ready is not None else 'per-head'} QK-Norm", "emits_qk_norm", (("head_dim", str(q_3d.layout.shape[-1])), ("shared_kv", str(shared_kv))))

    if emit_v_norm_op and traits.has_v_norm and v_3d is not None and not shared_kv:
        v_out = emit_v_norm(ctx, v_3d, layer_idx=layer_idx, prefix=prefix, slice_view=qkv_slice_views["value"] if qkv_slice_views and "value" in qkv_slice_views else None)

    return q_out, k_out, v_out


def emit_quant_activation(
    ctx: NormResidualContext, x: TensorValue, *, layer_idx: int, role: str, prefix: str,
    policy: QuantActivationPolicy | None = None,
) -> QuantPair:
    """Emit static/dynamic INT8, FP8, MXFP8, or MXFP4 activation quantization."""
    active = policy if policy is not None else ctx.quant_policy
    if not active.enabled:
        raise ModelingError(f"emit_quant_activation_policy_disabled:layer={layer_idx}:role={role}")
    stem, op_id = f"{role}_quant", _full_op_id(prefix, f"{role}_quant")
    if active.kind in {QuantPreset.DYNAMIC_MXFP8, QuantPreset.DYNAMIC_MXFP4}:
        pair = ctx.builder.dynamic_mx_quant(x, dtype=active.payload_dtype, scale_dtype=active.scale_dtype, group=active.group_size or _MX_GROUP_SIZE, pack=active.pack or _MX_SCALE_PACK, name=stem, accepts_strided=True)
    elif active.kind == QuantPreset.DYNAMIC_FP8.value:
        pair = ctx.builder.dynamic_quant(x, dtype=active.payload_dtype, scale_dtype=active.scale_dtype, group=active.group_size or _FP8_BLOCK_GROUP, pack=active.pack, name=stem, accepts_strided=True)
    elif active.kind == QuantPreset.STATIC_INT8.value:
        in_shape = x.layout.shape
        payload_spec = TensorSpec("payload", in_shape, DTypeCode.INT8, tensor_bytes(in_shape, DTypeCode.INT8))
        out_geom = TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of(in_shape))
        (payload_val,) = ctx.builder.native_vector(
            ((PortName("x"), x),), family=make_op_family("quantize"), output_dtype=Slot.of(DTypeCode.INT8),
            native_call=Slot.of(NativeCallDeclaration(native_kinds=("AscendQuantV2",), outputs=(out_geom,))),
            name=stem, accepts_strided=True,
        )
        blk_slot = Slot.of(_ROLE_TO_STRUCTURE_BLOCK[role]) if role in _ROLE_TO_STRUCTURE_BLOCK else EMPTY_SLOT
        ctx.builder.configure_node(
            payload_val,
            SsaNodeContractSpec(
                semantic_kind=Slot.of("quantize"),
                lowering=Slot.of(OpLoweringContract(native_kind=_STATIC_QUANT_SYMBOL, structure_block=blk_slot)),
                source_boundary=Slot.of("kernel"),
                quant_override=Slot.of(OpQuantContract(
                    input_format=Slot.of(op_enums.parse_numeric_format(x.dtype.value)),
                    output_format=Slot.of(op_enums.parse_numeric_format(DTypeCode.INT8.value)),
                )),
                outputs_override=(payload_spec,),
                ports_override=Slot.of(OpPortContract(
                    tensor_outputs=(out_geom,), primary_output=Slot.of(PortName("payload")),
                )),
            ),
        )
        scale_val = TensorValue(payload_val.producer, DTypeCode.FP32, TensorLayout.contiguous((1,)), "scale", layout_kind="ND")
        pair = QuantPair(payload=replace(payload_val, output="payload"), scale=scale_val)
    else:
        pair = ctx.builder.dynamic_quant(x, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, group=0, pack=1, name=stem, accepts_strided=True)
    if role in _ROLE_TO_STRUCTURE_BLOCK and active.kind != QuantPreset.STATIC_INT8.value:
        ctx.builder.configure_node(pair.payload, SsaNodeContractSpec(lowering=Slot.of(OpLoweringContract(structure_block=Slot.of(_ROLE_TO_STRUCTURE_BLOCK[role])))))
    ctx.last_quant_pair = Slot.of(pair)
    _explain_op(ctx, op_id, f"L{layer_idx} activation quant ({active.kind}, {role})", "emits_activation_quant", (("quant_kind", active.kind), ("payload_dtype", active.payload_dtype.value)))
    return pair


def _new_layer_builder(layer_ctx: LayerBuildContext) -> LogicalGraphBuilder:
    rctx = layer_ctx.replica_ctx
    return LogicalGraphBuilder(
        prefix=layer_ctx.prefix, layer_idx=layer_ctx.layer_idx, role=rctx.role, stage=layer_ctx.stage,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )


def build_pre_norm_ops(
    layer_ctx: LayerBuildContext, x: TensorValue, explain: ExplainAccumulator, *, role: NormRole,
    residual: TensorValue | None = None, fuse_quant: bool = False, quant_policy: QuantActivationPolicy | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Standalone wrapper emitting ``(nodes, TensorValue)`` for one pre-branch normalization."""
    builder = _new_layer_builder(layer_ctx)
    norm_ctx = make_norm_context(builder, layer_ctx, explain, quant_policy=quant_policy)
    out = emit_pre_norm(norm_ctx, x, layer_idx=layer_ctx.layer_idx, role=role, prefix=layer_ctx.prefix, residual=residual, fuse_quant=fuse_quant)
    return builder.emit_logical_nodes(stage=layer_ctx.stage, requests=layer_ctx.replica_ctx.request_ids, layer_idx=layer_ctx.layer_idx), out


def build_tgr_attention_input(
    layer_ctx: LayerBuildContext, x: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue, HyperConnBranchState]:
    """Expose the stream and injection ports alongside the normalized attention input."""
    builder = _new_layer_builder(layer_ctx)
    ctx = make_norm_context(builder, layer_ctx, explain)
    out = _emit_tgr_pre(ctx, x, layer_idx=layer_ctx.layer_idx, role="attention", prefix=layer_ctx.prefix)
    return builder.emit_logical_nodes(), out, ctx.branch_states["attention"]


def build_post_norm_residual_ops(
    layer_ctx: LayerBuildContext, residual: TensorValue, branch_out: TensorValue, explain: ExplainAccumulator, *,
    role: NormRole, fuse_next_norm: bool = False, fuse_next_quant: bool = False, quant_policy: QuantActivationPolicy | None = None,
    aux_handle: TensorValue | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Standalone wrapper emitting ``(nodes, TensorValue)`` for one post-branch residual merge."""
    builder = _new_layer_builder(layer_ctx)
    norm_ctx = make_norm_context(builder, layer_ctx, explain, quant_policy=quant_policy)
    out = emit_post_norm_residual(norm_ctx, residual, branch_out, layer_idx=layer_ctx.layer_idx, role=role, prefix=layer_ctx.prefix, fuse_next_norm=fuse_next_norm, fuse_next_quant=fuse_next_quant, aux_handle=aux_handle)
    return builder.emit_logical_nodes(stage=layer_ctx.stage, requests=layer_ctx.replica_ctx.request_ids, layer_idx=layer_ctx.layer_idx), out


def _dedupe_strs(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


@dataclass(slots=True)
class AttnResState:
    """Cross-layer AttentionResidual prefix/bank/pending-MLP state machine (``W_REF`` parity)."""

    model: ModelSpec
    capacity: int
    block_size: int
    prefix: TensorValue
    bank_ids: tuple[str | None, ...]
    pending_mlp: TensorValue | None = None
    clear_before_attention: bool = False

    @classmethod
    def start(cls, rctx: ReplicaBuildContext, entry_hidden: TensorValue) -> AttnResState:
        block = next((p.residual_block_size for p in rctx.model.layer_plans if p.residual_block_size > 0), 0)
        if block < 1:
            raise ModelingError("attn_res_requires_residual_block_size")
        end = max((p.index for p in rctx.model.layer_plans), default=-1) + 1
        cap = max(1, ceil(max(1, end) / block))
        return cls(rctx.model, cap, block, entry_hidden, (None,) * cap)

    def _emit_point(
        self, rctx: ReplicaBuildContext, *, layer_idx: int, stage: int, op_prefix: str, block: str,
        prefix_val: TensorValue, addend_val: TensorValue | None, valid_blocks: int, write_slot: int | None,
        output_norm: bool, explain: ExplainAccumulator,
    ) -> tuple[LogicalOpNode, TensorValue, TensorValue]:
        tokens, hidden, dt_code = prefix_val.layout.shape[0], self.model.hidden_size, prefix_val.dtype
        dt, out_shape = Slot.of(dt_code), (tokens, hidden)
        cap = build_capture_declaration(rctx.step, tokens, layer_idx)
        op_id = _full_op_id(op_prefix, f"{block}.attn_res_fwd") if block else op_prefix
        raw_id = op_id if addend_val is not None else prefix_val.producer
        raw_port = "prefix_out" if addend_val is not None else str(prefix_val.output)
        ins = [
            TensorGeometry(PortName("prefix_sum"), dt, Slot.of(out_shape), producer=Slot.of(NodeId(prefix_val.producer)), producer_port=Slot.of(PortName(str(prefix_val.output)))),
            TensorGeometry(PortName("block_residual"), dt, Slot.of((tokens, self.capacity, hidden))),
            TensorGeometry(PortName("proj_weight"), dt, Slot.of((1, hidden))),
            TensorGeometry(PortName("norm_weight"), dt, Slot.of((hidden,))),
        ]
        named_in: list[tuple[PortName, TensorValue]] = [(PortName("prefix_sum"), prefix_val)]
        if addend_val is not None:
            ins.append(TensorGeometry(PortName("addend"), dt, Slot.of(out_shape), producer=Slot.of(NodeId(addend_val.producer)), producer_port=Slot.of(PortName(str(addend_val.output)))))
            named_in.append((PortName("addend"), addend_val))
        if output_norm:
            ins.append(TensorGeometry(PortName("output_norm_weight"), dt, Slot.of((hidden,))))
        outs = [
            TensorGeometry(PortName("hidden_states"), dt, Slot.of(out_shape)),
            TensorGeometry(PortName("prefix_out"), dt, Slot.of(out_shape), producer=Slot.of(NodeId(raw_id)), producer_port=Slot.of(PortName(raw_port))),
            TensorGeometry(PortName("materialized"), dt, Slot.of(out_shape), producer_port=Slot.of(PortName("hidden_states"))),
        ]
        if write_slot is not None:
            outs.append(TensorGeometry(PortName("block_residual"), dt, Slot.of((tokens, self.capacity, hidden)), data_version=Slot.of(write_slot)))
        bank_deps = tuple(b for b in self.bank_ids[:valid_blocks] if b is not None)
        deps = _dedupe_strs((prefix_val.producer, *((addend_val.producer,) if addend_val is not None else ()), *bank_deps))
        call = NativeCallDeclaration(abi_id=Slot.of(_ATTN_RES_ABI_ID), implementation=Slot.of(_ATTN_RES_IMPL), inputs=tuple(ins), outputs=tuple(outs), native_kinds=(_ATTN_RES_NATIVE_KIND,))
        builder = LogicalGraphBuilder(prefix=op_prefix if block else "", layer_idx=layer_idx, role=rctx.role, stage=stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent))
        stem = f"{block}.attn_res_fwd" if block else op_prefix
        ar_outs = builder.native_vector(tuple(named_in), family=make_op_family("attn_res_prefix"), output_dtype=dt, native_call=Slot.of(call), extra_deps=tuple(NodeId(d) for d in bank_deps), name=stem, capture=cap)
        ar_params = AttnResParams(self.capacity, valid_blocks, hidden * self.capacity, fuse_add=addend_val is not None, output_norm=output_norm, fused_chain=True, save_materialized=False)
        builder.configure_node(
            ar_outs[0],
            SsaNodeContractSpec(
                data_deps_override=Slot.of(deps),
                source_boundary=Slot.of("kernel"),
                clear_native_implementation=True,
                ports_override=Slot.of(OpPortContract(tensor_inputs=tuple(ins), tensor_outputs=tuple(outs), primary_output=Slot.of(PortName("hidden_states")))),
                lowering=Slot.of(
                    OpLoweringContract(
                        native_kind=Slot.of(SymbolName(_ATTN_RES_NATIVE_KIND)),
                        implementation=Slot.of(_ATTN_RES_IMPL),
                        program_execution=Slot.of(NativeProgramExecution(submitted_kernels=Slot.of(1))),
                    ),
                ),
                kernels_override=Slot.of(
                    KernelExecutionDeclarations(
                        hyper_connection=Slot.of(
                            HyperConnKernelSpec(
                                variant="attn_res_prefix",
                                tokens=tokens,
                                hidden_size=hidden,
                                dtype=dt_code,
                                attn_res=Slot.of(ar_params),
                            ),
                        ),
                    ),
                ),
                capture=cap,
            ),
        )
        (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
        explain.add_node(f"op:{op_id}", "logical_op", f"L{layer_idx} AttnResFwd ({block or 'final'})", (("bank_capacity", str(self.capacity)),))
        explain.link("policy:model_structure", f"op:{op_id}", "emits_attn_res")
        hidden_val = ar_outs[0]
        next_prefix = TensorValue(op_id, dt_code, TensorLayout.contiguous(out_shape), "prefix_out", layout_kind="ND") if addend_val is not None else prefix_val
        return node, hidden_val, next_prefix

    def prepare(self, lctx: LayerBuildContext, explain: ExplainAccumulator) -> tuple[LogicalOpNode, TensorValue]:
        idx = lctx.layer_idx
        boundary = idx == 0 or idx % self.block_size == 0
        valid = ceil(idx / self.block_size) if idx > 0 else 0
        slot = idx // self.block_size if boundary else None
        node, hidden_val, next_prefix = self._emit_point(
            lctx.replica_ctx, layer_idx=idx, stage=lctx.stage, op_prefix=lctx.prefix, block="attention",
            prefix_val=self.prefix, addend_val=self.pending_mlp, valid_blocks=valid, write_slot=slot,
            output_norm=True, explain=explain,
        )
        self.prefix = next_prefix
        if slot is not None:
            banks = list(self.bank_ids)
            banks[slot] = node.op_id
            self.bank_ids = tuple(banks)
        self.pending_mlp = None
        self.clear_before_attention = boundary
        return node, hidden_val

    def attention_added(self, lctx: LayerBuildContext, attn_out: TensorValue, explain: ExplainAccumulator) -> tuple[LogicalOpNode, TensorValue]:
        idx = lctx.layer_idx
        boundary = self.clear_before_attention
        valid = (ceil(idx / self.block_size) if idx > 0 else 0) + int(boundary)
        node, hidden_val, next_prefix = self._emit_point(
            lctx.replica_ctx, layer_idx=idx, stage=lctx.stage, op_prefix=lctx.prefix, block="ffn",
            prefix_val=attn_out if boundary else self.prefix, addend_val=None if boundary else attn_out,
            valid_blocks=valid, write_slot=None, output_norm=True, explain=explain,
        )
        self.prefix = next_prefix
        self.clear_before_attention = False
        return node, hidden_val

    def defer_mlp(self, ffn_out: TensorValue) -> None:
        self.pending_mlp = ffn_out

    def final(self, exit_ctx: ReplicaBuildContext, explain: ExplainAccumulator) -> tuple[LogicalOpNode, TensorValue]:
        last_idx = max(0, len(self.model.layer_plans) - 1)
        valid = ceil((last_idx + 1) / self.block_size)
        node, hidden_val, _ = self._emit_point(
            exit_ctx, layer_idx=-1, stage=exit_ctx.stage, op_prefix="final.attn_res_fwd", block="",
            prefix_val=self.prefix, addend_val=self.pending_mlp, valid_blocks=valid, write_slot=None,
            output_norm=False, explain=explain,
        )
        return node, hidden_val


FfnCollective: TypeAlias = Callable[[TensorValue], tuple[tuple[LogicalOpNode, ...], TensorValue]]


@dataclass(frozen=True, slots=True)
class FfnBoundary:
    """Select which FFN edges the enclosing residual and SP blocks own.

    AttnRes supplies a normalized input. mHC supplies the mixed hidden state.
    Both consume the FFN branch directly. Dense SP retains the attention
    sum locally and gathers its normalized value for the gate projection.
    """

    mode: Literal["standard", "mhc", "attn_res"] = "standard"
    pre_gather: Slot[FfnCollective] = EMPTY_SLOT
    post_scatter: Slot[FfnCollective] = EMPTY_SLOT
    superkernel_moe: bool = False


def emit_ffn_pre_norm(
    emitter: SinglePassFfnEmitter,
    ctx: LayerBuildContext,
    hidden_in: TensorValue,
    residual_in: TensorValue,
    explain: ExplainAccumulator,
    *,
    boundary: FfnBoundary,
    primary_output: PortName,
) -> tuple[TensorValue, Slot[TensorValue], NormResidualContext | None]:
    """Let the selected residual owner supply the normalized FFN input."""
    rctx = ctx.replica_ctx
    if boundary.mode == FfnBoundaryMode.ATTN_RES.value:
        return hidden_in, EMPTY_SLOT, None
    if boundary.mode == FfnBoundaryMode.MHC.value:
        normed = emitter.norm(
            hidden_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="norm2",
            primary_output=primary_output,
            capture=build_capture_declaration(rctx.step, hidden_in.layout.shape[0], ctx.layer_idx),
        )
        return normed, EMPTY_SLOT, None
    pre_b = emitter.new_builder()
    pre_ctx: NormResidualContext | None = None
    if ctx.plan.hyper_connections and ctx.plan.hc_lowrank > 0:
        pre_ctx = make_norm_context(pre_b, ctx, explain)
        hc_merged_shape = (hidden_in.layout.shape[0], ctx.plan.hc_mult * rctx.model.hidden_size)
        tgr_state = residual_in
        if hidden_in.producer != residual_in.producer and residual_in.layout.shape != hc_merged_shape:
            tgr_state = emit_post_norm_residual(pre_ctx, residual_in, hidden_in, layer_idx=ctx.layer_idx, role="attention", prefix=ctx.prefix)
        normed = emit_pre_norm(pre_ctx, tgr_state, layer_idx=ctx.layer_idx, role="ffn", prefix=ctx.prefix)
        res_val = pre_ctx.last_residual.value_or(tgr_state)
    else:
        pre_ctx = make_norm_context(pre_b, ctx, explain)
        normed = emit_scalar_norm(
            pre_ctx, hidden_in, stem="norm2", prefix=ctx.prefix, residual=residual_in, role="ffn",
            primary_output=primary_output,
        )
        res_val = pre_ctx.last_residual.value
    pre_nodes = pre_b.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx)
    for node in pre_nodes:
        emitter.append_finalized(node)
    return normed, Slot.of(res_val), pre_ctx


def finish_ffn_residual(
    emitter: SinglePassFfnEmitter,
    ctx: LayerBuildContext,
    post_residual: Slot[TensorValue],
    ffn_out: TensorValue,
    explain: ExplainAccumulator,
    capture: Slot[PhysicalCaptureDeclaration],
    pre_norm_ctx: NormResidualContext | None,
    *,
    boundary: FfnBoundary,
    reduce_tp: bool,
) -> TensorValue:
    """Reduce the branch before its residual owner consumes it."""
    if boundary.post_scatter.present:
        nodes, scattered = boundary.post_scatter.value(ffn_out)
        if nodes:
            for node in nodes:
                emitter.append_finalized(node)
            ffn_out, reduce_tp = scattered, False
    if reduce_tp:
        ffn_out = emitter.collective(
            ffn_out, kind="allreduce", axis="tp", group_size=ctx.replica_ctx.scenario.parallel.tp,
            name="ffn_allreduce", capture=capture,
        )
    if not post_residual.present:
        return ffn_out
    residual = post_residual.value
    post_b = emitter.new_builder()
    norm_ctx = pre_norm_ctx if pre_norm_ctx is not None else make_norm_context(post_b, ctx, explain)
    norm_ctx.builder = post_b
    if norm_ctx.traits.residual_mode == ResidualKind.TGR.value or (
        norm_ctx.traits.residual_mode != ResidualKind.HC.value and (norm_ctx.traits.has_sandwich_norm or norm_ctx.traits.has_layer_scalar)
    ):
        res_out = emit_post_norm_residual(norm_ctx, residual, ffn_out, layer_idx=ctx.layer_idx, role="ffn", prefix=ctx.prefix)
        post_nodes = post_b.emit_logical_nodes(stage=ctx.stage, requests=ctx.replica_ctx.request_ids, layer_idx=ctx.layer_idx)
        for node in post_nodes:
            emitter.append_finalized(node)
        return res_out
    return emitter.vector_ssa(
        (VectorTermBinding("sum_out", "binary", "add", ("x", "res"), ffn_out.layout.shape, ffn_out.dtype),),
        ((PortName("x"), ffn_out), (PortName("res"), residual)),
        family=make_op_family("add"), name="ffn_residual_add",
        capture=build_capture_declaration(ctx.replica_ctx.step, ffn_out.layout.shape[0], ctx.layer_idx),
    )


def emit_ffn_branch_norm(
    emitter: SinglePassFfnEmitter, ctx: LayerBuildContext, x: TensorValue, explain: ExplainAccumulator,
    *, role: Literal["post_dense", "post_experts"], stream: str = "",
) -> TensorValue:
    """Normalize the dense or routed branch on its own execution stream before the join."""
    builder = emitter.new_builder()
    value = emit_scalar_norm(
        make_norm_context(builder, ctx, explain), x, stem=f"{role}_norm", prefix=ctx.prefix,
        residual=None, role=role,
    )
    for node in builder.emit_logical_nodes(stream=stream):
        emitter.append_finalized(node)
    return value


def emit_fused_latent_norm_mx_quant(
    emitter: SinglePassFfnEmitter,
    x: TensorValue,
    *,
    eps: float,
    qplan: LinearQuantPlan,
    capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Emit fused ``RmsNormDynamicMxQuant`` (``latent_norm``) directly when post-latent MXFP8 norm+quant fuses."""
    rows, width = x.layout.shape[0], x.layout.shape[1]
    src_dt = x.dtype
    tail = ffn_quantized_epilogue(f"{emitter.ctx.prefix}.latent_norm", (rows, width), src_dt, qplan)
    payload_spec, scale_spec = tail.outputs

    def _finalize_norm_q(node: SsaOpSpec) -> SsaOpSpec:
        fused_q = replace(
            tail.quant,
            source_dtype=Slot.of(src_dt), input_dtype=Slot.of(src_dt), norm_weight_dtype=Slot.of(src_dt),
        )
        low = replace(node.execution.lowering, native_kind=Slot.of(SymbolName("RmsNormDynamicMxQuant")))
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
        return replace(
            node, semantic_kind="rmsnorm_quant",
            logical_outputs=(payload_spec, scale_spec),
            quant=fused_q, semantics=sem,
            capture=capture if capture.present else node.capture,
            ports=replace(node.ports, primary_output=Slot.of(PortName(payload_spec.name)), tensor_outputs=t_outs),
            # MC2 returns a capture bucket. Latent projection consumes
            # every routed row before the runner trims to active queries.
            execution=replace(
                node.execution, lowering=low, pointwise=pw,
                token_work=replace(node.execution.token_work, expected_rows=Slot.of(float(rows))),
            ),
        )

    emitter.norm(x, kind="rmsnorm", eps=Slot.of(eps), has_weight=True, name="latent_norm", capture=capture, configure=_finalize_norm_q)
    return tail.payload


def emit_parallel_moe_inputs(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, hidden_in: TensorValue,
    residual_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue]:
    """Branch from the same attention sum into shared, expert and router inputs."""
    b, rctx = builder, ctx.replica_ctx
    norm_shape, norm_dt = hidden_in.layout.shape, hidden_in.dtype
    cap = build_capture_declaration(rctx.step, norm_shape[0], ctx.layer_idx)
    res_v = b.vector_ssa(
        (VectorTermBinding("sum_out", "binary", "add", ("x", "res"), norm_shape, norm_dt),),
        ((PortName("x"), hidden_in), (PortName("res"), residual_in)),
        family=make_op_family("add"), name="attn_residual_add", capture=cap,
    )
    norm_ctx = make_norm_context(builder, ctx, explain)
    shared = emit_scalar_norm(norm_ctx, res_v, stem="norm2", prefix=ctx.prefix, residual=None, role="ffn")
    pre_exp_v = emit_scalar_norm(norm_ctx, res_v, stem="pre_experts_norm", prefix=ctx.prefix, residual=None, role="pre_experts")
    r_norm_v = emit_scalar_norm(norm_ctx, res_v, stem="router_norm", prefix=ctx.prefix, residual=None, role="router")
    (r_sc_v,) = b.native_vector(((PortName("x1"), r_norm_v),), family=make_op_family("elementwise"), output_dtype=Slot.of(norm_dt), name="router_scalar", capture=cap)
    (r_dim_v,) = b.native_vector(((PortName("x1"), r_sc_v),), family=make_op_family("elementwise"), output_dtype=Slot.of(norm_dt), name="router_dim_scale", capture=cap)
    fmt = Slot.of(op_enums.parse_numeric_format(norm_dt.value))
    mul_low = Slot.of(OpLoweringContract(semantic_family=Slot.of(OpFamilyId("elementwise")), native_kind=Slot.of(SymbolName("Mul"))))
    mul_quant = Slot.of(OpQuantContract(input_format=fmt, output_format=fmt))
    width = norm_shape[-1]
    for mul_val, mul_w in ((r_sc_v, 1), (r_dim_v, width)):
        b.configure_node(
            mul_val,
            SsaNodeContractSpec(
                lowering=mul_low,
                quant_override=mul_quant,
                ports_override=Slot.of(
                    OpPortContract(tensor_inputs=(TensorGeometry(PortName("x1"), shape=Slot.of(norm_shape)), TensorGeometry(PortName("x2"), shape=Slot.of((mul_w,))))),
                ),
            ),
        )
    explain.add_node(f"op:{r_norm_v.producer}", "logical_op", f"L{ctx.layer_idx} sandwich parallel MoE norms")
    explain.link("policy:model_structure", f"op:{r_norm_v.producer}", "emits_parallel_moe_norms")
    return shared, pre_exp_v, r_dim_v, res_v


def canonicalize_norm_residual_graph(
    nodes: Sequence[LogicalOpNode], *, model: ModelSpec,
    allow_norm_quant_fusion: bool = True,
) -> tuple[LogicalOpNode, ...]:
    """Contract only norm chains whose complete usage is now known."""
    plans = model.layer_plans

    def traits_of(node: LogicalOpNode) -> NormTraitsHint | None:
        if node.role == ExecutionRole.DRAFT.value or not plans:
            return None
        tr = resolve_norm_traits(plans[node.layer_idx] if 0 <= node.layer_idx < len(plans) else plans[-1], model)
        return NormTraitsHint(
            eps=tr.eps,
            gamma_offset=tr.gamma_offset,
            standalone_gemma_rmsnorm=tr.standalone_gemma_rmsnorm,
            has_sandwich_norm=tr.has_sandwich_norm,
            fp32_residual=tr.fp32_residual,
        )

    mla_layers = {
        idx: MlaLayerGeometryHint(
            q_lora_rank=lp.q_lora_rank,
            mla_variant=lp.mla_variant,
        )
        for idx, lp in enumerate(plans)
    }

    has_gated_ring = any(p.compressor_kind == CompressorKind.GATED_RING for p in plans)
    return canonicalize_norm_residual_graph_ir(
        nodes,
        traits_of=traits_of,
        hidden_size=model.hidden_size,
        has_gated_ring=has_gated_ring,
        mla_layers=mla_layers,
        allow_norm_quant_fusion=allow_norm_quant_fusion,
        gamma_source=GAMMA_SOURCE,
        unit_native_source_class=_GEMMA_RMS_SOURCE_CLASS,
        static_quant_symbol=_STATIC_QUANT_SYMBOL,
    )


__all__ = [
    "FfnBoundary", "emit_ffn_branch_norm", "emit_ffn_pre_norm", "emit_fused_latent_norm_mx_quant", "finish_ffn_residual",
    "AttnResState", "HyperConnBranchState", "NormResidualContext", "NormRole", "NormTraits", "QuantActivationKind",
    "QuantActivationPolicy", "ResidualMode", "emit_parallel_moe_inputs",
    "build_post_norm_residual_ops", "build_pre_norm_ops", "build_tgr_attention_input", "canonicalize_norm_residual_graph", "emit_gamma_shift",
    "emit_scalar_norm", "emit_mhc_head", "emit_tgr_head",
    "emit_post_norm_residual", "emit_pre_norm", "emit_qk_norm", "emit_quant_activation", "emit_v_norm",
    "make_norm_context", "resolve_norm_traits", "resolve_quant_activation_policy",
]
