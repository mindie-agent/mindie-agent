# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified clean-sheet L5 normalization, activation quantization, and residual micro-capsule.

[Role] Emit typed SSA ``LogicalOpNode`` graphs strictly from structural traits for
  RMSNorm, fused AddRmsNorm/AddRmsNormQuant, Gemma unit-offset norms and external
  ``gamma_shift`` (``GAMMA_SOURCE``), sandwich/QK/V norms, HC, TGR, and AttnRes.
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
from mindie_agent.sim.ir.leaf_specs import (
    AttnResParams,
    HyperConnKernelSpec,
    MhcParams,
    TextGatedResidualParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, SourceBoundaryKind, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpQuantContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeProgramExecution,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    LogicalAbiDeclaration,
    OperandExecutionDeclaration,
    PortByteCount,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    CastConversionSpec,
    NormPointwiseSemantics,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.ssa.params import QuantPair
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, build_affine_realization
from mindie_agent.sim.resolve.scenario import ResolvedScenario
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
    tensor_bytes,
)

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
_ADD_RMS_NORM_BIAS_SOURCE = SourceRef(
    repository="vllm-ascend",
    revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
    relative_path="csrc/moe/add_rms_norm_bias/op_kernel/add_rms_norm_bias.h",
    source_sha256="5ad66e31f5cdea5c7c61ddf3bde84743deca97965381f049fd197a272a281eed",
).to_declaration("AddRmsNormBias")
_FP32_BYTES = 4
_NATIVE_NORM_DTYPES = frozenset({DTypeCode.BF16, DTypeCode.FP16})
_GEMMA_RMS_SOURCE_CLASS = Slot.of("GemmaRMSNorm")
_STATIC_QUANT_SYMBOL = Slot.of(SymbolName("AscendQuantV2"))
_STATIC_MLA_CONSUMER_ROLES: Mapping[str, str] = {
    "mla.q_a": "self_attn.q_a_proj",
    "mla.kv_a": "self_attn.kv_a_proj_with_mqa",
    "mla.q_b": "self_attn.q_b_proj",
    "mla.o": "self_attn.o_proj",
    "indexer.wq": "self_attn.q_b_proj",
}
_STATIC_MLA_LEAF_ROLES: Mapping[str, str] = {
    "q_a": "self_attn.q_a_proj",
    "q_a_proj": "self_attn.q_a_proj",
    "qkv_a_proj": "self_attn.q_a_proj",
    "kv_a": "self_attn.kv_a_proj_with_mqa",
    "kv_a_proj": "self_attn.kv_a_proj_with_mqa",
    "q_b": "self_attn.q_b_proj",
    "q_b_proj": "self_attn.q_b_proj",
    "o_proj": "self_attn.o_proj",
    "index_q": "self_attn.q_b_proj",
}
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
        return self.kind != "none"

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


@dataclass(frozen=True, slots=True)
class _NodePatch:
    semantic_kind: Slot[op_enums.KernelFamily] = EMPTY_SLOT
    native_kind: Slot[SymbolName] = EMPTY_SLOT
    kernel: Slot[SymbolName] = EMPTY_SLOT
    implementation: Slot[str] = EMPTY_SLOT
    native_source: Slot[DeclarationSource] = EMPTY_SLOT
    native_call: Slot[NativeCallDeclaration] = EMPTY_SLOT
    rms_norm_source_class: Slot[op_enums.RmsNormSourceClass] = EMPTY_SLOT
    pointwise: Slot[OpPointwiseContract] = EMPTY_SLOT
    quant: Slot[OpQuantContract] = EMPTY_SLOT
    norm_weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    hyper_conn: Slot[HyperConnKernelSpec] = EMPTY_SLOT
    extra_outputs: tuple[TensorSpec, ...] = ()
    outputs_override: tuple[TensorSpec, ...] = ()
    extra_inputs: tuple[tuple[TensorSpec, str, str], ...] = ()
    affine_realizations: tuple[AffinePortRealization, ...] = ()
    ports_override: Slot[OpPortContract] = EMPTY_SLOT
    primary_output: Slot[PortName] = EMPTY_SLOT
    source_boundary: Slot[SourceBoundaryKind] = EMPTY_SLOT
    clear_gamma_offset: bool = False
    semantic_family: Slot[OpFamilyId] = EMPTY_SLOT
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT
    clear_inputs: bool = False
    structure_subgraphs: tuple[StructureMembership, ...] = ()


@dataclass(slots=True)
class NormResidualContext:
    """Mutable builder-scoped context shared across norm, quant, and residual emitters."""

    builder: LogicalGraphBuilder
    layer_ctx: LayerBuildContext
    explain: ExplainAccumulator
    quant_policy: QuantActivationPolicy
    traits: NormTraits
    branch_states: dict[str, HyperConnBranchState] = field(default_factory=dict)
    node_patches: dict[str, _NodePatch] = field(default_factory=dict)
    last_residual: Slot[TensorValue] = EMPTY_SLOT
    last_quant_pair: Slot[QuantPair] = EMPTY_SLOT
    qk_local_stats: Slot[TensorValue] = EMPTY_SLOT
    qk_stats_ready: Slot[TensorValue] = EMPTY_SLOT


def _normalization_fact_dict(model: ModelSpec) -> Mapping[str, JsonValue]:
    for key, value in reversed(model.catalog_facts):
        if key == "normalization" and isinstance(value, Mapping):
            return value
    return {}


def _fact_bool(fact: Mapping[str, JsonValue], key: str) -> bool:
    return bool(raw) if type(raw := fact.get(key)) in {bool, int} else False


def _fact_float(fact: Mapping[str, JsonValue], key: str) -> float:
    return raw if type(raw := fact.get(key)) is float else float(raw) if type(raw) is int else 0.0


def _fact_int(fact: Mapping[str, JsonValue], key: str) -> int:
    return raw if type(raw := fact.get(key)) is int else 0


def resolve_norm_traits(plan: LayerPlan, model: ModelSpec) -> NormTraits:
    """Derive orthogonal normalization & residual traits without model-name checks (AG014)."""
    nf = _normalization_fact_dict(model)
    gamma_offset = 1.0 if plan.norm_unit_offset else _fact_float(nf, "norm_weight_offset")
    standalone_gemma = _fact_bool(nf, "standalone_gemma_rmsnorm")
    has_sandwich = bool(plan.has_sandwich_norm) or _fact_int(nf, "norms_per_layer") >= _SANDWICH_MIN_NORMS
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
        has_sandwich_norm=has_sandwich, has_layer_scalar=_fact_bool(nf, "layer_scalar"),
        has_v_norm=bool(plan.v_norm) or _fact_bool(nf, "v_norm"), qk_norm=bool(plan.qk_norm),
        qk_norm_full_hidden=bool(plan.qk_norm and model.fact_qk_norm_scope == "full_hidden"),
        fp32_residual=_fact_bool(nf, "fp32_residual"), residual_mode=residual_mode,
        hc_mult=hc_mult, hc_lowrank=hc_lowrank, hc_sinkhorn_iters=plan.hc_sinkhorn_iters,
        hc_final_collapse=plan.hc_final_collapse, residual_block_size=plan.residual_block_size,
    )


def resolve_quant_activation_policy(scenario: ResolvedScenario) -> QuantActivationPolicy:
    """Resolve active activation quantization policy purely from ``ResolvedScenario.quant``."""
    method = scenario.quant.quant_method.strip().lower()
    return QuantActivationPolicy.static_int8() if method in {"w8a8_static", "static_int8", "w8a8s"} else (
        QuantActivationPolicy.dynamic_int8() if method in {"w8a8", "w8a8_dynamic", "int8", "w4a8"} else
        QuantActivationPolicy.dynamic_fp8() if method in {"fp8", "fp8_e4m3", "fp8_e4m3fn", "w8a8_fp8"} else
        QuantActivationPolicy.dynamic_mxfp8() if method in {"mxfp8", "w8a8_mxfp8"} else
        QuantActivationPolicy.dynamic_mxfp4() if method in {"mxfp4", "w4a4", "w4a4_mxfp4"} else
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


def _use_external_gamma_shift(
    ctx: NormResidualContext, *, has_residual: bool, has_weight: bool, offset: float, is_2d: bool = True,
) -> bool:
    if not has_weight or offset != 1.0:
        return False
    arch = ctx.layer_ctx.replica_ctx.scenario.hardware.arch_family
    return has_residual or (arch == "A5" and is_2d and not ctx.traits.fp32_residual)


def emit_gamma_shift(
    ctx: NormResidualContext, width: int, dtype: DTypeCode, *, stem: str, prefix: str,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> tuple[str, TensorSpec]:
    """Emit caller-side ``aclnnAdds(gamma, 1.0)`` node tagged with ``GAMMA_SOURCE`` for static-gamma."""
    shift_stem, op_id = f"{stem}.gamma_shift", _full_op_id(prefix, f"{stem}.gamma_shift")
    ctx.builder.native_vector(((PortName("x"), ctx.builder.input("x", (width,), dtype)),), family=make_op_family("elementwise"), output_dtype=Slot.of(dtype), output_layout=Slot.of(TensorLayout.contiguous((width,))), name=shift_stem, capture=capture)
    gamma_spec, num_fmt = TensorSpec("gamma", (width,), dtype, tensor_bytes((width,), dtype)), Slot.of(op_enums.parse_numeric_format(dtype.value))
    ctx.node_patches[op_id] = _NodePatch(native_source=Slot.of(GAMMA_SOURCE), semantic_family=Slot.of(OpFamilyId("elementwise")), quant=Slot.of(OpQuantContract(input_format=num_fmt, output_format=num_fmt, weight_offset=Slot.of(1.0))), outputs_override=(gamma_spec,), ports_override=Slot.of(EMPTY_OP_PORT_CONTRACT), capture=capture, clear_inputs=True)
    return op_id, gamma_spec


def _record_norm_patch(
    ctx: NormResidualContext, op_id: str, shape: tuple[int, ...], dtype: DTypeCode, *,
    has_weight: bool = True, gamma_offset: float | None = None, record_reduction_width: bool = False,
    gamma_shift_edge: tuple[str, TensorSpec] | None = None, has_residual: bool = False,
    affine_realizations: tuple[AffinePortRealization, ...] = (),
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> None:
    if not shape:
        return
    traits, offset = ctx.traits, ctx.traits.gamma_offset if gamma_offset is None else gamma_offset
    width, arch = shape[-1], ctx.layer_ctx.replica_ctx.scenario.hardware.arch_family
    if gamma_shift_edge is not None:
        shift_id, shift_spec = gamma_shift_edge
        ctx.node_patches[op_id] = _NodePatch(native_kind=Slot.of(SymbolName("AddRmsNorm")) if has_residual else EMPTY_SLOT, pointwise=Slot.of(_norm_pw(traits.eps, width, gamma_offset=0.0, has_weight=True)), norm_weight_dtype=Slot.of(dtype), extra_inputs=((shift_spec, shift_id, shift_spec.name),), clear_gamma_offset=True, affine_realizations=affine_realizations, capture=capture)
        return
    use_gemma = has_weight and offset == 1.0 and not has_residual and (len(shape) != _HC_STREAM_BIAS or arch in {"A2", "A3"})
    if not use_gemma and not record_reduction_width and not affine_realizations and not capture.present:
        return
    pw = _norm_pw(traits.eps, width, gamma_offset=offset, has_weight=has_weight)
    if use_gemma:
        ctx.node_patches[op_id] = _NodePatch(native_kind=Slot.of(SymbolName(_GEMMA_NORM_SYMBOL)), native_call=Slot.of(_gemma_native_call(shape, dtype)), rms_norm_source_class=Slot.of("GemmaRMSNorm"), pointwise=Slot.of(pw), affine_realizations=affine_realizations, capture=capture)
    elif record_reduction_width or affine_realizations:
        ctx.node_patches[op_id] = _NodePatch(pointwise=Slot.of(pw), native_kind=Slot.of(SymbolName("RmsNorm")) if affine_realizations else EMPTY_SLOT, affine_realizations=affine_realizations, capture=capture)
    else:
        ctx.node_patches[op_id] = _NodePatch(capture=capture)


def _emit_fused_norm_quant(
    ctx: NormResidualContext, x: TensorValue, *, residual: TensorValue | None,
    stem: str, prefix: str, policy: QuantActivationPolicy,
) -> TensorValue:
    """Emit fused ``AddRmsNormQuant`` or ``RmsNormQuant`` (static/dynamic INT8, FP8, MXFP)."""
    if not policy.enabled:
        raise ModelingError("fused_norm_quant_requires_enabled_policy")
    traits, shape = ctx.traits, x.layout.shape
    rows, width, has_res = (prod(shape[:-1]) if len(shape) > 1 else 1), shape[-1], residual is not None
    norm_res = ctx.builder.norm(x, kind="add_rmsnorm" if has_res else "rmsnorm", residual=residual, eps=Slot.of(traits.eps), gamma_offset=traits.gamma_offset, has_weight=True, output_dtype=Slot.of(policy.payload_dtype), name=stem)
    if norm_res.residual.present:
        ctx.last_residual = norm_res.residual
    scale_shape: tuple[int, ...]
    if policy.kind in {"dynamic_mxfp8", "dynamic_mxfp4"}:
        group_size, scale_shape, native_name = _MX_GROUP_SIZE, _mx_scale_shape(rows, width), ("AddRmsNormDynamicMxQuant" if has_res else "RmsNormDynamicMxQuant")
    elif policy.kind == "dynamic_fp8":
        group_size = policy.group_size or _FP8_BLOCK_GROUP
        scale_shape, native_name = (rows, ceil(width / group_size)), ("AddRmsNormDynamicQuant" if has_res else "RmsNormDynamicQuant")
    elif policy.kind == "static_int8":
        group_size, scale_shape, native_name = width, (width,), ("AddRmsNormQuant" if has_res else "RmsNormQuant")
    else:
        group_size, scale_shape, native_name = width, (rows,), ("AddRmsNormDynamicQuant" if has_res else "RmsNormDynamicQuant")
    sem_kind: op_enums.KernelFamily = "add_rmsnorm_quant" if has_res else "rmsnorm_quant"
    scale_bytes, op_id = tensor_bytes(scale_shape, policy.scale_dtype), _full_op_id(prefix, stem)
    scale_spec = TensorSpec("activation_scales", scale_shape, policy.scale_dtype, scale_bytes)
    q_contract = OpQuantContract(source_dtype=Slot.of(x.dtype), input_dtype=Slot.of(x.dtype), output_dtype=Slot.of(policy.payload_dtype), input_format=Slot.of(op_enums.parse_numeric_format(x.dtype.value)), output_format=Slot.of(op_enums.parse_numeric_format(policy.payload_dtype.value)), activation_group_size=Slot.of(group_size), activation_scale_shape=Slot.of(scale_shape), activation_scale_format=Slot.of(op_enums.parse_scale_format(policy.scale_dtype.value)), activation_scale_bytes=Slot.of(float(scale_bytes)), norm_weight_dtype=Slot.of(x.dtype))
    ctx.node_patches[op_id] = _NodePatch(semantic_kind=Slot.of(sem_kind), native_kind=Slot.of(SymbolName(native_name)), pointwise=Slot.of(_norm_pw(traits.eps, width, gamma_offset=traits.gamma_offset, has_weight=True)), quant=Slot.of(q_contract), extra_outputs=(scale_spec,), primary_output=Slot.of(PortName("payload")))
    scale_val, payload_val = TensorValue(norm_res.normed.producer, policy.scale_dtype, TensorLayout.contiguous(scale_shape), "activation_scales", layout_kind="ND"), replace(norm_res.normed, output="payload")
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
    ctx.node_patches[_full_op_id(prefix, f"{block}.hc_values_fp32")] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("values_fp32"))))
    project = builder.matmul(values_fp32, weight_shape=(mixed, hc_dim), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name=f"{block}.hc_project", capture=cap)
    (inv_rms,) = builder.native_vector(((PortName("x"), values_fp32),), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_out(DTypeCode.FP32, (tokens, 1)), name=f"{block}.hc_inv_rms", capture=cap)
    ctx.node_patches[_full_op_id(prefix, f"{block}.hc_inv_rms")] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("inverse_rms"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))))
    (affine,) = builder.native_vector(((PortName("x"), project), (PortName("inv_rms"), inv_rms)), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_out(DTypeCode.FP32, (tokens, mixed)), name=f"{block}.hc_affine", capture=cap)
    ctx.node_patches[_full_op_id(prefix, f"{block}.hc_affine")] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("affine"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))))
    sinkhorn = builder.native_vector(
        ((PortName("x"), affine),), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_out(DTypeCode.FP32, (tokens, hc)),
        extra_outputs=(TensorGeometry(PortName("post"), Slot.of(DTypeCode.FP32), Slot.of((tokens, hc))), TensorGeometry(PortName("comb"), Slot.of(DTypeCode.FP32), Slot.of((tokens, hc, hc)))),
        name=f"{block}.hc_sinkhorn", capture=cap,
    )[0]
    ctx.node_patches[_full_op_id(prefix, f"{block}.hc_sinkhorn")] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("sinkhorn"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))), hyper_conn=Slot.of(HyperConnKernelSpec(variant="mhc_sinkhorn", tokens=tokens, hidden_size=hidden, dtype=DTypeCode.FP32, mhc=Slot.of(mhc_params))))
    (mixed_branch,) = builder.native_vector(((PortName("x"), stream_in), (PortName("weights"), sinkhorn)), family=mhc_fam, output_dtype=Slot.of(stream_in.dtype), native_call=_native_out(stream_in.dtype, (tokens, hidden)), name=f"{block}.hc_mix", capture=cap)
    mix_id = _full_op_id(prefix, f"{block}.hc_mix")
    ctx.node_patches[mix_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("pre_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))), hyper_conn=Slot.of(HyperConnKernelSpec(variant="mhc_pre_mix", tokens=tokens, hidden_size=hidden, dtype=stream_in.dtype, mhc=Slot.of(mhc_params))))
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
    block_tag: Literal["attention", "ffn"] = "attention" if role == "attention" else "ffn"
    group = StructureMembership(
        key=_full_op_id(prefix, f"{block}.hc_pre"), role=Slot.of("hc_pre"), block=Slot.of(block_tag),
        member_ids=(NodeId(norm_id), NodeId(down_id), NodeId(silu_id), NodeId(up_id), NodeId(mix_id)),
    )
    tgr_params = TextGatedResidualParams(hc_mult=hc, d_dim=hc_dim, rank=lr, has_gate=True, has_gamma=True)
    hc_out_spec = TensorSpec("output", (tokens, hc_dim), x.dtype, tensor_bytes((tokens, hc_dim), x.dtype))
    ctx.node_patches[norm_id] = _NodePatch(
        pointwise=Slot.of(replace(_norm_pw(traits.eps, hidden, gamma_offset=1.0, has_weight=True), hc_mult=Slot.of(hc))),
        outputs_override=(hc_out_spec,), ports_override=Slot.of(EMPTY_OP_PORT_CONTRACT), capture=cap, structure_subgraphs=(group,),
    )
    ctx.node_patches[down_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_down_inject"))), structure_subgraphs=(group,))
    ctx.node_patches[silu_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_silu"))), structure_subgraphs=(group,))
    ctx.node_patches[up_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_up"))), structure_subgraphs=(group,))
    ctx.node_patches[mix_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("gate_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))), hyper_conn=Slot.of(HyperConnKernelSpec(variant="text_gated_residual", tokens=tokens, hidden_size=hidden, dtype=x.dtype, text_gated=Slot.of(tgr_params))), structure_subgraphs=(group,))
    ctx.branch_states[role] = HyperConnBranchState("tgr", x, hc_down, hc, lr)
    _explain_op(ctx, mix_id, f"L{layer_idx} TGR pre-mix ({block}, mult={hc}, rank={lr})", "emits_tgr_pre", (("hc_mult", str(hc)), ("hc_lowrank", str(lr))))
    return mixed_branch


def _emit_attn_res_pre(ctx: NormResidualContext, x: TensorValue, *, layer_idx: int, role: NormRole, prefix: str, residual: TensorValue | None = None) -> TensorValue:
    """Emit native ``AttnResFwd`` prefix mix (binds ``attn_res_*``/``mlp_res_*``/``output_attn_res_*``)."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    tokens, hidden, block = x.layout.shape[0], rctx.model.hidden_size, _ROLE_TO_BLOCK[role]
    cap, res_blk = build_capture_declaration(rctx.step, tokens, layer_idx), max(1, traits.residual_block_size)
    bank_cap = max(1, ceil(max(1, len(rctx.model.layer_plans)) / res_blk))
    valid_blocks, dt, out_shape = (bank_cap if role == "final" else min(bank_cap, (layer_idx // res_blk) + 1)), Slot.of(x.dtype), (tokens, hidden)
    ins = [TensorGeometry(PortName("prefix_sum"), dt, Slot.of(out_shape), producer=Slot.of(NodeId(x.producer)), producer_port=Slot.of(PortName(str(x.output))))]
    named_in: list[tuple[PortName, TensorValue]] = [(PortName("prefix_sum"), x)]
    if residual is not None:
        ins.append(TensorGeometry(PortName("addend"), dt, Slot.of(out_shape), producer=Slot.of(NodeId(residual.producer)), producer_port=Slot.of(PortName(str(residual.output)))))
        named_in.append((PortName("addend"), residual))
    ins.extend((TensorGeometry(PortName("block_residual"), dt, Slot.of((tokens, bank_cap, hidden))), TensorGeometry(PortName("proj_weight"), dt, Slot.of((1, hidden))), TensorGeometry(PortName("norm_weight"), dt, Slot.of((hidden,)))))
    if role != "final":
        ins.append(TensorGeometry(PortName("output_norm_weight"), dt, Slot.of((hidden,))))
    outs = tuple(TensorGeometry(PortName(p), dt, Slot.of(out_shape)) for p in ("hidden_states", "prefix_out", "materialized"))
    call, stem = NativeCallDeclaration(abi_id=Slot.of(_ATTN_RES_ABI_ID), implementation=Slot.of(_ATTN_RES_IMPL), inputs=tuple(ins), outputs=outs, native_kinds=(_ATTN_RES_NATIVE_KIND,)), f"{block}.attn_res_fwd"
    ar_outs = builder.native_vector(tuple(named_in), family=make_op_family("attn_res_prefix"), output_dtype=dt, native_call=Slot.of(call), name=stem, capture=cap)
    mixed, op_id = ar_outs[0], _full_op_id(prefix, stem)
    if residual is not None:
        ctx.last_residual = Slot.of(ar_outs[1] if len(ar_outs) > 1 else mixed)
    ar_params = AttnResParams(bank_cap, valid_blocks, hidden * bank_cap, fuse_add=residual is not None, output_norm=role != "final", fused_chain=True, save_materialized=role != "final")
    ctx.node_patches[op_id] = _NodePatch(native_kind=Slot.of(SymbolName(_ATTN_RES_NATIVE_KIND)), implementation=Slot.of(_ATTN_RES_IMPL), native_call=Slot.of(call), source_boundary=Slot.of("kernel"), ports_override=Slot.of(OpPortContract(tensor_inputs=tuple(ins), tensor_outputs=outs, primary_output=Slot.of(PortName("hidden_states")))), hyper_conn=Slot.of(HyperConnKernelSpec(variant="attn_res_prefix", tokens=tokens, hidden_size=hidden, dtype=x.dtype, attn_res=Slot.of(ar_params))))
    _explain_op(ctx, op_id, f"L{layer_idx} AttnResFwd ({block})", "emits_attn_res", (("bank_capacity", str(bank_cap)),))
    return mixed


def _emit_hc_final_collapse(ctx: NormResidualContext, x: TensorValue, *, prefix: str) -> TensorValue:
    """Emit HC/TGR multi-stream final collapse head (binds ``hc_head_*`` + ``final_norm``)."""
    builder, rctx, traits = ctx.builder, ctx.layer_ctx.replica_ctx, ctx.traits
    tokens, hidden, hc, lr = x.layout.shape[0], rctx.model.hidden_size, traits.hc_mult, traits.hc_lowrank
    cap, hc_dim = build_capture_declaration(rctx.step, tokens, -1), hc * hidden
    if traits.residual_mode == "tgr":
        if x.layout.shape[-1] not in {hidden, hc_dim}:
            raise ModelingError(f"hc_stream_width_mismatch:got={x.layout.shape[-1]}:expected={hidden}_or_{hc_dim}")
        h_norm_raw = builder.norm(x, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=1.0, has_weight=True, name="final.hc_head_norm").normed
        h_norm = replace(h_norm_raw, layout=TensorLayout.contiguous((tokens, hc_dim)))
        h_down = builder.matmul(h_norm, weight_shape=(lr, hc_dim), transpose_b=True, name="final.hc_head_down", capture=cap)
        (h_silu,) = builder.native_vector(((PortName("x"), h_down),), family=make_op_family("activation"), output_dtype=Slot.of(h_down.dtype), native_call=_native_out(h_down.dtype, (tokens, lr)), name="final.hc_head_silu", capture=cap)
        h_up = builder.matmul(h_silu, weight_shape=(hc_dim, lr), transpose_b=True, name="final.hc_head_up", capture=cap)
        (collapsed,) = builder.native_vector(((PortName("norm"), h_norm), (PortName("up"), h_up)), family=make_op_family("mhc"), output_dtype=Slot.of(x.dtype), native_call=_native_out(x.dtype, (tokens, hidden)), name="final.hc_head_mix", capture=cap)
        n_id, d_id = _full_op_id(prefix, "final.hc_head_norm"), _full_op_id(prefix, "final.hc_head_down")
        s_id, u_id, m_id = _full_op_id(prefix, "final.hc_head_silu"), _full_op_id(prefix, "final.hc_head_up"), _full_op_id(prefix, "final.hc_head_mix")
        group = StructureMembership(
            key=_full_op_id(prefix, "final.hc_pre"), role=Slot.of("hc_pre"), block=Slot.of("head"),
            member_ids=(NodeId(n_id), NodeId(d_id), NodeId(s_id), NodeId(u_id), NodeId(m_id)),
        )
        hc_out_spec = TensorSpec("output", (tokens, hc_dim), x.dtype, tensor_bytes((tokens, hc_dim), x.dtype))
        ctx.node_patches[n_id] = _NodePatch(
            pointwise=Slot.of(replace(_norm_pw(traits.eps, hidden, gamma_offset=1.0, has_weight=True), hc_mult=Slot.of(hc))),
            outputs_override=(hc_out_spec,), ports_override=Slot.of(EMPTY_OP_PORT_CONTRACT), capture=cap, structure_subgraphs=(group,),
        )
        ctx.node_patches[d_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_head_down"))), structure_subgraphs=(group,))
        ctx.node_patches[s_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_silu"))), structure_subgraphs=(group,))
        ctx.node_patches[u_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("lowrank_head_up"))), structure_subgraphs=(group,))
        ctx.node_patches[m_id] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("gate_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))), structure_subgraphs=(group,))
        return collapsed
    stream_in = _ensure_hc_stream(builder, x, hidden=hidden, hc_mult=hc, block="final")
    proj = builder.matmul(stream_in, weight_shape=(hc, hc_dim), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name="hc_head_proj", capture=cap)
    sig = builder.vector_ssa(terms=(VectorTermBinding("head_sig", "unary", "sigmoid", ("x",), (tokens, hc), DTypeCode.FP32),), inputs=((PortName("x"), proj),), family=make_op_family("sigmoid"), name="hc_head_sigmoid", capture=cap)
    ctx.node_patches[_full_op_id(prefix, "hc_head_sigmoid")] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("final_collapse_sigmoid"))))
    (collapsed,) = builder.native_vector(((PortName("block_output"), sig), (PortName("residual"), stream_in)), family=make_op_family("mhc"), output_dtype=Slot.of(stream_in.dtype), native_call=_native_out(stream_in.dtype, (tokens, hidden)), name="hc_head_mix", capture=cap)
    ctx.node_patches[_full_op_id(prefix, "hc_head_mix")] = _NodePatch(pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of("final_collapse_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))))
    return _emit_scalar_norm(ctx, collapsed, stem="final_norm", prefix=prefix, residual=None)


def _emit_scalar_norm(
    ctx: NormResidualContext, x: TensorValue, *, stem: str, prefix: str, residual: TensorValue | None,
) -> TensorValue:
    traits, has_res, rctx = ctx.traits, residual is not None, ctx.layer_ctx.replica_ctx
    cap = build_capture_declaration(rctx.step, x.layout.shape[0], ctx.layer_ctx.layer_idx)
    ext_shift = _use_external_gamma_shift(ctx, has_residual=has_res, has_weight=True, offset=traits.gamma_offset)
    shift_edge = emit_gamma_shift(ctx, x.layout.shape[-1], x.dtype, stem=stem, prefix=prefix, capture=cap) if ext_shift else None
    eff_offset, op_id = (0.0 if ext_shift else traits.gamma_offset), _full_op_id(prefix, stem)
    res = ctx.builder.norm(x, kind="add_rmsnorm" if has_res else "rmsnorm", residual=residual, eps=Slot.of(traits.eps), gamma_offset=eff_offset, has_weight=True, name=stem)
    if has_res:
        ctx.last_residual = res.residual
    _record_norm_patch(ctx, op_id, x.layout.shape, x.dtype, gamma_offset=eff_offset, gamma_shift_edge=shift_edge, has_residual=has_res, capture=cap)
    return res.normed


def emit_pre_norm(
    ctx: NormResidualContext, x: TensorValue, *, layer_idx: int, role: NormRole, prefix: str,
    residual: TensorValue | None = None, fuse_quant: bool = False,
) -> TensorValue:
    """Emit trait-driven pre-branch normalization (RMSNorm, GemmaRmsNorm, AddRmsNorm[Quant], HC/TGR/AttnRes)."""
    traits = ctx.traits
    if role == "final" and traits.residual_mode in {"hc", "tgr"}:
        return _emit_hc_final_collapse(ctx, x, prefix=prefix)
    if role in {"attention", "ffn", "final"} and traits.residual_mode == "attn_res":
        mixed = _emit_attn_res_pre(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix, residual=residual)
        if role == "final":
            return _emit_scalar_norm(ctx, mixed, stem="final_norm", prefix=prefix, residual=None)
        return emit_quant_activation(ctx, mixed, layer_idx=layer_idx, role=role, prefix=prefix).payload if fuse_quant and ctx.quant_policy.enabled else mixed
    if role in {"attention", "ffn"} and traits.residual_mode == "tgr":
        if role == "attention" and x.producer.endswith((".attention.hc_gate_mix", ".sp_pre_attn_allgather")):
            return emit_quant_activation(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix).payload if fuse_quant and ctx.quant_policy.enabled else x
        mixed = _emit_tgr_pre(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix)
        return emit_quant_activation(ctx, mixed, layer_idx=layer_idx, role=role, prefix=prefix).payload if fuse_quant and ctx.quant_policy.enabled else mixed

    norm_in = _emit_hc_pre(ctx, x, layer_idx=layer_idx, role=role, prefix=prefix) if role in {"attention", "ffn"} and traits.residual_mode == "hc" else x
    eff_res = None if role in {"attention", "ffn"} and traits.residual_mode == "hc" else residual
    stem = "pre_ffn_norm" if role == "ffn" and traits.has_sandwich_norm else _ROLE_TO_NORM_STEM[role]
    if fuse_quant and ctx.quant_policy.enabled:
        return _emit_fused_norm_quant(ctx, norm_in, residual=eff_res, stem=stem, prefix=prefix, policy=ctx.quant_policy)

    normed = _emit_scalar_norm(ctx, norm_in, stem=stem, prefix=prefix, residual=eff_res)
    op_id = _full_op_id(prefix, stem)
    if eff_res is not None:
        _explain_op(ctx, op_id, f"L{layer_idx} fused AddRmsNorm ({role})", "emits_add_rmsnorm", (("gamma_offset", str(traits.gamma_offset)),))
    else:
        label = "GemmaRmsNorm" if traits.is_gemma_unit_offset and not _use_external_gamma_shift(ctx, has_residual=False, has_weight=True, offset=traits.gamma_offset) else "RMSNorm"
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
    if role in {"attention", "ffn"} and traits.residual_mode in {"hc", "tgr"}:
        state = ctx.branch_states.get(role)
        hc = state.hc_mult if state is not None else traits.hc_mult
        res_stream = (
            state.residual_stream
            if state is not None
            else (residual if traits.residual_mode == "tgr" else _ensure_hc_stream(builder, residual, hidden=hidden, hc_mult=hc, block=block))
        )
        eff_aux = aux_handle if aux_handle is not None else (state.aux_handle if state is not None else None)
        hc_inputs: list[tuple[PortName, TensorValue]] = [(PortName("x"), branch_out), (PortName("residual"), res_stream)]
        if eff_aux is not None:
            hc_inputs.append((PortName("aux"), eff_aux))
        (merged_stream,) = builder.native_vector(tuple(hc_inputs), family=make_op_family("mhc"), output_dtype=Slot.of(branch_out.dtype), native_call=_native_out(branch_out.dtype, (tokens, hc * hidden)), name=f"{block}.hc_post", accepts_strided=True, capture=cap)
        post_id = _full_op_id(prefix, f"{block}.hc_post")
        hc_role_name: Literal["post_mix", "combine"] = "combine" if traits.residual_mode == "tgr" else "post_mix"
        mhc_params = MhcParams(hc_mult=hc, n_mix=(_HC_STREAM_BIAS + hc) * hc)
        post_block: Literal["attention", "ffn"] = "attention" if role == "attention" else "ffn"
        post_group = StructureMembership(
            key=_full_op_id(prefix, f"{block}.hc_post_group"), role=Slot.of("hc_post"), block=Slot.of(post_block),
            member_ids=(NodeId(post_id),),
        )
        ctx.node_patches[post_id] = _NodePatch(
            pointwise=Slot.of(OpPointwiseContract(hc_role=Slot.of(hc_role_name), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))),
            hyper_conn=Slot.of(HyperConnKernelSpec(variant="mhc_post_mix", tokens=tokens, hidden_size=hidden, dtype=branch_out.dtype, mhc=Slot.of(mhc_params))),
            structure_subgraphs=(post_group,),
        )
        ctx.last_residual = Slot.of(merged_stream)
        _explain_op(ctx, post_id, f"L{layer_idx} {'TGR combine' if traits.residual_mode == 'tgr' else 'HC post-mix'} ({block})", "emits_hc_post", (("hc_mult", str(hc)), ("mode", traits.residual_mode)))
        return merged_stream

    addend = branch_out
    if traits.has_sandwich_norm and role in {"attention", "ffn", "post_attention", "post_ffn"}:
        post_stem = "post_attn_norm" if role in {"attention", "post_attention"} else "post_ffn_norm"
        addend = _emit_scalar_norm(ctx, branch_out, stem=post_stem, prefix=prefix, residual=None)
        _explain_op(ctx, _full_op_id(prefix, post_stem), f"L{layer_idx} sandwich {post_stem}", "emits_sandwich_post_norm", (("gamma_offset", str(traits.gamma_offset)),))

    if fuse_next_norm and not traits.has_sandwich_norm:
        next_role: NormRole = "ffn" if role == "attention" else "final"
        return emit_pre_norm(ctx, addend, layer_idx=layer_idx, role=next_role, prefix=prefix, residual=residual, fuse_quant=fuse_next_quant)

    merged = builder.vector_ssa(
        terms=(VectorTermBinding("sum_out", "binary", "add", ("x", "res"), addend.layout.shape, addend.dtype),),
        inputs=((PortName("x"), addend), (PortName("res"), residual)), family=make_op_family("add"), name=f"{block}_residual_add", capture=cap,
    )
    if traits.has_layer_scalar and role in {"ffn", "post_ffn"}:
        merged = builder.vector_ssa(
            terms=(VectorTermBinding("scaled_out", "binary", "mul", ("x", 1.0), merged.layout.shape, merged.dtype),),
            inputs=((PortName("x"), merged),), family=make_op_family("elementwise"), name="layer_scalar", capture=cap,
        )
        ctx.node_patches[_full_op_id(prefix, "layer_scalar")] = _NodePatch(native_kind=Slot.of(SymbolName("Mul")))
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
    _record_norm_patch(ctx, v_op_id, v_3d.layout.shape, v_3d.dtype, has_weight=False, gamma_offset=0.0, record_reduction_width=True, affine_realizations=v_reals)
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
            ctx.node_patches[stats_id] = _NodePatch(native_kind=Slot.of(SymbolName(stats_sym)), kernel=Slot.of(SymbolName(stats_sym)))
            stats_ready = builder.collective(local_stats, kind="allreduce", axis="tp", group_size=tp, name="qk_stats_allreduce", capture=cap) if tp > 1 else local_stats
            ctx.qk_local_stats, ctx.qk_stats_ready = Slot.of(local_stats), Slot.of(stats_ready)
            _explain_op(ctx, stats_id, f"L{layer_idx} full-hidden QK-Norm stats (tp={tp})", "reduces_full_hidden_qk_var", (("qk_norm_scope", "full_hidden"), ("tp", str(tp))), policy_node="policy:parallel")
            if fuse_full_hidden_into_rope:
                return stats_outs[1], stats_outs[2], stats_outs[3] if v_3d is not None else None
        ext_shift = _use_external_gamma_shift(
            ctx, has_residual=False, has_weight=True, offset=traits.gamma_offset,
            is_2d=len(q_3d.layout.shape) == _HC_STREAM_BIAS,
        )
        eff_off, q_op_id = (0.0 if ext_shift else traits.gamma_offset), _full_op_id(prefix, "q_norm")
        targets: list[tuple[str, str, str, TensorValue]] = [("q_norm", "query", "q", q_3d)] + ([("k_norm", "key", "k", k_3d)] if k_3d is not None and not shared_kv else [])
        normed_map: dict[str, TensorValue] = {}
        for stem, port_name, sfx, src in targets:
            shift = emit_gamma_shift(ctx, src.layout.shape[-1], src.dtype, stem=stem, prefix=prefix, capture=cap) if ext_shift else None
            out_v = builder.norm(src, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=eff_off, has_weight=True, name=stem, accepts_strided=True).normed
            reals = _slice_realization(qkv_slice_views.get(port_name) if qkv_slice_views else None, port_name=port_name, suffix=sfx, prefix=prefix)
            _record_norm_patch(ctx, _full_op_id(prefix, stem), src.layout.shape, src.dtype, gamma_offset=eff_off, record_reduction_width=True, gamma_shift_edge=shift, affine_realizations=reals, capture=cap)
            if stats_ready is not None:
                builder.add_control_dep(out_v, stats_ready)
            normed_map[stem] = out_v
        q_out = normed_map["q_norm"]
        if "k_norm" in normed_map:
            k_out = normed_map["k_norm"]
        _explain_op(ctx, q_op_id, f"L{layer_idx} {'full-hidden' if stats_ready is not None else 'per-head'} QK-Norm", "emits_qk_norm", (("head_dim", str(q_3d.layout.shape[-1])), ("shared_kv", str(shared_kv))))

    if emit_v_norm_op and traits.has_v_norm and v_3d is not None and not shared_kv:
        v_out = emit_v_norm(ctx, v_3d, layer_idx=layer_idx, prefix=prefix, slice_view=qkv_slice_views.get("value") if qkv_slice_views else None)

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
    if active.kind in {"dynamic_mxfp8", "dynamic_mxfp4"}:
        pair = ctx.builder.dynamic_mx_quant(x, dtype=active.payload_dtype, scale_dtype=active.scale_dtype, group=active.group_size or _MX_GROUP_SIZE, pack=active.pack or _MX_SCALE_PACK, name=stem, accepts_strided=True)
    elif active.kind == "dynamic_fp8":
        pair = ctx.builder.dynamic_quant(x, dtype=active.payload_dtype, scale_dtype=active.scale_dtype, group=active.group_size or _FP8_BLOCK_GROUP, pack=active.pack, name=stem, accepts_strided=True)
    elif active.kind == "static_int8":
        in_shape = x.layout.shape
        payload_spec = TensorSpec("payload", in_shape, DTypeCode.INT8, tensor_bytes(in_shape, DTypeCode.INT8))
        out_geom = TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of(in_shape))
        (payload_val,) = ctx.builder.native_vector(
            ((PortName("x"), x),), family=make_op_family("quantize"), output_dtype=Slot.of(DTypeCode.INT8),
            native_call=Slot.of(NativeCallDeclaration(native_kinds=("AscendQuantV2",), outputs=(out_geom,))),
            name=stem, accepts_strided=True,
        )
        ctx.node_patches[op_id] = _NodePatch(
            semantic_kind=Slot.of("quantize"), native_kind=_STATIC_QUANT_SYMBOL,
            source_boundary=Slot.of("kernel"),
            quant=Slot.of(OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(x.dtype.value)),
                output_format=Slot.of(op_enums.parse_numeric_format(DTypeCode.INT8.value)),
            )),
            outputs_override=(payload_spec,),
            ports_override=Slot.of(OpPortContract(
                tensor_outputs=(out_geom,), primary_output=Slot.of(PortName("payload")),
            )),
        )
        scale_val = TensorValue(payload_val.producer, DTypeCode.FP32, TensorLayout.contiguous((1,)), "scale", layout_kind="ND")
        pair = QuantPair(payload=replace(payload_val, output="payload"), scale=scale_val)
    else:
        pair = ctx.builder.dynamic_quant(x, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, group=0, pack=1, name=stem, accepts_strided=True)
    ctx.last_quant_pair = Slot.of(pair)
    _explain_op(ctx, op_id, f"L{layer_idx} activation quant ({active.kind}, {role})", "emits_activation_quant", (("quant_kind", active.kind), ("payload_dtype", active.payload_dtype.value)))
    return pair


def apply_norm_patches(nodes: list[LogicalOpNode], ctx: NormResidualContext) -> None:
    """Apply typed norm/quant/HC/AttnRes contracts collected on ``ctx`` onto ``LogicalOpNode``s."""
    if not ctx.node_patches:
        return
    for idx, node in enumerate(nodes):
        if (patch := ctx.node_patches.get(node.op_id)) is None:
            continue
        ex, low, pw, kernels = node.execution, node.execution.lowering, node.execution.pointwise, node.execution.kernels
        if (patch.native_kind.present or patch.kernel.present or patch.implementation.present
                or patch.native_source.present or patch.semantic_family.present
                or patch.native_call.present or patch.rms_norm_source_class.present
                or patch.structure_subgraphs):
            low = replace(
                low,
                native_kind=patch.native_kind if patch.native_kind.present else low.native_kind,
                kernel=patch.kernel if patch.kernel.present else low.kernel,
                implementation=patch.implementation if patch.implementation.present else low.implementation,
                native_source=patch.native_source if patch.native_source.present else low.native_source,
                semantic_family=patch.semantic_family if patch.semantic_family.present else low.semantic_family,
                native_implementation=patch.native_call if patch.native_call.present else low.native_implementation,
                rms_norm_source_class=patch.rms_norm_source_class if patch.rms_norm_source_class.present else low.rms_norm_source_class,
                structure_subgraphs=(*low.structure_subgraphs, *patch.structure_subgraphs) if patch.structure_subgraphs else low.structure_subgraphs,
            )
        pw = patch.pointwise.value if patch.pointwise.present else pw
        if patch.hyper_conn.present:
            kernels = Slot.of(replace(kernels.value if kernels.present else KernelExecutionDeclarations(), hyper_connection=patch.hyper_conn))
        ex = replace(ex, lowering=low, pointwise=pw, kernels=kernels)
        outputs = patch.outputs_override if patch.outputs_override else node.logical_outputs
        if patch.extra_outputs:
            seen = {spec.name for spec in outputs}
            outputs = (*outputs, *(spec for spec in patch.extra_outputs if spec.name not in seen))
        inputs, deps, prods = (() if patch.clear_inputs else node.logical_inputs), node.data_deps, node.input_producers
        if patch.extra_inputs:
            in_l, dep_l, prod_l = list(inputs), list(deps), list(prods)
            for spec, src_id, src_port in patch.extra_inputs:
                prod_l.append((len(in_l), src_id, src_port))
                in_l.append(spec)
                if src_id not in dep_l:
                    dep_l.append(src_id)
            inputs, deps, prods = tuple(in_l), tuple(dep_l), tuple(prod_l)
        ports = patch.ports_override.value if patch.ports_override.present else node.ports
        ports = replace(ports, primary_output=patch.primary_output) if patch.primary_output.present else ports
        ports = replace(ports, affine_realizations=patch.affine_realizations) if patch.affine_realizations else ports
        sem_kind = patch.semantic_kind.value if patch.semantic_kind.present else node.semantic_kind
        quant = patch.quant.value if patch.quant.present else node.quant
        quant = replace(quant, norm_weight_dtype=patch.norm_weight_dtype) if patch.norm_weight_dtype.present else quant
        sem = Slot.of(replace(node.semantics.value, gamma_offset=0.0)) if (patch.clear_gamma_offset and node.semantics.present and isinstance(node.semantics.value, NormPointwiseSemantics)) else node.semantics
        if patch.semantic_kind.present and sem_kind in {"add_rmsnorm_quant", "rmsnorm_quant"}:
            sem = Slot.of(NormPointwiseSemantics("add_rmsnorm" if sem_kind == "add_rmsnorm_quant" else "rmsnorm", pw.norm_eps, pw.norm_weight_offset.value_or(0.0), True, False, "pre_add_emit_both" if sem_kind == "add_rmsnorm_quant" else "none", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT))
        attrs = node.logical_attrs
        if (patch.native_kind.present or pw.hidden_size.present or pw.hc_mult.present
                or pw.norm_weight_offset.present or quant.norm_weight_dtype.present):
            attrs = replace(
                attrs,
                native_kind=patch.native_kind if patch.native_kind.present else attrs.native_kind,
                hidden_size=pw.hidden_size if pw.hidden_size.present else attrs.hidden_size,
                hc_mult=pw.hc_mult if pw.hc_mult.present else attrs.hc_mult,
                norm_weight_offset=pw.norm_weight_offset if pw.norm_weight_offset.present else attrs.norm_weight_offset,
                norm_weight_dtype=quant.norm_weight_dtype if quant.norm_weight_dtype.present else attrs.norm_weight_dtype,
            )
        nodes[idx] = replace(
            node, semantic_kind=sem_kind, logical_inputs=inputs, logical_outputs=outputs, data_deps=deps,
            input_producers=prods, ports=ports, quant=quant, logical_attrs=attrs, execution=ex, semantics=sem,
            source_boundary=patch.source_boundary.value if patch.source_boundary.present else node.source_boundary,
            capture=patch.capture if patch.capture.present else node.capture,
        )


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
    nodes = list(builder.emit_logical_nodes(stage=layer_ctx.stage, requests=layer_ctx.replica_ctx.request_ids, layer_idx=layer_ctx.layer_idx))
    apply_norm_patches(nodes, norm_ctx)
    return tuple(nodes), out


def build_post_norm_residual_ops(
    layer_ctx: LayerBuildContext, residual: TensorValue, branch_out: TensorValue, explain: ExplainAccumulator, *,
    role: NormRole, fuse_next_norm: bool = False, fuse_next_quant: bool = False, quant_policy: QuantActivationPolicy | None = None,
    aux_handle: TensorValue | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Standalone wrapper emitting ``(nodes, TensorValue)`` for one post-branch residual merge."""
    builder = _new_layer_builder(layer_ctx)
    norm_ctx = make_norm_context(builder, layer_ctx, explain, quant_policy=quant_policy)
    out = emit_post_norm_residual(norm_ctx, residual, branch_out, layer_idx=layer_ctx.layer_idx, role=role, prefix=layer_ctx.prefix, fuse_next_norm=fuse_next_norm, fuse_next_quant=fuse_next_quant, aux_handle=aux_handle)
    nodes = list(builder.emit_logical_nodes(stage=layer_ctx.stage, requests=layer_ctx.replica_ctx.request_ids, layer_idx=layer_ctx.layer_idx))
    apply_norm_patches(nodes, norm_ctx)
    return tuple(nodes), out


def _make_gamma_shift_node(anchor: LogicalOpNode, width: int, dt: DTypeCode) -> LogicalOpNode:
    num_fmt = Slot.of(op_enums.parse_numeric_format(dt.value))
    return LogicalOpNode(
        op_id=f"{anchor.op_id}.gamma_shift", semantic_kind="elementwise", layer_idx=anchor.layer_idx, role=anchor.role,
        logical_inputs=(), logical_outputs=(TensorSpec("gamma", (width,), dt, tensor_bytes((width,), dt)),),
        data_deps=(), control_deps=(), quant_role="vector", stage=anchor.stage, requests=anchor.requests,
        stream=anchor.stream, capture=anchor.capture, capture_intent=anchor.capture_intent, ports=EMPTY_OP_PORT_CONTRACT,
        quant=OpQuantContract(input_format=num_fmt, output_format=num_fmt, weight_offset=Slot.of(1.0)),
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("elementwise")), native_source=Slot.of(GAMMA_SOURCE))),
    )


def _redirect_residual_consumer(node: LogicalOpNode, old_id: str, new_id: str) -> LogicalOpNode:
    if old_id not in node.data_deps and old_id not in node.control_deps and not any(p == old_id for _, p, _ in node.input_producers):
        return node
    deps, cdeps = tuple(new_id if d == old_id else d for d in node.data_deps), tuple(new_id if d == old_id else d for d in node.control_deps)
    old_ports = {pn for _, p, pn in node.input_producers if p == old_id}
    prods = tuple((i, new_id, "residual") if p == old_id else (i, p, pn) for i, p, pn in node.input_producers)
    ins = tuple(replace(s, name="residual") if any(p == old_id and i == idx for i, p, _ in node.input_producers) else s for idx, s in enumerate(node.logical_inputs))
    sem = node.semantics
    if sem.present and isinstance(sem.value, VectorSemantics):
        sem = Slot.of(replace(sem.value, inputs=tuple((pn, replace(tc, producer_op_id=new_id, producer_port_name="residual") if tc.producer_op_id == old_id else tc) for pn, tc in sem.value.inputs)))
    ports = node.ports
    if ports.input_bindings.present:
        ports = replace(ports, input_bindings=Slot.of(tuple(replace(b, producer=NodeId(new_id), port=PortName("residual")) if b.producer.value == old_id else b for b in ports.input_bindings.value)))
    if ports.tensor_inputs:
        ports = replace(
            ports,
            tensor_inputs=tuple(
                replace(
                    g,
                    port=PortName("residual") if g.port.value in old_ports else g.port,
                    producer=Slot.of(NodeId(new_id)),
                    producer_port=Slot.of(PortName("residual")),
                )
                if g.producer.present and g.producer.value.value == old_id
                else g
                for g in ports.tensor_inputs
            ),
        )
    if ports.affine_realizations and old_ports:
        ports = replace(
            ports,
            affine_realizations=tuple(
                replace(
                    r,
                    port_name="residual" if r.port_name in old_ports else r.port_name,
                    operand_port="residual" if r.operand_port in old_ports else r.operand_port,
                )
                for r in ports.affine_realizations
            ),
        )
    return replace(node, data_deps=deps, control_deps=cdeps, input_producers=prods, logical_inputs=ins, semantics=sem, ports=ports)


def _dedupe_strs(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _redirect_quant_consumer(node: LogicalOpNode, old_id: str, new_id: str) -> LogicalOpNode:
    if old_id not in node.data_deps and old_id not in node.control_deps and not any(p == old_id for _, p, _ in node.input_producers):
        return node
    deps = _dedupe_strs(new_id if d == old_id else d for d in node.data_deps)
    cdeps = _dedupe_strs(new_id if d == old_id else d for d in node.control_deps)
    prods = tuple((i, new_id, pn) if p == old_id else (i, p, pn) for i, p, pn in node.input_producers)
    sem = node.semantics
    if sem.present and isinstance(sem.value, VectorSemantics):
        sem = Slot.of(replace(sem.value, inputs=tuple((pn, replace(tc, producer_op_id=new_id) if tc.producer_op_id == old_id else tc) for pn, tc in sem.value.inputs)))
    ports = node.ports
    if ports.input_bindings.present:
        ports = replace(ports, input_bindings=Slot.of(tuple(replace(b, producer=NodeId(new_id)) if b.producer.value == old_id else b for b in ports.input_bindings.value)))
    return replace(node, data_deps=deps, control_deps=cdeps, input_producers=prods, semantics=sem, ports=ports)


def _redirect_port_consumer(
    node: LogicalOpNode, old_id: str, new_id: str, new_port: str, *, match_port: str | None = None,
) -> LogicalOpNode:
    has_prod = any(p == old_id and (match_port is None or pn == match_port) for _, p, pn in node.input_producers)
    if not has_prod and old_id not in node.data_deps:
        return node
    matched_idx = {i for i, p, pn in node.input_producers if p == old_id and (match_port is None or pn == match_port)}
    if match_port is not None and node.input_producers and not matched_idx:
        return node
    prods = tuple((i, new_id, new_port) if i in matched_idx else (i, p, pn) for i, p, pn in node.input_producers)
    ins = tuple(replace(s, name=new_port) if idx in matched_idx else s for idx, s in enumerate(node.logical_inputs))
    still_uses_old = any(p == old_id for _, p, _ in prods)
    deps = _dedupe_strs(new_id if (d == old_id and not still_uses_old) else d for d in node.data_deps)
    if new_id not in deps:
        deps = (*deps, new_id)
    old_ports = {pn for i, _, pn in node.input_producers if i in matched_idx}
    ports = node.ports
    if ports.input_bindings.present:
        ports = replace(ports, input_bindings=Slot.of(tuple(
            replace(b, producer=NodeId(new_id), port=PortName(new_port))
            if b.producer.value == old_id and (match_port is None or b.port.value == match_port) else b
            for b in ports.input_bindings.value
        )))
    if ports.tensor_inputs:
        ports = replace(
            ports,
            tensor_inputs=tuple(
                replace(
                    g,
                    port=PortName(new_port) if g.port.value in old_ports else g.port,
                    producer=Slot.of(NodeId(new_id)),
                    producer_port=Slot.of(PortName(new_port)),
                )
                if g.producer.present and g.producer.value.value == old_id
                and (match_port is None or (g.producer_port.present and g.producer_port.value.value == match_port))
                else g
                for g in ports.tensor_inputs
            ),
        )
    if ports.affine_realizations and old_ports:
        ports = replace(
            ports,
            affine_realizations=tuple(
                replace(
                    r,
                    port_name=new_port if r.port_name in old_ports else r.port_name,
                    operand_port=new_port if r.operand_port in old_ports else r.operand_port,
                )
                for r in ports.affine_realizations
            ),
        )
    return replace(node, data_deps=deps, input_producers=prods, logical_inputs=ins, ports=ports)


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
        (raw_node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
        ar_params = AttnResParams(self.capacity, valid_blocks, hidden * self.capacity, fuse_add=addend_val is not None, output_norm=output_norm, fused_chain=True, save_materialized=False)
        node = replace(
            raw_node,
            data_deps=deps,
            source_boundary="kernel",
            ports=OpPortContract(tensor_inputs=tuple(ins), tensor_outputs=tuple(outs), primary_output=Slot.of(PortName("hidden_states"))),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(
                    native_kind=Slot.of(SymbolName(_ATTN_RES_NATIVE_KIND)),
                    implementation=Slot.of(_ATTN_RES_IMPL),
                    program_execution=Slot.of(NativeProgramExecution(submitted_kernels=Slot.of(1))),
                ),
                kernels=Slot.of(KernelExecutionDeclarations(hyper_connection=Slot.of(HyperConnKernelSpec(variant="attn_res_prefix", tokens=tokens, hidden_size=hidden, dtype=dt_code, attn_res=Slot.of(ar_params))))),
            ),
            capture=cap,
        )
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


def adapt_parallel_dense_moe_norms(
    lctx: LayerBuildContext, ffn_nodes: tuple[LogicalOpNode, ...], explain: ExplainAccumulator,
) -> tuple[LogicalOpNode, ...]:
    """Emit sandwich parallel dense+MoE norms (``pre_experts_norm``, ``router_norm``, ``post_experts_norm``)."""
    plan, rctx, prefix = lctx.plan, lctx.replica_ctx, lctx.prefix
    if not (plan.has_sandwich_norm and plan.ffn == "moe" and plan.num_shared_experts > 0):
        return ffn_nodes
    norm2_id, pack_id, router_id = f"{prefix}.norm2", f"{prefix}.pack", f"{prefix}.router"
    unpack_id, join_id, add_id = f"{prefix}.unpack", f"{prefix}.join", f"{prefix}.ffn_residual_add"
    norm2 = next((n for n in ffn_nodes if n.op_id == norm2_id), None)
    if norm2 is None or not norm2.logical_outputs:
        return ffn_nodes
    traits = resolve_norm_traits(plan, rctx.model)
    norm_shape, norm_dt = norm2.logical_outputs[0].shape, norm2.logical_outputs[0].dtype
    cap = build_capture_declaration(rctx.step, norm_shape[0], lctx.layer_idx)
    res_add_id = f"{prefix}.attn_residual_add"
    split_norm2 = norm2.semantic_kind == "add_rmsnorm" and len(norm2.logical_inputs) == _HC_STREAM_BIAS
    b = _new_layer_builder(lctx)
    if split_norm2:
        in0, in1 = norm2.logical_inputs[0], norm2.logical_inputs[1]
        p0, p1 = norm2.input_producers[0], norm2.input_producers[1]
        v0 = TensorValue(p0[1], in0.dtype, TensorLayout.contiguous(in0.shape), p0[2], layout_kind="ND")
        v1 = TensorValue(p1[1], in1.dtype, TensorLayout.contiguous(in1.shape), p1[2], layout_kind="ND")
        res_v = b.vector_ssa(terms=(VectorTermBinding("sum_out", "binary", "add", ("x", "res"), norm_shape, norm_dt),), inputs=((PortName("x"), v0), (PortName("res"), v1)), family=make_op_family("add"), name="attn_residual_add", capture=cap)
        res_src_id, res_src_port = res_add_id, "output"
    else:
        res_src_id = norm2.op_id
        res_src_port = "residual" if any(s.name == "residual" for s in norm2.logical_outputs) else norm2.logical_outputs[0].name
        res_v = TensorValue(res_src_id, norm_dt, TensorLayout.contiguous(norm_shape), res_src_port, layout_kind="ND")
    pre_exp_v = b.norm(res_v, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=traits.gamma_offset, has_weight=True, name="pre_experts_norm").normed
    r_norm_v = b.norm(res_v, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=traits.gamma_offset, has_weight=True, name="router_norm").normed
    (r_sc_v,) = b.native_vector(((PortName("x1"), r_norm_v),), family=make_op_family("elementwise"), output_dtype=Slot.of(norm_dt), name="router_scalar", capture=cap)
    (r_dim_v,) = b.native_vector(((PortName("x1"), r_sc_v),), family=make_op_family("elementwise"), output_dtype=Slot.of(norm_dt), name="router_dim_scale", capture=cap)
    pre_built = list(b.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx))
    fmt = Slot.of(op_enums.parse_numeric_format(norm_dt.value))
    mul_exec = OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("elementwise")), native_kind=Slot.of(SymbolName("Mul"))))
    mul_quant = OpQuantContract(input_format=fmt, output_format=fmt)
    width = norm_shape[-1]
    patched_pre: list[LogicalOpNode] = []
    router_scalar_id, router_dim_id = f"{prefix}.router_scalar", f"{prefix}.router_dim_scale"
    for pn in pre_built:
        if pn.op_id in {router_scalar_id, router_dim_id}:
            p_w = 1 if pn.op_id == router_scalar_id else width
            pn = replace(pn, quant=mul_quant, execution=mul_exec, ports=OpPortContract(tensor_inputs=(TensorGeometry(PortName("x1"), shape=Slot.of(norm_shape)), TensorGeometry(PortName("x2"), shape=Slot.of((p_w,))))))
        patched_pre.append(pn)
    shared_out = next(
        (n for n in ffn_nodes if n.op_id == f"{prefix}.shared.allreduce"),
        next((n for n in ffn_nodes if n.op_id == f"{prefix}.shared.down"), None),
    )
    post_dense_nodes: tuple[LogicalOpNode, ...] = ()
    post_dense_id = f"{prefix}.post_dense_norm"
    if shared_out is not None and shared_out.logical_outputs and not any(n.op_id == post_dense_id for n in ffn_nodes):
        s_spec = shared_out.logical_outputs[0]
        db = _new_layer_builder(lctx)
        s_val = TensorValue(shared_out.op_id, s_spec.dtype, TensorLayout.contiguous(s_spec.shape), s_spec.name, layout_kind="ND")
        db.norm(s_val, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=traits.gamma_offset, has_weight=True, name="post_dense_norm")
        post_dense_nodes = db.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
    ffn_by_id = {n.op_id: n for n in ffn_nodes}
    join_node = ffn_by_id.get(join_id)
    routed_out: LogicalOpNode | None = None
    if join_node is not None:
        shared_id = shared_out.op_id if shared_out is not None else ""
        for dep_id in (*(p for _, p, _ in join_node.input_producers), *join_node.data_deps):
            if dep_id and dep_id != shared_id and dep_id != post_dense_id and ".shared." not in dep_id:
                cand = ffn_by_id.get(dep_id)
                if cand is not None and cand.logical_outputs:
                    routed_out = cand
                    break
    if routed_out is None:
        for cand_id in (f"{prefix}.moe_sp_trim", f"{prefix}.moe_sp_gather", unpack_id, f"{prefix}.combine"):
            cand = ffn_by_id.get(cand_id)
            if cand is not None and cand.logical_outputs:
                routed_out = cand
                break
    post_exp_nodes: tuple[LogicalOpNode, ...] = ()
    post_exp_id = f"{prefix}.post_experts_norm"
    if (
        join_node is not None
        and routed_out is not None
        and routed_out.logical_outputs
        and not any(n.op_id == post_exp_id for n in ffn_nodes)
    ):
        u_spec = routed_out.logical_outputs[0]
        pb = _new_layer_builder(lctx)
        u_val = TensorValue(routed_out.op_id, u_spec.dtype, TensorLayout.contiguous(u_spec.shape), u_spec.name, layout_kind="ND")
        pb.norm(u_val, kind="rmsnorm", eps=Slot.of(traits.eps), gamma_offset=traits.gamma_offset, has_weight=True, name="post_experts_norm")
        post_exp_nodes = pb.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
    routed_entry_ids = frozenset({
        pack_id, f"{prefix}.dispatch", f"{prefix}.moe_quant", f"{prefix}.moe_dispatch", f"{prefix}.mc2_dispatch",
    })
    has_named_routed = any(n.op_id in routed_entry_ids and norm2_id in n.data_deps for n in ffn_nodes)
    out: list[LogicalOpNode] = []
    for node in ffn_nodes:
        if node.op_id == norm2_id:
            if split_norm2:
                out.append(patched_pre[0])
                sem = Slot.of(replace(node.semantics.value, op_kind="rmsnorm", residual_order="none")) if (node.semantics.present and isinstance(node.semantics.value, NormPointwiseSemantics)) else node.semantics
                out.append(replace(
                    node, semantic_kind="rmsnorm", data_deps=(res_add_id,),
                    logical_inputs=(TensorSpec("output", norm_shape, norm_dt, tensor_bytes(norm_shape, norm_dt)),),
                    input_producers=((0, res_add_id, "output"),), logical_outputs=node.logical_outputs[:1],
                    ports=replace(node.ports, tensor_inputs=node.ports.tensor_inputs[:1], tensor_outputs=node.ports.tensor_outputs[:1], input_bindings=EMPTY_SLOT),
                    semantics=sem,
                ))
                out.extend(patched_pre[1:])
            else:
                out.append(node)
                out.extend(patched_pre)
            continue
        cur = node
        if cur.op_id in routed_entry_ids or (
            not has_named_routed and norm2_id in cur.data_deps
            and cur.op_id not in {router_id, add_id} and ".shared." not in cur.op_id
        ):
            cur = _redirect_port_consumer(cur, norm2_id, pre_exp_v.producer, "output", match_port="output")
        elif cur.op_id == router_id:
            cur = _redirect_port_consumer(cur, norm2_id, r_dim_v.producer, "output", match_port="output")
        elif cur.op_id == join_id:
            if post_exp_nodes and routed_out is not None:
                cur = _redirect_port_consumer(cur, routed_out.op_id, post_exp_id, "output")
            if post_dense_nodes and shared_out is not None:
                cur = _redirect_port_consumer(cur, shared_out.op_id, post_dense_id, "output")
        elif cur.op_id == add_id and split_norm2:
            cur = _redirect_port_consumer(cur, norm2_id, res_add_id, "output", match_port="residual")
        out.append(cur)
        if routed_out is not None and cur.op_id == routed_out.op_id and post_exp_nodes:
            out.extend(post_exp_nodes)
        if shared_out is not None and cur.op_id == shared_out.op_id and post_dense_nodes:
            out.extend(post_dense_nodes)
    explain.add_node(f"op:{prefix}.router_norm", "logical_op", f"L{lctx.layer_idx} sandwich parallel MoE norms")
    explain.link("policy:model_structure", f"op:{prefix}.router_norm", "emits_parallel_moe_norms")
    return tuple(out)


def _capture_compatible(a: LogicalOpNode, b: LogicalOpNode) -> bool:
    return a.capture_intent == b.capture_intent and (not (a.capture.present and b.capture.present) or (a.capture.value.mode == b.capture.value.mode and a.capture.value.graph_captured == b.capture.value.graph_captured))


def _norm_only_residual_externally_used(norm: LogicalOpNode, quant_id: str, users: Mapping[str, list[str]], by_id: Mapping[str, LogicalOpNode]) -> bool:
    for uid in (u if (u := users.get(norm.op_id)) is not None else ()):
        if uid == quant_id:
            continue
        consumer = by_id.get(uid)
        if consumer is None:
            return False
        prods = [pn for _, p, pn in consumer.input_producers if p == norm.op_id]
        if prods:
            if any(pn != "residual" for pn in prods):
                return False
        elif consumer.ports.input_bindings.present:
            b_ports = [b.port.value for b in consumer.ports.input_bindings.value if b.producer.value == norm.op_id]
            if not b_ports or any(pn != "residual" for pn in b_ports):
                return False
        elif norm.op_id in consumer.data_deps:
            return False
    return True


def _strip_static_scale_consumer(node: LogicalOpNode, quant_id: str) -> LogicalOpNode:
    if quant_id not in node.data_deps and not any(p == quant_id for _, p, _ in node.input_producers):
        return node
    kept_idx: list[int] = []
    new_prods: list[tuple[int, str, str]] = []
    for idx, prod_id, port_name in node.input_producers:
        if prod_id == quant_id and port_name in {"activation_scales", "scale"}:
            continue
        new_prods.append((len(kept_idx), prod_id, port_name))
        kept_idx.append(idx)
    new_ins = (
        tuple(node.logical_inputs[i] for i in kept_idx if i < len(node.logical_inputs))
        if node.input_producers else node.logical_inputs
    )
    ports = node.ports
    if ports.tensor_inputs:
        t_in = tuple(
            g for g in ports.tensor_inputs
            if not (
                g.producer.present and g.producer.value.value == quant_id
                and (
                    (g.producer_port.present and g.producer_port.value.value in {"activation_scales", "scale"})
                    or g.port.value in {"activation_scales", "scale"}
                )
            )
        )
        ports = replace(ports, tensor_inputs=t_in)
    if ports.input_bindings.present:
        filtered = tuple(
            b for b in ports.input_bindings.value
            if not (b.producer.value == quant_id and b.port.value in {"activation_scales", "scale"})
        )
        ports = replace(ports, input_bindings=Slot.of(filtered))
    scale_fmt = node.quant.scale_format if node.quant.scale_format.present else node.quant.activation_scale_format
    q_up = replace(
        node.quant,
        activation_group_size=EMPTY_SLOT,
        activation_scale_shape=EMPTY_SLOT,
        activation_scale_format=EMPTY_SLOT,
        activation_scale_bytes=EMPTY_SLOT,
        scale_format=scale_fmt,
    )
    return replace(node, logical_inputs=new_ins, input_producers=tuple(new_prods), ports=ports, quant=q_up)


def _consumer_static_role(consumer: LogicalOpNode, model: ModelSpec) -> str:
    if consumer.semantic_kind != "gemm":
        return ""
    if 0 <= consumer.layer_idx < len(model.layer_plans):
        plan = model.layer_plans[consumer.layer_idx]
        if plan.attention != "mla":
            return ""
        if plan.q_lora_rank == 0 and consumer.op_id.rsplit(".", 1)[-1] == "q_proj":
            return ""
    if consumer.logical_attrs.linear_role.present:
        role_val = consumer.logical_attrs.linear_role.value.value
        if role_val in _STATIC_MLA_CONSUMER_ROLES:
            return _STATIC_MLA_CONSUMER_ROLES[role_val]
    leaf = consumer.op_id.rsplit(".", 1)[-1]
    if leaf in _STATIC_MLA_LEAF_ROLES:
        return _STATIC_MLA_LEAF_ROLES[leaf]
    return ""


def _lower_static_act_quant_pass(
    work: list[LogicalOpNode], *, model: ModelSpec, arch_family: str, static_quant_roles: frozenset[str],
) -> list[LogicalOpNode]:
    """Convert A3 static per-tensor INT8 MLA quantizers to 1-output ``AscendQuantV2``."""
    if arch_family != "A3" or not static_quant_roles:
        return work
    by_id, users = {n.op_id: n for n in work}, dict[str, list[str]]()
    for n in work:
        for dep in n.data_deps:
            users.setdefault(dep, []).append(n.op_id)
    static_q_ids: set[str] = set()
    for node in work:
        if (node.semantic_kind != "quantize" or node.source_boundary
                or not node.logical_outputs or node.logical_outputs[0].dtype != DTypeCode.INT8
                or node.execution.lowering.native_kind == _STATIC_QUANT_SYMBOL):
            continue
        cons_ids = users.get(node.op_id)
        if not cons_ids:
            continue
        matched_all = True
        for cid in cons_ids:
            cons = by_id.get(cid)
            if cons is None:
                matched_all = False
                break
            role = _consumer_static_role(cons, model)
            alt_role = f"mla.{role.removeprefix('self_attn.')}" if role.startswith("self_attn.") else ""
            if not role or (role not in static_quant_roles and alt_role not in static_quant_roles):
                matched_all = False
                break
        if matched_all:
            static_q_ids.add(node.op_id)
    if not static_q_ids:
        return work
    out: list[LogicalOpNode] = []
    for node in work:
        if node.op_id in static_q_ids:
            pay = node.logical_outputs[0]
            in_dt = node.logical_inputs[0].dtype if node.logical_inputs else DTypeCode.BF16
            out_geom = TensorGeometry(PortName("y"), Slot.of(pay.dtype), Slot.of(pay.shape))
            q_up = replace(
                node.quant,
                input_format=Slot.of(op_enums.parse_numeric_format(in_dt.value)),
                output_format=Slot.of(op_enums.parse_numeric_format(pay.dtype.value)),
                activation_group_size=EMPTY_SLOT,
                activation_scale_shape=EMPTY_SLOT,
                activation_scale_format=EMPTY_SLOT,
                activation_scale_bytes=EMPTY_SLOT,
            )
            low = replace(node.execution.lowering, native_kind=_STATIC_QUANT_SYMBOL)
            attrs = replace(node.logical_attrs, native_kind=_STATIC_QUANT_SYMBOL)
            out.append(replace(
                node,
                source_boundary="kernel",
                logical_outputs=(pay,),
                logical_attrs=attrs,
                ports=replace(node.ports, primary_output=Slot.of(PortName(pay.name)), tensor_outputs=(out_geom,)),
                quant=q_up,
                execution=replace(node.execution, lowering=low),
            ))
            continue
        cur = node
        for qid in static_q_ids:
            if qid in cur.data_deps:
                cur = _strip_static_scale_consumer(cur, qid)
        out.append(cur)
    return out


def _has_int4_quantize(work: Sequence[LogicalOpNode]) -> bool:
    return any(
        n.semantic_kind == "quantize"
        and n.logical_outputs
        and n.logical_outputs[0].dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}
        for n in work
    )


def _feeds_msa_packed_qkv(
    q: LogicalOpNode, users: Mapping[str, list[str]], by_id: Mapping[str, LogicalOpNode],
) -> bool:
    if q.op_id not in users:
        return False
    return any(
        any(p.port.value == "index_query" for p in by_id[u].ports.packed_projection_slices)
        for u in users[q.op_id]
        if u in by_id
    )


def _fuse_add_rmsnorm_quant_pass(work: list[LogicalOpNode], traits_of: Callable[[LogicalOpNode], NormTraits | None]) -> list[LogicalOpNode]:
    if _has_int4_quantize(work):
        return work
    by_id, users = {n.op_id: n for n in work}, dict[str, list[str]]()
    for n in work:
        for dep in (*n.data_deps, *n.control_deps):
            users.setdefault(dep, []).append(n.op_id)
    fuse_q, removed_q = dict[str, str](), set[str]()
    mx_scale_fmt = Slot.of(op_enums.parse_scale_format(DTypeCode.FP8_E8M0.value))
    for q in work:
        if (q.semantic_kind != "quantize" or q.source_boundary or q.control_deps or len(q.data_deps) != 1
                or q.execution.lowering.native_kind == _STATIC_QUANT_SYMBOL
                or len(q.logical_outputs) < _HC_STREAM_BIAS or q.logical_outputs[0].dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}):
            continue
        norm = by_id.get(q.data_deps[0])
        if (norm is None or norm.semantic_kind != "add_rmsnorm" or norm.source_boundary or norm.execution.lowering.native_implementation.present
                or not norm.logical_outputs or len(norm.logical_outputs[0].shape) != _HC_STREAM_BIAS
                or norm.logical_outputs[0].dtype not in {DTypeCode.BF16, DTypeCode.FP16}
                or norm.logical_outputs[0].shape != q.logical_outputs[0].shape
                or norm.stage != q.stage or norm.stream != q.stream or not _capture_compatible(norm, q)
                or norm.op_id in fuse_q or not any(s.name == "residual" for s in norm.logical_outputs)):
            continue
        tr = traits_of(norm)
        offset = tr.gamma_offset if tr is not None else norm.execution.pointwise.norm_weight_offset.value_or(0.0)
        is_mx = q.logical_outputs[1].dtype == DTypeCode.FP8_E8M0 or q.quant.activation_scale_format == mx_scale_fmt
        if q.logical_outputs[0].dtype == DTypeCode.FP8_E4M3 and (not is_mx or (q.quant.activation_group_size.value_or(0) > 0 and offset == 0.0)):
            continue
        if offset not in {0.0, 1.0} or (
            offset != 0.0 and (
                _feeds_msa_packed_qkv(q, users, by_id)
                or any(d.endswith((".sp_pre_ffn_allgather", ".sp_pre_ffn_allgather_view")) for d in norm.data_deps)
            )
        ):
            continue
        if not _norm_only_residual_externally_used(norm, q.op_id, users, by_id):
            continue
        fuse_q[norm.op_id] = q.op_id
        removed_q.add(q.op_id)
    if not fuse_q:
        return work
    redirects, fused_list = dict[str, str](), list[LogicalOpNode]()
    gamma_source_slot = Slot.of(GAMMA_SOURCE)
    for node in work:
        if node.op_id in removed_q:
            continue
        cur = node
        for old_id, new_id in redirects.items():
            cur = _redirect_quant_consumer(cur, old_id, new_id)
        if cur.op_id in fuse_q:
            q = by_id[fuse_q[cur.op_id]]
            res_spec = next(s for s in cur.logical_outputs if s.name == "residual")
            payload_spec, scale_spec = q.logical_outputs[0], q.logical_outputs[1]
            (_, width), src_dt = cur.logical_outputs[0].shape, cur.logical_outputs[0].dtype
            mx_scale_fmt = Slot.of(op_enums.parse_scale_format(DTypeCode.FP8_E8M0.value))
            is_mx = scale_spec.dtype == DTypeCode.FP8_E8M0 or q.quant.activation_scale_format == mx_scale_fmt
            native_name = "AddRmsNormDynamicMxQuant" if is_mx else "AddRmsNormDynamicQuant"
            tr = traits_of(cur)
            eps = tr.eps if tr is not None else cur.execution.pointwise.norm_eps.value_or(1e-6)
            offset = tr.gamma_offset if tr is not None else cur.execution.pointwise.norm_weight_offset.value_or(0.0)
            has_gamma_dep = any((s := by_id.get(d)) is not None and s.execution.lowering.native_source == gamma_source_slot for d in cur.data_deps)
            gamma_dt = cur.quant.norm_weight_dtype.value_or(src_dt)
            fused_deps, fused_ins, fused_prods = cur.data_deps, cur.logical_inputs, cur.input_producers
            if offset == 1.0 and not has_gamma_dep:
                shift = _make_gamma_shift_node(cur, width, gamma_dt)
                g_spec = shift.logical_outputs[0]
                fused_list.append(shift)
                fused_deps = (*fused_deps, shift.op_id)
                fused_prods = (*fused_prods, (len(fused_ins), shift.op_id, g_spec.name))
                fused_ins = (*fused_ins, g_spec)
            fused_q = replace(q.quant, source_dtype=Slot.of(src_dt), input_dtype=Slot.of(src_dt), norm_weight_dtype=Slot.of(gamma_dt))
            low = replace(cur.execution.lowering, native_kind=Slot.of(SymbolName(native_name)))
            sem = Slot.of(NormPointwiseSemantics("add_rmsnorm", Slot.of(eps), 0.0, True, False, "pre_add_emit_both", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT))
            t_outs = (
                TensorGeometry(PortName(payload_spec.name), Slot.of(payload_spec.dtype), Slot.of(payload_spec.shape)),
                TensorGeometry(PortName(scale_spec.name), Slot.of(scale_spec.dtype), Slot.of(scale_spec.shape)),
                TensorGeometry(PortName("residual"), Slot.of(res_spec.dtype), Slot.of(res_spec.shape)),
            )
            cur = replace(
                cur, semantic_kind="add_rmsnorm_quant",
                data_deps=fused_deps, logical_inputs=fused_ins, input_producers=fused_prods,
                logical_outputs=(payload_spec, scale_spec, res_spec),
                quant=fused_q, semantics=sem,
                ports=replace(cur.ports, primary_output=Slot.of(PortName(payload_spec.name)), tensor_outputs=t_outs),
                execution=replace(cur.execution, lowering=low, pointwise=_norm_pw(eps, width, gamma_offset=0.0, has_weight=True)),
            )
            redirects[q.op_id] = cur.op_id
        fused_list.append(cur)
    return fused_list


def _fuse_rmsnorm_dynamic_quant_pass(
    work: list[LogicalOpNode], traits_of: Callable[[LogicalOpNode], NormTraits | None], *, model: ModelSpec,
) -> list[LogicalOpNode]:
    """Fuse standalone ``rmsnorm -> dynamic INT8/MXFP8 quantize`` into ``RmsNormDynamic[Mx]Quant`` (``W_REF`` parity)."""
    if _has_int4_quantize(work):
        return work
    hidden_size, plans = model.hidden_size, model.layer_plans
    has_gated_ring = any(p.compressor_kind == "gated_ring" for p in plans)
    by_id, users = {n.op_id: n for n in work}, dict[str, list[str]]()
    for n in work:
        for dep in (*n.data_deps, *n.control_deps):
            users.setdefault(dep, []).append(n.op_id)
    mx_scale_fmt = Slot.of(op_enums.parse_scale_format(DTypeCode.FP8_E8M0.value))
    inpl_rot_sym = Slot.of(SymbolName("InplacePartialRotaryMul"))
    inpl_rot_counts: dict[tuple[int, int], int] = {}
    inverse_rot_layers: set[tuple[int, int]] = set()
    for n in work:
        if n.execution.lowering.native_kind == inpl_rot_sym:
            layer_key = (n.stage, n.layer_idx)
            inpl_rot_counts[layer_key] = inpl_rot_counts.get(layer_key, 0) + 1
            if n.execution.attention.inverse == Slot.of(True):
                inverse_rot_layers.add(layer_key)
    opaque_layers = frozenset(inverse_rot_layers) | frozenset(
        k for k, cnt in inpl_rot_counts.items() if cnt >= _SANDWICH_MIN_NORMS - 1
    )
    fuse_q, removed_q = dict[str, str](), set[str]()
    for q in work:
        if (q.semantic_kind != "quantize" or q.source_boundary or q.control_deps or len(q.data_deps) != 1
                or q.execution.lowering.native_kind == _STATIC_QUANT_SYMBOL
                or len(q.logical_outputs) < _HC_STREAM_BIAS):
            continue
        q_dt = q.logical_outputs[0].dtype
        is_mx = q_dt == DTypeCode.FP8_E4M3 and (
            q.logical_outputs[1].dtype == DTypeCode.FP8_E8M0 or q.quant.activation_scale_format == mx_scale_fmt
        )
        if q_dt != DTypeCode.INT8 and not is_mx:
            continue
        norm = by_id.get(q.data_deps[0])
        if (norm is None or norm.semantic_kind != "rmsnorm" or norm.source_boundary or norm.execution.lowering.native_implementation.present
                or not norm.logical_outputs or len(norm.logical_outputs[0].shape) != _HC_STREAM_BIAS
                or norm.logical_outputs[0].dtype not in _NATIVE_NORM_DTYPES
                or norm.logical_outputs[0].shape != q.logical_outputs[0].shape
                or norm.stage != q.stage or norm.stream != q.stream or not _capture_compatible(norm, q)
                or norm.op_id in fuse_q or not norm.execution.pointwise.norm_has_weight.value_or(True)
                or norm.execution.pointwise.hc_mult.present
                or users.get(norm.op_id) != [q.op_id]):
            continue
        if (is_mx and (q.stage, q.layer_idx) in opaque_layers
                and (q.execution.lowering.structure_block == Slot.of("attention")
                     or norm.execution.lowering.structure_block == Slot.of("attention")
                     or norm.op_id.rsplit(".", 1)[-1] in {"norm1", "q_norm", "kv_norm"})):
            continue
        if q_dt == DTypeCode.INT8:
            q_users = users.get(q.op_id) or ()
            q_dst = by_id.get(q_users[0]) if len(q_users) == 1 else None
            width = norm.logical_outputs[0].shape[1]
            is_latent_norm = (
                width != hidden_size
                and q_dst is not None
                and q_dst.semantic_kind == "gemm"
                and bool(q_dst.logical_outputs)
                and q_dst.logical_outputs[0].shape[-1] == hidden_size
            )
            plan = plans[norm.layer_idx] if (norm.role != "draft" and 0 <= norm.layer_idx < len(plans)) else None
            is_latent_mqa_q_norm = (
                plan is not None
                and not has_gated_ring
                and plan.mla_variant == "latent_mqa"
                and plan.q_lora_rank > 0
                and width == plan.q_lora_rank
                and q_dst is not None
                and q_dst.semantic_kind == "gemm"
            )
            if not (is_latent_norm or is_latent_mqa_q_norm):
                continue
        tr = traits_of(norm)
        offset = tr.gamma_offset if tr is not None else norm.execution.pointwise.norm_weight_offset.value_or(0.0)
        if offset != 0.0 and not (is_mx and offset == 1.0 and not _feeds_msa_packed_qkv(q, users, by_id)):
            continue
        fuse_q[norm.op_id] = q.op_id
        removed_q.add(q.op_id)
    if not fuse_q:
        return work
    redirects, fused_list = dict[str, str](), list[LogicalOpNode]()
    gamma_source_slot = Slot.of(GAMMA_SOURCE)
    for node in work:
        if node.op_id in removed_q:
            continue
        cur = node
        for old_id, new_id in redirects.items():
            cur = _redirect_quant_consumer(cur, old_id, new_id)
        if cur.op_id in fuse_q:
            q = by_id[fuse_q[cur.op_id]]
            payload_spec, scale_spec = q.logical_outputs[0], q.logical_outputs[1]
            (_, width), src_dt = cur.logical_outputs[0].shape, cur.logical_outputs[0].dtype
            is_mx = payload_spec.dtype == DTypeCode.FP8_E4M3 and (
                scale_spec.dtype == DTypeCode.FP8_E8M0 or q.quant.activation_scale_format == mx_scale_fmt
            )
            native_name = "RmsNormDynamicMxQuant" if is_mx else "RmsNormDynamicQuant"
            tr = traits_of(cur)
            eps = tr.eps if tr is not None else cur.execution.pointwise.norm_eps.value_or(1e-6)
            offset = tr.gamma_offset if tr is not None else cur.execution.pointwise.norm_weight_offset.value_or(0.0)
            has_gamma_dep = any((s := by_id.get(d)) is not None and s.execution.lowering.native_source == gamma_source_slot for d in cur.data_deps)
            gamma_dt = cur.quant.norm_weight_dtype.value_or(src_dt)
            fused_deps, fused_ins, fused_prods = cur.data_deps, cur.logical_inputs, cur.input_producers
            if offset == 1.0 and not has_gamma_dep:
                shift = _make_gamma_shift_node(cur, width, gamma_dt)
                g_spec = shift.logical_outputs[0]
                fused_list.append(shift)
                fused_deps = (*fused_deps, shift.op_id)
                fused_prods = (*fused_prods, (len(fused_ins), shift.op_id, g_spec.name))
                fused_ins = (*fused_ins, g_spec)
            fused_q = replace(q.quant, source_dtype=Slot.of(src_dt), input_dtype=Slot.of(src_dt), norm_weight_dtype=Slot.of(gamma_dt))
            low = replace(cur.execution.lowering, native_kind=Slot.of(SymbolName(native_name)))
            sem = Slot.of(NormPointwiseSemantics("rmsnorm", Slot.of(eps), 0.0, True, False, "none", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT))
            t_outs = (
                TensorGeometry(PortName(payload_spec.name), Slot.of(payload_spec.dtype), Slot.of(payload_spec.shape)),
                TensorGeometry(PortName(scale_spec.name), Slot.of(scale_spec.dtype), Slot.of(scale_spec.shape)),
            )
            cur = replace(
                cur, semantic_kind="rmsnorm_quant",
                data_deps=fused_deps, logical_inputs=fused_ins, input_producers=fused_prods,
                logical_outputs=(payload_spec, scale_spec),
                quant=fused_q, semantics=sem,
                ports=replace(cur.ports, primary_output=Slot.of(PortName(payload_spec.name)), tensor_outputs=t_outs),
                execution=replace(cur.execution, lowering=low, pointwise=_norm_pw(eps, width, gamma_offset=0.0, has_weight=True)),
            )
            redirects[q.op_id] = cur.op_id
        fused_list.append(cur)
    return fused_list


def _norm_semantics(node: LogicalOpNode) -> NormPointwiseSemantics | None:
    if node.semantics.present and isinstance(node.semantics.value, NormPointwiseSemantics):
        return node.semantics.value
    return None


def _split_standalone_gemma_add_rmsnorm(
    work: list[LogicalOpNode], traits_of: Callable[[LogicalOpNode], NormTraits | None],
) -> list[LogicalOpNode]:
    """Split pre-emitted ``add_rmsnorm`` into 2D residual ``add`` + standalone ``rmsnorm`` / ``GemmaRmsNorm``."""
    out: list[LogicalOpNode] = []
    res_redirects: dict[str, str] = {}
    for node in work:
        cur = node
        for old_id, new_id in res_redirects.items():
            cur = _redirect_port_consumer(cur, old_id, new_id, new_port="output", match_port="residual")
        tr = traits_of(cur)
        res_spec = next((s for s in cur.logical_outputs if s.name == "residual"), None)
        if (tr is not None and (tr.standalone_gemma_rmsnorm or tr.has_sandwich_norm) and cur.semantic_kind == "add_rmsnorm"
                and not cur.source_boundary and res_spec is not None
                and len(cur.logical_outputs) >= _HC_STREAM_BIAS and len(cur.logical_outputs[0].shape) == _HC_STREAM_BIAS
                and len(cur.data_deps) >= _HC_STREAM_BIAS and len(cur.logical_inputs) >= _HC_STREAM_BIAS):
            (rows, width), dt = cur.logical_outputs[0].shape, cur.logical_outputs[0].dtype
            add_id = f"{cur.op_id}.res_add"
            add_out = replace(res_spec, name="output")
            add_ports = OpPortContract(
                primary_output=Slot.of(PortName("output")),
                tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(add_out.dtype), Slot.of(add_out.shape)),),
                input_bindings=cur.ports.input_bindings,
            )
            add_node = LogicalOpNode(
                op_id=add_id, semantic_kind="add", layer_idx=cur.layer_idx, role=cur.role, stage=cur.stage,
                stream=cur.stream, requests=cur.requests, quant_role="none", data_deps=cur.data_deps[:_HC_STREAM_BIAS],
                control_deps=cur.control_deps, logical_inputs=cur.logical_inputs[:_HC_STREAM_BIAS],
                logical_outputs=(add_out,), input_producers=cur.input_producers[:_HC_STREAM_BIAS],
                ports=add_ports, capture=cur.capture,
            )
            norm_out = cur.logical_outputs[0]
            norm_offset = 1.0 if tr.standalone_gemma_rmsnorm else tr.gamma_offset
            norm_sem = Slot.of(NormPointwiseSemantics("rmsnorm", Slot.of(tr.eps), norm_offset, True, False, "none", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT))
            norm_ports = OpPortContract(
                primary_output=Slot.of(PortName(norm_out.name)),
                tensor_outputs=(TensorGeometry(PortName(norm_out.name), Slot.of(norm_out.dtype), Slot.of(norm_out.shape)),),
                input_bindings=Slot.of((PortBindingRecord(NodeId(add_id), PortName("output")),)),
            )
            norm_low = (
                replace(
                    cur.execution.lowering, native_kind=Slot.of(SymbolName(_GEMMA_NORM_SYMBOL)),
                    native_implementation=Slot.of(_gemma_native_call((rows, width), dt)),
                    rms_norm_source_class=Slot.of("GemmaRMSNorm"),
                )
                if tr.standalone_gemma_rmsnorm
                else cur.execution.lowering
            )
            norm_node = replace(
                cur, semantic_kind="rmsnorm", data_deps=(add_id,), control_deps=(),
                logical_inputs=(add_out,), logical_outputs=(norm_out,),
                input_producers=((0, add_id, "output"),), semantics=norm_sem, ports=norm_ports,
                execution=replace(cur.execution, lowering=norm_low, pointwise=_norm_pw(tr.eps, width, gamma_offset=norm_offset, has_weight=True)),
            )
            out.extend((add_node, norm_node))
            res_redirects[cur.op_id] = add_id
            continue
        out.append(cur)
    return out


def _lower_unit_offset_and_bias_norms(
    work: list[LogicalOpNode],
    traits_of: Callable[[LogicalOpNode], NormTraits | None],
    *,
    model: ModelSpec,
    arch_family: str,
) -> tuple[LogicalOpNode, ...]:
    """Lower unit-offset RMSNorms (gamma_shift / GemmaRMSNorm / AddRmsNorm) and native AddRmsNormBias."""
    by_id, out = {n.op_id: n for n in work}, list[LogicalOpNode]()
    first_l0_attn: dict[int, str] = {}
    for n in work:
        if n.role != "draft" and n.layer_idx == 0 and n.semantic_kind in {"rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"}:
            first_l0_attn.setdefault(n.stage, n.op_id)
    emitted_ids = {n.op_id for n in work}
    split_mrope_sym = Slot.of(SymbolName("split_qkv_rmsnorm_mrope_kernel"))
    mrope_qk_shift = arch_family == "A5" or model.vision.present
    for node in work:
        tr = traits_of(node)
        if (arch_family in {"A3", "A5"} and node.semantic_kind == "rotary" and node.execution.lowering.native_kind == split_mrope_sym
                and tr is not None and tr.gamma_offset == 1.0 and (mrope_qk_shift or tr.standalone_gemma_rmsnorm) and node.logical_outputs):
            hd = node.execution.attention.head_dim.value_or(node.logical_outputs[0].shape[-1] if node.logical_outputs[0].shape else 0)
            if hd > 0:
                dt = node.logical_outputs[0].dtype
                roles = ("q", "k") if any(o.name == "key" for o in node.logical_outputs) else ("q",)
                ctrl = (node.data_deps[0],) if node.data_deps else ()
                shifts: list[LogicalOpNode] = []
                for sfx in roles:
                    sid = f"{node.op_id}.{sfx}_norm.gamma_shift"
                    if sid not in emitted_ids:
                        sh_n = replace(_make_gamma_shift_node(node, hd, dt), op_id=sid, control_deps=ctrl)
                        shifts.append(sh_n)
                        emitted_ids.add(sid)
                if shifts:
                    out.extend(shifts)
                    out.append(replace(node, control_deps=(*node.control_deps, *(s.op_id for s in shifts))))
                    continue
        node_sem = _norm_semantics(node)
        is_gemma_native = node.execution.lowering.rms_norm_source_class == _GEMMA_RMS_SOURCE_CLASS
        pw = node.execution.pointwise
        if (node.semantic_kind in {"rmsnorm", "add_rmsnorm"}
                and pw.hc_mult.present and pw.hidden_size.present
                and (not node.logical_attrs.hidden_size.present or not node.logical_attrs.hc_mult.present)):
            node = replace(
                node,
                logical_attrs=replace(
                    node.logical_attrs,
                    hidden_size=pw.hidden_size if not node.logical_attrs.hidden_size.present else node.logical_attrs.hidden_size,
                    hc_mult=pw.hc_mult if not node.logical_attrs.hc_mult.present else node.logical_attrs.hc_mult,
                    norm_weight_offset=pw.norm_weight_offset if (pw.norm_weight_offset.present and not node.logical_attrs.norm_weight_offset.present) else node.logical_attrs.norm_weight_offset,
                ),
            )
            out.append(node)
            continue
        if (node.semantic_kind not in {"rmsnorm", "add_rmsnorm"} or node.source_boundary
                or (node.execution.lowering.native_implementation.present and not (is_gemma_native and arch_family == "A5"))
                or not node.logical_outputs or len(node.logical_outputs[0].shape) != _HC_STREAM_BIAS or not pw.norm_has_weight.value_or(True)
                or (pw.hc_mult.present and pw.hidden_size.present)
                or (node_sem is not None and node_sem.op_kind == "gated_rmsnorm")):
            out.append(node)
            continue
        has_gamma_dep = any((s := by_id.get(d)) is not None and s.execution.lowering.native_source == Slot.of(GAMMA_SOURCE) for d in node.data_deps)
        offset = tr.gamma_offset if tr is not None else (node_sem.gamma_offset if node_sem is not None else pw.norm_weight_offset.value_or(0.0))
        (rows, width), dt, eps, has_res = node.logical_outputs[0].shape, node.quant.norm_weight_dtype.value_or(node.logical_outputs[0].dtype), (tr.eps if tr is not None else model.norm_eps), node.semantic_kind == "add_rmsnorm"
        is_l0 = node.op_id == first_l0_attn.get(node.stage)
        if not has_gamma_dep and offset == 1.0:
            if has_res or (arch_family == "A5" and (is_l0 or is_gemma_native or (tr is not None and tr.standalone_gemma_rmsnorm)) and not (tr is not None and tr.fp32_residual)):
                shift = _make_gamma_shift_node(node, width, dt)
                g_spec = shift.logical_outputs[0]
                sem = Slot.of(replace(node_sem, gamma_offset=0.0)) if node_sem is not None else node.semantics
                low = (
                    replace(node.execution.lowering, native_kind=Slot.of(SymbolName("AddRmsNorm"))) if has_res
                    else replace(node.execution.lowering, native_implementation=EMPTY_SLOT, native_kind=EMPTY_SLOT, rms_norm_source_class=EMPTY_SLOT) if is_gemma_native
                    else node.execution.lowering
                )
                attrs = replace(node.logical_attrs, native_kind=EMPTY_SLOT, norm_weight_offset=Slot.of(0.0)) if (is_gemma_native and not has_res) else node.logical_attrs
                out.extend((shift, replace(node, data_deps=(*node.data_deps, shift.op_id), logical_inputs=(*node.logical_inputs, g_spec), input_producers=(*node.input_producers, (len(node.logical_inputs), shift.op_id, g_spec.name)), logical_attrs=attrs, quant=replace(node.quant, norm_weight_dtype=Slot.of(dt)), semantics=sem, execution=replace(node.execution, lowering=low, pointwise=_norm_pw(eps, width, gamma_offset=0.0, has_weight=True)))))
            elif not has_res and not is_gemma_native and arch_family in {"A2", "A3"} and ((tr is not None and tr.standalone_gemma_rmsnorm) or is_l0):
                low = replace(node.execution.lowering, native_kind=Slot.of(SymbolName(_GEMMA_NORM_SYMBOL)), native_implementation=Slot.of(_gemma_native_call((rows, width), dt)), rms_norm_source_class=Slot.of("GemmaRMSNorm"))
                out.append(replace(node, execution=replace(node.execution, lowering=low, pointwise=_norm_pw(eps, width, gamma_offset=1.0, has_weight=True))))
            elif is_gemma_native:
                out.append(node)
            else:
                sem = Slot.of(replace(node_sem, gamma_offset=1.0)) if node_sem is not None else Slot.of(NormPointwiseSemantics("rmsnorm", Slot.of(eps), 1.0, True, False, "none", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT))
                out.append(replace(node, semantics=sem, execution=replace(node.execution, pointwise=_norm_pw(eps, width, gamma_offset=1.0, has_weight=True))))
        elif has_res and not has_gamma_dep and offset == 0.0 and dt in _NATIVE_NORM_DTYPES and node.execution.lowering.native_kind != Slot.of(SymbolName("AddRmsNorm")):
            row_bytes, stats_bytes = tensor_bytes((rows, width), dt), rows * _FP32_BYTES
            norm_spec = node.logical_outputs[0]
            res_spec = next((s for s in node.logical_outputs[1:] if s.name == "residual"), TensorSpec("residual", (rows, width), dt, row_bytes))
            rstd_spec = next((s for s in node.logical_outputs[1:] if s.name == "rstd"), TensorSpec("rstd", (rows, 1), DTypeCode.FP32, stats_bytes))
            outputs = (norm_spec, rstd_spec, res_spec)
            t_outs = (
                TensorGeometry(PortName(norm_spec.name), Slot.of(norm_spec.dtype), Slot.of(norm_spec.shape)),
                TensorGeometry(PortName("residual"), Slot.of(res_spec.dtype), Slot.of(res_spec.shape)),
            )
            writes = (PortByteCount(PortName("norm"), row_bytes), PortByteCount(PortName("residual"), row_bytes), PortByteCount(PortName("rstd"), stats_bytes))
            operands = node.execution.operands.value_or(OperandExecutionDeclaration())
            low = replace(
                node.execution.lowering,
                native_source=Slot.of(_ADD_RMS_NORM_BIAS_SOURCE),
                native_kind=Slot.of(SymbolName("AddRmsNormBias")),
                native_implementation=Slot.of(NativeCallDeclaration(abi_id=Slot.of("AddRmsNormBias"), source=Slot.of(_ADD_RMS_NORM_BIAS_SOURCE), native_kinds=("AddRmsNormBias",))),
            )
            sem = node.semantics if (node.semantics.present and isinstance(node.semantics.value, NormPointwiseSemantics)) else Slot.of(NormPointwiseSemantics("add_rmsnorm", Slot.of(eps), 0.0, True, False, "pre_add_emit_both", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT))
            abi_attr = replace(node.logical_attrs.abi.value_or(LogicalAbiDeclaration()), native_norm_kind=Slot.of(SymbolName("AddRmsNormBias")))
            attrs = replace(node.logical_attrs, abi=Slot.of(abi_attr))
            out.append(replace(
                node, logical_outputs=outputs, semantics=sem, logical_attrs=attrs,
                ports=replace(node.ports, tensor_outputs=t_outs),
                execution=replace(node.execution, lowering=low, pointwise=_norm_pw(eps, width, gamma_offset=0.0, has_weight=True), operands=Slot.of(replace(operands, write_bytes=Slot.of(writes)))),
            ))
        else:
            out.append(node)
    return tuple(out)


def canonicalize_norm_residual_graph(
    nodes: Sequence[LogicalOpNode], *, model: ModelSpec, arch_family: str,
    static_quant_roles: frozenset[str] = frozenset(), allow_norm_quant_fusion: bool = True,
) -> tuple[LogicalOpNode, ...]:
    """Fuse post-FFN residual adds into subsequent RMSNorms and lower unit-offset/native norms."""
    work, plans = _lower_static_act_quant_pass(list(nodes), model=model, arch_family=arch_family, static_quant_roles=static_quant_roles), model.layer_plans

    def traits_of(node: LogicalOpNode) -> NormTraits | None:
        if node.role == "draft" or not plans:
            return None
        return resolve_norm_traits(plans[node.layer_idx] if 0 <= node.layer_idx < len(plans) else plans[-1], model)
    work = _split_standalone_gemma_add_rmsnorm(work, traits_of)
    pos, by_id, users = {n.op_id: i for i, n in enumerate(work)}, {n.op_id: n for n in work}, dict[str, list[str]]()
    for n in work:
        for dep in (*n.data_deps, *n.control_deps):
            users.setdefault(dep, []).append(n.op_id)
    fuse_pairs, removed_adds = dict[str, str](), set[str]()
    gamma_source_slot = Slot.of(GAMMA_SOURCE)
    for norm in work:
        norm_tr = traits_of(norm)
        is_standalone_gemma = norm.execution.lowering.rms_norm_source_class == _GEMMA_RMS_SOURCE_CLASS
        if norm_tr is not None and norm_tr.standalone_gemma_rmsnorm:
            continue
        act_deps = tuple(
            d for d in norm.data_deps
            if not ((src := by_id.get(d)) is not None and src.execution.lowering.native_source == gamma_source_slot)
        )
        if (norm.semantic_kind != "rmsnorm" or norm.source_boundary or norm.control_deps
                or (norm.execution.lowering.native_implementation.present and not is_standalone_gemma)
                or len(act_deps) != 1 or not norm.logical_outputs or len(norm.logical_outputs[0].shape) != _HC_STREAM_BIAS
                or not norm.execution.pointwise.norm_has_weight.value_or(True)
                or (norm.execution.pointwise.hc_mult.present and norm.execution.pointwise.hidden_size.present)
                or (norm.semantics.present and isinstance(norm.semantics.value, NormPointwiseSemantics) and norm.semantics.value.op_kind == "gated_rmsnorm")):
            continue
        add_n = by_id.get(act_deps[0])
        if (add_n is None or add_n.semantic_kind != "add" or add_n.source_boundary or add_n.control_deps or add_n.is_component_exit
                or add_n.execution.moe.ffn_role.present or len(add_n.data_deps) != _HC_STREAM_BIAS or len(add_n.logical_inputs) != _HC_STREAM_BIAS
                or len(add_n.logical_outputs) != 1 or add_n.op_id in removed_adds or add_n.stage != norm.stage or add_n.stream != norm.stream
                or not _capture_compatible(add_n, norm) or add_n.logical_outputs[0].shape != norm.logical_outputs[0].shape):
            continue
        add_tr = traits_of(add_n)
        add_users: Sequence[str] = u if (u := users.get(add_n.op_id)) is not None else ()
        if (add_tr is not None and add_tr.has_sandwich_norm) or norm.op_id not in add_users or not all(u == norm.op_id or pos[u] > pos[norm.op_id] for u in add_users):
            continue
        fuse_pairs[norm.op_id] = add_n.op_id
        removed_adds.add(add_n.op_id)
    if fuse_pairs:
        redirects, fused_list = dict[str, str](), list[LogicalOpNode]()
        for node in work:
            if node.op_id in removed_adds:
                continue
            cur = node
            for old_id, new_id in redirects.items():
                cur = _redirect_residual_consumer(cur, old_id, new_id)
            if cur.op_id in fuse_pairs:
                add_n = by_id[fuse_pairs[cur.op_id]]
                for old_id, new_id in redirects.items():
                    add_n = _redirect_residual_consumer(add_n, old_id, new_id)
                gamma_deps = tuple(
                    d for d in cur.data_deps
                    if (src := by_id.get(d)) is not None and src.execution.lowering.native_source == gamma_source_slot
                )
                fused_deps = (*add_n.data_deps, *gamma_deps)
                fused_ins, fused_prods = list(add_n.logical_inputs), list(add_n.input_producers)
                for gd in gamma_deps:
                    g_spec = by_id[gd].logical_outputs[0]
                    fused_prods.append((len(fused_ins), gd, g_spec.name))
                    fused_ins.append(g_spec)
                res_spec = replace(add_n.logical_outputs[0], name="residual")
                cur_sem = _norm_semantics(cur)
                sem = Slot.of(replace(cur_sem, op_kind="add_rmsnorm", residual_order="pre_add_emit_both", gamma_offset=0.0 if gamma_deps else cur_sem.gamma_offset)) if cur_sem is not None else cur.semantics
                t_outs = cur.ports.tensor_outputs
                if t_outs and not any(g.port.value == "residual" for g in t_outs):
                    t_outs = (*t_outs, TensorGeometry(PortName("residual"), Slot.of(res_spec.dtype), Slot.of(res_spec.shape)))
                fused_cap = cur.capture if cur.capture.present else (Slot.of(replace(add_n.capture.value, layer=Slot.of(cur.layer_idx) if cur.layer_idx >= 0 else EMPTY_SLOT)) if add_n.capture.present else EMPTY_SLOT)
                low = cur.execution.lowering
                if low.rms_norm_source_class == _GEMMA_RMS_SOURCE_CLASS:
                    low = replace(low, native_implementation=EMPTY_SLOT, native_kind=EMPTY_SLOT, rms_norm_source_class=EMPTY_SLOT)
                if gamma_deps:
                    low = replace(low, native_kind=Slot.of(SymbolName("AddRmsNorm")))
                cur = replace(cur, semantic_kind="add_rmsnorm", data_deps=fused_deps, logical_inputs=tuple(fused_ins), input_producers=tuple(fused_prods), logical_outputs=(cur.logical_outputs[0], res_spec), semantics=sem, capture=fused_cap, ports=replace(cur.ports, tensor_outputs=t_outs, input_bindings=add_n.ports.input_bindings), execution=replace(cur.execution, lowering=low))
                redirects[add_n.op_id] = cur.op_id
            fused_list.append(cur)
        work = fused_list
    if allow_norm_quant_fusion:
        work = _fuse_add_rmsnorm_quant_pass(work, traits_of)
        work = _fuse_rmsnorm_dynamic_quant_pass(work, traits_of, model=model)
    return _lower_unit_offset_and_bias_norms(work, traits_of, model=model, arch_family=arch_family)


__all__ = [
    "AttnResState", "HyperConnBranchState", "NormResidualContext", "NormRole", "NormTraits", "QuantActivationKind",
    "QuantActivationPolicy", "ResidualMode", "adapt_parallel_dense_moe_norms", "apply_norm_patches",
    "build_post_norm_residual_ops", "build_pre_norm_ops", "canonicalize_norm_residual_graph", "emit_gamma_shift",
    "emit_post_norm_residual", "emit_pre_norm", "emit_qk_norm", "emit_quant_activation", "emit_v_norm",
    "make_norm_context", "resolve_norm_traits", "resolve_quant_activation_policy",
]
