# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet L5 independent DiT / Diffusion and Multimodal Vision frontend domain.

[Role] Emit pure-SSA ``LogicalOpNode`` graphs and detached ``FrontendExplainTrace``
  for non-autoregressive DiT / MMDiT / Wan / Flux / SD3 denoising steps and standalone
  multimodal Vision Encoders (ViT / Vision Tower / PatchMerge / Projector).
[Invariants] Strictly L5 (never imports L6/L7); zero autoregressive KV cache; zero
  model-name branching (AG014); zero ``LogicalOpNode.provenance`` writes; zero
  ``OpSpec`` or parallel shape fields (AG023..AG027); full independent
  ``ir/conservation.py`` admission and real ``hub/spine`` + ``Engine`` execution.
[Timeouts & Locks] Pure in-memory SSA construction and compilation; no I/O or locks.
[Side-Effect Policy] Returns frozen dataclasses; never mutates caller inputs.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import mindie_agent.sim.ir.bindings as ir_b
import mindie_agent.sim.ir.leaf_specs as ls
import mindie_agent.sim.ir.logical_graph as lg
import mindie_agent.sim.ir.op_contracts as oc
import mindie_agent.sim.ir.op_domain_contracts as odc
import mindie_agent.sim.ir.op_enums as op_enums
import mindie_agent.sim.ir.op_execution_contracts as oec
import mindie_agent.sim.ir.op_extended_contracts as oxc
import mindie_agent.sim.ir.op_semantics as osem
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.media import media_geometry
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
)
from mindie_agent.sim.catalog.projection_roles import LinearRole
from mindie_agent.sim.catalog.vision import image_patch_grids
from mindie_agent.sim.catalog.weight_layer_terms import (
    dit_dual_stream_terms,
    dit_output_terms,
    dit_single_stream_terms,
)
from mindie_agent.sim.catalog.weight_terms import WeightTerm
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.conservation import FullComponentStepBoundary, admit_logical_graph
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.feature_plan import StepPhase
from mindie_agent.sim.ir.tensor_geometry import rotary_sincos_four_layer_geometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaCollectiveKind,
    SsaOpSpec,
)
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.resolve.deployment import (
    Deployment,
    deployment_primitives,
    resolve_deployment,
)
from mindie_agent.sim.resolve.step import ResolvedStep, resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DitModelConfig, VisionSpec
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.overrides import is_set
from mindie_agent.sim.spec.requests import DenoiseRequest

from .common import ExplainAccumulator, build_step_capture_intent, resolve_dtype_code, tensor_bytes
from .driver import FrontendBuildResult, FrontendCompiledStep
from .modes import (
    AttentionProvider,
    AttentionVariant,
    CommKind,
    DenoiseCache,
    DiffusionComponent,
    EncoderParallelism,
    ExpertOperation,
    NormKind,
    OptionValue,
    ParallelAxis,
    ShardMode,
    SparseAttention,
    StackKind,
    StepKind,
)

DenoiserStageKind: TypeAlias = Literal["target", "high_noise", "low_noise"]
DitCacheMethod: TypeAlias = Literal["none", "step_cache", "teacache", "taylorseer"]
DitSparseOp: TypeAlias = Literal["none", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"]
_SparseVariant: TypeAlias = Literal["block_sparse", "rainfusion_attention", "ada_bsa", "eagle_bsa", "eagle_qbsa"]

_VISION_QKV_PROJECTIONS: Final[int] = 3
_DEFAULT_TEXT_TOKENS: Final[int] = 256
_DEFAULT_INFER_STEPS: Final[int] = 50
_DEFAULT_CFG_BRANCHES: Final[int] = 2
_CACHE_METHODS: Final[tuple[DitCacheMethod, ...]] = (
    DenoiseCache.NONE.value, DenoiseCache.STEP_CACHE.value, DenoiseCache.TEACACHE.value, DenoiseCache.TAYLORSEER.value,
)
_SPARSE_OPS: Final[tuple[DitSparseOp, ...]] = (
    SparseAttention.NONE.value, SparseAttention.BLOCK_SPARSE.value, SparseAttention.RAINFUSION.value,
    SparseAttention.ADA_BSA.value, SparseAttention.EAGLE_BSA.value, SparseAttention.EAGLE_QBSA.value,
)
_SPARSE_ABI_BY_VARIANT: Final[Mapping[_SparseVariant, str]] = MappingProxyType({
    "block_sparse": cann_symbols.GenericBlockSparseAttention,
    "rainfusion_attention": "RainFusionBlockSparseAttention",
    "ada_bsa": "AdaBlockSparseAttention",
    "eagle_bsa": "EagleBlockSparseAttention",
    "eagle_qbsa": "EagleQuantBlockSparseAttention",
})


@dataclass(frozen=True, slots=True)
class DenoiserStageSchedule:
    """Inclusive-start, exclusive-stop denoising timestep interval for one weight set."""

    weight_set: DenoiserStageKind
    start_step: int
    stop_step: int
    computed_steps: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DenoiserStepPlan:
    """Resolved non-autoregressive DiT/MMDiT geometry, parallelism, CFG, and stage schedule."""

    infer_steps: int
    active_step_index: int
    computed_steps: tuple[int, ...]
    stages: tuple[DenoiserStageSchedule, ...]
    active_weight_set: DenoiserStageKind
    image_tokens: int
    text_tokens: int
    dual_layers: int
    single_layers: int
    cross_attention: bool
    rope_axes: tuple[int, ...]
    latent_width: int
    cfg_branches: int
    cfg_degree: int
    local_batch: int
    tp: int
    ulysses: int
    ring: int
    sparse_op: DitSparseOp
    sparse_block_size: int | None
    sparse_keep_blocks: int | None
    use_fused_norm_rope: bool


@dataclass(frozen=True, slots=True)
class VisionEncoderGeometry:
    """Resolved ViT / Vision Tower / PatchMerge geometry matching ``catalog/media.py``."""

    patch_tokens: int
    text_positions: int
    seq_lens: tuple[int, ...]
    grid_thw: tuple[tuple[int, int, int], ...]
    frames: int
    vision_tp: int
    uses_tpool: bool


@dataclass(frozen=True, slots=True)
class _EmitScope:
    replica: int
    role: lg.LogicalRole
    phase: Literal["denoise_step", "prefill"]
    requests: tuple[str, ...]
    dt: ir_b.DTypeCode
    capture_intent: lg.CaptureIntentSpec
    use_diffusion_sparse_leaf: bool = False


@dataclass(frozen=True, slots=True)
class _DitShard:
    scope: _EmitScope
    model: ModelSpec
    plan: DenoiserStepPlan
    tp_group: tuple[int, ...]
    ulysses_group: tuple[int, ...]
    ring_group: tuple[int, ...]
    cfg_group: tuple[int, ...]
    sp_group: tuple[int, ...]
    hidden: int
    local_heads: int
    head_dim: int
    local_inter: int


# --- Shared SSA primitives ---


def _make_ssa(sc: _EmitScope, layer: int, prefix: str = "") -> LogicalGraphBuilder:
    return LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=sc.role, stage=0, requests=sc.requests, replica=sc.replica, capture_intent=Slot.of(sc.capture_intent))


def _emit_one(
    sc: _EmitScope, builder: LogicalGraphBuilder, configure: Callable[[SsaOpSpec], SsaOpSpec],
) -> lg.LogicalOpNode:
    """Bind the enclosing stage and operation-specific ports before publishing."""
    node, = builder.emit_logical_nodes(phase=sc.phase, configure=configure)
    return node


def _dedup_deps(deps: tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    for d in deps:
        if d not in out:
            out.append(d)
    return tuple(out)


def _emit_unary_vec(sc: _EmitScope, op_id: str, data_deps: tuple[str, ...], ctrl_deps: tuple[str, ...], layer: int, shape: tuple[int, ...], *, op: Literal["add", "mul"], abi: str, is_exit: bool = False) -> lg.LogicalOpNode:
    ssa = _make_ssa(sc, layer)
    x = ssa.input("x", shape, sc.dt)
    in_p, out_p = ir_b.PortName("self" if op == ExpertOperation.MUL.value else "x"), ir_b.PortName("out" if op == ExpertOperation.MUL.value else "y")
    native = odc.NativeCallDeclaration(abi_id=Slot.of(abi), native_kinds=(abi,), inputs=(odc.TensorGeometry(port=in_p, dtype=Slot.of(sc.dt), shape=Slot.of(shape)),), outputs=(odc.TensorGeometry(port=out_p, dtype=Slot.of(sc.dt), shape=Slot.of(shape)),))
    ssa.vector_ssa((osem.VectorTermBinding("out", "binary", op, ("x", 1.0 if op == ExpertOperation.MUL.value else 0.0), shape, sc.dt),), ((ir_b.PortName("x"), x),), family=OpFamilyId("mul" if op == ExpertOperation.MUL.value else "add"), native_call=Slot.of(native), name=op_id)
    return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=data_deps, control_deps=ctrl_deps, is_component_exit=is_exit))


def _emit_binary_vec(sc: _EmitScope, op_id: str, data_deps: tuple[str, ...], ctrl_deps: tuple[str, ...], layer: int, shape: tuple[int, ...], *, op: Literal["add", "mul"], is_exit: bool = False) -> lg.LogicalOpNode:
    ssa = _make_ssa(sc, layer)
    x, y = ssa.input("x1", shape, sc.dt), ssa.input("x2", shape, sc.dt)
    ssa.vector_ssa((osem.VectorTermBinding("out", "binary", op, ("x1", "x2"), shape, sc.dt),), ((ir_b.PortName("x1"), x), (ir_b.PortName("x2"), y)), family=OpFamilyId(op), name=op_id)
    return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=data_deps, control_deps=ctrl_deps, is_component_exit=is_exit))


def _emit_binary_add(sc: _EmitScope, op_id: str, lhs: str, rhs: str, layer: int, shape: tuple[int, ...], *, is_exit: bool = False) -> lg.LogicalOpNode:
    return _emit_binary_vec(sc, op_id, (lhs, rhs), (), layer, shape, op="add", is_exit=is_exit)


def _emit_activation(sc: _EmitScope, op_id: str, dep: str, layer: int, shape: tuple[int, ...], *, gated: bool = False) -> lg.LogicalOpNode:
    ssa = _make_ssa(sc, layer)
    if gated:
        in_sh = (shape[0], shape[1] * 2) if len(shape) == 2 else shape
        native = odc.NativeCallDeclaration(native_kinds=(cann_symbols.SwiGlu,), outputs=(odc.TensorGeometry(port=ir_b.PortName("out"), dtype=Slot.of(sc.dt), shape=Slot.of(shape)),))
        ssa.native_vector(((ir_b.PortName("x"), ssa.input("x", in_sh, sc.dt)),), family=OpFamilyId("swiglu"), native_call=Slot.of(native), name=op_id)
    else:
        ssa.vector_ssa((osem.VectorTermBinding("out", "unary", "tanh", ("x",), shape, sc.dt),), ((ir_b.PortName("x"), ssa.input("x", shape, sc.dt)),), family=OpFamilyId("activation"), name=op_id)
    return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=(dep,)))


def _emit_copy_or_merge(sc: _EmitScope, op_id: str, data_deps: tuple[str, ...], ctrl_deps: tuple[str, ...], layer: int, in_shape: tuple[int, ...], out_shape: tuple[int, ...]) -> lg.LogicalOpNode:
    ssa = _make_ssa(sc, layer)
    ssa.vector_ssa((osem.VectorTermBinding("out", "indexed_move", "copy", ("x",), out_shape, sc.dt, result_shape=Slot.of(out_shape)),), ((ir_b.PortName("x"), ssa.input("x", in_shape, sc.dt)),), family=OpFamilyId("copy"), output_layout=Slot.of(TensorLayout.contiguous(out_shape)), name=op_id)
    return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=data_deps, control_deps=ctrl_deps))


def _emit_norm(sc: _EmitScope, op_id: str, data_deps: tuple[str, ...], ctrl_deps: tuple[str, ...], layer: int, shape: tuple[int, ...], *, kind: Literal["layernorm", "rmsnorm"], eps: float = 1e-6, aux_semantics: Slot[osem.AuxiliaryModelSemantics] = EMPTY_SLOT) -> lg.LogicalOpNode:
    ssa = _make_ssa(sc, layer)
    ssa.norm(ssa.input("x", shape, sc.dt), kind=kind, eps=Slot.of(eps), has_weight=True, has_norm_bias=kind == NormKind.LAYERNORM.value, name=op_id)
    return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=data_deps, control_deps=ctrl_deps, semantics=aux_semantics if aux_semantics.present else spec.semantics))


def _emit_comm(sc: _EmitScope, op_id: str, deps: tuple[str, ...], layer: int, kind: SsaCollectiveKind, axis: str, group: tuple[int, ...], out_shape: tuple[int, ...], abi_id: str, *, ctrl_deps: tuple[str, ...] = (), ring_algo: bool = False, is_exit: bool = False) -> lg.LogicalOpNode:
    mesh_axis: MeshAxisName = "tp" if axis == ParallelAxis.TP.value else "custom_subgroup"
    in_shape = (out_shape[0] // len(group), *out_shape[1:]) if kind == CommKind.ALLGATHER.value else out_shape
    ssa = _make_ssa(sc, layer)
    ssa.collective(ssa.input("x", in_shape, sc.dt), kind=kind, axis=mesh_axis, group_size=len(group), ordered_group_ranks=group, received_extent=Slot.of(out_shape[0]) if kind == CommKind.ALLTOALL.value else EMPTY_SLOT, name=op_id)
    algo: Literal["ring", "auto"] = "auto"
    if ring_algo:
        algo = "ring"
    proto = ls.CollectiveKernelSpec(algorithm=algo, payload_bytes=tensor_bytes(in_shape if kind == CommKind.ALLGATHER.value else out_shape, sc.dt), dtype=sc.dt)
    return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=deps, control_deps=ctrl_deps, is_component_exit=is_exit, quant=oc.OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(sc.dt.value))), sharding=oc.OpShardingContract(group_axis=Slot.of(AxisName(axis)), comm_axis=Slot.of(AxisName(axis)), collective=Slot.of(kind), group_ranks=group, comm_group_size=Slot.of(len(group)), steps=EMPTY_SLOT if abi_id else Slot.of(1)), execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(abi_id=Slot.of(abi_id) if abi_id else EMPTY_SLOT), transport=Slot.of(oxc.TransportExecutionDeclaration(collective=Slot.of(oxc.CollectiveExecutionDeclaration(protocol=Slot.of(proto))))))))


def _emit_matmul(sc: _EmitScope, op_id: str, data_deps: tuple[str, ...], layer: int, rows: int, out_cols: int, in_cols: int, *, ctrl_deps: tuple[str, ...] = (), tp_ar_ranks: tuple[int, ...] = (), ar_suffix: str = ".allreduce", is_exit: bool = False, linear_role: Slot[OpFamilyId] = EMPTY_SLOT) -> tuple[lg.LogicalOpNode, ...]:
    ssa = _make_ssa(sc, layer)
    ssa.matmul(ssa.input("x", (rows, in_cols), sc.dt), weight_shape=(out_cols, in_cols), transpose_b=True, output_dtype=Slot.of(sc.dt), weight_dtype=Slot.of(sc.dt), name=op_id)
    has_ar = len(tp_ar_ranks) > 1
    node = _emit_one(sc, ssa, lambda spec: replace(
        spec,
        data_deps=data_deps,
        control_deps=ctrl_deps,
        is_component_exit=is_exit and not has_ar,
        logical_attrs=replace(spec.logical_attrs, linear_role=linear_role) if linear_role.present else spec.logical_attrs,
        execution=replace(spec.execution, lowering=replace(spec.execution.lowering, linear_role=linear_role)) if linear_role.present else spec.execution,
    ))
    return (node, _emit_comm(sc, f"{op_id}{ar_suffix}", (op_id,), layer, "allreduce", "tp", tp_ar_ranks, (rows, out_cols), "hcom_allReduce", is_exit=is_exit)) if has_ar else (node,)


def _emit_noncausal_attention(sc: _EmitScope, prefix: str, name: str, ctrl_deps: tuple[str, ...], layer: int, sequences: tuple[tuple[int, int], ...], heads: int, dim: int, *, abi_id: Slot[str] = EMPTY_SLOT, vision_seq_lens: tuple[int, ...] = (), sparse_plan: tuple[_SparseVariant, int, int, int, int, int] | None = None) -> lg.LogicalOpNode:
    q_rows, kv_rows, seq_pairs = sum(q for q, _ in sequences), sum(k for _, k in sequences), tuple(oc.SequenceLengthPair(q, k) for q, k in sequences)
    ssa = _make_ssa(sc, layer, prefix=prefix)
    if sparse_plan is not None:
        variant, blk, keep, cfg_b, uly, rng = sparse_plan
        q_seq, kv_seq, abi = sequences[0][0], sequences[0][1], _SPARSE_ABI_BY_VARIANT[variant]
        sel_kv = blk * keep
        sp_params = ls.DiffusionSparseAttnParams(len(sequences), heads, dim, q_seq, kv_seq, blk, blk, 1.0 - sel_kv / kv_seq, (q_seq // blk) * keep, (q_seq // blk) * (kv_seq // blk), "BNSD", sc.dt, sc.dt, variant == AttentionVariant.RAINFUSION_ATTENTION.value, False)
        diff_spec = ls.DiffusionKernelSpec(variant=variant, dtype=sc.dt, output_dtype=sc.dt, sparse_attn=Slot.of(sp_params), cfg_branches=cfg_b, ulysses_degree=uly, ring_degree=rng)
        sp_attn_spec = ls.AttentionKernelSpec(variant="gqa_prefill", phase="prefill", batch_size=len(sequences), query_tokens=q_rows, num_q_heads=heads, num_kv_heads=heads, head_dim=dim, v_head_dim=dim, sequences=((q_seq, sel_kv),) * len(sequences), causal=False, kv_layout="ND", kv_dtype=sc.dt, query_dtype=sc.dt, output_dtype=sc.dt)
        ssa.attention(ssa.input("q", (q_rows, heads, dim), sc.dt), ssa.input("k", (kv_rows, heads, dim), sc.dt), ssa.input("v", (kv_rows, heads, dim), sc.dt), kind="attention", v_head_dim=dim, output_dtype=Slot.of(sc.dt), kv_layout="ND", output_layout=Slot.of(TensorLayout.contiguous((q_rows, heads * dim))), attention_spec=Slot.of(sp_attn_spec), name=name)
        use_diff_leaf = sc.use_diffusion_sparse_leaf
        native: Slot[odc.NativeCallDeclaration] = EMPTY_SLOT
        if use_diff_leaf and variant == SparseAttention.BLOCK_SPARSE.value:
            def geometry(port: str, rows: int) -> odc.TensorGeometry:
                return odc.TensorGeometry(
                    port=ir_b.PortName(port), dtype=Slot.of(sc.dt),
                    shape=Slot.of((len(sequences), heads, rows, dim)),
                )

            native = Slot.of(odc.NativeCallDeclaration(
                abi_id=Slot.of(abi), native_kinds=(abi,),
                inputs=(geometry("query", q_seq), geometry("key", kv_seq), geometry("value", kv_seq)),
                outputs=(geometry("out", q_seq),),
            ))
        k_decl = oxc.KernelExecutionDeclarations(
            diffusion=Slot.of(diff_spec) if use_diff_leaf else EMPTY_SLOT,
            block_shape=Slot.of((blk, blk)),
            sparse_keep_blocks=Slot.of(keep),
        )
        return _emit_one(sc, ssa, lambda spec: replace(spec, semantic_kind="diffusion" if use_diff_leaf else spec.semantic_kind, data_deps=(), control_deps=ctrl_deps, quant=oc.OpQuantContract(kv_cache_dtype=Slot.of(sc.dt)), execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(native_implementation=native, semantic_family=Slot.of(OpFamilyId("diffusion")) if use_diff_leaf else EMPTY_SLOT, abi_id=Slot.of(abi) if use_diff_leaf else abi_id), attention=oec.OpAttentionContract(query_rows=Slot.of(q_seq), context_rows=Slot.of(kv_seq), heads=Slot.of(heads), kv_heads=Slot.of(heads), head_dim=Slot.of(dim), v_head_dim=Slot.of(dim), noncausal=Slot.of(True), attention_batch=Slot.of(len(sequences)), kv_layout=Slot.of("ND"), sequences=seq_pairs, local_pairs=Slot.of(len(sequences) * q_seq * sel_kv), kv_block_size=Slot.of(blk), sel_topk=Slot.of(keep), attention_contract=EMPTY_SLOT if use_diff_leaf else spec.execution.attention.attention_contract), fusion=oec.OpFusionContract(fusion_role=Slot.of("block_sparse_attention") if use_diff_leaf else EMPTY_SLOT), kernels=Slot.of(k_decl))))
    dense_spec = ls.AttentionKernelSpec(variant="gqa_prefill", phase="prefill", batch_size=len(sequences), query_tokens=q_rows, num_q_heads=heads, num_kv_heads=heads, head_dim=dim, v_head_dim=dim, sequences=sequences, causal=False, kv_layout="ND", kv_dtype=sc.dt, query_dtype=sc.dt, output_dtype=sc.dt)
    ssa.attention(ssa.input("q", (q_rows, heads, dim), sc.dt), ssa.input("k", (kv_rows, heads, dim), sc.dt), ssa.input("v", (kv_rows, heads, dim), sc.dt), kind="attention", v_head_dim=dim, output_dtype=Slot.of(sc.dt), kv_layout="ND", output_layout=Slot.of(TensorLayout.contiguous((q_rows, heads * dim))), attention_spec=Slot.of(dense_spec), name=name)
    if vision_seq_lens:
        return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=(), control_deps=ctrl_deps, execution=replace(spec.execution, attention=replace(spec.execution.attention, attention_seq_lens=vision_seq_lens, noncausal=Slot.of(True), heads=Slot.of(heads), kv_heads=Slot.of(heads), head_dim=Slot.of(dim), v_head_dim=Slot.of(dim), kv_lora_rank=Slot.of(0), sequences=seq_pairs))))
    q_seq, kv_seq = sequences[0]
    return _emit_one(sc, ssa, lambda spec: replace(spec, data_deps=(), control_deps=ctrl_deps, quant=oc.OpQuantContract(kv_cache_dtype=Slot.of(sc.dt)), execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(abi_id=abi_id), attention=oec.OpAttentionContract(query_rows=Slot.of(q_seq), context_rows=Slot.of(kv_seq), heads=Slot.of(heads), kv_heads=Slot.of(heads), head_dim=Slot.of(dim), v_head_dim=Slot.of(dim), noncausal=Slot.of(True), attention_batch=Slot.of(len(sequences)), kv_layout=Slot.of("ND"), sequences=seq_pairs, local_pairs=Slot.of(sum(q * k for q, k in sequences))))))


# --- DiT / MMDiT / Wan / Flux / SD3 Schedule & Graph Domain ---


def _parse_diffusion_options(step: ResolvedStep, deployment: Deployment | None = None) -> dict[str, str]:
    opts: dict[str, str] = {}
    if deployment is not None:
        receipt = deployment.runtime.spine_contract
        if receipt.present and receipt.value.requested_options.diffusion_options.present:
            ov = receipt.value.requested_options.diffusion_options.value
            for key, slot in (
                ("denoise_timesteps", ov.denoise_timesteps),
                ("cfg_branches", ov.cfg_branches),
                ("block_size", ov.block_size),
                ("sparse_keep_blocks", ov.sparse_attention_keep_blocks),
                ("step_cache_warmup", ov.step_cache_warmup),
                ("step_cache_interval", ov.step_cache_interval),
                ("wan22_weight_switch_step", ov.wan22_weight_switch_step),
            ):
                if slot.present:
                    opts[key] = str(slot.value)
            if ov.sparse_attention_op:
                opts["sparse_attention_op"] = ov.sparse_attention_op
    raw = step.scenario.spec.expert.diffusion_options
    if is_set(raw):
        opts.update({k.strip().lower(): v.strip() for k, v in raw})
    return opts


def _opt_int(opts: Mapping[str, str], key: str, default: int) -> int:
    if key not in opts or not opts[key]:
        return default
    raw = opts[key]
    try:
        return int(raw)
    except ValueError as exc:
        raise ModelingError(f"diffusion_option_int_invalid:{key}={raw!r}") from exc


def _opt_float(opts: Mapping[str, str], key: str, default: float) -> float:
    if key not in opts or not opts[key]:
        return default
    raw = opts[key]
    try:
        return float(raw)
    except ValueError as exc:
        raise ModelingError(f"diffusion_option_float_invalid:{key}={raw!r}") from exc


def _opt_bool(opts: Mapping[str, str], key: str, default: bool) -> bool:
    if key not in opts or not opts[key]:
        return default
    raw = opts[key]
    if raw.lower() in {OptionValue.ONE, OptionValue.TRUE, OptionValue.YES, OptionValue.ON}:
        return True
    if raw.lower() in {OptionValue.ZERO, OptionValue.FALSE, OptionValue.NO, OptionValue.OFF}:
        return False
    raise ModelingError(f"diffusion_option_bool_invalid:{key}={raw!r}")


def _compute_cached_steps(steps: int, method: DitCacheMethod, warmup: int, interval: int, threshold: float, distances: tuple[float, ...]) -> tuple[int, ...]:
    if method == DenoiseCache.NONE.value:
        return tuple(range(steps))
    if method in {DenoiseCache.STEP_CACHE, DenoiseCache.TAYLORSEER}:
        if not 0 <= warmup <= steps:
            raise ModelingError("dit_step_cache_warmup_invalid")
        eff = max(1, interval)
        return tuple(s for s in range(steps) if s < warmup or s == steps - 1 or (s - warmup) % eff == 0)
    if not math.isfinite(threshold) or threshold <= 0 or warmup < 1 or (steps > 1 and warmup > steps):
        raise ModelingError("dit_teacache_threshold_or_warmup_invalid")
    if len(distances) != steps - 1:
        raise ModelingError(f"dit_teacache_requires_rescaled_rel_l1_trace:{steps - 1}")
    computed, acc = [0], 0.0
    for idx, dist in enumerate(distances, start=1):
        if not math.isfinite(dist) or dist < 0:
            raise ModelingError(f"dit_teacache_distance_invalid:{idx}:{dist}")
        acc += dist
        if idx < warmup or idx == steps - 1 or acc >= threshold:
            computed.append(idx)
            acc = 0.0
    return tuple(computed)


def _build_denoiser_stages(steps: int, method: DitCacheMethod, warmup: int, interval: int, threshold: float, distances: tuple[float, ...], switch_step: Slot[int]) -> tuple[DenoiserStageSchedule, ...]:
    if not switch_step.present:
        return (DenoiserStageSchedule("target", 0, steps, _compute_cached_steps(steps, method, warmup, interval, threshold, distances)),)
    split = switch_step.value
    if not 0 < split < steps:
        raise ModelingError(f"dit_denoiser_switch_step_out_of_range:{split}:{steps}")
    if method == DenoiseCache.TEACACHE.value and len(distances) != steps - 1:
        raise ModelingError(f"dit_teacache_requires_rescaled_rel_l1_trace:{steps - 1}")

    def _stage(kind: DenoiserStageKind, start: int, stop: int) -> DenoiserStageSchedule:
        span = stop - start
        local_dist = distances[start : stop - 1] if method == DenoiseCache.TEACACHE.value else ()
        return DenoiserStageSchedule(kind, start, stop, tuple(start + s for s in _compute_cached_steps(span, method, min(warmup, span), interval, threshold, local_dist)))

    return _stage("high_noise", 0, split), _stage("low_noise", split, steps)


def _default_latent_tokens(dit: DitModelConfig) -> int:
    if dit.video_height > 0 and dit.video_width > 0 and dit.vae_spatial_stride > 0:
        t_lat = (max(1, dit.video_frames) - 1) // max(1, dit.vae_temporal_stride) + 1 if dit.video_frames > 1 else 1
        ps = dit.patch_size.value if dit.patch_size.present and len(dit.patch_size.value) == 3 else (1, 2, 2)
        return max(1, (t_lat // max(1, ps[0])) * ((dit.video_height // dit.vae_spatial_stride) // max(1, ps[1])) * ((dit.video_width // dit.vae_spatial_stride) // max(1, ps[2])))
    return 1


def plan_denoiser_schedule(step: ResolvedStep, deployment: Deployment, *, teacache_distances: tuple[float, ...] = ()) -> DenoiserStepPlan:
    """Resolve DiT/MMDiT latent geometry, SP/CFG parallelism, and multi-stage timestep schedule."""
    model = deployment.contract.model
    if not model.lowering_hints.dit_config.present:
        raise ModelingError("dit_config_required")
    dit, req = model.lowering_hints.dit_config.value, step.request
    opts = {
        "dit_cache_method": dit.dit_cache_method or DenoiseCache.NONE.value,
        "sparse_attention_op": dit.sparse_attention_op or SparseAttention.NONE.value,
        **_parse_diffusion_options(step, deployment),
    }
    if isinstance(req, DenoiseRequest):
        image_tokens, req_bs, active_step, default_steps, default_cfg = req.latent_tokens, req.bs, req.step_index, req.total_steps, req.cfg_scale_factor
    else:
        views = step.request_views
        image_tokens, req_bs = (views[0].q_len if views else _default_latent_tokens(dit)), max(1, len(views))
        active_step, default_steps, default_cfg = _opt_int(opts, "step_index", 0), (dit.denoise_timesteps or dit.infer_steps or _DEFAULT_INFER_STEPS), (dit.cfg_branches or _DEFAULT_CFG_BRANCHES)

    infer_steps = _opt_int(opts, "denoise_timesteps", _opt_int(opts, "infer_steps", default_steps))
    text_tokens = _opt_int(opts, "text_sequence_len", dit.text_sequence_len or _DEFAULT_TEXT_TOKENS)
    cfg_branches, cfg_degree = _opt_int(opts, "cfg_branches", default_cfg), _opt_int(opts, "cfg_parallel", max(1, dit.cfg_parallel))
    ulysses, ring, par = _opt_int(opts, "ulysses_degree", max(1, dit.ulysses_degree)), _opt_int(opts, "ring_degree", max(1, dit.ring_degree)), deployment.runtime.parallel
    tp = par.tp
    if min(infer_steps, image_tokens, cfg_branches, cfg_degree, ulysses, ring) < 1 or text_tokens < 0:
        raise ModelingError("dit_geometry_or_parallel_degree_invalid")
    if par.pp != 1 or par.ep != 1:
        raise ModelingError("dit_requires_unsharded_pp_ep")
    if ulysses * ring * cfg_degree != par.pcp:
        raise ModelingError(f"dit_pcp_requires_ulysses_times_ring_times_cfg:{ulysses}*{ring}*{cfg_degree}!={par.pcp}")
    if image_tokens % (ulysses * ring) or text_tokens % (ulysses * ring) or cfg_branches % cfg_degree:
        raise ModelingError("dit_tokens_or_cfg_not_divisible_by_parallel_degree")
    if model.num_heads % (tp * ulysses) or model.intermediate_size % tp:
        raise ModelingError("dit_heads_or_ffn_not_divisible_by_parallel_degree")

    raw_cache = opts["dit_cache_method"]
    cache_method: DitCacheMethod = operator_choice(DenoiseCache.NONE.value if raw_cache in {DenoiseCache.UNSET, DenoiseCache.NO_CACHE} else raw_cache, _CACHE_METHODS)
    warmup = _opt_int(opts, "teacache_warmup_steps", _opt_int(opts, "step_cache_warmup", dit.teacache_warmup_steps))
    interval, thresh = _opt_int(opts, "step_cache_interval", max(1, dit.step_cache_interval)), _opt_float(opts, "teacache_rel_l1_thresh", dit.teacache_rel_l1_thresh or 0.15)
    switch_step = dit.wan22_weight_switch_step
    if "wan22_weight_switch_step" in opts and opts["wan22_weight_switch_step"]:
        switch_step = Slot.of(_opt_int(opts, "wan22_weight_switch_step", 0))
    stages = _build_denoiser_stages(infer_steps, cache_method, warmup, interval, thresh, teacache_distances if cache_method == DenoiseCache.TEACACHE.value else (), switch_step)
    computed, active_idx = tuple(s for st in stages for s in st.computed_steps), min(max(0, active_step), infer_steps - 1)
    active_set: DenoiserStageKind = next((st.weight_set for st in stages if st.start_step <= active_idx < st.stop_step), stages[-1].weight_set)

    dual_layers = min(max(0, dit.double_stream_layers), model.layers)
    cross_attn = _opt_bool(opts, "cross_attention", dit.text_hidden_size > 0 and dual_layers == 0 and text_tokens > 0)
    raw_sparse = opts["sparse_attention_op"]
    sparse_op: DitSparseOp = operator_choice(SparseAttention.NONE.value if raw_sparse in {SparseAttention.UNSET, SparseAttention.NO_SPARSE} else raw_sparse, _SPARSE_OPS)
    sparse_block, sparse_keep = None, None
    if sparse_op != SparseAttention.NONE.value:
        if ring > 1:
            raise ModelingError("dit_ring_requires_dense_softmax")
        blk, keep = _opt_int(opts, "block_size", dit.sparse_attention_block_size), _opt_int(opts, "sparse_keep_blocks", dit.sparse_attention_keep_blocks)
        seq_per_ring = (image_tokens if cross_attn else image_tokens + text_tokens) // ring
        if blk < 1 or seq_per_ring % blk != 0:
            raise ModelingError("dit_sparse_attention_block_size_requires_aligned_sequence")
        if not 1 <= keep < seq_per_ring // blk:
            raise ModelingError("dit_sparse_attention_keep_blocks_invalid")
        sparse_block, sparse_keep = blk, keep

    latent_width = dit.latent_width()
    if latent_width < 1:
        raise ModelingError("dit_latent_width_required")
    env = deployment.runtime.environment
    providers = env.value.packages.installed_providers if env.present else ()
    return DenoiserStepPlan(
        infer_steps, active_idx, computed, stages, active_set, image_tokens, text_tokens,
        dual_layers, model.layers - dual_layers, cross_attn, dit.rope_axes if dit.rope_axes else (model.head_dim,),
        latent_width, cfg_branches, cfg_degree, req_bs * (cfg_branches // cfg_degree),
        tp, ulysses, ring, sparse_op, sparse_block, sparse_keep, AttentionProvider.MINDIE_SD in providers,
    )


def _sub_ranks(ranks: tuple[int, ...], stride: int, deg: int) -> tuple[int, ...]:
    return tuple(ranks[peer * stride] for peer in range(deg))


def _build_dit_shard(step: ResolvedStep, deployment: Deployment, plan: DenoiserStepPlan, replica: int, views: tuple[RequestView, ...], capture_intent: lg.CaptureIntentSpec) -> _DitShard:
    ranks = tuple(Topology(deployment.contract.hardware, deployment.runtime.parallel).ranks(replica, 0))
    tp, uly, rng, cfg, m = plan.tp, plan.ulysses, plan.ring, plan.cfg_degree, deployment.contract.model
    scope = _EmitScope(replica, "denoise", "denoise_step", tuple(v.request_id for v in views) or ("den_0",), resolve_dtype_code(step.scenario.quant.activation_dtype, ir_b.DTypeCode.BF16), capture_intent, use_diffusion_sparse_leaf=deployment.contract.stack_id in {StackKind.DIFFUSION_NATIVE, StackKind.DIFFUSION_NATIVE_DASH})
    return _DitShard(scope, m, plan, _sub_ranks(ranks, 1, tp), _sub_ranks(ranks, tp, uly), _sub_ranks(ranks, tp * uly, rng), _sub_ranks(ranks, tp * uly * rng, cfg), _sub_ranks(ranks, tp, uly * rng), m.hidden_size, m.num_heads // tp, m.head_dim, m.intermediate_size // tp)


def _dit_linear(shard: _DitShard, prefix: str, data_deps: tuple[str, ...], layer: int, rows: int, weight: WeightTerm, *, ctrl_deps: tuple[str, ...] = (), is_exit: bool = False, linear_role: Slot[OpFamilyId] = EMPTY_SLOT) -> tuple[lg.LogicalOpNode, ...]:
    op_id, tp = (f"{prefix}.{weight.name}" if prefix else weight.name), shard.plan.tp
    out_c, in_c = (weight.rows // tp if weight.shard == ShardMode.OUT_TP.value else weight.rows), (weight.cols // tp if weight.shard == ShardMode.IN_TP.value else weight.cols)
    return _emit_matmul(shard.scope, op_id, data_deps, layer, rows, out_c, in_c, ctrl_deps=ctrl_deps, tp_ar_ranks=shard.tp_group if weight.shard == ShardMode.IN_TP.value and tp > 1 else (), is_exit=is_exit, linear_role=linear_role)


def _dit_adaln(shard: _DitShard, prefix: str, ready: tuple[str, ...], layer: int, rows: int, mod_w: WeightTerm, norm_name: str) -> tuple[lg.LogicalOpNode, lg.LogicalOpNode]:
    (mod,) = _dit_linear(shard, prefix, (), layer, shard.plan.local_batch, mod_w)
    norm = _emit_norm(shard.scope, f"{prefix}.{norm_name}", ready, (mod.op_id,), layer, (rows, shard.hidden), kind="layernorm", aux_semantics=Slot.of(osem.AuxiliaryModelSemantics("dit_adaln", modulation_dim=shard.hidden)))
    return mod, norm


def _dit_gate_residual(shard: _DitShard, prefix: str, residual: tuple[str, ...], proj_id: str, mod_id: str, layer: int, rows: int, *, is_exit: bool = False) -> tuple[lg.LogicalOpNode, ...]:
    scaled = _emit_binary_vec(shard.scope, f"{prefix}_gate_scale", (proj_id,), (mod_id,), layer, (rows, shard.hidden), op="mul", is_exit=is_exit and not residual)
    return (scaled, _emit_binary_add(shard.scope, f"{prefix}_gate_add", residual[0], scaled.op_id, layer, (rows, shard.hidden), is_exit=is_exit)) if residual else (scaled,)


def _dit_attention(shard: _DitShard, prefix: str, qkv_deps: tuple[str, ...], layer: int, image_local: int, text_local: int, explain: ExplainAccumulator) -> list[lg.LogicalOpNode]:
    plan, sc, batch, local_seq = shard.plan, shard.scope, shard.plan.local_batch, image_local + text_local
    rows, heads, dim = batch * local_seq, shard.local_heads, shard.head_dim
    rope_sem = osem.RotaryPositionalSemantics("mrope_3d", sum(plan.rope_axes), plan.rope_axes, "cached_cos_sin_index")
    nodes: list[lg.LogicalOpNode] = []

    if plan.use_fused_norm_rope:
        diff_spec = ls.DiffusionKernelSpec(variant="norm_rope_concat", dtype=sc.dt, output_dtype=sc.dt, norm_rope=Slot.of(ls.DiffusionNormRopeParams(batch, heads, dim, image_local, text_local, rope_axes=plan.rope_axes)))
        ssa_nr = _make_ssa(sc, layer)
        ssa_nr.native_vector(((ir_b.PortName("x"), ssa_nr.input("x", (2, rows, heads, dim), sc.dt)),), family=OpFamilyId("norm_rope_concat"), output_dtype=Slot.of(sc.dt), output_layout=Slot.of(TensorLayout.contiguous((2, rows, heads, dim))), name=f"{prefix}.qk_norm_rope")
        num_fmt = Slot.of(op_enums.parse_numeric_format(sc.dt.value))
        rope_node = _emit_one(sc, ssa_nr, lambda spec: replace(spec, data_deps=qkv_deps, quant=oc.OpQuantContract(input_format=num_fmt, output_format=num_fmt), semantics=Slot.of(rope_sem), execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("norm_rope_concat")), abi_id=Slot.of("RmsNormRopeConcatFused")), attention=oec.OpAttentionContract(rotated_tokens=Slot.of(image_local)), kernels=Slot.of(oxc.KernelExecutionDeclarations(diffusion=Slot.of(diff_spec))))))
        nodes.append(rope_node)
        qkv_ready = rope_node.op_id
    else:
        qk_norm = _emit_norm(sc, f"{prefix}.qk_norm", (), qkv_deps, layer, (rows, heads * dim), kind="layernorm")
        rope_dim = min(dim, sum(plan.rope_axes))
        sincos = rotary_sincos_four_layer_geometry(tokens=rows, rope_dim=rope_dim, dtype=sc.dt, max_positions=Slot.of(max(rows, plan.image_tokens + plan.text_tokens)), pool_id=Slot.of(ir_b.BufferName(f"{prefix}.rope3d_sincos")))
        ssa_r = _make_ssa(sc, layer, prefix=prefix)
        ssa_r.rotary(ssa_r.input("q", (rows, heads, dim), sc.dt), ssa_r.input("k", (rows, heads, dim), sc.dt), mode="apply_qk", rope_dim=rope_dim, port_geometries=(lg.PortFourLayerGeometry(ir_b.PortName("cos"), "input", sincos), lg.PortFourLayerGeometry(ir_b.PortName("sin"), "input", sincos)), name="rope_3d")
        rope_node = _emit_one(sc, ssa_r, lambda spec: replace(spec, data_deps=(), control_deps=(qk_norm.op_id,), semantics=Slot.of(rope_sem), execution=replace(spec.execution, attention=replace(spec.execution.attention, rotated_tokens=Slot.of(image_local)))))
        nodes.extend((qk_norm, rope_node))
        qkv_ready = rope_node.op_id

    attn_seq, attn_heads = local_seq * plan.ulysses, heads // plan.ulysses
    kv_seq, q_dep, k_dep, v_dep = attn_seq * plan.ring, qkv_ready, qkv_ready, qkv_ready
    if plan.ulysses > 1:
        a2a_in = _emit_comm(sc, f"{prefix}.ulysses_qkv", (), layer, "alltoall", "ulysses", shard.ulysses_group, (3 * batch * attn_seq * attn_heads * dim,), "hcom_alltoall", ctrl_deps=(qkv_ready,))
        nodes.append(a2a_in)
        q_dep = k_dep = v_dep = a2a_in.op_id
        explain.add_node(f"op:{a2a_in.op_id}", "logical_op", f"L{layer} Ulysses SP QKV AllToAll", (("ulysses", str(plan.ulysses)),))
        explain.link("policy:dit_parallel", f"op:{a2a_in.op_id}", "emits_ulysses_exchange")
    if plan.ring > 1:
        rk = _emit_comm(sc, f"{prefix}.ring_key", (), layer, "allgather", "pcp", shard.ring_group, (batch * kv_seq, attn_heads, dim), "hcom_allGather", ctrl_deps=(k_dep,), ring_algo=True)
        rv = _emit_comm(sc, f"{prefix}.ring_value", (), layer, "allgather", "pcp", shard.ring_group, (batch * kv_seq, attn_heads, dim), "hcom_allGather", ctrl_deps=(v_dep,), ring_algo=True)
        nodes.extend((rk, rv))
        k_dep, v_dep = rk.op_id, rv.op_id
        explain.add_node(f"op:{rk.op_id}", "logical_op", f"L{layer} Ring SP KV AllGather", (("ring", str(plan.ring)),))
        explain.link("policy:dit_parallel", f"op:{rk.op_id}", "emits_ring_kv_gather")

    sparse_cfg: tuple[_SparseVariant, int, int, int, int, int] | None = None
    if plan.sparse_op != SparseAttention.NONE.value and plan.sparse_block_size is not None and plan.sparse_keep_blocks is not None:
        variant: _SparseVariant = "rainfusion_attention" if plan.sparse_op == SparseAttention.RAINFUSION.value else plan.sparse_op
        sparse_cfg = (variant, plan.sparse_block_size, plan.sparse_keep_blocks, plan.cfg_branches, plan.ulysses, plan.ring)
    attn_node = _emit_noncausal_attention(sc, prefix, "attention.0", _dedup_deps((q_dep, k_dep, v_dep)), layer, ((attn_seq, kv_seq),) * batch, attn_heads, dim, abi_id=Slot.of(cann_symbols.FusedInferAttentionScore), sparse_plan=sparse_cfg)
    nodes.append(attn_node)
    explain.add_node(f"op:{attn_node.op_id}", "logical_op", f"L{layer} DiT joint attention", (("attn_seq", str(attn_seq)), ("kv_seq", str(kv_seq))))
    explain.link("policy:dit_parallel", f"op:{attn_node.op_id}", "shapes_joint_attention")
    if plan.ulysses > 1:
        nodes.append(_emit_comm(sc, f"{prefix}.ulysses_output", (), layer, "alltoall", "ulysses", shard.ulysses_group, (batch * attn_seq * attn_heads * dim,), "hcom_alltoall", ctrl_deps=(attn_node.op_id,)))
    return nodes


def _emit_dual_stream_block(shard: _DitShard, layer: int, ready: tuple[str, ...], image_local: int, text_local: int, explain: ExplainAccumulator) -> tuple[list[lg.LogicalOpNode], tuple[str, ...]]:
    prefix, batch = f"dit.l{layer}.dual", shard.plan.local_batch
    mod_w, qkv_w, out_w, fc1_w, fc2_w = dit_dual_stream_terms(shard.model)
    sides, row_counts, streams = (f"{prefix}.image", f"{prefix}.text"), (batch * image_local, batch * text_local), (ready[:1], ready[1:2] if len(ready) > 1 else ready[:1])
    nodes, mods, qkv_ids = list[lg.LogicalOpNode](), list[lg.LogicalOpNode](), list[str]()
    for side, rows, sdep in zip(sides, row_counts, streams, strict=True):
        mod, norm = _dit_adaln(shard, side, sdep, layer, rows, mod_w, "adaln_attention")
        (qkv,) = _dit_linear(shard, side, (norm.op_id,), layer, rows, qkv_w)
        mods.append(mod)
        qkv_ids.append(qkv.op_id)
        nodes.extend((mod, norm, qkv))
    attn_nodes = _dit_attention(shard, prefix, tuple(qkv_ids), layer, image_local, text_local, explain)
    nodes.extend(attn_nodes)
    attn_tail, outputs = attn_nodes[-1].op_id, list[str]()
    for side, rows, sdep, mod in zip(sides, row_counts, streams, mods, strict=True):
        out_proj = _dit_linear(shard, side, (), layer, rows, out_w, ctrl_deps=(attn_tail,))
        skip = _dit_gate_residual(shard, f"{side}.attention", sdep, out_proj[-1].op_id, mod.op_id, layer, rows)
        ffn_norm = _emit_norm(shard.scope, f"{side}.adaln_ffn", (skip[-1].op_id,), (mod.op_id,), layer, (rows, shard.hidden), kind="layernorm", aux_semantics=Slot.of(osem.AuxiliaryModelSemantics("dit_adaln", modulation_dim=shard.hidden)))
        fc1 = _dit_linear(shard, side, (ffn_norm.op_id,), layer, rows, fc1_w)
        gelu = _emit_activation(shard.scope, f"{side}.gelu", fc1[-1].op_id, layer, (rows, shard.local_inter))
        fc2 = _dit_linear(shard, side, (gelu.op_id,), layer, rows, fc2_w)
        final = _dit_gate_residual(shard, f"{side}.ffn", (skip[-1].op_id,), fc2[-1].op_id, mod.op_id, layer, rows)
        nodes.extend((*out_proj, *skip, ffn_norm, *fc1, gelu, *fc2, *final))
        outputs.append(final[-1].op_id)
    return nodes, tuple(outputs)


def _emit_single_stream_block(shard: _DitShard, layer: int, ready: tuple[str, ...], image_local: int, text_local: int, text_cond_id: str, explain: ExplainAccumulator) -> tuple[list[lg.LogicalOpNode], tuple[str, ...]]:
    prefix, plan = f"dit.l{layer}", shard.plan
    mod_w, expand_w, out_w = dit_single_stream_terms(shard.model)
    rows, nodes = plan.local_batch * (image_local if plan.cross_attention else image_local + text_local), list[lg.LogicalOpNode]()
    if len(ready) > 1:
        merge = _emit_copy_or_merge(shard.scope, f"{prefix}.join_residual", (), ready, layer, (rows, shard.hidden), (rows, shard.hidden))
        nodes.append(merge)
        ready = (merge.op_id,)
    mod, norm = _dit_adaln(shard, prefix, ready, layer, rows, mod_w, "adaln_attention")
    (expand,) = _dit_linear(shard, prefix, (norm.op_id,), layer, rows, expand_w)
    attn_nodes = _dit_attention(shard, prefix, (expand.op_id,), layer, image_local, 0 if plan.cross_attention else text_local, explain)
    nodes.extend((mod, norm, expand, *attn_nodes))
    attn_tail = attn_nodes[-1].op_id
    if plan.cross_attention and text_local > 0:
        xattn = _emit_noncausal_attention(shard.scope, prefix, "cross_attention", (attn_tail, text_cond_id), layer, ((image_local, text_local),) * plan.local_batch, shard.local_heads, shard.head_dim, abi_id=Slot.of(cann_symbols.FusedInferAttentionScore))
        nodes.append(xattn)
        explain.add_node(f"op:{xattn.op_id}", "logical_op", f"L{layer} DiT cross-attention", (("image_tokens", str(image_local)), ("text_tokens", str(text_local))))
        explain.link("policy:diffusion_domain", f"op:{xattn.op_id}", "emits_cross_attention")
        attn_tail = xattn.op_id
    gelu = _emit_activation(shard.scope, f"{prefix}.gelu", expand.op_id, layer, (rows, shard.local_inter))
    concat_cols = shard.hidden // plan.tp + shard.local_inter
    concat = _emit_copy_or_merge(shard.scope, f"{prefix}.concat", (), (attn_tail, gelu.op_id), layer, (rows, concat_cols), (rows, concat_cols))
    out_proj = _dit_linear(shard, prefix, (concat.op_id,), layer, rows, out_w)
    final = _dit_gate_residual(shard, f"{prefix}.single", ready, out_proj[-1].op_id, mod.op_id, layer, rows)
    nodes.extend((gelu, concat, *out_proj, *final))
    return nodes, (final[-1].op_id,)


def _emit_dit_output_and_cfg(shard: _DitShard, last_layer: int, ready: tuple[str, ...], image_local: int, explain: ExplainAccumulator) -> list[lg.LogicalOpNode]:
    plan, sc, rows_local, sp_factor = shard.plan, shard.scope, shard.plan.local_batch * image_local, shard.plan.ulysses * shard.plan.ring
    mod_w, noise_w = dit_output_terms(shard.model)
    dit_final_role = Slot.of(OpFamilyId(LinearRole.DIT_FINAL))
    (mod,) = _dit_linear(shard, "dit.final", (), last_layer, plan.local_batch, mod_w, linear_role=dit_final_role)
    norm = _emit_norm(sc, "dit.final.adaln_norm", (), (*ready, mod.op_id), last_layer, (rows_local, shard.hidden), kind="layernorm", aux_semantics=Slot.of(osem.AuxiliaryModelSemantics("dit_adaln", modulation_dim=shard.hidden)))
    noise = _dit_linear(shard, "dit", (norm.op_id,), last_layer, rows_local, noise_w, is_exit=sp_factor == 1 and plan.cfg_branches == 1 and plan.cfg_degree == 1, linear_role=dit_final_role)
    nodes, tail, cur_rows = [mod, norm, *noise], noise[-1].op_id, rows_local
    if sp_factor > 1:
        cur_rows = rows_local * sp_factor
        sp_g = _emit_comm(sc, "dit.sp_unpatchify_gather", (tail,), last_layer, "allgather", "sp", shard.sp_group, (cur_rows, plan.latent_width), "hcom_allGather", is_exit=plan.cfg_branches == 1 and plan.cfg_degree == 1)
        nodes.append(sp_g)
        tail = sp_g.op_id
    if plan.cfg_degree > 1:
        cur_rows *= plan.cfg_degree
        cfg_g = _emit_comm(sc, "dit.cfg_gather", (tail,), last_layer, "allgather", "cfg", shard.cfg_group, (cur_rows, plan.latent_width), "hcom_allGather")
        nodes.append(cfg_g)
        tail = cfg_g.op_id
    if plan.cfg_branches > 1:
        guidance = _emit_unary_vec(sc, "dit.cfg_guidance", (), (tail,), last_layer, (max(1, cur_rows // plan.cfg_branches), plan.latent_width), op="add", abi=cann_symbols.Adds, is_exit=True)
        nodes.append(guidance)
        explain.add_node("op:dit.cfg_guidance", "logical_op", "DiT CFG guidance combine", (("cfg_branches", str(plan.cfg_branches)),))
        explain.link("policy:dit_cfg", "op:dit.cfg_guidance", "combines_cfg_branches")
    return nodes


def build_dit_denoiser_graph(step: ResolvedStep, deployment: Deployment, request: StepRequest, *, teacache_distances: tuple[float, ...] = ()) -> FrontendBuildResult:
    """Build pure-SSA DiT / MMDiT / Wan / Flux / SD3 denoiser graph (zero KV cache)."""
    plan, capture_intent, explain, scen = plan_denoiser_schedule(step, deployment, teacache_distances=teacache_distances), build_step_capture_intent(step), ExplainAccumulator(), step.scenario
    for nid, lbl, attr in (
        ("spec:model", f"model={scen.spec.model}", (("value", scen.spec.model),)),
        ("spec:hardware.sku", f"hardware.sku={scen.hardware.sku}", (("num_devices", str(scen.hardware.num_devices)),)),
        ("spec:parallel.tp", f"tp={plan.tp} ulysses={plan.ulysses} ring={plan.ring}", ()),
        ("spec:diffusion.schedule", f"steps={plan.infer_steps} active={plan.active_step_index}", (("weight_set", plan.active_weight_set),)),
        ("spec:diffusion.cfg", f"cfg_branches={plan.cfg_branches} cfg_parallel={plan.cfg_degree}", ()),
    ):
        explain.add_node(nid, "spec_field", lbl, attr)
    for nid, lbl in (
        ("policy:diffusion_domain", f"dual={plan.dual_layers} single={plan.single_layers} cross_attn={plan.cross_attention}"),
        ("policy:dit_parallel", f"tp={plan.tp} ulysses={plan.ulysses} ring={plan.ring} cfg_deg={plan.cfg_degree}"),
        ("policy:dit_cfg", f"cfg_branches={plan.cfg_branches} local_batch={plan.local_batch}"),
    ):
        explain.add_node(nid, "policy_decision", lbl)
    for src, dst, rel in (("spec:model", "policy:diffusion_domain", "selects_dit_domain"), ("spec:diffusion.schedule", "policy:diffusion_domain", "selects_active_stage"), ("spec:parallel.tp", "policy:dit_parallel", "resolves_dit_sp_sharding"), ("spec:hardware.sku", "policy:dit_parallel", "bounds_dit_world_size"), ("spec:diffusion.cfg", "policy:dit_cfg", "resolves_cfg_batch_geometry")):
        explain.link(src, dst, rel)

    sp_factor = plan.ulysses * plan.ring
    image_local, text_local, model_layers = plan.image_tokens // sp_factor, plan.text_tokens // sp_factor, deployment.contract.model.layers
    ranked_nodes: list[tuple[int, tuple[lg.LogicalOpNode, ...]]] = []
    for replica, views in request.requests_by_replica:
        active = tuple(view for view in views if not view.padding and view.q_len > 0)
        if not active:
            continue
        # The step resolver has already assigned requests to DP replicas. Collapse
        # incoming CFG groups once, then split the chosen branches across CFG ranks.
        batch, leftover = divmod(len(active), step.step_identity.denoise_cfg_scale)
        if leftover or any(view.q_len != plan.image_tokens for view in active):
            raise ModelingError(f"dit_inconsistent_latent_group:{replica}:{len(active)}")
        local = replace(plan, local_batch=batch * (plan.cfg_branches // plan.cfg_degree))
        shard = _build_dit_shard(step, deployment, local, replica, active, capture_intent)
        patchify = _emit_unary_vec(shard.scope, "dit.patchify", (), (), 0, (shard.plan.local_batch * image_local, shard.hidden), op="add", abi=cann_symbols.Adds)
        nodes: list[lg.LogicalOpNode] = [patchify]
        explain.add_node("op:dit.patchify", "logical_op", "DiT latent patchify", (("image_tokens", str(plan.image_tokens)),))
        explain.link("policy:diffusion_domain", "op:dit.patchify", "emits_patchify")
        text_cond_id, ready = patchify.op_id, tuple[str, ...]((patchify.op_id,))
        if text_local > 0 and (plan.dual_layers > 0 or plan.cross_attention):
            text_emb = _emit_unary_vec(shard.scope, "dit.text_embed", (), (patchify.op_id,), 0, (shard.plan.local_batch * text_local, shard.hidden), op="add", abi=cann_symbols.Adds)
            nodes.append(text_emb)
            text_cond_id = text_emb.op_id
            if plan.dual_layers > 0:
                ready = (patchify.op_id, text_emb.op_id)
        for layer in range(model_layers):
            blk, ready = _emit_dual_stream_block(shard, layer, ready, image_local, text_local, explain) if layer < plan.dual_layers else _emit_single_stream_block(shard, layer, ready, image_local, text_local, text_cond_id, explain)
            nodes.extend(blk)
        # The dual block returns both streams together. Only the denoiser publishes noise.
        nodes.extend(_emit_dit_output_and_cfg(shard, model_layers - 1, ready, image_local, explain))
        ranked_nodes.append((replica, tuple(nodes)))
    return FrontendBuildResult(step=step, deployment=deployment, request=request, nodes_by_rank=tuple(ranked_nodes), explain_trace=explain.freeze(), capture_intent=capture_intent, kv_pool_num_blocks=0)


# --- Multimodal Vision Encoder Domain (ViT / Vision Tower / PatchMerge / Projector) ---


def _vision_uses_tpool(vision: VisionSpec) -> bool:
    return vision.uses_replicated_patch_merger or (vision.aligner_hidden_size > 0 and not vision.bias)


def _vision_attention_seq_lens(patch_tokens: int, grid_h: int, grid_w: int, frames: int, vision: VisionSpec) -> tuple[int, ...]:
    if _vision_uses_tpool(vision):
        return (patch_tokens,)
    groups = max(1, math.ceil(max(1, frames) / max(1, vision.temporal_patch)))
    if grid_h > 0 and grid_w > 0:
        return (grid_h * grid_w,) * groups
    if groups <= 1:
        return (patch_tokens,)
    base, rem = divmod(patch_tokens, groups)
    return tuple(base + (1 if i < rem else 0) for i in range(groups) if base + (1 if i < rem else 0) > 0)


def _vision_post_merge_positions(patch_tokens: int, grid_h: int, grid_w: int, frames: int, vision: VisionSpec) -> int:
    if grid_h <= 0 or grid_w <= 0:
        return vision.merged_tokens(math.ceil(patch_tokens / max(1, math.ceil(max(1, frames) / max(1, vision.temporal_patch))))) if _vision_uses_tpool(vision) else vision.merged_tokens(patch_tokens)
    merged_groups = 1 if _vision_uses_tpool(vision) else max(1, math.ceil(max(1, frames) / max(1, vision.temporal_patch)))
    area = max(1, vision.merge_area)
    stride = vision.downsample_ratio if vision.downsample_ratio > 1 else math.isqrt(area)
    return math.ceil(grid_h / stride) * math.ceil(grid_w / stride) * merged_groups if stride > 1 and stride * stride == area else vision.merged_tokens(grid_h * grid_w) * merged_groups


def resolve_vision_geometry(step: ResolvedStep, deployment: Deployment, request: StepRequest, *, media_tokens: int = 0, image_grid_thw: Sequence[Sequence[int]] = ()) -> VisionEncoderGeometry:
    """Resolve ViT patch tokens, post-merge positions, attention groups, and vision TP."""
    model = deployment.contract.model
    if not model.vision.present:
        raise ModelingError("vision_encoder_requires_vision_config")
    vision, runtime = model.vision.value, deployment.runtime
    vision.validate()
    grids = image_patch_grids([list(g) for g in image_grid_thw]) if image_grid_thw else ()
    if grids:
        tp_patch = max(1, vision.temporal_patch)
        patch_tokens = sum(t * h * w for t, h, w in grids)
        seq_lens = tuple(ln for t, h, w in grids for ln in _vision_attention_seq_lens(t * h * w, h, w, t * tp_patch, vision))
        text_positions = sum(_vision_post_merge_positions(t * h * w, h, w, t * tp_patch, vision) for t, h, w in grids)
        frames = sum(t * tp_patch for t, _, _ in grids)
    elif (req_media := media_tokens or request.media_tokens_per_sequence.value_or(0)) > 0:
        patches, gh, gw, frames = media_geometry(runtime, vision, media_tokens=req_media)
        seq_count = max(1, len(step.request_views))
        patch_tokens, text_positions, seq_lens = patches * seq_count, req_media * seq_count, _vision_attention_seq_lens(patches, gh, gw, frames, vision) * seq_count
    else:
        patch_tokens = max(vision.merge_area, step.active_tokens)
        text_positions, frames, seq_lens = vision.merged_tokens(patch_tokens), 1, _vision_attention_seq_lens(patch_tokens, 0, 0, 1, vision)
    tp = (max(1, runtime.parallel.tp) if vision.num_heads % max(1, runtime.parallel.tp) == 0 else 1) if runtime.sharding_overrides.mm_encoder_tp_mode != EncoderParallelism.DATA.value else 1
    return VisionEncoderGeometry(patch_tokens, text_positions, seq_lens, grids, frames, tp, _vision_uses_tpool(vision))


def _emit_vis_norm_pair(sc: _EmitScope, op_id: str, dep: str, layer: int, rows: int, width: int, norm_type: str, eps: float, *, emit_bias: bool) -> tuple[list[lg.LogicalOpNode], str]:
    norm = _emit_norm(sc, op_id, (dep,), (), layer, (rows, width), kind="layernorm" if norm_type == NormKind.LAYERNORM.value else "rmsnorm", eps=eps)
    if not emit_bias:
        return [norm], norm.op_id
    bias = _emit_unary_vec(sc, f"{op_id}_bias", (norm.op_id,), (), layer, (rows, width), op="add", abi=cann_symbols.Adds)
    return [norm, bias], bias.op_id


def _emit_vis_linear(sc: _EmitScope, op_id: str, dep: str, layer: int, rows: int, out_c: int, in_c: int, *, emit_bias: bool, tp_ranks: tuple[int, ...] = ()) -> tuple[list[lg.LogicalOpNode], str]:
    mm = list(_emit_matmul(sc, op_id, (dep,), layer, rows, out_c, in_c, tp_ar_ranks=tp_ranks, ar_suffix="_allreduce"))
    tail = mm[-1].op_id
    if emit_bias:
        b = _emit_unary_vec(sc, f"{op_id}_bias", (tail,), (), layer, (rows, out_c), op="add", abi=cann_symbols.Adds)
        mm.append(b)
        tail = b.op_id
    return mm, tail


def _emit_vision_projector(sc: _EmitScope, vision: VisionSpec, geom: VisionEncoderGeometry, merge_id: str, tp_group: tuple[int, ...], prefix: str, *, postshuffle_norm: bool) -> tuple[list[lg.LogicalOpNode], str]:
    nodes, rows, in_w, out_w = list[lg.LogicalOpNode](), geom.text_positions, vision.aligner_input_width, vision.out_hidden_size
    v_tp = 1 if vision.uses_replicated_patch_merger else geom.vision_tp
    if vision.aligner_hidden_size > 0 and vision.bias:
        p_tp = v_tp if (v_tp > 1 and out_w % v_tp == 0) else 1
        mid = out_w // p_tp
        n_nodes, dep = _emit_vis_norm_pair(sc, f"{prefix}aligner_norm", merge_id, -1, rows, in_w, vision.norm_type, vision.norm_eps, emit_bias=False)
        w1, dep = _emit_vis_linear(sc, f"{prefix}aligner_w1", dep, -1, rows, mid, in_w, emit_bias=True)
        act = _emit_activation(sc, f"{prefix}aligner_gelu", dep, -1, (rows, mid))
        w2, dep = _emit_vis_linear(sc, f"{prefix}aligner_w2", act.op_id, -1, rows, out_w, mid, emit_bias=True, tp_ranks=tp_group[:p_tp] if p_tp > 1 else ())
        return [*n_nodes, *w1, act, *w2], dep
    if vision.aligner_hidden_size > 0:
        mid = vision.aligner_hidden_size
        w0, dep = _emit_vis_linear(sc, f"{prefix}projector_w0", merge_id, -1, rows, mid, in_w, emit_bias=False)
        act = _emit_activation(sc, f"{prefix}projector_gelu", dep, -1, (rows, mid))
        w2, dep = _emit_vis_linear(sc, f"{prefix}projector_w2", act.op_id, -1, rows, out_w, mid, emit_bias=False)
        pn, dep = _emit_vis_norm_pair(sc, f"{prefix}projector_norm", dep, -1, rows, out_w, "rmsnorm", vision.norm_eps, emit_bias=False)
        return [*w0, act, *w2, *pn], dep
    p_tp = v_tp if (v_tp > 1 and in_w % v_tp == 0) else 1
    mid, dep = in_w // p_tp, merge_id
    if postshuffle_norm:
        mn, dep = _emit_vis_norm_pair(sc, f"{prefix}merger_norm", dep, -1, rows, in_w, vision.norm_type, vision.norm_eps, emit_bias=vision.norm_type == NormKind.LAYERNORM.value)
        nodes.extend(mn)
    w1, dep = _emit_vis_linear(sc, f"{prefix}merger_w1", dep, -1, rows, mid, in_w, emit_bias=True)
    act = _emit_activation(sc, f"{prefix}merger_gelu", dep, -1, (rows, mid))
    w2, dep = _emit_vis_linear(sc, f"{prefix}merger", act.op_id, -1, rows, out_w, mid, emit_bias=True, tp_ranks=tp_group[:p_tp] if p_tp > 1 else ())
    return [*nodes, *w1, act, *w2], dep


def build_vision_encoder_graph(step: ResolvedStep, deployment: Deployment, request: StepRequest, *, media_tokens: int = 0, image_grid_thw: Sequence[Sequence[int]] = ()) -> FrontendBuildResult:
    """Build pure-SSA standalone ViT / Vision Tower / PatchMerge / Projector graph."""
    model = deployment.contract.model
    if not model.vision.present:
        raise ModelingError("vision_encoder_requires_vision_config")
    vision, geom, capture_intent = model.vision.value, resolve_vision_geometry(step, deployment, request, media_tokens=media_tokens, image_grid_thw=image_grid_thw), build_step_capture_intent(step)
    dt, explain = resolve_dtype_code(step.scenario.quant.activation_dtype, ir_b.DTypeCode.BF16), ExplainAccumulator()
    explain.add_node("spec:model", "spec_field", f"model={step.scenario.spec.model}", (("value", step.scenario.spec.model),))
    explain.add_node("spec:vision.geometry", "spec_field", f"patches={geom.patch_tokens} merged={geom.text_positions}")
    explain.add_node("policy:vision_domain", "policy_decision", f"vit_layers={vision.layers} tp={geom.vision_tp} tpool={geom.uses_tpool}")
    explain.link("spec:model", "policy:vision_domain", "selects_vision_tower")
    explain.link("spec:vision.geometry", "policy:vision_domain", "resolves_patch_merge")

    ranked_nodes: list[tuple[int, tuple[lg.LogicalOpNode, ...]]] = []
    for replica, views in request.requests_by_replica:
        if not views:
            continue
        reqs = tuple(v.request_id for v in views)
        tp_group = tuple(Topology(deployment.contract.hardware, deployment.runtime.parallel).ranks(replica, 0))[: geom.vision_tp]
        sc, nodes = _EmitScope(replica, "prefill", "prefill", reqs, dt, capture_intent), list[lg.LogicalOpNode]()
        (patch,) = _emit_matmul(sc, "vision_patch", (), -1, geom.patch_tokens, vision.hidden_size, vision.patch_input_width)
        nodes.append(patch)
        last = patch.op_id
        if vision.bias:
            pb = _emit_unary_vec(sc, "vision_patch_bias", (last,), (), -1, (geom.patch_tokens, vision.hidden_size), op="add", abi=cann_symbols.Adds)
            nodes.append(pb)
            last = pb.op_id
        pos = _emit_unary_vec(sc, "vision_pos", (last,), (), -1, (geom.patch_tokens, vision.hidden_size), op="add", abi=cann_symbols.Adds)
        nodes.append(pos)
        last = pos.op_id
        explain.add_node("op:vision_patch", "logical_op", "Vision patch embedding", (("patch_tokens", str(geom.patch_tokens)),))
        explain.link("policy:vision_domain", "op:vision_patch", "emits_patch_embed")

        attn_tp = geom.vision_tp if (geom.vision_tp > 1 and vision.num_heads % geom.vision_tp == 0) else 1
        ffn_tp = geom.vision_tp if (geom.vision_tp > 1 and vision.intermediate_size % geom.vision_tp == 0) else 1
        local_heads, head_dim = vision.num_heads // attn_tp, vision.head_dim
        local_q_w, local_qkv_w = local_heads * head_dim, _VISION_QKV_PROJECTIONS * local_heads * head_dim
        local_inter, local_fc0_w = vision.intermediate_size // ffn_tp, (2 if vision.gated_mlp else 1) * (vision.intermediate_size // ffn_tp)
        has_ln_bias, tap_sources = vision.norm_type == NormKind.LAYERNORM.value, list[str]()

        for layer in range(vision.layers):
            lp = f"s0.l{layer}"
            n1, n1_id = _emit_vis_norm_pair(sc, f"{lp}.vision_norm1", last, layer, geom.patch_tokens, vision.hidden_size, vision.norm_type, vision.norm_eps, emit_bias=has_ln_bias)
            qkv, qkv_id = _emit_vis_linear(sc, f"{lp}.vision_qkv", n1_id, layer, geom.patch_tokens, local_qkv_w, vision.hidden_size, emit_bias=vision.bias)
            va = _emit_noncausal_attention(sc, lp, "vision_attn", (qkv_id,), layer, tuple((ln, ln) for ln in geom.seq_lens), local_heads, head_dim, vision_seq_lens=geom.seq_lens)
            wo, wo_id = _emit_vis_linear(sc, f"{lp}.vision_wo", va.op_id, layer, geom.patch_tokens, vision.hidden_size, local_q_w, emit_bias=vision.bias, tp_ranks=tp_group[:attn_tp] if attn_tp > 1 else ())
            res1 = _emit_binary_add(sc, f"{lp}.vision_res1", wo_id, last, layer, (geom.patch_tokens, vision.hidden_size))
            n2, n2_id = _emit_vis_norm_pair(sc, f"{lp}.vision_norm2", res1.op_id, layer, geom.patch_tokens, vision.hidden_size, vision.norm_type, vision.norm_eps, emit_bias=has_ln_bias)
            fc0, fc0_id = _emit_vis_linear(sc, f"{lp}.vision_fc0", n2_id, layer, geom.patch_tokens, local_fc0_w, vision.hidden_size, emit_bias=vision.bias)
            act = _emit_activation(sc, f"{lp}.vision_act", fc0_id, layer, (geom.patch_tokens, local_inter), gated=vision.gated_mlp)
            fc1, fc1_id = _emit_vis_linear(sc, f"{lp}.vision_fc1", act.op_id, layer, geom.patch_tokens, vision.hidden_size, local_inter, emit_bias=vision.bias, tp_ranks=tp_group[:ffn_tp] if ffn_tp > 1 else ())
            res2 = _emit_binary_add(sc, f"{lp}.vision_out", fc1_id, res1.op_id, layer, (geom.patch_tokens, vision.hidden_size))
            nodes.extend((*n1, *qkv, va, *wo, res1, *n2, *fc0, act, *fc1, res2))
            last = res2.op_id
            if layer in vision.deepstack_visual_indexes:
                tap_sources.append(last)

        fn_nodes, last = _emit_vis_norm_pair(sc, "vision_final_norm", last, -1, geom.patch_tokens, vision.hidden_size, vision.norm_type, vision.norm_eps, emit_bias=has_ln_bias)
        nodes.extend(fn_nodes)
        if vision.uses_replicated_patch_merger:
            pn_nodes, last = _emit_vis_norm_pair(sc, "projector_pre_norm", last, -1, geom.patch_tokens, vision.hidden_size, "layernorm", vision.norm_eps, emit_bias=True)
            nodes.extend(pn_nodes)
        merge = _emit_copy_or_merge(sc, "vision_patch_merge", (), (last,), -1, (geom.text_positions, vision.aligner_input_width), (geom.text_positions, vision.aligner_input_width))
        proj_nodes, last = _emit_vision_projector(sc, vision, geom, merge.op_id, tp_group, "", postshuffle_norm=False)
        nodes.extend((merge, *proj_nodes))
        explain.add_node("op:vision_patch_merge", "logical_op", "Vision PatchMerge", (("text_positions", str(geom.text_positions)),))
        explain.link("policy:vision_domain", "op:vision_patch_merge", "emits_patch_merge")
        ctrl_tail_deps: tuple[str, ...] = ()
        if tap_sources:
            ds_merge = _emit_copy_or_merge(sc, "vision_deepstack_merge", (), tuple(tap_sources), -1, (geom.text_positions, vision.aligner_input_width), (geom.text_positions, vision.aligner_input_width))
            ds_nodes, ds_tail = _emit_vision_projector(sc, vision, geom, ds_merge.op_id, tp_group, "vision_deepstack_", postshuffle_norm=True)
            nodes.extend((ds_merge, *ds_nodes))
            ctrl_tail_deps = (ds_tail,)
        out_shape = (geom.text_positions, vision.out_hidden_size)
        img_s = _emit_unary_vec(sc, "image_start", (last,), ctrl_tail_deps, -1, out_shape, op="add", abi=cann_symbols.Adds)
        img_e = _emit_unary_vec(sc, "image_end", (img_s.op_id,), (), -1, out_shape, op="add", abi=cann_symbols.Adds)
        img_n = _emit_unary_vec(sc, "image_newline", (img_e.op_id,), (), -1, out_shape, op="add", abi=cann_symbols.Adds, is_exit=True)
        nodes.extend((img_s, img_e, img_n))
        ranked_nodes.append((replica, tuple(nodes)))
    return FrontendBuildResult(step=step, deployment=deployment, request=request, nodes_by_rank=tuple(ranked_nodes), explain_trace=explain.freeze(), capture_intent=capture_intent, kv_pool_num_blocks=0)


# --- Canonical Public Dispatch & Independent Admission / Compile / Engine Replay ---


def build_diffusion_graph(step: ResolvedStep, deployment: Deployment, request: StepRequest) -> FrontendBuildResult:
    """Canonical L5 entrypoint dispatching DiT denoising vs multimodal Vision Encoder domains."""
    model = deployment.contract.model
    if model.lowering_hints.dit_config.present or step.phase == StepKind.DENOISE.value:
        return build_dit_denoiser_graph(step, deployment, request)
    if model.vision.present:
        return build_vision_encoder_graph(step, deployment, request)
    raise ModelingError("diffusion_frontend_requires_dit_or_vision_model")


def _build_domain_parallel_topology(deployment: Deployment) -> lg.ParallelTopology:
    par, groups, assigned = deployment.runtime.parallel, list[tuple[int, ...]](), set[int]()
    placement = deployment.contract.hardware.validate_placement(par)
    for replica in range(par.external_dp * par.dp):
        for stage in range(par.pp):
            for lane, rank in enumerate(placement.stage_ranks(replica, stage)):
                if rank not in assigned:
                    group = tuple(map(int, placement.ep_group_ranks(replica, stage, lane=lane)))
                    assigned.update(group)
                    groups.append(group)
    return par.resolve_topology(sp=False, rank_table=tuple(groups), pp_layer_partition=deployment.runtime.pp_layer_partition.value_or(()))


def compile_diffusion_step(step: ResolvedStep, deployment: Deployment | None = None, *, media_tokens: int = 0, image_grid_thw: Sequence[Sequence[int]] = (), teacache_distances: tuple[float, ...] = (), evaluate: bool = False) -> FrontendCompiledStep:
    """Build DiT/Vision graph -> independent conservation admission -> real Spine compile & Engine."""
    deployment = deployment if deployment is not None else resolve_deployment(step.scenario)
    req = resolve_step_request(step)
    request_views = dict(req.requests_by_replica)
    model = deployment.contract.model
    if model.lowering_hints.dit_config.present or step.phase == StepKind.DENOISE.value:
        build_res = build_dit_denoiser_graph(step, deployment, req, teacache_distances=teacache_distances)
        component: Literal["dit_backbone", "vision_encoder"] = "dit_backbone"
        graph_phase: StepPhase = "denoise"
    elif model.vision.present:
        build_res = build_vision_encoder_graph(step, deployment, req, media_tokens=media_tokens, image_grid_thw=image_grid_thw)
        component, graph_phase = "vision_encoder", "prefill"
    else:
        raise ModelingError("diffusion_frontend_requires_dit_or_vision_model")
    spine = CanonicalOriginSpine.from_deployment(deployment, deployment_primitives(step.scenario), resource_fusion=False)
    if component == DiffusionComponent.VISION_ENCODER.value:
        geom = resolve_vision_geometry(step, deployment, req, media_tokens=media_tokens, image_grid_thw=image_grid_thw)
        req = replace(req, phase="prefill", tokens=geom.patch_tokens, context=0, media_tokens_per_sequence=Slot.of(max(1, geom.text_positions // max(1, len(step.request_views)))))
    env = spine.resolve_environment(req, scenario=deployment.contract)
    batch = sum(len(g) for g in request_views.values()) or 1
    raw_graph = lg.LogicalModelGraph(model_id=model.name, checkpoint_quant=env.checkpoint_quant, parallel=_build_domain_parallel_topology(deployment), phase=graph_phase, role="colocated", batch_size=batch, prompt_tokens=req.tokens, context_tokens=0, speculative=lg.SpeculativeContract("none", 0, 1.0), nodes_by_rank=build_res.nodes_by_rank, lowering_binding_sha256=ir_b.canonical_sha256((req, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan)))
    formal_boundary, src_ctx = FullComponentStepBoundary(component=component, stage_end=deployment.runtime.parallel.pp), ObligationDerivationContext.from_runtime(deployment.runtime)
    ledger_req = replace(req, requests=())
    if component == DiffusionComponent.DIT_BACKBONE.value:
        src_ctx = replace(src_ctx, denoise_cfg_scale=step.step_identity.denoise_cfg_scale)
    source_ledger = derive_source_ledger(model, env.checkpoint_quant, src_ctx, ledger_req, formal_boundary)
    verified_program = admit_logical_graph(bind_logical_boundary(raw_graph, model, src_ctx, ledger_req, formal_boundary), source_ledger, materialized_boundary=True)
    physical_plan = spine.compile_logical_program(verified_program, environment=env, request=req, request_views=request_views, resource_fusion=False)
    realized_sha = ir_b.canonical_sha256((tuple((r, tuple((op.occurrence_key, op.family, op.abi_binding, op.spec, op.hccl_group) for op in ks)) for r, ks in physical_plan.kernels_by_rank), physical_plan.hardware_env.canonical_sku, step.effective_table_sha256, physical_plan.stack_id))
    evaluated = Slot.of(spine.evaluate(physical_plan, scope=req.scope)) if evaluate else EMPTY_SLOT
    return FrontendCompiledStep(build_result=build_res, environment=env, source_ledger=source_ledger, verified_program=verified_program, physical_plan=physical_plan, evaluated_origin=evaluated, realized_execution_sha256=realized_sha)


__all__ = [
    "DenoiserStageKind", "DenoiserStageSchedule", "DenoiserStepPlan", "DitCacheMethod", "DitSparseOp",
    "VisionEncoderGeometry", "build_diffusion_graph", "build_dit_denoiser_graph",
    "build_vision_encoder_graph", "compile_diffusion_step", "plan_denoiser_schedule", "resolve_vision_geometry",
]
