# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet L5 frontend driver: assembly, iteration/repeat, and post-lowering capture audit.

[Role] Orchestrate single-graph compilation across prefill/decode/verify/denoise,
  multi-replica DP, ``IterationPlan`` / multi-step repeat assembly, structural
  layer-group folding, dynamic sibling micro-capsule dispatch (``norm_residual``,
  ``spmd``, ``diffusion``), post-ABI/post-lowering capture boundary auditing via
  ``ir/feature_plan.py`` + ``prediction/graph.py``, and detached 4-stage causal
  explain traces (never mutating ``LogicalOpNode.provenance``).
[Invariants] Strictly L5 (never imports L6 ``explain/`` or L7 ``agent/``);
  zero model-name branching (AG014); zero mock Engine or fake timings (ZH006/ZH009).
[Timeouts & Locks] Synchronous in-memory compilation and Engine replay; no locks.
[Side-Effect Policy] Returns frozen dataclasses; never mutates input specs/steps.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, runtime_checkable

from mindie_agent.sim.catalog.engram import lower_engram_logical
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
)
from mindie_agent.sim.catalog.weights import is_ple_engram
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    ResolvedStepEnvironment,
)
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    OccurrenceKey,
    PortName,
    canonical_sha256,
)
from mindie_agent.sim.ir.conservation import (
    FullComponentStepBoundary,
    LayerSliceBoundary,
    SourceObligationLedger,
    StepBoundary,
    SyntheticMicroGraphBoundary,
    VerifiedLogicalProgram,
    admit_logical_graph,
    derive_directed_port_edges,
)
from mindie_agent.sim.ir.domain_types import stack_revision_text
from mindie_agent.sim.ir.feature_plan import (
    CaptureBreakReason,
    CaptureRegion,
    CaptureSegmentKey,
    SequenceParallelPolicy,
    StepPhase,
)
from mindie_agent.sim.ir.graph_rewriter import PortRef
from mindie_agent.sim.ir.hub_contracts import LeafFamilyRegistry
from mindie_agent.sim.ir.leaf_specs import HyperConnKernelSpec, MhcParams
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    LogicalModelGraph,
    LogicalOpNode,
    LogicalRole,
    ParallelTopology,
    SpeculativeContract,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    NativeCallDeclaration,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpLoweringContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaNodeContractSpec
from mindie_agent.sim.prediction.structure_types import LogicalIterationWork
from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step
from mindie_agent.sim.resolve.deployment import (
    Deployment,
    deployment_primitives,
    read_case_contract,
    resolve_deployment,
)
from mindie_agent.sim.resolve.step import ResolvedStep, resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec, WorkloadSpec
from mindie_agent.sim.schema.model_types import DraftSpec, LayerAttention
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from . import common as _fe_common
from . import norm_residual as _norm_residual_capsule
from . import spmd as _spmd_capsule
from .attn_gqa import BlockMsaMetadata, build_gqa_attention_layer
from .attn_linear import build_linear_attention_layer
from .attn_linear import emit_attention_input_norm as emit_linear_input_norm
from .attn_mla import build_mla_attention_layer
from .attn_mla import emit_attention_input_norm as emit_mla_input_norm
from .common import (
    AuditedCaptureSegment,
    CompiledExplainTrace,
    ExplainAccumulator,
    FrontendExplainTrace,
    LayerBuildContext,
    LayerGroupFoldingSchedule,
    LayerGroupScheduleEntry,
    PostLoweringCaptureAudit,
    ReplicaBuildContext,
    build_compiled_explain_trace,
    plan_layer_group_folding,
)
from .ffn_moe import FfnBoundary, build_ffn_layer
from .modes import (
    CaptureMode,
    CollapseMode,
    DeploymentRole,
    ExecutionRole,
    Scope,
    SpeculationMode,
    StepKind,
)
from .quantization import ActivationQuantMode
from .speculation import (
    emit_prefill_draft,
    emit_speculative_accept_and_draft,
    resolve_effective_draft_spec,
)
from .spmd import PpStageRole, SpmdContext, SpmdPlan
from .step_boundary import (
    build_denoise_replica_graph,
    emit_logits_and_sampling_exit,
    emit_step_sync_barrier,
    emit_vocab_embedding,
    verify_step_boundary_ownership,
)

_DIFFUSION_MOD = "mindie_agent.sim.frontend.diffusion"
# The spine publishes the same callable at runtime. The implementation owns
# its type, since the hub has no explicit type-level re-export.
if TYPE_CHECKING:
    from mindie_agent.sim.hub.evaluator import _AccelStatusObserver
    from mindie_agent.sim.prediction.operator_analysis import implicit_analysis_views
else:
    from mindie_agent.sim.hub.spine import implicit_analysis_views


@runtime_checkable
class _MicrobatchBinding(Protocol):
    @property
    def replica(self) -> int: ...

    @property
    def plan_iteration(self) -> int: ...


_DispatchValue: TypeAlias = (
    int | tuple[RequestView, ...] | tuple[int, ...] | Mapping[int, tuple[RequestView, ...]] | _MicrobatchBinding
)


class _NormResidualCapsule(Protocol):
    AttnResState: type[_norm_residual_capsule.AttnResState]
    def build_pre_norm_ops(self, layer_ctx: LayerBuildContext, x: TensorValue, explain: ExplainAccumulator, *, role: Literal["attention", "ffn", "final", "post_attention", "post_ffn", "post_dense", "pre_experts", "post_experts", "router", "qk", "v"]) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def build_post_norm_residual_ops(self, layer_ctx: LayerBuildContext, residual: TensorValue, branch_out: TensorValue, explain: ExplainAccumulator, *, role: Literal["attention", "ffn", "final", "post_attention", "post_ffn", "post_dense", "pre_experts", "post_experts", "router", "qk", "v"], aux_handle: TensorValue | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def canonicalize_norm_residual_graph(self, nodes: Sequence[LogicalOpNode], *, model: ModelSpec, allow_norm_quant_fusion: bool = True) -> tuple[LogicalOpNode, ...]: ...


class _SpmdCapsule(Protocol):
    def plan_spmd_sharding(self, step: ResolvedStep) -> SpmdPlan: ...
    def emit_pp_boundary(self, ctx: SpmdContext, x: TensorValue, *, stage_role: PpStageRole, prefix: str, src_stage: int | None = None, dst_stage: int | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_entry_scatter(self, ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None, body_view_alias: bool = False) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_pre_attn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None, input_sharded: bool = True) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_post_attn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_pre_ffn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_post_ffn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_close_sp(self, ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...


class _DiffusionCapsule(Protocol):
    def build_diffusion_graph(self, step: ResolvedStep, deployment: Deployment, request: StepRequest) -> FrontendBuildResult: ...


_DIFFUSION_CAPSULES: list[_DiffusionCapsule] = []


def register_diffusion_capsule(capsule: _DiffusionCapsule) -> None:
    """Register the lazy diffusion capsule onto the frontend driver without import cycles."""
    _DIFFUSION_CAPSULES[:] = [capsule]


@dataclass(frozen=True, slots=True)
class CapsuleDispatchRegistry:
    """Registry of sibling micro-capsules available in ``sim/frontend``."""
    norm_residual: _NormResidualCapsule | None = None
    spmd: _SpmdCapsule | None = None
    diffusion: _DiffusionCapsule | None = None
    @property
    def norm_residual_available(self) -> bool:
        return self.norm_residual is not None
    @property
    def spmd_available(self) -> bool:
        return self.spmd is not None
    @property
    def diffusion_available(self) -> bool:
        return self.diffusion is not None


def resolve_capsule_registry() -> CapsuleDispatchRegistry:
    """Return statically bound L5 micro-capsules plus registered diffusion hook."""
    return CapsuleDispatchRegistry(norm_residual=_norm_residual_capsule, spmd=_spmd_capsule, diffusion=_DIFFUSION_CAPSULES[-1] if _DIFFUSION_CAPSULES else None)


@dataclass(frozen=True, slots=True)
class FrontendBuildResult:
    """Uncertified clean-sheet logical graph paired with detached explain trace."""
    step: ResolvedStep
    deployment: Deployment
    request: StepRequest
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]
    explain_trace: FrontendExplainTrace
    capture_intent: CaptureIntentSpec
    kv_pool_num_blocks: int
    hidden_outputs: tuple[tuple[int, PortRef], ...] = ()
    layer_group_schedule: LayerGroupFoldingSchedule = LayerGroupFoldingSchedule()
    iteration_plans: tuple[tuple[int, IterationPlan], ...] = ()
    resolved_draft: Slot[DraftSpec] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class FrontendCompiledStep:
    """Independently admitted, physically compiled, audited, and optionally Engine-evaluated step."""
    build_result: FrontendBuildResult
    environment: ResolvedStepEnvironment
    source_ledger: SourceObligationLedger
    verified_program: VerifiedLogicalProgram
    physical_plan: PhysicalKernelPlan
    evaluated_origin: Slot[EvaluatedOriginReceipt]
    realized_execution_sha256: str
    capture_audit: Slot[PostLoweringCaptureAudit] = EMPTY_SLOT
    compiled_explain_trace: CompiledExplainTrace = CompiledExplainTrace()
    @property
    def span_ns(self) -> int:
        if not self.evaluated_origin.present:
            return 0
        s = self.evaluated_origin.value.summary
        return s.step_span_ns if s.step_span_ns > 0 else round(s.step_span_us * 1_000.0)
    @property
    def span_ms(self) -> float:
        return self.span_ns / 1_000_000.0 if self.evaluated_origin.present else 0.0
    @property
    def spec_digest(self) -> str:
        return self.build_result.step.spec_digest
    @property
    def resolved_digest(self) -> str:
        return self.build_result.step.resolved_digest
    @property
    def table_sha256(self) -> str:
        return self.build_result.step.table_sha256
    @property
    def effective_table_sha256(self) -> str:
        return self.build_result.step.effective_table_sha256
    @property
    def explain_map(self) -> FrontendExplainTrace:
        return self.build_result.explain_trace


@dataclass(frozen=True, slots=True)
class IterationStepEntry:
    """One assembled step (or repeated step group) in a multi-step schedule."""
    iteration_index: int
    step: ResolvedStep
    plans_by_replica: tuple[tuple[int, IterationPlan], ...]
    build_result: FrontendBuildResult
    repeat_count: int = 1


@dataclass(frozen=True, slots=True)
class MultiStepAssemblyPlan:
    """Multi-step / repeated iteration assembly reusing identical step graphs."""
    entries: tuple[IterationStepEntry, ...]
    total_effective_steps: int
    unique_built_steps: int
    layer_group_schedule: LayerGroupFoldingSchedule
    explain_trace: FrontendExplainTrace


def _seed_spec_and_policy_explain(step: ResolvedStep, explain: ExplainAccumulator, *, folding: LayerGroupFoldingSchedule, capsules: CapsuleDispatchRegistry) -> None:
    _fe_common.seed_spec_and_policy_explain(step, explain, folding=folding, spmd_available=capsules.spmd_available, norm_available=capsules.norm_residual_available, diffusion_available=capsules.diffusion_available, )
    if capsules.spmd is not None:
        spmd_plan = capsules.spmd.plan_spmd_sharding(step)
        explain.add_node("policy:spmd", "policy_decision", f"spmd_plan={type(spmd_plan).__name__}")
        explain.link("spec:parallel.tp", "policy:spmd", "plans_spmd_sharding")


def _replica_role(step: ResolvedStep, views: tuple[RequestView, ...]) -> LogicalRole:
    if step.phase == StepKind.DENOISE.value:
        return "denoise"
    if step.phase == StepKind.VERIFY.value:
        return "verify"
    phases = {v.phase for v in views if not v.padding}
    if len(phases) > 1:
        return "mixed"
    if phases == {StepKind.PREFILL} or step.phase == StepKind.PREFILL.value:
        return "prefill"
    if phases == {StepKind.DENOISE_STEP}:
        return "denoise"
    return "decode"


def _effective_query_len(view: RequestView, step: ResolvedStep) -> int:
    if view.phase == StepKind.DECODE.value and view.draft_proposal_tokens > 0:
        return view.verify_query_len
    if step.phase == StepKind.VERIFY.value and step.verify_width > 1:
        return max(view.q_len, step.verify_width)
    return view.q_len


def _emit_pp_stage_handoff(
    rctx: ReplicaBuildContext, hidden: TensorValue, *, src_stage: int, dst_stage: int, explain: ExplainAccumulator, capsules: CapsuleDispatchRegistry,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit pipeline-parallel stage Send/Recv boundary across ``pp_layer_partition``."""
    prefix = f"s{src_stage}_to_s{dst_stage}"
    if capsules.spmd is not None:
        return capsules.spmd.emit_pp_boundary(rctx, hidden, stage_role="send_recv", prefix=prefix, src_stage=src_stage, dst_stage=dst_stage)
    shape = hidden.layout.shape
    nbytes = _fe_common.tensor_bytes(shape, hidden.dtype)
    op_id = f"{prefix}.pp_send_recv"
    node = LogicalOpNode(
        op_id=op_id, semantic_kind="pp_p2p", layer_idx=-1, role=rctx.role,
        logical_inputs=(TensorSpec(str(hidden.output), shape, hidden.dtype, nbytes),),
        logical_outputs=(TensorSpec("out", shape, hidden.dtype, nbytes),),
        data_deps=(hidden.producer,) if hidden.producer else (), control_deps=(), quant_role="collective",
        input_producers=((0, hidden.producer, str(hidden.output)),) if hidden.producer else (),
        stage=src_stage, requests=rctx.request_ids,
        logical_attrs=LogicalOpAttributes(destination_stage=Slot.of(dst_stage)),
        capture_intent=Slot.of(rctx.capture_intent),
    )
    explain.add_node(f"op:{op_id}", "logical_op", f"PP stage {src_stage}->{dst_stage} send/recv", (("src_stage", str(src_stage)), ("dst_stage", str(dst_stage))))
    explain.link("policy:parallel", f"op:{op_id}", "transfers_pp_activation")
    out_val = TensorValue(producer=op_id, dtype=hidden.dtype, layout=TensorLayout.contiguous(shape), output="out", layout_kind="ND")
    return (node,), out_val


def _make_replica_context(
    step: ResolvedStep, deployment: Deployment, request: StepRequest, replica: int, views: tuple[RequestView, ...], *,
    kv_pool_num_blocks: int, capture_intent: CaptureIntentSpec,
) -> ReplicaBuildContext:
    scen, model = step.scenario, deployment.contract.model
    role = _replica_role(step, views)
    active_views = tuple(v for v in views if not v.padding and v.q_len > 0) or views
    q_lens = tuple(_effective_query_len(v, step) for v in active_views)
    ctx_lens = tuple(v.context for v in active_views)
    seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
    active_tokens = sum(q_lens)
    logit_rows = sum((_effective_query_len(v, step) if v.phase == StepKind.DECODE.value else 1) for v in active_views if v.samples and not v.padding)
    request_views = dict(request.requests_by_replica)
    if any(
        v.phase == StepKind.DECODE.value and v.draft_proposal_tokens > 0
        for vs in request_views.values()
        for v in vs
    ):
        expanded_views = {
            rep: tuple(
                replace(v, q_len=v.verify_query_len) if (v.phase == StepKind.DECODE.value and v.draft_proposal_tokens > 0) else v
                for v in vs
            )
            for rep, vs in request_views.items()
        }
        request_views = expanded_views
    return ReplicaBuildContext(
        scenario=scen, step=step, runtime=deployment.runtime, machine=deployment.contract.hardware,
        request_views=request_views, model=model, replica=replica, stage=0, role=role,
        views=active_views, request_ids=tuple(v.request_id for v in active_views),
        active_tokens=active_tokens, padded_tokens=_fe_common.replica_padded_tokens(step, active_tokens),
        logit_rows=logit_rows, q_lens=q_lens, context_lens=ctx_lens, seq_lens=seq_lens,
        sequence_pairs=tuple(SequenceLengthPair(q, c) for q, c in zip(q_lens, seq_lens, strict=True)),
        act_dtype=_fe_common.resolve_dtype_code(scen.quant.activation_dtype, DTypeCode.BF16),
        kv_dtype=_fe_common.resolve_dtype_code(scen.quant.kv_cache_dtype, DTypeCode.BF16),
        index_dtype=_fe_common.resolve_dtype_code(scen.quant.indexer_kv_dtype, DTypeCode.BF16),
        block_size=step.allocator_block_size, kernel_block_size=step.kernel_block_size,
        kv_pool_num_blocks=kv_pool_num_blocks, capture_intent=capture_intent,
        capture_decl=_fe_common.build_capture_declaration(step, active_tokens, -1),
        static_quant_ports=_static_quant_ports(deployment),
    )


def _static_quant_ports(deployment: Deployment) -> frozenset[tuple[int, str]]:
    """Keep checkpoint layer coordinates. Explicit layout overrides apply to all layers."""
    roles: set[tuple[int, str]] = set()
    for key, val in deployment.runtime.tensor_layouts.items():
        if isinstance(key, str) and key.startswith("static_act_quant.") and val == ActivationQuantMode.STATIC_PER_TENSOR.value:
            roles.add((-1, key.removeprefix("static_act_quant.")))
    checkpoint = dict(deployment.contract.quant_plan.port_abis)
    for (owner, layer, name), abi in checkpoint.items():
        if owner != ExecutionRole.TARGET.value or abi.activation_quant_mode != ActivationQuantMode.STATIC_PER_TENSOR.value or abi.weight_dtype != DTypeCode.INT8:
            continue
        roles.add((layer, name))
        # ModelSlim resolves fused_qkv_a_proj from matching Q-A and KV-A
        # shard descriptions. Do not combine unrelated layout overrides.
        kv_key = owner, layer, "self_attn.kv_a_proj_with_mqa"
        if name == "self_attn.q_a_proj" and kv_key in checkpoint and checkpoint[kv_key] == abi:
            roles.add((layer, "self_attn.fused_qkv_a_proj"))
    return frozenset(roles)


_QKV_IPROJ_SCOPED_TP_KEYS = frozenset({"qkv_iproj_tensor_parallel_size", "qkv_iproj_tp", "qkv_iproj"})


def _validate_scoped_tp_contract(step: ResolvedStep, model: ModelSpec) -> None:
    """Enforce fail-closed deployment contract for fine-grained ``qkv_iproj`` TP."""
    qkv_tp = next((w for k, w in step.scenario.parallel.scoped_tp if k in _QKV_IPROJ_SCOPED_TP_KEYS), 1)
    if qkv_tp <= 1:
        return
    par = step.scenario.parallel
    if (par.tp, par.pcp, par.pp) != (1, 1, 1):
        raise ModelingError("QKV input projection TP requires TP=1, PCP=1 and PP=1.")
    if step.scenario.serving.deployment_role != DeploymentRole.PD_DECODE.value:
        raise ModelingError("QKV input projection TP is supported only on a PD decode node.")
    kda_heads = next((p.linear_heads or p.linear_key_heads for p in model.layer_plans if p.attention == LayerAttention.KDA), 0)
    if kda_heads <= 0 or kda_heads % qkv_tp != 0:
        raise ModelingError("qkv_iproj_tensor_parallel_size must divide the KDA head count.")


def _native_geom_call(dtype: DTypeCode, shape: tuple[int, ...]) -> Slot[NativeCallDeclaration]:
    return Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of(shape)),)))


def _emit_mhc_pre(
    lctx: LayerBuildContext, stream_in: TensorValue, *, block: Literal["attention", "ffn"],
) -> tuple[tuple[LogicalOpNode, ...], TensorValue, tuple[TensorValue, TensorValue]]:
    """Emit the fusable 6-node mHC ``HcPre`` subgraph with ``StructureMembership``."""
    rctx, plan = lctx.replica_ctx, lctx.plan
    tokens, hidden, hc = stream_in.layout.shape[0], rctx.model.hidden_size, plan.hc_mult
    hc_dim, mixed = hc * hidden, (2 + hc) * hc
    cap = _fe_common.build_capture_declaration(rctx.step, tokens, lctx.layer_idx)
    mhc_fam = _fe_common.make_op_family("mhc")
    mhc_params = MhcParams(hc_mult=hc, n_mix=mixed, sinkhorn_iters=plan.hc_sinkhorn_iters)
    b = LogicalGraphBuilder(prefix=lctx.prefix, layer_idx=lctx.layer_idx, role=rctx.role, stage=lctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent), )
    (v_fp32,) = b.native_vector(((PortName("x"), stream_in),), family=_fe_common.make_op_family("cast"), output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_geom_call(DTypeCode.FP32, (tokens, hc_dim)), name=f"{block}.hc_values_fp32", capture=cap)
    proj = b.matmul(v_fp32, weight_shape=(mixed, hc_dim), transpose_b=True, output_dtype=Slot.of(DTypeCode.FP32), weight_dtype=Slot.of(DTypeCode.FP32), compute_dtype=Slot.of(DTypeCode.FP32), name=f"{block}.hc_project", capture=cap)
    (inv_rms,) = b.native_vector(((PortName("x"), v_fp32),), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_geom_call(DTypeCode.FP32, (tokens,)), name=f"{block}.hc_inv_rms", capture=cap)
    (affine,) = b.native_vector(((PortName("x"), proj), (PortName("inv_rms"), inv_rms)), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=_native_geom_call(DTypeCode.FP32, (tokens, mixed)), name=f"{block}.hc_affine", capture=cap)
    sink_call = NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of((tokens, hc))), TensorGeometry(PortName("post"), Slot.of(DTypeCode.FP32), Slot.of((tokens, hc))), TensorGeometry(PortName("comb"), Slot.of(DTypeCode.FP32), Slot.of((tokens, hc, hc))), ))
    s_pre, s_post, s_comb = b.native_vector(((PortName("x"), affine),), family=mhc_fam, output_dtype=Slot.of(DTypeCode.FP32), native_call=Slot.of(sink_call), name=f"{block}.hc_sinkhorn", capture=cap)
    (mixed_out,) = b.native_vector(((PortName("x"), stream_in), (PortName("weights"), s_pre)), family=mhc_fam, output_dtype=Slot.of(stream_in.dtype), native_call=_native_geom_call(stream_in.dtype, (tokens, hidden)), name=f"{block}.hc_mix", capture=cap)
    member_ids = (
        NodeId(v_fp32.producer),
        NodeId(proj.producer),
        NodeId(inv_rms.producer),
        NodeId(affine.producer),
        NodeId(s_pre.producer),
        NodeId(mixed_out.producer),
    )
    group = StructureMembership(key=f"{lctx.prefix}.{block}.hc_pre", role=Slot.of("hc_pre"), block=Slot.of(block), member_ids=member_ids)
    group_low = Slot.of(OpLoweringContract(structure_subgraphs=(group,)))
    sink_h = Slot.of(HyperConnKernelSpec(variant="mhc_sinkhorn", tokens=tokens, hidden_size=hidden, dtype=DTypeCode.FP32, mhc=Slot.of(mhc_params)))
    in_spec = TensorSpec(str(stream_in.output), (tokens, hc_dim), stream_in.dtype, _fe_common.tensor_bytes((tokens, hc_dim), stream_in.dtype))
    b.configure_node(
        v_fp32,
        SsaNodeContractSpec(
            lowering=group_low,
            clear_native_implementation=True,
            pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("values_fp32"))),
            logical_inputs_override=(in_spec,),
        ),
    )
    b.configure_node(proj, SsaNodeContractSpec(lowering=group_low))
    b.configure_node(inv_rms, SsaNodeContractSpec(lowering=group_low, pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("inverse_rms")))))
    b.configure_node(affine, SsaNodeContractSpec(lowering=group_low, pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("affine")))))
    b.configure_node(s_pre, SsaNodeContractSpec(lowering=group_low, pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("sinkhorn"))), hyper_conn=sink_h))
    b.configure_node(mixed_out, SsaNodeContractSpec(lowering=group_low, pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("pre_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden)))))
    emitted = b.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
    return emitted, mixed_out, (s_post, s_comb)


def _emit_mhc_post(
    lctx: LayerBuildContext, branch_out: TensorValue, stream_in: TensorValue, sinkhorn_aux: tuple[TensorValue, TensorValue], *, block: Literal["attention", "ffn"],
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit the fusable mHC ``HcPost`` residual stream merge node."""
    rctx, plan = lctx.replica_ctx, lctx.plan
    tokens, hidden, hc = branch_out.layout.shape[0], rctx.model.hidden_size, plan.hc_mult
    cap, (s_post, s_comb) = _fe_common.build_capture_declaration(rctx.step, tokens, lctx.layer_idx), sinkhorn_aux
    b = LogicalGraphBuilder(prefix=lctx.prefix, layer_idx=lctx.layer_idx, role=rctx.role, stage=lctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent), )
    (merged,) = b.native_vector(((PortName("x"), branch_out), (PortName("residual"), stream_in), (PortName("post"), s_post), (PortName("comb"), s_comb)), family=_fe_common.make_op_family("mhc"), output_dtype=Slot.of(branch_out.dtype), native_call=_native_geom_call(branch_out.dtype, (tokens, hc * hidden)), name=f"{block}.hc_post", capture=cap, )
    group = StructureMembership(key=f"{lctx.prefix}.{block}.hc_post_group", role=Slot.of("hc_post"), block=Slot.of(block), member_ids=(NodeId(merged.producer),))
    binds = (PortBindingRecord(NodeId(stream_in.producer), PortName(str(stream_in.output))), PortBindingRecord(NodeId(s_post.producer), PortName("post")), PortBindingRecord(NodeId(s_comb.producer), PortName("comb")), )
    b.configure_node(
        merged,
        SsaNodeContractSpec(
            lowering=Slot.of(OpLoweringContract(structure_subgraphs=(group,))),
            ports=Slot.of(OpPortContract(input_bindings=Slot.of(binds))),
            pointwise_override=Slot.of(OpPointwiseContract(hc_role=Slot.of("post_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden))),
            token_work=Slot.of(OpTokenWorkContract(tokens=Slot.of(tokens))),
        ),
    )
    emitted = b.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
    return emitted, merged


def _emit_layer_engram_ops(
    lctx: LayerBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit non-PLE Engram lookup/gate/apply subgraph via ``catalog.engram.lower_engram_logical``."""
    rctx, plan = lctx.replica_ctx, lctx.plan
    if not (plan.engram and rctx.model.engram.present and not is_ple_engram(rctx.model.engram.value)):
        return (), hidden_in
    if not rctx.model.quant.present:
        raise ModelingError(f"engram_requires_model_quant:layer{lctx.layer_idx}")
    raw_nodes, last_id = lower_engram_logical(
        prefix=lctx.prefix, plan=plan, stage=lctx.stage, deps=hidden_in.producer,
        model=rctx.model, parallel=rctx.runtime.parallel, node_ranks=Slot.of(rctx.machine.ranks_per_node),
        quant=rctx.model.quant.value, mode=rctx.role, padded_tokens=hidden_in.layout.shape[0],
        views=rctx.views, runtime=rctx.runtime, capture_intent=Slot.of(rctx.capture_intent),
    )
    explain.add_node(f"op:{last_id}", "logical_op", f"L{lctx.layer_idx} Engram lookup/apply")
    explain.link("policy:model_structure", f"op:{last_id}", "emits_engram")
    return tuple(raw_nodes), TensorValue(producer=last_id, dtype=hidden_in.dtype, layout=hidden_in.layout, output="output", layout_kind="ND")


def _emit_mhc_mean_collapse(rctx: ReplicaBuildContext, hidden: TensorValue, hc_mult: int) -> tuple[LogicalOpNode, TensorValue]:
    tokens, width = hidden.layout.shape[0], rctx.model.hidden_size
    cap = _fe_common.build_capture_declaration(rctx.step, tokens, -1)
    b = LogicalGraphBuilder(prefix="", layer_idx=-1, role=rctx.role, stage=rctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent), )
    (collapsed,) = b.native_vector(((PortName("x"), hidden),), family=_fe_common.make_op_family("mhc"), output_dtype=Slot.of(hidden.dtype), native_call=_native_geom_call(hidden.dtype, (tokens, width)), name="hc_head_mean", capture=cap, )
    b.configure_node(collapsed, SsaNodeContractSpec(pointwise_override=Slot.of(OpPointwiseContract(hc_mult=Slot.of(hc_mult)))))
    (node,) = b.emit_logical_nodes(stage=rctx.stage, requests=rctx.request_ids, layer_idx=-1)
    return node, collapsed


@dataclass(frozen=True, slots=True)
class _LayerParallelism:
    """Collective producers bound to one layer and one immutable parallel plan."""

    ctx: LayerBuildContext
    plan: SpmdPlan
    spmd: _SpmdCapsule
    explain: ExplainAccumulator

    def post_attention(self, value: TensorValue) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
        return self.spmd.emit_spmd_post_attn(
            self.ctx, value, layer_idx=self.ctx.layer_idx, prefix=self.ctx.prefix, plan=self.plan, explain=self.explain,
        )

    def gather_ffn(self, value: TensorValue) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
        return self.spmd.emit_spmd_pre_ffn(
            self.ctx, value, layer_idx=self.ctx.layer_idx, prefix=self.ctx.prefix, plan=self.plan, explain=self.explain,
        )

    def scatter_ffn(self, value: TensorValue) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
        return self.spmd.emit_spmd_post_ffn(
            self.ctx, value, layer_idx=self.ctx.layer_idx, prefix=self.ctx.prefix, plan=self.plan, explain=self.explain,
        )

    def pre_attention(self, x: TensorValue) -> tuple[LayerBuildContext, tuple[LogicalOpNode, ...], TensorValue]:
        ctx, plan = self.ctx, self.plan
        local_norm = (
            plan.sp_enabled and plan.tp > 1
            and not (plan.deferred_sp_layer and ctx.layer_idx <= plan.deferred_sp_layer)
            and not (plan.cp_plan.pcp_active and plan.cp_plan.pcp_o_proj_weight_sharding)
            and not (ctx.plan.hyper_connections or ctx.plan.residual_block_size or ctx.attention_input_normalized)
            and len(x.layout.shape) == 2 and x.layout.shape[-1] == ctx.replica_ctx.model.hidden_size
        )
        local: tuple[LogicalOpNode, ...] = ()
        if local_norm:
            if ctx.plan.uses_mla:
                local, x = emit_mla_input_norm(ctx, x, self.explain)
            elif ctx.plan.attention in {LayerAttention.GDN, LayerAttention.KDA, LayerAttention.MAMBA}:
                local, x = emit_linear_input_norm(ctx, x, self.explain)
            else:
                local, x = _norm_residual_capsule.build_pre_norm_ops(ctx, x, self.explain, role="attention")
        prepared = replace(
            ctx, attention_input_normalized=ctx.attention_input_normalized or bool(local),
            attention_post=Slot.of(self.post_attention),
        )
        gathered, x = self.spmd.emit_spmd_pre_attn(
            prepared, x, layer_idx=ctx.layer_idx, prefix=ctx.prefix, plan=plan, explain=self.explain,
        )
        return prepared, (*local, *gathered), x


@dataclass(frozen=True, slots=True)
class _ReplicaGraph:
    nodes: tuple[LogicalOpNode, ...]
    hidden_output: Slot[PortRef] = EMPTY_SLOT


def _publish_hidden_value(ctx: ReplicaBuildContext, hidden: TensorValue) -> tuple[tuple[LogicalOpNode, ...], PortRef]:
    """Publish exactly the producer's valid rows, excluding capture padding."""
    rows = ctx.active_tokens
    extra: tuple[LogicalOpNode, ...] = ()
    if len(hidden.layout.shape) == 2 and hidden.layout.shape[0] > rows:
        if hidden.layout.shape[0] != ctx.padded_tokens:
            raise ModelingError(f"undeclared_body_padding:{hidden.layout.shape[0]}!={ctx.padded_tokens}")
        b = LogicalGraphBuilder(
            prefix="exit", layer_idx=-1, role=ctx.role, stage=ctx.stage, requests=ctx.request_ids,
            replica=ctx.replica, capture_intent=Slot.of(ctx.capture_intent),
        )
        hidden = b.materialize_view(b.narrow(hidden, axis=0, start=0, length=rows), name="valid_hidden")
        extra = b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
    return extra, PortRef(NodeId(hidden.producer), PortName(str(hidden.output)))


def _finish_replica_graph(
    exit_ctx: ReplicaBuildContext, hidden: TensorValue, nodes: list[LogicalOpNode], *,
    embed_nodes: tuple[LogicalOpNode, ...], explain: ExplainAccumulator, capsules: CapsuleDispatchRegistry,
    scope: Literal["body", "model"], iteration: Slot[IterationPlan], spmd_plan: SpmdPlan | None,
    attn_res_state: _norm_residual_capsule.AttnResState | None,
) -> _ReplicaGraph:
    """Close residual and SP boundaries before publishing logits, hidden rows or idle completion."""
    spmd = capsules.spmd
    emit_head = scope == Scope.MODEL.value and exit_ctx.logit_rows > 0
    if emit_head:
        hc_plans = [p for p in exit_ctx.model.layer_plans if p.hyper_connections and p.hc_mult > 1]
        hc_mean_mult = next((p.hc_mult for p in hc_plans if p.hc_lowrank == 0 and p.hc_final_collapse == CollapseMode.MEAN), 0)
        hc_needs_full_stream = any(p.hc_lowrank > 0 or (p.hc_final_collapse or CollapseMode.LEARNED).strip().lower() == CollapseMode.LEARNED for p in hc_plans)
        if hc_mean_mult > 1:
            mean_node, hidden = _emit_mhc_mean_collapse(exit_ctx, hidden, hc_mean_mult)
            nodes.append(mean_node)
        elif not hc_needs_full_stream and hidden.layout.shape[-1] != exit_ctx.model.hidden_size:
            hc_view_b = LogicalGraphBuilder(prefix=f"s{exit_ctx.stage}.hc_exit", layer_idx=max(0, len(exit_ctx.model.layer_plans) - 1), role=exit_ctx.role, stage=exit_ctx.stage, requests=exit_ctx.request_ids, replica=exit_ctx.replica, capture_intent=Slot.of(exit_ctx.capture_intent))
            (hidden,) = hc_view_b.native_vector(((PortName("x"), hidden),), family=_fe_common.make_op_family("copy"), output_dtype=Slot.of(hidden.dtype), native_call=_native_geom_call(hidden.dtype, (hidden.layout.shape[0], exit_ctx.model.hidden_size)), name="hc_stream0")
            nodes.extend(hc_view_b.emit_logical_nodes(stage=exit_ctx.stage, requests=exit_ctx.request_ids, layer_idx=max(0, len(exit_ctx.model.layer_plans) - 1)))
        if attn_res_state is not None:
            final_ar_node, hidden = attn_res_state.final(exit_ctx, explain)
            nodes.append(final_ar_node)
    if spmd is not None and spmd_plan is not None and spmd_plan.uses_flashcomm1_sp:
        cl_nodes, hidden = spmd.emit_spmd_close_sp(exit_ctx, hidden, prefix="exit", plan=spmd_plan, explain=explain)
        nodes.extend(cl_nodes)
    hidden_output: Slot[PortRef] = EMPTY_SLOT
    if not emit_head and any(not v.padding and v.q_len > 0 for v in exit_ctx.views):
        valid_nodes, output = _publish_hidden_value(exit_ctx, hidden)
        nodes.extend(valid_nodes)
        hidden_output = Slot.of(output)
    elif not emit_head:
        # An idle replica participates in collectives but publishes no sampled
        # rows. Completion of its last real operation is the only exit.
        completion, _ = emit_step_sync_barrier(
            exit_ctx, barrier_role="replica_complete", control_deps=(NodeId(hidden.producer),), explain=explain,
        )
        nodes.append(completion)
    if emit_head:
        logits_out = emit_logits_and_sampling_exit(exit_ctx, hidden, explain)
        nodes.extend(logits_out.nodes)
        verify_step_boundary_ownership((*embed_nodes, *logits_out.nodes))
        nodes.extend(emit_speculative_accept_and_draft(exit_ctx, logits_out.logits, explain))
    if scope == Scope.MODEL.value:
        nodes.extend(emit_prefill_draft(exit_ctx, hidden, explain, iteration=iteration))
    out_nodes = tuple(nodes)
    if capsules.norm_residual is not None:
        out_nodes = capsules.norm_residual.canonicalize_norm_residual_graph(
            out_nodes, model=exit_ctx.model,
            allow_norm_quant_fusion=exit_ctx.runtime.enable_torch_compile and not exit_ctx.runtime.stack_context.raw_eager,
        )
    return _ReplicaGraph(out_nodes, hidden_output)


def _build_replica_graph(
    rctx: ReplicaBuildContext, *,
    explain: ExplainAccumulator, capsules: CapsuleDispatchRegistry, scope: Literal["body", "model"] = "model",
    iteration: Slot[IterationPlan] = EMPTY_SLOT,
) -> _ReplicaGraph:
    """Build a replica in stage order, carrying residual and SP state across layers."""
    step = rctx.step
    if step.phase == StepKind.DENOISE.value:
        return _ReplicaGraph(build_denoise_replica_graph(rctx, explain))
    nodes: list[LogicalOpNode] = []
    if scope == Scope.BODY.value:
        embed_nodes: tuple[LogicalOpNode, ...] = ()
        hidden = TensorValue(
            producer="analysis_input", dtype=rctx.act_dtype,
            layout=TensorLayout.contiguous((rctx.active_tokens, rctx.model.hidden_size)),
            output="activation", layout_kind="ND", binding="external", binding_name="analysis_input",
        )
    else:
        embed_nodes, hidden = emit_vocab_embedding(rctx, explain)
        nodes.extend(embed_nodes)
    spmd = capsules.spmd
    spmd_plan = spmd.plan_spmd_sharding(step) if spmd is not None else None
    use_flashcomm1_sp = spmd is not None and spmd_plan is not None and spmd_plan.uses_flashcomm1_sp
    superkernel_on = rctx.runtime.npugraph_ex_enabled and rctx.scenario.capture.super_kernel
    if superkernel_on and spmd_plan is not None and spmd_plan.deferred_sp_layer > 0:
        spmd_plan = replace(spmd_plan, deferred_sp_layer=0)
    sp_policy = SequenceParallelPolicy.for_ffn_layers(use_flashcomm1_sp, ((p.ffn, p.hc_mult) for p in rctx.model.layer_plans))
    if use_flashcomm1_sp and spmd is not None:
        sc_nodes, hidden = spmd.emit_spmd_entry_scatter(
            rctx, hidden, prefix="entry", plan=spmd_plan, explain=explain, body_view_alias=(scope == Scope.BODY.value),
        )
        nodes.extend(sc_nodes)
    has_attn_res = any(p.residual_block_size > 0 for p in rctx.model.layer_plans)
    attn_res_state = (
        capsules.norm_residual.AttnResState.start(rctx, hidden)
        if has_attn_res and capsules.norm_residual is not None else None
    )
    block_metadata: BlockMsaMetadata = {}
    partition, prev_stage = rctx.scenario.parallel.pp_layer_partition, 0
    for layer_idx, plan in enumerate(rctx.model.layer_plans):
        stage = _fe_common.stage_for_layer(layer_idx, partition)
        if layer_idx > 0 and stage != prev_stage and rctx.scenario.parallel.pp > 1:
            pp_nodes, hidden = _emit_pp_stage_handoff(rctx, hidden, src_stage=prev_stage, dst_stage=stage, explain=explain, capsules=capsules)
            nodes.extend(pp_nodes)
            if attn_res_state is not None:
                attn_res_state.prefix = hidden
        prev_stage = stage
        lctx = LayerBuildContext(rctx, layer_idx, plan, stage, f"s{stage}.l{layer_idx}")
        ple_nodes, hidden = _fe_common.emit_layer_ple_ops(lctx, hidden, explain)
        nodes.extend(ple_nodes)
        is_mhc = bool(plan.hyper_connections and plan.hc_mult > 1 and plan.hc_lowrank == 0)
        is_tgr = bool(plan.hyper_connections and plan.hc_lowrank > 0)
        # Replicated latent-MQA mHC consumes the Engram-updated residual
        # at the layer entrance, before the attention Pre mix.
        engram_before_attention = is_mhc and plan.uses_latent_mqa and plan.engram
        if engram_before_attention:
            eng_nodes, hidden = _emit_layer_engram_ops(lctx, hidden, explain)
            nodes.extend(eng_nodes)
        residual_in = hidden
        attn_in = hidden
        attn_hc_aux: tuple[TensorValue, TensorValue] | None = None
        attn_tgr_down: TensorValue | None = None
        if is_mhc:
            hc_pre_nodes, attn_in, attn_hc_aux = _emit_mhc_pre(lctx, hidden, block="attention")
            nodes.extend(hc_pre_nodes)
        if is_tgr and capsules.norm_residual is not None:
            ar_nodes, attn_in, tgr_state = _norm_residual_capsule.build_tgr_attention_input(lctx, hidden, explain)
            nodes.extend(ar_nodes)
            lctx = replace(lctx, pre_attn_tgr_emitted=True)
            residual_in, attn_tgr_down = tgr_state.residual_stream, tgr_state.aux_handle
        if attn_res_state is not None and plan.residual_block_size > 0:
            ar_node, attn_in = attn_res_state.prepare(lctx, explain)
            nodes.append(ar_node)
            lctx = replace(lctx, attention_input_normalized=True)
        parallel = (
            _LayerParallelism(lctx, spmd_plan, spmd, explain)
            if use_flashcomm1_sp and spmd is not None and spmd_plan is not None else None
        )
        attn_ctx = lctx
        if parallel is not None:
            attn_ctx, pre_nodes, attn_in = parallel.pre_attention(attn_in)
            nodes.extend(pre_nodes)
        if plan.uses_mla:
            attn_nodes, attn_out = build_mla_attention_layer(attn_ctx, attn_in, explain)
        elif plan.attention in {LayerAttention.GDN, LayerAttention.KDA, LayerAttention.MAMBA}:
            attn_nodes, attn_out = build_linear_attention_layer(attn_ctx, attn_in, explain)
        else:
            attn_nodes, attn_out = build_gqa_attention_layer(attn_ctx, attn_in, explain, block_metadata=block_metadata)
        nodes.extend(attn_nodes)
        if is_tgr and capsules.norm_residual is not None:
            tp_nodes, residual_in = capsules.norm_residual.build_post_norm_residual_ops(lctx, residual_in, attn_out, explain, role="attention", aux_handle=attn_tgr_down)
            nodes.extend(tp_nodes)
        if is_mhc and attn_hc_aux is not None:
            hp_nodes, after_attn = _emit_mhc_post(lctx, attn_out, residual_in, attn_hc_aux, block="attention")
            nodes.extend(hp_nodes)
            if not engram_before_attention:
                eng_nodes, after_attn = _emit_layer_engram_ops(lctx, after_attn, explain)
                nodes.extend(eng_nodes)
            fpre_nodes, ffn_in, ffn_hc_aux = _emit_mhc_pre(lctx, after_attn, block="ffn")
            nodes.extend(fpre_nodes)
            ffn_lctx = lctx
            mhc_boundary = FfnBoundary(mode="mhc")
            if parallel is not None:
                if plan.num_experts > 0 or sp_policy.replicated_sp_dense_ffn:
                    local = replace(rctx, active_tokens=ffn_in.layout.shape[0])
                    if plan.num_experts == 0:
                        local = replace(local, scenario=replace(rctx.scenario, parallel=replace(rctx.scenario.parallel, tp=1)))
                    ffn_lctx = replace(lctx, replica_ctx=local)
                else:
                    pf_nodes, ffn_in = parallel.gather_ffn(ffn_in)
                    nodes.extend(pf_nodes)
                    mhc_boundary = FfnBoundary(mode="mhc", post_scatter=Slot.of(parallel.scatter_ffn))
            ffn_nodes, ffn_branch = build_ffn_layer(ffn_lctx, ffn_in, ffn_in, explain, boundary=mhc_boundary)
            nodes.extend(ffn_nodes)
            fpost_nodes, hidden = _emit_mhc_post(lctx, ffn_branch, after_attn, ffn_hc_aux, block="ffn")
            nodes.extend(fpost_nodes)
        elif attn_res_state is not None and plan.residual_block_size > 0:
            ffn_ar_node, ffn_in = attn_res_state.attention_added(lctx, attn_out, explain)
            nodes.append(ffn_ar_node)
            attn_res_boundary = FfnBoundary(mode="attn_res")
            if parallel is not None and plan.num_experts == 0:
                pf_nodes, ffn_in = parallel.gather_ffn(ffn_in)
                nodes.extend(pf_nodes)
                attn_res_boundary = FfnBoundary(mode="attn_res", post_scatter=Slot.of(parallel.scatter_ffn))
            ffn_lctx = replace(lctx, replica_ctx=replace(rctx, active_tokens=ffn_in.layout.shape[0]))
            ffn_nodes, hidden = build_ffn_layer(ffn_lctx, ffn_in, ffn_in, explain, boundary=attn_res_boundary)
            nodes.extend(ffn_nodes)
            attn_res_state.defer_mlp(hidden)
        else:
            eng_nodes, residual_in = _emit_layer_engram_ops(lctx, residual_in, explain)
            nodes.extend(eng_nodes)
            ffn_lctx, ffn_in, residual = lctx, attn_out, residual_in
            boundary = FfnBoundary()
            if parallel is not None and plan.num_experts > 0:
                sh_nodes, residual = _spmd_capsule.emit_deferred_residual_shard(lctx, residual_in, attn_out.layout.shape[0], parallel.plan)
                nodes.extend(sh_nodes)
                ffn_lctx = replace(lctx, replica_ctx=replace(rctx, active_tokens=attn_out.layout.shape[0]))
                boundary = FfnBoundary(superkernel_moe=superkernel_on)
            elif parallel is not None:
                deferred = layer_idx < parallel.plan.deferred_sp_layer
                if not deferred:
                    sh_nodes, residual = _spmd_capsule.emit_deferred_residual_shard(lctx, residual_in, attn_out.layout.shape[0], parallel.plan)
                    nodes.extend(sh_nodes)
                boundary = FfnBoundary(
                    pre_gather=EMPTY_SLOT if deferred else Slot.of(parallel.gather_ffn),
                    post_scatter=Slot.of(parallel.scatter_ffn),
                )
            ffn_nodes, hidden = build_ffn_layer(ffn_lctx, ffn_in, residual, explain, boundary=boundary)
            nodes.extend(ffn_nodes)
    exit_ctx = replace(rctx, stage=prev_stage) if prev_stage != rctx.stage else rctx
    return _finish_replica_graph(
        exit_ctx, hidden, nodes, embed_nodes=embed_nodes, explain=explain, capsules=capsules,
        scope=scope, iteration=iteration, spmd_plan=spmd_plan, attn_res_state=attn_res_state,
    )


def build_logical_graph(step: ResolvedStep, *, kv_pool_num_blocks: int | None = None, iteration_plans: Mapping[int, IterationPlan] | None = None, scope: Literal["body", "model"] = "model") -> FrontendBuildResult:
    """Build pure clean-sheet SSA logical graph + detached explain trace (no self-certification)."""
    scheduled = (
        tuple((rank, plan.requests) for rank, plan in sorted(iteration_plans.items()) if plan.requests)
        if iteration_plans is not None else None
    )
    request = resolve_step_request(step, scope=scope, scheduled=scheduled)
    return _build_graph(
        step, resolve_deployment(step.scenario), request,
        kv_pool_num_blocks=kv_pool_num_blocks, iteration_plans=iteration_plans,
    )


def _build_graph(
    step: ResolvedStep, deployment: Deployment, request: StepRequest, *,
    kv_pool_num_blocks: int | None = None, iteration_plans: Mapping[int, IterationPlan] | None = None,
) -> FrontendBuildResult:
    model = deployment.contract.model
    _validate_scoped_tp_contract(step, model)
    capsules = resolve_capsule_registry()
    if (
        step.phase == StepKind.DENOISE.value and capsules.diffusion is not None
        and model.lowering_hints.dit_config.present and iteration_plans is None
    ):
        return capsules.diffusion.build_diffusion_graph(step, deployment, request)
    scope = request.scope
    views_by_replica = dict(request.requests_by_replica)
    capture_intent = _fe_common.build_step_capture_intent(step)
    all_views = tuple(v for vs in views_by_replica.values() for v in vs if not v.padding)
    all_seq_lens = tuple(_effective_query_len(v, step) + v.context for v in all_views)
    pool_blocks = (kv_pool_num_blocks if kv_pool_num_blocks is not None else _fe_common.default_kv_pool_num_blocks(step.scenario, all_seq_lens, step.allocator_block_size) )
    if pool_blocks < 1:
        raise ModelingError(f"kv_pool_num_blocks_must_be_positive:{pool_blocks}")
    folding = plan_layer_group_folding(deployment.contract.model, step.scenario.parallel.pp_layer_partition)
    explain = ExplainAccumulator()
    _seed_spec_and_policy_explain(step, explain, folding=folding, capsules=capsules)
    ranked_nodes: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
    hidden_outputs: list[tuple[int, PortRef]] = []
    resolved_draft_slot: Slot[DraftSpec] = EMPTY_SLOT
    for replica, views in sorted(views_by_replica.items()):
        if not views:
            continue
        rctx = _make_replica_context(
            step, deployment, request, replica, views, kv_pool_num_blocks=pool_blocks, capture_intent=capture_intent,
        )
        if not resolved_draft_slot.present and (eff_draft := resolve_effective_draft_spec(rctx)) is not None:
            resolved_draft_slot = Slot.of(eff_draft)
        built = _build_replica_graph(
            rctx,
            explain=explain, capsules=capsules, scope=scope,
            iteration=Slot.of(iteration_plans[replica]) if iteration_plans is not None else EMPTY_SLOT,
        )
        ranked_nodes.append((replica, built.nodes))
        if built.hidden_output.present:
            hidden_outputs.append((replica, built.hidden_output.value))
    iter_tuple = tuple(sorted(iteration_plans.items())) if iteration_plans is not None else ()
    return FrontendBuildResult(step=step, deployment=deployment, request=request, nodes_by_rank=tuple(ranked_nodes), hidden_outputs=tuple(hidden_outputs), explain_trace=explain.freeze(), capture_intent=capture_intent, kv_pool_num_blocks=pool_blocks, layer_group_schedule=folding, iteration_plans=iter_tuple, resolved_draft=resolved_draft_slot, )


def build_iteration_graph(step: ResolvedStep, plans_by_replica: Mapping[int, IterationPlan], *, kv_pool_num_blocks: int | None = None) -> FrontendBuildResult:
    """Assemble one serving iteration from per-replica ``IterationPlan`` schedules."""
    if not plans_by_replica:
        raise ModelingError("iteration_graph_requires_nonempty_plans")
    return build_logical_graph(step, kv_pool_num_blocks=kv_pool_num_blocks, iteration_plans=plans_by_replica)


def assemble_multi_step_repeat(
    steps: Sequence[ResolvedStep], *, repeat_counts: Sequence[int] | None = None, iteration_plans: Sequence[Mapping[int, IterationPlan] | None] | None = None,
    kv_pool_num_blocks: int | None = None,
) -> MultiStepAssemblyPlan:
    """Assemble a repeated multi-step / iteration schedule, caching identical step builds."""
    if not steps:
        raise ModelingError("multi_step_assembly_requires_steps")
    counts = tuple(repeat_counts) if repeat_counts is not None else (1,) * len(steps)
    if len(counts) != len(steps) or any(type(c) is not int or c < 1 for c in counts):
        raise ModelingError("multi_step_assembly_invalid_repeat_counts")
    plans_seq = tuple(iteration_plans) if iteration_plans is not None else (None,) * len(steps)
    if len(plans_seq) != len(steps):
        raise ModelingError("multi_step_assembly_iteration_plans_length_mismatch")
    memo: dict[tuple[str, str, int | None, str], FrontendBuildResult] = {}
    entries: list[IterationStepEntry] = []
    explain = ExplainAccumulator()
    total_effective = 0
    for idx, (step, repeat_n, iter_map) in enumerate(zip(steps, counts, plans_seq, strict=True)):
        plan_digest = canonical_sha256(tuple(sorted(iter_map.items()))) if iter_map is not None else ""
        identity_key = canonical_sha256(
            (step.step_identity, step.request_views, step.requests_by_replica, bool(step.request.request_views))
        )
        cache_key = (step.resolved_digest, identity_key, kv_pool_num_blocks, plan_digest)
        if cache_key in memo and (
            memo[cache_key].step.step_identity == step.step_identity
            and memo[cache_key].step.scenario == step.scenario
            and memo[cache_key].step.requests_by_replica == step.requests_by_replica
        ):
            built = memo[cache_key]
            if built.step != step:
                built = replace(built, step=step)
        else:
            built = (
                build_iteration_graph(step, iter_map, kv_pool_num_blocks=kv_pool_num_blocks)
                if iter_map is not None else build_logical_graph(step, kv_pool_num_blocks=kv_pool_num_blocks)
            )
            memo[cache_key] = built
        iter_pairs = tuple(sorted(iter_map.items())) if iter_map is not None else ()
        entries.append(IterationStepEntry(idx, step, iter_pairs, built, repeat_n))
        explain.add_node(f"policy:iteration_{idx}", "policy_decision", f"iter={idx} phase={step.phase} repeat={repeat_n}", (("repeat_count", str(repeat_n)), ("phase", step.phase)), )
        total_effective += repeat_n
    return MultiStepAssemblyPlan(entries=tuple(entries), total_effective_steps=total_effective, unique_built_steps=len(memo), layer_group_schedule=entries[0].build_result.layer_group_schedule, explain_trace=explain.freeze(), )


def _build_parallel_topology(deployment: Deployment, env: ResolvedStepEnvironment) -> ParallelTopology:
    par = deployment.runtime.parallel
    placement = deployment.contract.hardware.validate_placement(par)
    groups: list[tuple[int, ...]] = []
    assigned: set[int] = set()
    for replica in range(par.external_dp * par.dp):
        for stage in range(par.pp):
            for lane, rank in enumerate(placement.stage_ranks(replica, stage)):
                if rank not in assigned:
                    group = tuple(map(int, placement.ep_group_ranks(replica, stage, lane=lane)))
                    assigned.update(group)
                    groups.append(group)
    return par.resolve_topology(sp=env.feature_plan.parallel.sp_enabled, rank_table=tuple(groups), pp_layer_partition=deployment.runtime.pp_layer_partition.value_or(()), )


def audit_post_lowering_capture(
    *, capture_intent: CaptureIntentSpec, verified_program: VerifiedLogicalProgram,
    physical_plan: PhysicalKernelPlan, deployment: Deployment, env: ResolvedStepEnvironment,
    request_views: Mapping[int, tuple[RequestView, ...]],
    leaf_registry: Slot[LeafFamilyRegistry] = EMPTY_SLOT,
) -> tuple[PhysicalKernelPlan, PostLoweringCaptureAudit]:
    """Audit effective capture boundaries and segment counts strictly post-ABI & post-lowering."""
    verified_program.verify_self_consistency()
    policy, runtime = GraphPolicy(), deployment.runtime
    if not runtime.splitting_ops.present:
        runtime = replace(runtime, splitting_ops=Slot.of(("attention", "gqa", "mla", "gdn", "kda", "mamba", "attention_qk", "attention_pv", "attention_softmax", "attention_merge", )))
    policy_breaks: tuple[CaptureBreakReason, ...] = env.feature_plan.essence.capture.break_reasons
    selected_bucket: int | None = None
    effective_scope: Literal["none", "full", "piecewise"] = "none"
    declarations: dict[tuple[int, str], PhysicalCaptureDeclaration] = {}
    for replica, rank_nodes in verified_program.graph.nodes_by_rank:
        views: tuple[RequestView, ...] = ()
        if replica in request_views:
            views = request_views[replica]
        bucket, scope = policy.select(views, runtime)
        active = sum(v.verify_query_len if v.phase == StepKind.DECODE.value and v.draft_proposal_tokens > 0 else v.q_len for v in views if not v.padding)
        physical = max(active, bucket or 0)
        phase = views[0].phase if views and len({v.phase for v in views}) == 1 else None
        captures = policy.declarations(
            rank_nodes, scope if views else "none", runtime,
            pool_key=f"{phase or 'mixed'}:{physical}",
            invocation_id=",".join(v.request_id for v in views) or f"r{replica}", phase=phase,
            active_rows=active, physical_rows=physical,
        )
        if bucket is not None:
            selected_bucket = max(selected_bucket or 0, bucket)
        for node, capture in zip(rank_nodes, captures, strict=True):
            declarations[replica, node.op_id] = capture
            if capture.mode == Slot.of(CaptureMode.ACLGRAPH_PIECEWISE.value):
                effective_scope = "piecewise"
            elif capture.mode == Slot.of(CaptureMode.ACLGRAPH_FULL.value) and effective_scope == CaptureMode.NONE.value:
                effective_scope = "full"
    audited_plan, audited_segs = CanonicalOriginSpine.project_and_bind_step_capture(
        physical_plan, verified_program.graph.nodes_by_rank, declarations=declarations,
        case=deployment.as_case(),
        effective_scope=effective_scope,
        abi_snapshot=Slot.of(env.abi_snapshot),
        feature_plan=Slot.of(env.feature_plan),
        hardware=Slot.of(env.hardware),
        leaf_registry=leaf_registry,
        stack_revision=stack_revision_text(env.stack_state.stack_revision, deployment.runtime.stack_version),
    )
    audited_kbr = audited_plan.kernels_by_rank
    seg_by_occ: dict[OccurrenceKey, CaptureSegmentKey] = dict(audited_segs)
    audited_segments: list[AuditedCaptureSegment] = []
    capture_regions: list[CaptureRegion] = []
    cap_kernels = eager_kernels = 0
    for rank, kernels in audited_kbr:
        if not kernels:
            continue
        r_segs, r_regs, r_cap, r_eager = _fe_common.partition_rank_capture_segments(rank, kernels, seg_by_occ, policy_breaks)
        audited_segments.extend(r_segs)
        capture_regions.extend(r_regs)
        cap_kernels += r_cap
        eager_kernels += r_eager
    audit = PostLoweringCaptureAudit(
        declared_intent=capture_intent, effective_scope=effective_scope, selected_bucket=selected_bucket,
        segments=tuple(audited_segments), captured_segment_count=sum(1 for seg in audited_segments if seg.captured),
        eager_segment_count=sum(1 for seg in audited_segments if not seg.captured),
        captured_kernel_count=cap_kernels, eager_kernel_count=eager_kernels,
        total_kernel_count=cap_kernels + eager_kernels, capture_regions=tuple(capture_regions),
    )
    return audited_plan, audit


def compile_logical_step(step: ResolvedStep, *, kv_pool_num_blocks: int | None = None, iteration_plans: Mapping[int, IterationPlan] | None = None, scope: Literal["body", "model"] = "model") -> FrontendCompiledStep:
    """Build logical graph -> derive independent obligations -> admit -> compile -> audit capture."""
    build_res = build_logical_graph(step, kv_pool_num_blocks=kv_pool_num_blocks, iteration_plans=iteration_plans, scope=scope)
    deployment, req = build_res.deployment, build_res.request
    request_views = dict(req.requests_by_replica)
    spine = CanonicalOriginSpine.from_deployment(deployment, deployment_primitives(step.scenario))
    env = spine.resolve_environment(req, scenario=deployment.contract)
    count = req.sequences if isinstance(req.sequences, int) else sum(req.sequences)
    batch = sum(len(g) for g in request_views.values()) or count
    parallel_topo = _build_parallel_topology(deployment, env)
    role_raw = env.stack_policy.role
    dep_role: Literal["colocated", "pd_prefill", "pd_decode"] = ("pd_prefill" if role_raw == DeploymentRole.PD_PREFILL.value else "pd_decode" if role_raw == DeploymentRole.PD_DECODE.value else "colocated" )
    sp = step.scenario.speculation
    spec_method: Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"] = ("eagle3" if sp.method == SpeculationMode.EAGLE.value else sp.method )
    spec_contract = (SpeculativeContract(spec_method, sp.proposal_tokens, sp.expected_acceptance_length) if spec_method != SpeculationMode.NONE.value and sp.proposal_tokens > 0 else SpeculativeContract("none", 0, 1.0) )
    graph_phase: StepPhase = ("denoise" if req.phase == StepKind.DENOISE_STEP.value else "prefill" if req.phase == StepKind.PREFILL.value else "decode" )
    raw_graph = LogicalModelGraph(model_id=deployment.contract.model.name, checkpoint_quant=env.checkpoint_quant, parallel=parallel_topo, phase=graph_phase, role=dep_role, batch_size=batch, prompt_tokens=req.tokens, context_tokens=req.context, speculative=spec_contract, nodes_by_rank=build_res.nodes_by_rank, lowering_binding_sha256=canonical_sha256((req, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan)), )
    src_boundary = StepBoundary(req.phase, req.tokens, req.context, count, req.scope)
    src_ctx = replace(
        ObligationDerivationContext.from_runtime(deployment.runtime),
        folded_mqsmla=env.feature_plan.fusions.mqsmla_dsl_544_320, sample_prefill_logits=True,
        iterations=build_res.iteration_plans, denoise_cfg_scale=step.step_identity.denoise_cfg_scale,
        draft=build_res.resolved_draft if build_res.resolved_draft.present else EMPTY_SLOT,
    )
    ledger_req = replace(req, requests=(), requests_by_replica=tuple(sorted(request_views.items())))
    source_ledger = derive_source_ledger(deployment.contract.model, env.checkpoint_quant, src_ctx, ledger_req, src_boundary)
    packed = {
        (replica, node.op_id): tuple(p.port for p in node.ports.packed_projection_slices)
        for replica, nodes in raw_graph.nodes_by_rank for node in nodes if node.ports.packed_projection_slices
    }
    bound_graph = bind_logical_boundary(raw_graph, deployment.contract.model, src_ctx, ledger_req, src_boundary, packed_projection_ports=packed, hidden_outputs=dict(build_res.hidden_outputs))
    verified_program = admit_logical_graph(
        bound_graph,
        source_ledger,
        port_edges=derive_directed_port_edges(bound_graph),
        materialized_boundary=True,
    )
    verified_program.verify_self_consistency()
    use_fusion = env.feature_plan.fusions.resource_fusion
    raw_physical_plan = spine.compile_logical_program(verified_program, environment=env, request=req, request_views=request_views, resource_fusion=use_fusion, )
    physical_plan, capture_audit = audit_post_lowering_capture(capture_intent=build_res.capture_intent, verified_program=verified_program, physical_plan=raw_physical_plan, deployment=deployment, request_views=request_views, env=env, leaf_registry=Slot.of(spine.leaf_registry), )
    compiled_trace = build_compiled_explain_trace(build_res.explain_trace, physical_plan, capture_audit)
    realized_sha = _fe_common.compute_realized_execution_sha256(physical_plan, step.effective_table_sha256)
    return FrontendCompiledStep(build_result=build_res, environment=env, source_ledger=source_ledger, verified_program=verified_program, physical_plan=physical_plan, evaluated_origin=EMPTY_SLOT, realized_execution_sha256=realized_sha, capture_audit=Slot.of(capture_audit), compiled_explain_trace=compiled_trace, )


def compile_iteration_step(step: ResolvedStep, plans_by_replica: Mapping[int, IterationPlan], *, kv_pool_num_blocks: int | None = None) -> FrontendCompiledStep:
    """Compile a serving iteration from per-replica ``IterationPlan`` schedules."""
    if not plans_by_replica:
        raise ModelingError("compile_iteration_step_requires_nonempty_plans")
    return compile_logical_step(step, kv_pool_num_blocks=kv_pool_num_blocks, iteration_plans=plans_by_replica)


def evaluate_compiled_step(
    compiled: FrontendCompiledStep, *, accel_observer: Slot[_AccelStatusObserver] = EMPTY_SLOT,
) -> FrontendCompiledStep:
    """Replay a sealed ``PhysicalKernelPlan`` on the real ``prediction/runtime/Engine``."""
    if compiled.evaluated_origin.present:
        return compiled
    built = compiled.build_result
    spine = CanonicalOriginSpine.from_deployment(built.deployment, deployment_primitives(built.step.scenario))
    receipt = spine.evaluate(compiled.physical_plan, scope=built.request.scope, reuse_periodic_lowering=True,
                             accel_observer=accel_observer)
    return replace(compiled, evaluated_origin=Slot.of(receipt))


def admit_and_compile_step(step: ResolvedStep, *, kv_pool_num_blocks: int | None = None, evaluate: bool = True) -> FrontendCompiledStep:
    """End-to-end clean-sheet frontend pipeline: build -> admit -> compile -> audit -> Engine."""
    compiled = compile_logical_step(step, kv_pool_num_blocks=kv_pool_num_blocks)
    return evaluate_compiled_step(compiled) if evaluate else compiled


_compute_realized_execution_sha256 = _fe_common.compute_realized_execution_sha256


def _spine_compile_program(
    spine: CanonicalOriginSpine, request: StepRequest, environment: ResolvedStepEnvironment,
    deployment: Deployment, *,
    boundary: StepBoundary | FullComponentStepBoundary | LayerSliceBoundary | SyntheticMicroGraphBoundary | None = None,
    iterations: tuple[tuple[int, IterationPlan], ...] = (),
) -> tuple[VerifiedLogicalProgram, Mapping[int, tuple[RequestView, ...]]]:
    case = deployment.as_case()
    iter_map: Mapping[int, IterationPlan] | None = None
    if iterations:
        iter_map = dict(iterations)
    elif request.requests_by_replica:
        iter_map = {r: IterationPlan(vs, 0) for r, vs in request.requests_by_replica if vs}
    elif request.requests:
        iter_map = {0: IterationPlan(request.requests, 0)}
    if iter_map is None and request.phase in {StepKind.PREFILL, StepKind.DECODE}:
        # Bind the same case-derived analysis views (ids + prefix identity) that Stage-E admission re-derives.
        view_case = case
        sp_in = view_case.runtime.speculative_input
        if sp_in.draft_accept_tokens.present and sp_in.draft_accept_tokens.value > sp_in.declared_proposal_tokens.value_or(0):
            view_case = replace(view_case, runtime=replace(view_case.runtime, speculative_input=replace(sp_in, draft_accept_tokens=EMPTY_SLOT)))
        implicit = implicit_analysis_views(view_case, request.phase, request.tokens, request.context, request.sequences, request.scope, draft_prepare=request.draft_prepare)
        iter_map = {r: IterationPlan(vs, 0) for r, vs in implicit.items() if vs}
    graph_request = request
    if iter_map is not None:
        ranked_views = tuple(sorted((rank, plan.requests) for rank, plan in iter_map.items()))
        graph_request = replace(
            request, requests=tuple(v for _, views in ranked_views for v in views), requests_by_replica=ranked_views,
        )
    step = case_request_to_resolved_step(case, graph_request)
    if iter_map is None:
        graph_request = resolve_step_request(step, scope=request.scope)
    built = _build_graph(step, deployment, graph_request, iteration_plans=iter_map)
    sp = step.scenario.speculation
    spec_method: Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"] = ("eagle3" if sp.method == SpeculationMode.EAGLE.value else sp.method )
    spec_contract = (SpeculativeContract(spec_method, sp.proposal_tokens, sp.expected_acceptance_length) if spec_method != SpeculationMode.NONE.value and sp.proposal_tokens > 0 else SpeculativeContract("none", 0, 1.0) )
    prog = spine._admit_verified_program(case, request, environment, built.nodes_by_rank, request_views=dict(built.request.requests_by_replica), hidden_outputs=dict(built.hidden_outputs), boundary=boundary, iterations=iterations, speculative=spec_contract, lowering_binding_sha256=canonical_sha256((request, environment.quant_plan_digest, environment.lowering_plan_digest, environment.feature_plan)), )
    return prog, dict(built.request.requests_by_replica)


class _FrontendIterationLowerer:
    """Clean-sheet serving iteration lowerer registered onto ``CanonicalOriginSpine``."""
    def lower_iteration_logical(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware, /, *,
        replica: _DispatchValue = 0, cohort_views_by_replica: _DispatchValue | None = None,
        **_dispatch: _DispatchValue,
    ) -> LogicalIterationWork:
        # The scheduler protocol allows every dispatch value in every keyword.
        # Reject a misbound count, view vector or batch before consuming ranks.
        if not isinstance(replica, int):
            raise ModelingError("iteration_replica_must_be_an_integer")
        if isinstance(cohort_views_by_replica, (int, tuple, _MicrobatchBinding)):
            raise ModelingError("iteration_cohort_requires_replica_views")
        plans_by_replica = {
            rank: IterationPlan(views, plan.iteration)
            for rank, views in (cohort_views_by_replica or {}).items() if views
        }
        if not plans_by_replica:
            plans_by_replica = {replica: plan}
        phase: Literal["prefill", "decode"] = ("prefill" if plan.requests and all(v.phase == StepKind.PREFILL.value for v in plan.requests if not v.padding) else "decode" )
        case = Case(machine=machine, model=model, workload=WorkloadSpec(()), runtime=runtime)
        req = StepRequest(phase=phase, scope="model", requests=plan.requests, requests_by_replica=tuple(sorted((r, p.requests) for r, p in plans_by_replica.items())))
        deployment = Deployment(read_case_contract(case, req), runtime)
        built = _build_graph(case_request_to_resolved_step(case, req), deployment, req, iteration_plans=plans_by_replica)
        try:
            nodes = dict(built.nodes_by_rank)[replica]
        except KeyError as exc:
            raise ModelingError(f"missing_iteration_replica:{replica}") from exc
        valid = sum(v.q_len for v in plan.requests if not v.padding)
        bucket, scope = GraphPolicy().select(plan.requests, runtime)
        return LogicalIterationWork(nodes=nodes, plan=plan, stage_count=runtime.parallel.pp, valid_tokens=valid, padded_tokens=max(valid, bucket or valid), graph_bucket=Slot.of(bucket) if bucket is not None else EMPTY_SLOT, mode=phase, replay_scope=scope, )


serving_iteration_lowerer = _FrontendIterationLowerer()
CanonicalOriginSpine.register_step_hooks(
    compile_program=_spine_compile_program, serving_lowerer=serving_iteration_lowerer,
)


__all__ = [
    "AuditedCaptureSegment", "CapsuleDispatchRegistry", "FrontendBuildResult", "FrontendCompiledStep",
    "IterationStepEntry", "LayerGroupFoldingSchedule", "LayerGroupScheduleEntry", "MultiStepAssemblyPlan",
    "PostLoweringCaptureAudit", "admit_and_compile_step", "assemble_multi_step_repeat",
    "audit_post_lowering_capture", "build_compiled_explain_trace", "build_iteration_graph",
    "build_logical_graph", "compile_iteration_step", "compile_logical_step", "evaluate_compiled_step",
    "plan_layer_group_folding", "resolve_capsule_registry",
]
