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
from math import prod
from typing import Literal, Protocol, TypeVar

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
    _bind_case_execution_policy,
    _effective_step_request,
    implicit_analysis_views,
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
)
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.feature_plan import (
    CaptureBreakReason,
    CaptureRegion,
    CaptureSegmentKey,
    SequenceParallelPolicy,
    StepPhase,
)
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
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
from mindie_agent.sim.ir.op_enums import StateObligationPlane, parse_graph_replay_scope
from mindie_agent.sim.ir.op_execution_contracts import OpPointwiseContract, OpTokenWorkContract
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.graph import GraphPolicy, annotate_geometry
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure_types import LogicalIterationWork
from mindie_agent.sim.resolve.runtime_bridge import RuntimeBridgeBundle, bridge_step_to_runtime
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec, WorkloadSpec
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.scenario_contracts import ScenarioContract
from mindie_agent.sim.schema.stack_contracts import RuntimeQuantPlan, StackLoweringPlan
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec.overrides import is_set

from . import common as _fe_common
from . import norm_residual as _norm_residual_capsule
from . import spmd as _spmd_capsule
from .attn_gqa import build_gqa_attention_layer
from .attn_linear import build_linear_attention_layer
from .attn_mla import build_mla_attention_layer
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
from .ffn_moe import build_ffn_layer
from .norm_residual import adapt_parallel_dense_moe_norms
from .speculation import emit_speculative_accept_and_draft, resolve_effective_draft_spec
from .spmd import PpStageRole, SpmdContext, SpmdPlan
from .step_boundary import (
    build_denoise_replica_graph,
    emit_logits_and_sampling_exit,
    emit_vocab_embedding,
    verify_step_boundary_ownership,
)

_EMPTY_CAPTURE_DECL = PhysicalCaptureDeclaration()
_DIFFUSION_MOD = "mindie_agent.sim.frontend.diffusion"
_KwargT = TypeVar("_KwargT")


class _NormResidualCapsule(Protocol):
    AttnResState: type[_norm_residual_capsule.AttnResState]
    def build_pre_norm_ops(self, layer_ctx: LayerBuildContext, x: TensorValue, explain: ExplainAccumulator, *, role: Literal["attention", "ffn", "final", "post_attention", "post_ffn", "post_dense", "pre_experts", "post_experts", "router", "qk", "v"]) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def build_post_norm_residual_ops(self, layer_ctx: LayerBuildContext, residual: TensorValue, branch_out: TensorValue, explain: ExplainAccumulator, *, role: Literal["attention", "ffn", "final", "post_attention", "post_ffn", "post_dense", "pre_experts", "post_experts", "router", "qk", "v"], aux_handle: TensorValue | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def adapt_parallel_dense_moe_norms(self, lctx: LayerBuildContext, ffn_nodes: tuple[LogicalOpNode, ...], explain: ExplainAccumulator) -> tuple[LogicalOpNode, ...]: ...
    def canonicalize_norm_residual_graph(self, nodes: Sequence[LogicalOpNode], *, model: ModelSpec, arch_family: str, static_quant_roles: frozenset[str] = frozenset(), allow_norm_quant_fusion: bool = True) -> tuple[LogicalOpNode, ...]: ...


class _SpmdCapsule(Protocol):
    def plan_spmd_sharding(self, step: ResolvedStep) -> SpmdPlan: ...
    def emit_pp_boundary(self, ctx: SpmdContext, x: TensorValue, *, stage_role: PpStageRole, prefix: str) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_entry_scatter(self, ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_pre_attn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None, input_sharded: bool = True) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_post_attn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_pre_ffn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_post_ffn(self, ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...
    def emit_spmd_close_sp(self, ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None) -> tuple[tuple[LogicalOpNode, ...], TensorValue]: ...


class _DiffusionCapsule(Protocol):
    def build_diffusion_graph(self, step: ResolvedStep, bridge: RuntimeBridgeBundle) -> FrontendBuildResult: ...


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
    bridge: RuntimeBridgeBundle
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]
    explain_trace: FrontendExplainTrace
    capture_intent: CaptureIntentSpec
    kv_pool_num_blocks: int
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
    if step.phase == "denoise":
        return "denoise"
    if step.phase == "verify":
        return "verify"
    phases = {v.phase for v in views if not v.padding}
    if len(phases) > 1:
        return "mixed"
    if phases == {"prefill"} or step.phase == "prefill":
        return "prefill"
    if phases == {"denoise_step"}:
        return "denoise"
    return "decode"


def _effective_query_len(view: RequestView, step: ResolvedStep) -> int:
    if view.phase == "decode" and view.draft_proposal_tokens > 0:
        return view.verify_query_len
    if step.phase == "verify" and step.verify_width > 1:
        return max(view.q_len, step.verify_width)
    return view.q_len


def _emit_pp_stage_handoff(
    rctx: ReplicaBuildContext, hidden: TensorValue, *, src_stage: int, dst_stage: int, explain: ExplainAccumulator, capsules: CapsuleDispatchRegistry,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit pipeline-parallel stage Send/Recv boundary across ``pp_layer_partition``."""
    prefix = f"s{src_stage}_to_s{dst_stage}"
    if capsules.spmd is not None:
        return capsules.spmd.emit_pp_boundary(rctx, hidden, stage_role="send_recv", prefix=prefix)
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
    step: ResolvedStep, bridge: RuntimeBridgeBundle, replica: int, views: tuple[RequestView, ...], *, kv_pool_num_blocks: int, capture_intent: CaptureIntentSpec,
) -> ReplicaBuildContext:
    scen, model = step.scenario, bridge.case.model
    role = _replica_role(step, views)
    active_views = tuple(v for v in views if not v.padding and v.q_len > 0) or views
    q_lens = tuple(_effective_query_len(v, step) for v in active_views)
    ctx_lens = tuple(v.context for v in active_views)
    seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
    active_tokens = sum(q_lens)
    logit_rows = sum((_effective_query_len(v, step) if v.phase == "decode" else 1) for v in active_views if v.samples) or max(1, len(active_views))
    eff_bundle = bridge
    if any(
        v.phase == "decode" and v.draft_proposal_tokens > 0
        for vs in bridge.request_views.values()
        for v in vs
    ):
        expanded_views = {
            rep: tuple(
                replace(v, q_len=v.verify_query_len) if (v.phase == "decode" and v.draft_proposal_tokens > 0) else v
                for v in vs
            )
            for rep, vs in bridge.request_views.items()
        }
        eff_bundle = replace(bridge, request_views=expanded_views)
    return ReplicaBuildContext(
        scenario=scen, step=step, bundle=eff_bundle, model=model, replica=replica, stage=0, role=role,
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
    )


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * shape[idx + 1]
    return tuple(strides)


def _resize_geometry(geom: TensorGeometry, shape: tuple[int, ...]) -> TensorGeometry:
    if not geom.shape.present or len(geom.shape.value) != len(shape):
        return geom
    lay = geom.layout
    if lay.present:
        lay = Slot.of(replace(
            lay.value, shape=Slot.of(shape), storage_shape=Slot.of(shape),
            strides=_contiguous_strides(shape), storage_elements=Slot.of(prod(shape)),
        ))
    return replace(geom, shape=Slot.of(shape), layout=lay)


def _resize_vector_semantics(
    sem: Slot[OpAlgebraicSemantics],
    shape: tuple[int, ...],
    *,
    rewire_inputs: Mapping[str, tuple[str, str]] | None = None,
    replace_non_key: tuple[str, tuple[str, str]] | None = None,
    resize_shapes: bool = True,
) -> Slot[OpAlgebraicSemantics]:
    if not sem.present or not isinstance(sem.value, VectorSemantics):
        return sem
    vs = sem.value
    rw = rewire_inputs if rewire_inputs is not None else {}
    old_rows = vs.independent_rows or next((tc.logical_shape[0] for _, tc in vs.inputs if len(tc.logical_shape) == 2), 0)

    def _rsh(s: tuple[int, ...]) -> tuple[int, ...]:
        if not resize_shapes or not shape:
            return s
        if len(s) == 2 and (old_rows == 0 or s[0] == old_rows):
            return (shape[0], s[1])
        if len(s) == 1 and old_rows > 0 and s[0] == old_rows and (len(shape) < 2 or old_rows != shape[1]):
            return (shape[0],)
        return s

    new_in = []
    for pname, tc in vs.inputs:
        n_tc = tc
        if tc.producer_op_id in rw:
            np_id, np_port = rw[tc.producer_op_id]
            n_tc = replace(n_tc, producer_op_id=np_id, producer_port_name=np_port)
        elif replace_non_key is not None and tc.producer_op_id != replace_non_key[0]:
            np_id, np_port = replace_non_key[1]
            n_tc = replace(n_tc, producer_op_id=np_id, producer_port_name=np_port)
        ns = _rsh(n_tc.logical_shape)
        if ns != n_tc.logical_shape:
            nb = _fe_common.tensor_bytes(ns, n_tc.dtype)
            n_tc = replace(n_tc, logical_shape=ns, physical_shape=ns, payload_bytes=nb, physical_bytes=nb)
        new_in.append((pname, n_tc))
    new_terms = tuple(
        replace(
            t,
            iteration_shape=_rsh(t.iteration_shape),
            result_shape=Slot.of(_rsh(t.result_shape.value)) if t.result_shape.present else t.result_shape,
        )
        for t in vs.terms
    )
    new_out = []
    for pname, tc in vs.outputs:
        n_tc = tc
        ns = _rsh(n_tc.logical_shape)
        if ns != n_tc.logical_shape:
            nb = _fe_common.tensor_bytes(ns, n_tc.dtype)
            n_tc = replace(n_tc, logical_shape=ns, physical_shape=ns, payload_bytes=nb, physical_bytes=nb)
        new_out.append((pname, n_tc))
    new_rows = shape[0] if (resize_shapes and shape) else vs.independent_rows
    return Slot.of(replace(vs, inputs=tuple(new_in), terms=new_terms, outputs=tuple(new_out), independent_rows=new_rows))


def _replace_allreduce_with_sp(
    layer_nodes: tuple[LogicalOpNode, ...], allreduce_id: str, sp_nodes: tuple[LogicalOpNode, ...], sp_out: TensorValue,
    *, fallback_out: TensorValue, sharded_residual: TensorValue | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    if not sp_nodes:
        return layer_nodes, fallback_out
    out: list[LogicalOpNode] = []
    replaced = False
    rs_id, rs_shape = sp_nodes[-1].op_id, sp_out.layout.shape
    rs_port = str(sp_out.output)
    res_pair = (sharded_residual.producer, str(sharded_residual.output)) if sharded_residual is not None else None
    for node in layer_nodes:
        if node.op_id == allreduce_id and node.semantic_kind == "allreduce":
            in_dep = node.data_deps[0] if node.data_deps else ""
            in_port = node.input_producers[0][2] if node.input_producers else "output"
            patched_sp = tuple(replace(sn, data_deps=(in_dep,), input_producers=((0, in_dep, in_port),)) if i == 0 and in_dep else sn for i, sn in enumerate(sp_nodes) )
            out.extend(patched_sp)
            replaced = True
            continue
        if replaced and allreduce_id in node.data_deps:
            new_deps = tuple(rs_id if d == allreduce_id else (res_pair[0] if res_pair is not None else d) for d in node.data_deps)
            new_prods = tuple(
                (p_i, rs_id, rs_port) if pr == allreduce_id
                else ((p_i, res_pair[0], res_pair[1]) if res_pair is not None else (p_i, pr, pn))
                for p_i, pr, pn in node.input_producers
            )
            prod_ports = {p_i: pn for p_i, _, pn in new_prods}
            new_ins = tuple(
                replace(
                    t,
                    name=pn if (pn := prod_ports.get(idx)) is not None else t.name,
                    shape=rs_shape if len(t.shape) == len(rs_shape) else t.shape,
                    logical_bytes=_fe_common.tensor_bytes(rs_shape, t.dtype) if len(t.shape) == len(rs_shape) else t.logical_bytes,
                )
                for idx, t in enumerate(node.logical_inputs)
            )
            new_outs = tuple(replace(t, shape=rs_shape, logical_bytes=_fe_common.tensor_bytes(rs_shape, t.dtype)) if len(t.shape) == len(rs_shape) else t for t in node.logical_outputs)
            new_p_in = tuple(
                replace(
                    _resize_geometry(g, rs_shape),
                    producer=Slot.of(NodeId(rs_id if g.producer.value.value == allreduce_id else (res_pair[0] if res_pair is not None else g.producer.value.value))),
                    producer_port=Slot.of(PortName(rs_port if g.producer.value.value == allreduce_id else (res_pair[1] if res_pair is not None else (g.producer_port.value.value if g.producer_port.present else "output")))),
                ) if g.producer.present else _resize_geometry(g, rs_shape)
                for g in node.ports.tensor_inputs
            )
            new_p_out = tuple(_resize_geometry(g, rs_shape) for g in node.ports.tensor_outputs)
            new_binds = node.ports.input_bindings
            if new_binds.present:
                new_binds = Slot.of(tuple(
                    PortBindingRecord(NodeId(rs_id), PortName(rs_port)) if b.producer.value == allreduce_id
                    else (PortBindingRecord(NodeId(res_pair[0]), PortName(res_pair[1])) if res_pair is not None else b)
                    for b in new_binds.value
                ))
            new_ports = replace(node.ports, tensor_inputs=new_p_in, tensor_outputs=new_p_out, input_bindings=new_binds)
            new_sem = _resize_vector_semantics(
                node.semantics, rs_shape, rewire_inputs={allreduce_id: (rs_id, rs_port)},
                replace_non_key=(allreduce_id, res_pair) if res_pair is not None else None,
            )
            node = replace(node, data_deps=new_deps, input_producers=new_prods, logical_inputs=new_ins, logical_outputs=new_outs, ports=new_ports, semantics=new_sem)
        out.append(node)
    if not replaced:
        out.extend(sp_nodes)
        return tuple(out), sp_out
    if fallback_out.producer == allreduce_id:
        return tuple(out), sp_out
    return tuple(out), TensorValue(producer=fallback_out.producer, dtype=fallback_out.dtype, layout=TensorLayout.contiguous(rs_shape), output=fallback_out.output, layout_kind=fallback_out.layout_kind)


def _hoist_sp_pre_attn_norm(
    lctx: LayerBuildContext,
    pre_nodes: tuple[LogicalOpNode, ...],
    attn_nodes: tuple[LogicalOpNode, ...],
    *,
    sharded_in: TensorValue,
) -> tuple[tuple[LogicalOpNode, ...], tuple[LogicalOpNode, ...]] | None:
    """Move ``norm1`` before ``sp_pre_attn_allgather`` on sharded ``(T/TP, H)`` (``W_REF/body.py:610-616``)."""
    if len(pre_nodes) != 1 or pre_nodes[0].semantic_kind != "allgather":
        return None
    ag_node = pre_nodes[0]
    norm1_id = f"{lctx.prefix}.norm1"
    norm_idx = next((i for i, n in enumerate(attn_nodes) if n.op_id == norm1_id), -1)
    if norm_idx < 0:
        return None
    norm = attn_nodes[norm_idx]
    if (norm.semantic_kind != "rmsnorm" or norm.source_boundary
            or ag_node.op_id not in norm.data_deps or len(norm.logical_outputs) != 1
            or len(norm.logical_outputs[0].shape) != 2 or len(sharded_in.layout.shape) != 2
            or norm.logical_outputs[0].shape[-1] != sharded_in.layout.shape[-1]):
        return None
    # Keep gamma_shift if it precedes norm1
    shift_id = f"{norm1_id}.gamma_shift"
    prefix_ops = [n for n in attn_nodes[:norm_idx] if n.op_id == shift_id]
    if len(prefix_ops) != norm_idx:
        return None
    local_sh = sharded_in.layout.shape
    sh_id, sh_port = sharded_in.producer, str(sharded_in.output)
    new_norm_deps = tuple(sh_id if d == ag_node.op_id else d for d in norm.data_deps)
    new_norm_prods = tuple((i, sh_id, sh_port) if p == ag_node.op_id else (i, p, pn) for i, p, pn in norm.input_producers)
    new_norm_ins = tuple(
        replace(s, name=sh_port, shape=local_sh, logical_bytes=_fe_common.tensor_bytes(local_sh, s.dtype))
        if len(s.shape) == 2 else s for s in norm.logical_inputs
    )
    new_norm_outs = tuple(
        replace(s, shape=local_sh, logical_bytes=_fe_common.tensor_bytes(local_sh, s.dtype))
        if len(s.shape) == 2 else s for s in norm.logical_outputs
    )
    new_norm_p_in = tuple(
        replace(_resize_geometry(g, local_sh), producer=Slot.of(NodeId(sh_id)), producer_port=Slot.of(PortName(sh_port)))
        if g.producer.present and g.producer.value.value == ag_node.op_id else _resize_geometry(g, local_sh)
        for g in norm.ports.tensor_inputs
    )
    new_norm_p_out = tuple(_resize_geometry(g, local_sh) for g in norm.ports.tensor_outputs)
    new_norm_binds = norm.ports.input_bindings
    if new_norm_binds.present:
        new_norm_binds = Slot.of(tuple(
            PortBindingRecord(NodeId(sh_id), PortName(sh_port)) if b.producer.value == ag_node.op_id else b
            for b in new_norm_binds.value
        ))
    new_norm_low = norm.execution.lowering
    if new_norm_low.native_implementation.present:
        nc = new_norm_low.native_implementation.value
        nc = replace(
            nc,
            inputs=tuple(_resize_geometry(g, local_sh) for g in nc.inputs),
            outputs=tuple(
                _resize_geometry(g, (local_sh[0], 1)) if g.port.value == "rstd" else _resize_geometry(g, local_sh)
                for g in nc.outputs
            ),
        )
        new_norm_low = replace(new_norm_low, native_implementation=Slot.of(nc))
    new_norm_sem = _resize_vector_semantics(norm.semantics, local_sh, rewire_inputs={ag_node.op_id: (sh_id, sh_port)})
    hoisted_norm = replace(
        norm, data_deps=new_norm_deps, input_producers=new_norm_prods,
        logical_inputs=new_norm_ins, logical_outputs=new_norm_outs,
        ports=replace(norm.ports, tensor_inputs=new_norm_p_in, tensor_outputs=new_norm_p_out, input_bindings=new_norm_binds),
        semantics=new_norm_sem,
        execution=replace(norm.execution, lowering=new_norm_low),
    )
    norm_out_port = new_norm_outs[0].name
    ag_p_in = tuple(
        replace(g, producer=Slot.of(NodeId(norm1_id)), producer_port=Slot.of(PortName(norm_out_port)))
        if g.producer.present else g for g in ag_node.ports.tensor_inputs
    )
    ag_binds = Slot.of((PortBindingRecord(NodeId(norm1_id), PortName(norm_out_port)),)) if ag_node.ports.input_bindings.present else EMPTY_SLOT
    ag_reals = tuple(replace(r, operand_port=norm_out_port) for r in ag_node.ports.affine_realizations)
    new_ag = replace(
        ag_node,
        data_deps=(norm1_id,),
        input_producers=((0, norm1_id, norm_out_port),),
        logical_inputs=(replace(ag_node.logical_inputs[0], name=norm_out_port), *ag_node.logical_inputs[1:]) if ag_node.logical_inputs else ag_node.logical_inputs,
        ports=replace(ag_node.ports, tensor_inputs=ag_p_in, input_bindings=ag_binds, affine_realizations=ag_reals),
    )
    ag_out_port = new_ag.logical_outputs[0].name if new_ag.logical_outputs else "output"
    ag_out_sh = new_ag.logical_outputs[0].shape if new_ag.logical_outputs else ()
    norm_out_sh = norm.logical_outputs[0].shape
    extra_view: tuple[LogicalOpNode, ...] = ()
    post_ag_id, post_ag_port = ag_node.op_id, ag_out_port
    if ag_out_sh and ag_out_sh != norm_out_sh and len(ag_out_sh) == 2 and ag_out_sh[0] >= norm_out_sh[0]:
        rctx = lctx.replica_ctx
        vb = LogicalGraphBuilder(
            prefix=lctx.prefix, layer_idx=lctx.layer_idx, role=rctx.role, stage=lctx.stage,
            requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
        )
        ag_tv = TensorValue(
            producer=new_ag.op_id, dtype=new_ag.logical_outputs[0].dtype,
            layout=TensorLayout.contiguous(ag_out_sh), output=ag_out_port, layout_kind="ND",
        )
        viewed = vb.materialize_view(
            vb.narrow(ag_tv, axis=0, start=0, length=norm_out_sh[0]),
            name="sp_pre_attn_view",
        )
        extra_view = vb.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
        post_ag_id, post_ag_port = viewed.producer, str(viewed.output)
    rewired_rest: list[LogicalOpNode] = []
    for n in attn_nodes[norm_idx + 1:]:
        if norm1_id not in n.data_deps and norm1_id not in n.control_deps and not any(p == norm1_id for _, p, _ in n.input_producers):
            rewired_rest.append(n)
            continue
        deps = tuple(post_ag_id if d == norm1_id else d for d in n.data_deps)
        cdeps = tuple(post_ag_id if d == norm1_id else d for d in n.control_deps)
        prods = tuple((i, post_ag_id, post_ag_port) if p == norm1_id else (i, p, pn) for i, p, pn in n.input_producers)
        ins = tuple(replace(s, name=post_ag_port) if any(p == norm1_id and i == idx for i, p, _ in n.input_producers) else s for idx, s in enumerate(n.logical_inputs))
        p_in = tuple(
            replace(g, producer=Slot.of(NodeId(post_ag_id)), producer_port=Slot.of(PortName(post_ag_port)))
            if g.producer.present and g.producer.value.value == norm1_id else g
            for g in n.ports.tensor_inputs
        )
        binds = n.ports.input_bindings
        if binds.present:
            binds = Slot.of(tuple(
                PortBindingRecord(NodeId(post_ag_id), PortName(post_ag_port)) if b.producer.value == norm1_id else b
                for b in binds.value
            ))
        n_sem = _resize_vector_semantics(
            n.semantics, (), rewire_inputs={norm1_id: (post_ag_id, post_ag_port)}, resize_shapes=False,
        )
        rewired_rest.append(replace(
            n, data_deps=deps, control_deps=cdeps, input_producers=prods, logical_inputs=ins,
            ports=replace(n.ports, tensor_inputs=p_in, input_bindings=binds), semantics=n_sem,
        ))
    return (*prefix_ops, hoisted_norm, new_ag, *extra_view), tuple(rewired_rest)


def _hoist_sp_pre_ffn_norm(
    lctx: LayerBuildContext,
    pf_nodes: tuple[LogicalOpNode, ...],
    ffn_nodes: tuple[LogicalOpNode, ...],
    *,
    sharded_attn: TensorValue,
    sharded_residual: TensorValue,
) -> tuple[tuple[LogicalOpNode, ...], tuple[LogicalOpNode, ...]] | None:
    """Hoist dense-FFN ``norm2`` before ``sp_pre_ffn_allgather`` on sharded ``(T/TP, H)`` (SuperKernel parity)."""
    if not pf_nodes or pf_nodes[0].semantic_kind != "allgather":
        return None
    ag_node = pf_nodes[0]
    post_pf_id = pf_nodes[-1].op_id
    norm2_id = f"{lctx.prefix}.norm2"
    norm_idx = next((i for i, n in enumerate(ffn_nodes) if n.op_id == norm2_id), -1)
    if norm_idx < 0:
        return None
    norm = ffn_nodes[norm_idx]
    if (norm.semantic_kind != "add_rmsnorm" or norm.source_boundary
            or post_pf_id not in norm.data_deps or len(norm.logical_outputs) < 2
            or len(norm.logical_outputs[0].shape) != 2 or len(sharded_attn.layout.shape) != 2
            or norm.logical_outputs[0].shape[-1] != sharded_attn.layout.shape[-1]
            or sharded_attn.layout.shape != sharded_residual.layout.shape):
        return None
    shift_id = f"{norm2_id}.gamma_shift"
    prefix_ops = [n for n in ffn_nodes[:norm_idx] if n.op_id == shift_id]
    if len(prefix_ops) != norm_idx:
        return None
    local_sh = sharded_attn.layout.shape
    a_id, a_port = sharded_attn.producer, str(sharded_attn.output)
    r_id, r_port = sharded_residual.producer, str(sharded_residual.output)
    in_specs = (
        replace(norm.logical_inputs[0], name=a_port, shape=local_sh, logical_bytes=_fe_common.tensor_bytes(local_sh, norm.logical_inputs[0].dtype)),
        replace(norm.logical_inputs[1], name=r_port, shape=local_sh, logical_bytes=_fe_common.tensor_bytes(local_sh, norm.logical_inputs[1].dtype)),
        *norm.logical_inputs[2:],
    )
    extra_deps = norm.data_deps[2:]
    new_norm_deps = (a_id, r_id, *extra_deps)
    new_norm_prods = ((0, a_id, a_port), (1, r_id, r_port), *norm.input_producers[2:])
    new_norm_outs = tuple(
        replace(s, shape=local_sh, logical_bytes=_fe_common.tensor_bytes(local_sh, s.dtype))
        if len(s.shape) == 2 and s.shape[-1] == local_sh[-1] else s for s in norm.logical_outputs
    )
    new_norm_p_in = tuple(
        replace(_resize_geometry(g, local_sh), producer=Slot.of(NodeId(a_id if idx == 0 else r_id)), producer_port=Slot.of(PortName(a_port if idx == 0 else r_port)))
        if idx < 2 and g.producer.present else _resize_geometry(g, local_sh)
        for idx, g in enumerate(norm.ports.tensor_inputs)
    )
    new_norm_p_out = tuple(_resize_geometry(g, local_sh) if len(g.shape.value_or(())) == 2 and g.shape.value[-1] == local_sh[-1] else g for g in norm.ports.tensor_outputs)
    new_norm_binds = Slot.of((PortBindingRecord(NodeId(a_id), PortName(a_port)), PortBindingRecord(NodeId(r_id), PortName(r_port)))) if norm.ports.input_bindings.present else EMPTY_SLOT
    hoisted_norm = replace(
        norm, data_deps=new_norm_deps, input_producers=new_norm_prods,
        logical_inputs=in_specs, logical_outputs=new_norm_outs,
        ports=replace(norm.ports, tensor_inputs=new_norm_p_in, tensor_outputs=new_norm_p_out, input_bindings=new_norm_binds),
    )
    norm_out_port = new_norm_outs[0].name
    ag_p_in = tuple(
        replace(g, producer=Slot.of(NodeId(norm2_id)), producer_port=Slot.of(PortName(norm_out_port)))
        if g.producer.present else g for g in ag_node.ports.tensor_inputs
    )
    ag_binds = Slot.of((PortBindingRecord(NodeId(norm2_id), PortName(norm_out_port)),)) if ag_node.ports.input_bindings.present else EMPTY_SLOT
    ag_reals = tuple(replace(r, operand_port=norm_out_port) for r in ag_node.ports.affine_realizations)
    new_ag = replace(
        ag_node, data_deps=(norm2_id,), input_producers=((0, norm2_id, norm_out_port),),
        logical_inputs=(replace(ag_node.logical_inputs[0], name=norm_out_port), *ag_node.logical_inputs[1:]) if ag_node.logical_inputs else ag_node.logical_inputs,
        ports=replace(ag_node.ports, tensor_inputs=ag_p_in, input_bindings=ag_binds, affine_realizations=ag_reals),
    )
    pf_chain = (new_ag, *pf_nodes[1:])
    post_ag_id = pf_chain[-1].op_id
    post_ag_port = pf_chain[-1].logical_outputs[0].name if pf_chain[-1].logical_outputs else "output"
    rewired_rest: list[LogicalOpNode] = []
    for n in ffn_nodes[norm_idx + 1:]:
        uses_norm_out = any(p == norm2_id and pn != "residual" for _, p, pn in n.input_producers)
        uses_norm_res = any(p == norm2_id and pn == "residual" for _, p, pn in n.input_producers)
        if not uses_norm_out and (uses_norm_res or norm2_id not in n.data_deps):
            rewired_rest.append(n)
            continue
        deps = tuple(post_ag_id if (d == norm2_id and not uses_norm_res) else d for d in n.data_deps)
        if post_ag_id not in deps:
            deps = (*deps, post_ag_id)
        prods = tuple((i, post_ag_id, post_ag_port) if (p == norm2_id and pn != "residual") else (i, p, pn) for i, p, pn in n.input_producers)
        ins = tuple(replace(s, name=post_ag_port) if any(p == norm2_id and pn != "residual" and i == idx for i, p, pn in n.input_producers) else s for idx, s in enumerate(n.logical_inputs))
        p_in = tuple(
            replace(g, producer=Slot.of(NodeId(post_ag_id)), producer_port=Slot.of(PortName(post_ag_port)))
            if g.producer.present and g.producer.value.value == norm2_id and g.producer_port.value_or(PortName("output")).value != "residual" else g
            for g in n.ports.tensor_inputs
        )
        binds = n.ports.input_bindings
        if binds.present:
            binds = Slot.of(tuple(
                PortBindingRecord(NodeId(post_ag_id), PortName(post_ag_port)) if (b.producer.value == norm2_id and b.port.value != "residual") else b
                for b in binds.value
            ))
        n_sem = _resize_vector_semantics(n.semantics, (), rewire_inputs={norm2_id: (post_ag_id, post_ag_port)}, resize_shapes=False) if not uses_norm_res else n.semantics
        rewired_rest.append(replace(
            n, data_deps=deps, input_producers=prods, logical_inputs=ins,
            ports=replace(n.ports, tensor_inputs=p_in, input_bindings=binds), semantics=n_sem,
        ))
    return (*prefix_ops, hoisted_norm, *pf_chain), tuple(rewired_rest)


def _strip_redundant_attn_res_norm1(
    lctx: LayerBuildContext, attn_nodes: tuple[LogicalOpNode, ...], attn_in: TensorValue,
    pre_nodes: tuple[LogicalOpNode, ...] = (),
) -> tuple[LogicalOpNode, ...]:
    """Strip duplicate ``norm1`` when ``attention.attn_res_fwd`` already emitted ``output_norm=True``."""
    norm1_id = f"{lctx.prefix}.norm1"
    norm_idx = next((i for i, n in enumerate(attn_nodes) if n.op_id == norm1_id and n.semantic_kind == "rmsnorm" and not n.source_boundary), -1)
    if norm_idx < 0:
        return attn_nodes
    norm = attn_nodes[norm_idx]
    src_id, src_port = (norm.input_producers[0][1], norm.input_producers[0][2]) if norm.input_producers else (attn_in.producer, str(attn_in.output))
    extra_view: tuple[LogicalOpNode, ...] = ()
    prod_node = next((n for n in reversed(pre_nodes) if n.op_id == src_id and n.logical_outputs), None)
    if prod_node is not None:
        in_sh = prod_node.logical_outputs[0].shape
    else:
        in_sh = attn_in.layout.shape if src_id == attn_in.producer else (norm.logical_inputs[0].shape if norm.logical_inputs else ())
    out_sh = norm.logical_outputs[0].shape if norm.logical_outputs else ()
    if in_sh and out_sh and len(in_sh) == 2 and len(out_sh) == 2 and in_sh[0] > out_sh[0] and in_sh[1] == out_sh[1]:
        rctx = lctx.replica_ctx
        vb = LogicalGraphBuilder(
            prefix=lctx.prefix, layer_idx=lctx.layer_idx, role=rctx.role, stage=lctx.stage,
            requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
        )
        src_tv = TensorValue(producer=src_id, dtype=norm.logical_outputs[0].dtype, layout=TensorLayout.contiguous(in_sh), output=src_port, layout_kind="ND")
        viewed = vb.materialize_view(vb.narrow(src_tv, axis=0, start=0, length=out_sh[0]), name="sp_pre_attn_view")
        extra_view = vb.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
        src_id, src_port = viewed.producer, str(viewed.output)
    out: list[LogicalOpNode] = list(extra_view)
    for idx, n in enumerate(attn_nodes):
        if idx == norm_idx:
            continue
        if norm1_id in n.data_deps or norm1_id in n.control_deps or any(p == norm1_id for _, p, _ in n.input_producers):
            deps = tuple(src_id if d == norm1_id else d for d in n.data_deps)
            cdeps = tuple(src_id if d == norm1_id else d for d in n.control_deps)
            prods = tuple((i, src_id, src_port) if p == norm1_id else (i, p, pn) for i, p, pn in n.input_producers)
            ins = tuple(replace(s, name=src_port) if any(p == norm1_id and i == k for i, p, _ in n.input_producers) else s for k, s in enumerate(n.logical_inputs))
            p_in = tuple(
                replace(g, producer=Slot.of(NodeId(src_id)), producer_port=Slot.of(PortName(src_port)))
                if g.producer.present and g.producer.value.value == norm1_id else g for g in n.ports.tensor_inputs
            )
            binds = n.ports.input_bindings
            if binds.present:
                binds = Slot.of(tuple(PortBindingRecord(NodeId(src_id), PortName(src_port)) if b.producer.value == norm1_id else b for b in binds.value))
            n_sem = _resize_vector_semantics(n.semantics, (), rewire_inputs={norm1_id: (src_id, src_port)}, resize_shapes=False)
            n = replace(n, data_deps=deps, control_deps=cdeps, input_producers=prods, logical_inputs=ins, ports=replace(n.ports, tensor_inputs=p_in, input_bindings=binds), semantics=n_sem)
        out.append(n)
    return tuple(out)


def _align_superkernel_moe_entry(lctx: LayerBuildContext, ffn_nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    """Place ``shared.sp_gather`` directly after ``router`` and bypass FP32 ``router_cast`` on A3 SuperKernel MoE layers."""
    if lctx.replica_ctx.scenario.hardware.arch_family != "A3":
        return ffn_nodes
    norm2_id, cast_id, router_id, gather_id = (
        f"{lctx.prefix}.norm2", f"{lctx.prefix}.router_cast", f"{lctx.prefix}.router", f"{lctx.prefix}.shared.sp_gather",
    )
    by_id = {n.op_id: n for n in ffn_nodes}
    cast_n, router_n, gather_n = by_id.get(cast_id), by_id.get(router_id), by_id.get(gather_id)
    work = list(ffn_nodes)
    if (cast_n is not None and router_n is not None and cast_n.semantic_kind == "cast"
            and cast_n.data_deps == (norm2_id,) and router_n.data_deps == (cast_id,)
            and cast_n.logical_inputs and cast_n.logical_inputs[0].dtype in {DTypeCode.BF16, DTypeCode.FP16}):
        in_spec = cast_n.logical_inputs[0]
        src_port = cast_n.input_producers[0][2] if cast_n.input_producers else in_spec.name
        r_q = replace(
            router_n.quant, weight_dtype=Slot.of(in_spec.dtype), weight_format=Slot.of(in_spec.dtype),
            input_format=Slot.of(in_spec.dtype), activation_format=Slot.of(in_spec.dtype),
            compute_format=Slot.of(in_spec.dtype),
        )
        r_p_in = tuple(
            replace(g, dtype=Slot.of(in_spec.dtype), producer=Slot.of(NodeId(norm2_id)), producer_port=Slot.of(PortName(src_port)))
            if g.producer.present and g.producer.value.value == cast_id else g for g in router_n.ports.tensor_inputs
        )
        r_binds = Slot.of((PortBindingRecord(NodeId(norm2_id), PortName(src_port)),)) if router_n.ports.input_bindings.present else EMPTY_SLOT
        patched_router = replace(
            router_n, data_deps=(norm2_id,), logical_inputs=(in_spec,), input_producers=((0, norm2_id, src_port),),
            quant=r_q,
            logical_attrs=replace(router_n.logical_attrs, weight_dtype=Slot.of(in_spec.dtype)),
            ports=replace(router_n.ports, tensor_inputs=r_p_in, input_bindings=r_binds),
        )
        work = [patched_router if n.op_id == router_id else n for n in work if n.op_id != cast_id]
    if gather_n is not None and gather_n.data_deps == (norm2_id,):
        r_pos = next((i for i, n in enumerate(work) if n.op_id == router_id), -1)
        g_pos = next((i for i, n in enumerate(work) if n.op_id == gather_id), -1)
        if 0 <= r_pos < g_pos and not any(d in {n.op_id for n in work[r_pos + 1:g_pos]} for d in (*gather_n.data_deps, *gather_n.control_deps)):
            g_item = work.pop(g_pos)
            work.insert(r_pos + 1, g_item)
    return tuple(
        replace(
            n,
            ports=replace(n.ports, materialization_reason=Slot.of("physical_padding")),
            logical_attrs=replace(n.logical_attrs, materialization_reason=Slot.of("physical_padding")),
        )
        if n.semantic_kind == "pad"
        else n
        for n in work
    )


def _canonicalize_router_gemms(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    """Promote MoE router GEMMs to ``semantic_kind='router'`` so A3 selects ``aclnnMm`` (``MatMulV3``)."""
    out: list[LogicalOpNode] = []
    router_fam = Slot.of(OpFamilyId("router"))
    router_role = Slot.of(OpFamilyId("moe.router"))
    for node in nodes:
        if (node.semantic_kind == "gemm"
                and (node.op_id.rsplit(".", 1)[-1] == "router" or node.logical_attrs.linear_role == router_role)
                and node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 and node.logical_outputs[0].shape[-1] > 1):
            low = replace(node.execution.lowering, semantic_family=router_fam, program_kind=Slot.of("matmul"))
            attrs = replace(node.logical_attrs, program_kind=Slot.of("matmul"), linear_role=router_role)
            q_up = replace(node.quant, linear_method=Slot.of("dense"), weight_layout=Slot.of("ND"))
            ports = replace(node.ports, layout_b=EMPTY_SLOT) if node.ports.layout_b.present else node.ports
            out.append(replace(node, semantic_kind="router", ports=ports, quant=q_up, logical_attrs=attrs, execution=replace(node.execution, lowering=low)))
        else:
            out.append(node)
    return tuple(out)


def _extract_static_act_quant_roles(bridge: RuntimeBridgeBundle) -> frozenset[str]:
    """Collect static per-tensor INT8 activation-quantized roles from runtime layouts and quant plan."""
    roles: set[str] = set()
    for key, val in bridge.case.runtime.tensor_layouts.items():
        if isinstance(key, str) and key.startswith("static_act_quant.") and val == "static_per_tensor":
            roles.add(key.removeprefix("static_act_quant."))
    for coord, abi in bridge.quant_plan.port_abis:
        if coord[0] == "target" and abi.activation_quant_mode == "static_per_tensor" and abi.weight_dtype == "int8":
            roles.add(coord[2])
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
    if step.scenario.serving.deployment_role != "pd_decode":
        raise ModelingError("QKV input projection TP is supported only on a PD decode node.")
    kda_heads = next((p.linear_heads or p.linear_key_heads for p in model.layer_plans if p.attention == "kda"), 0)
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
    emitted = b.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
    member_ids = tuple(NodeId(n.op_id) for n in emitted)
    group = StructureMembership(key=f"{lctx.prefix}.{block}.hc_pre", role=Slot.of("hc_pre"), block=Slot.of(block), member_ids=member_ids)
    pw_by_id: dict[str, OpPointwiseContract] = {
        v_fp32.producer: OpPointwiseContract(hc_role=Slot.of("values_fp32")),
        inv_rms.producer: OpPointwiseContract(hc_role=Slot.of("inverse_rms")),
        affine.producer: OpPointwiseContract(hc_role=Slot.of("affine")),
        s_pre.producer: OpPointwiseContract(hc_role=Slot.of("sinkhorn")),
        mixed_out.producer: OpPointwiseContract(hc_role=Slot.of("pre_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden)),
    }
    sink_k = Slot.of(KernelExecutionDeclarations(hyper_connection=Slot.of(HyperConnKernelSpec(variant="mhc_sinkhorn", tokens=tokens, hidden_size=hidden, dtype=DTypeCode.FP32, mhc=Slot.of(mhc_params)))))
    patched_list: list[LogicalOpNode] = []
    for n in emitted:
        p_node = replace(n, execution=replace(n.execution, lowering=replace(n.execution.lowering, structure_subgraphs=(*n.execution.lowering.structure_subgraphs, group)), pointwise=pw if (pw := pw_by_id.get(n.op_id)) is not None else n.execution.pointwise, kernels=sink_k if n.op_id == s_pre.producer else n.execution.kernels))
        if n.op_id == v_fp32.producer and n.logical_inputs:
            in_spec = replace(n.logical_inputs[0], shape=(tokens, hc_dim), logical_bytes=_fe_common.tensor_bytes((tokens, hc_dim), n.logical_inputs[0].dtype))
            p_node = replace(
                p_node, logical_inputs=(in_spec,),
                execution=replace(p_node.execution, lowering=replace(p_node.execution.lowering, native_implementation=EMPTY_SLOT)),
            )
        patched_list.append(p_node)
    return tuple(patched_list), mixed_out, (s_post, s_comb)


def _emit_mhc_post(
    lctx: LayerBuildContext, branch_out: TensorValue, stream_in: TensorValue, sinkhorn_aux: tuple[TensorValue, TensorValue], *, block: Literal["attention", "ffn"],
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit the fusable mHC ``HcPost`` residual stream merge node."""
    rctx, plan = lctx.replica_ctx, lctx.plan
    tokens, hidden, hc = branch_out.layout.shape[0], rctx.model.hidden_size, plan.hc_mult
    cap, (s_post, s_comb) = _fe_common.build_capture_declaration(rctx.step, tokens, lctx.layer_idx), sinkhorn_aux
    b = LogicalGraphBuilder(prefix=lctx.prefix, layer_idx=lctx.layer_idx, role=rctx.role, stage=lctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent), )
    (merged,) = b.native_vector(((PortName("x"), branch_out), (PortName("residual"), stream_in), (PortName("post"), s_post), (PortName("comb"), s_comb)), family=_fe_common.make_op_family("mhc"), output_dtype=Slot.of(branch_out.dtype), native_call=_native_geom_call(branch_out.dtype, (tokens, hc * hidden)), name=f"{block}.hc_post", capture=cap, )
    (node,) = b.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx)
    group = StructureMembership(key=f"{lctx.prefix}.{block}.hc_post_group", role=Slot.of("hc_post"), block=Slot.of(block), member_ids=(NodeId(node.op_id),))
    binds = (PortBindingRecord(NodeId(stream_in.producer), PortName(str(stream_in.output))), PortBindingRecord(NodeId(s_post.producer), PortName("post")), PortBindingRecord(NodeId(s_comb.producer), PortName("comb")), )
    patched = replace(node, ports=replace(node.ports, input_bindings=Slot.of(binds)), execution=replace(node.execution, lowering=replace(node.execution.lowering, structure_subgraphs=(*node.execution.lowering.structure_subgraphs, group)), pointwise=OpPointwiseContract(hc_role=Slot.of("post_mix"), hc_mult=Slot.of(hc), hidden_size=Slot.of(hidden)), token_work=OpTokenWorkContract(tokens=Slot.of(tokens)), ), )
    return (patched,), merged


def _adapt_ffn_for_mhc(ffn_nodes: tuple[LogicalOpNode, ...], prefix: str, ffn_in: TensorValue, fallback_out: TensorValue) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Convert plain ``add_rmsnorm``/``ffn_residual_add`` seam to standalone ``rmsnorm`` for mHC."""
    norm2_id, add_id = f"{prefix}.norm2", f"{prefix}.ffn_residual_add"
    out: list[LogicalOpNode] = []
    branch_out = fallback_out
    for node in ffn_nodes:
        if node.op_id == norm2_id and node.semantic_kind == "add_rmsnorm":
            sem = node.semantics
            if sem.present and isinstance(sem.value, NormPointwiseSemantics):
                sem = Slot.of(replace(sem.value, op_kind="rmsnorm", residual_order="none"))
            node = replace(
                node, semantic_kind="rmsnorm",
                data_deps=(ffn_in.producer,) if ffn_in.producer else (),
                input_producers=((0, ffn_in.producer, str(ffn_in.output)),) if ffn_in.producer else (),
                logical_inputs=node.logical_inputs[:1], logical_outputs=node.logical_outputs[:1],
                ports=replace(node.ports, tensor_inputs=node.ports.tensor_inputs[:1], tensor_outputs=node.ports.tensor_outputs[:1], input_bindings=EMPTY_SLOT),
                semantics=sem,
            )
            out.append(node)
        elif node.op_id == add_id:
            if node.input_producers and node.logical_inputs:
                _, prod, port = node.input_producers[0]
                spec0 = node.logical_inputs[0]
                branch_out = TensorValue(producer=prod, dtype=spec0.dtype, layout=TensorLayout.contiguous(spec0.shape), output=port, layout_kind="ND")
        else:
            out.append(node)
    return tuple(out), branch_out


def _adapt_ffn_for_attn_res(
    ffn_nodes: tuple[LogicalOpNode, ...], prefix: str, ffn_attn_res: LogicalOpNode, fallback_out: TensorValue,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Replace local ``ffn.attn_res_fwd`` with chained state node and strip ``ffn_residual_add``."""
    ar_id, add_id = f"{prefix}.ffn.attn_res_fwd", f"{prefix}.ffn_residual_add"
    out: list[LogicalOpNode] = []
    replaced_ar = False
    branch_out = fallback_out
    for node in ffn_nodes:
        if node.op_id == ar_id:
            out.append(ffn_attn_res)
            replaced_ar = True
        elif node.op_id == add_id:
            if node.input_producers and node.logical_inputs:
                _, prod, port = node.input_producers[0]
                spec0 = node.logical_inputs[0]
                branch_out = TensorValue(producer=prod, dtype=spec0.dtype, layout=TensorLayout.contiguous(spec0.shape), output=port, layout_kind="ND")
        else:
            out.append(node)
    if not replaced_ar:
        out.insert(0, ffn_attn_res)
    return tuple(out), branch_out


def _emit_layer_engram_ops(
    lctx: LayerBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit non-PLE Engram lookup/gate/apply subgraph via ``catalog.engram.lower_engram_logical``."""
    rctx, plan = lctx.replica_ctx, lctx.plan
    if not (plan.engram and rctx.model.engram.present and not is_ple_engram(rctx.model.engram.value)):
        return (), hidden_in
    if not rctx.model.quant.present:
        raise ModelingError(f"engram_requires_model_quant:layer{lctx.layer_idx}")
    eff_runtime = (
        replace(rctx.bundle.case.runtime, engram_cpu_offload=True)
        if not rctx.bundle.case.runtime.engram_cpu_offload and rctx.model.engram.value.storage_mode == "device_bf16"
        else rctx.bundle.case.runtime
    )
    if eff_runtime.engram_cpu_offload and eff_runtime.stack_context.model_runner_v2 == Slot.of(False):
        eff_runtime = replace(
            eff_runtime,
            stack_context=replace(eff_runtime.stack_context, model_runner_v2=Slot.of(True)),
        )
    raw_nodes, last_id = lower_engram_logical(
        prefix=lctx.prefix, plan=plan, stage=lctx.stage, deps=hidden_in.producer,
        model=rctx.model, parallel=eff_runtime.parallel,
        quant=rctx.model.quant.value, mode=rctx.role, padded_tokens=hidden_in.layout.shape[0],
        views=rctx.views, runtime=eff_runtime,
    )
    cap_intent = Slot.of(rctx.capture_intent)
    view_redirect = {n.op_id: n.data_deps[0] for n in raw_nodes if n.semantic_kind == "view" and len(n.data_deps) == 1}
    tagged = tuple(
        replace(
            n,
            data_deps=tuple(r if (r := view_redirect.get(d)) is not None else d for d in n.data_deps),
            capture_intent=cap_intent if not n.capture_intent.present else n.capture_intent,
        )
        for n in raw_nodes if n.op_id not in view_redirect
    )
    explain.add_node(f"op:{last_id}", "logical_op", f"L{lctx.layer_idx} Engram lookup/apply")
    explain.link("policy:model_structure", f"op:{last_id}", "emits_engram")
    return tagged, TensorValue(producer=last_id, dtype=hidden_in.dtype, layout=hidden_in.layout, output="output", layout_kind="ND")


def _normalize_hc_exit_nodes(
    exit_ctx: ReplicaBuildContext, exit_nodes: tuple[LogicalOpNode, ...],
) -> tuple[LogicalOpNode, ...]:
    """Align learned mHC ``hc_head_mix`` operand order and TGR 5-node ``TextGatedResidual`` head."""
    by_id = {n.op_id: n for n in exit_nodes}
    mix = by_id.get("hc_head_mix")
    if (mix is not None and mix.execution.pointwise.hc_role == Slot.of("final_collapse_mix")
            and len(mix.data_deps) == 2 and len(mix.logical_inputs) == 2
            and mix.logical_inputs[0].dtype != DTypeCode.FP32 and mix.logical_inputs[1].dtype == DTypeCode.FP32):
        swapped_deps = (mix.data_deps[1], mix.data_deps[0])
        swapped_ins = (mix.logical_inputs[1], mix.logical_inputs[0])
        swapped_prods = (
            ((0, mix.input_producers[1][1], mix.input_producers[1][2]),
             (1, mix.input_producers[0][1], mix.input_producers[0][2]))
            if len(mix.input_producers) == 2 else mix.input_producers
        )
        binds = mix.ports.input_bindings
        if binds.present and len(binds.value) == 2:
            binds = Slot.of((binds.value[1], binds.value[0]))
        p_in = mix.ports.tensor_inputs
        if len(p_in) == 2:
            p_in = (p_in[1], p_in[0])
        new_mix = replace(
            mix, data_deps=swapped_deps, logical_inputs=swapped_ins, input_producers=swapped_prods,
            ports=replace(mix.ports, input_bindings=binds, tensor_inputs=p_in),
        )
        exit_nodes = tuple(new_mix if n.op_id == "hc_head_mix" else n for n in exit_nodes)
    h_norm, h_down, h_up, h_mix = (
        by_id.get("final.hc_head_norm"), by_id.get("final.hc_head_down"),
        by_id.get("final.hc_head_up"), by_id.get("final.hc_head_mix"),
    )
    if (h_norm is not None and h_down is not None and h_up is not None and h_mix is not None
            and "final.hc_head_silu" not in by_id and h_down.logical_outputs and h_norm.logical_outputs):
        hc_plans = [p for p in exit_ctx.model.layer_plans if p.hyper_connections and p.hc_lowrank > 0]
        hc_mult = max((p.hc_mult for p in hc_plans), default=1)
        tokens, lr = h_down.logical_outputs[0].shape[0], h_down.logical_outputs[0].shape[-1]
        hidden, dt = exit_ctx.model.hidden_size, h_down.logical_outputs[0].dtype
        cap = _fe_common.build_capture_declaration(exit_ctx.step, tokens, -1)
        sb = LogicalGraphBuilder(
            prefix="", layer_idx=-1, role=exit_ctx.role, stage=exit_ctx.stage,
            requests=exit_ctx.request_ids, replica=exit_ctx.replica, capture_intent=Slot.of(exit_ctx.capture_intent),
        )
        d_val = sb.input("x", (tokens, lr), dt, producer=NodeId(h_down.op_id), port=PortName(h_down.logical_outputs[0].name))
        sb.native_vector(
            ((PortName("x"), d_val),), family=_fe_common.make_op_family("activation"),
            output_dtype=Slot.of(dt), native_call=_native_geom_call(dt, (tokens, lr)),
            name="final.hc_head_silu", capture=cap,
        )
        (raw_silu,) = sb.emit_logical_nodes(stage=exit_ctx.stage, requests=exit_ctx.request_ids, layer_idx=-1)
        gate_id = h_mix.op_id
        group = StructureMembership(
            key="final.hc_pre", role=Slot.of("hc_pre"), block=Slot.of("head"),
            member_ids=(NodeId(h_norm.op_id), NodeId(h_down.op_id), NodeId(raw_silu.op_id), NodeId(h_up.op_id), NodeId(gate_id)),
        )
        norm_pw = OpPointwiseContract(
            norm_type=Slot.of("rmsnorm"), norm_eps=Slot.of(exit_ctx.model.norm_eps), norm_weight_offset=Slot.of(1.0),
            norm_has_weight=Slot.of(True), norm_has_bias=Slot.of(False), hidden_size=Slot.of(hidden),
            reduction_width=Slot.of(hidden), hc_mult=Slot.of(hc_mult),
        )
        out: list[LogicalOpNode] = []
        for n in exit_nodes:
            if n.op_id == h_norm.op_id:
                n_sem = Slot.of(replace(n.semantics.value, gamma_offset=1.0)) if (n.semantics.present and isinstance(n.semantics.value, NormPointwiseSemantics)) else n.semantics
                out.append(replace(
                    n, capture=cap, semantics=n_sem,
                    execution=replace(n.execution, pointwise=norm_pw, lowering=replace(n.execution.lowering, structure_subgraphs=(*n.execution.lowering.structure_subgraphs, group))),
                ))
            elif n.op_id == h_down.op_id:
                out.append(replace(
                    n, capture=cap,
                    execution=replace(n.execution, pointwise=OpPointwiseContract(hc_role=Slot.of("lowrank_head_down")), lowering=replace(n.execution.lowering, structure_subgraphs=(*n.execution.lowering.structure_subgraphs, group))),
                ))
                out.append(replace(
                    raw_silu,
                    execution=replace(raw_silu.execution, pointwise=OpPointwiseContract(hc_role=Slot.of("lowrank_silu")), lowering=replace(raw_silu.execution.lowering, structure_subgraphs=(*raw_silu.execution.lowering.structure_subgraphs, group))),
                ))
            elif n.op_id == h_up.op_id:
                up_binds = n.ports.input_bindings
                if up_binds.present:
                    up_binds = Slot.of(tuple(PortBindingRecord(NodeId(raw_silu.op_id), PortName("output")) if b.producer.value == h_down.op_id else b for b in up_binds.value))
                up_p_in = tuple(replace(g, producer=Slot.of(NodeId(raw_silu.op_id)), producer_port=Slot.of(PortName("output"))) if g.producer.present and g.producer.value.value == h_down.op_id else g for g in n.ports.tensor_inputs)
                out.append(replace(
                    n, capture=cap, data_deps=(raw_silu.op_id,),
                    input_producers=((0, raw_silu.op_id, "output"),),
                    ports=replace(n.ports, input_bindings=up_binds, tensor_inputs=up_p_in),
                    execution=replace(n.execution, pointwise=OpPointwiseContract(hc_role=Slot.of("lowrank_head_up")), lowering=replace(n.execution.lowering, structure_subgraphs=(*n.execution.lowering.structure_subgraphs, group))),
                ))
            elif n.op_id == h_mix.op_id:
                out.append(replace(
                    n, op_id=gate_id, capture=cap,
                    execution=replace(n.execution, pointwise=OpPointwiseContract(hc_role=Slot.of("gate_mix"), hc_mult=Slot.of(hc_mult), hidden_size=Slot.of(hidden)), lowering=replace(n.execution.lowering, structure_subgraphs=(*n.execution.lowering.structure_subgraphs, group))),
                ))
            else:
                if h_mix.op_id in n.data_deps or h_mix.op_id in n.control_deps or any(p == h_mix.op_id for _, p, _ in n.input_producers):
                    n_binds = n.ports.input_bindings
                    if n_binds.present:
                        n_binds = Slot.of(tuple(replace(b, producer=NodeId(gate_id)) if b.producer.value == h_mix.op_id else b for b in n_binds.value))
                    n_p_in = tuple(replace(g, producer=Slot.of(NodeId(gate_id))) if g.producer.present and g.producer.value.value == h_mix.op_id else g for g in n.ports.tensor_inputs)
                    n = replace(
                        n,
                        data_deps=tuple(gate_id if d == h_mix.op_id else d for d in n.data_deps),
                        control_deps=tuple(gate_id if d == h_mix.op_id else d for d in n.control_deps),
                        input_producers=tuple((i, gate_id, pn) if p == h_mix.op_id else (i, p, pn) for i, p, pn in n.input_producers),
                        ports=replace(n.ports, input_bindings=n_binds, tensor_inputs=n_p_in),
                    )
                out.append(n)
        exit_nodes = tuple(out)
    return exit_nodes


def _ensure_draft_gqa_indexer_planes(
    draft_nodes: tuple[LogicalOpNode, ...], draft: DraftSpec | None,
) -> tuple[LogicalOpNode, ...]:
    """Attach missing ``dsa_index`` / ``conv`` state obligation planes on indexed GQA draft layers."""
    if draft is None or not draft_nodes:
        return draft_nodes
    req_planes: dict[int, tuple[StateObligationPlane, ...]] = {}
    for p in draft.layer_plans:
        if p.attention != "mla" and p.indexer and p.owns_index_k:
            req_planes[p.index] = ("dsa_index", "conv") if (p.index_kpool > 1 and p.index_kpool_compress) else ("dsa_index",)
    if not req_planes:
        return draft_nodes
    existing: set[tuple[str, int, str]] = set()
    for n in draft_nodes:
        if n.role == "draft":
            cid = n.op_id.partition(".")[0]
            for pl in n.logical_attrs.state_obligation_planes:
                existing.add((cid, n.layer_idx, pl))
    out: list[LogicalOpNode] = []
    for n in draft_nodes:
        if n.role == "draft" and n.semantic_kind == "cache_store" and n.layer_idx in req_planes:
            cid = n.op_id.partition(".")[0]
            missing = tuple(pl for pl in req_planes[n.layer_idx] if (cid, n.layer_idx, pl) not in existing)
            if missing:
                merged = (*n.logical_attrs.state_obligation_planes, *missing)
                n = replace(n, logical_attrs=replace(n.logical_attrs, state_obligation_planes=merged))
                for pl in missing:
                    existing.add((cid, n.layer_idx, pl))
        out.append(n)
    return tuple(out)


def _strip_placeholder_final_attn_res(exit_nodes: tuple[LogicalOpNode, ...], replacement: TensorValue) -> tuple[LogicalOpNode, ...]:
    """Strip placeholder ``final.attn_res_fwd`` emitted by ``step_boundary`` and rewire ``final_norm``."""
    out: list[LogicalOpNode] = []
    for node in exit_nodes:
        if node.op_id == "final.attn_res_fwd":
            continue
        if "final.attn_res_fwd" in node.data_deps or any(p == "final.attn_res_fwd" for _, p, _ in node.input_producers):
            new_port = str(replacement.output)
            deps = tuple(replacement.producer if d == "final.attn_res_fwd" else d for d in node.data_deps)
            prods = tuple((i, replacement.producer, new_port) if p == "final.attn_res_fwd" else (i, p, pn) for i, p, pn in node.input_producers)
            ins = tuple(replace(s, name=new_port) if any(p == "final.attn_res_fwd" and i == idx for i, p, _ in node.input_producers) else s for idx, s in enumerate(node.logical_inputs))
            node = replace(node, data_deps=deps, input_producers=prods, logical_inputs=ins)
        out.append(node)
    return tuple(out)


def _emit_mhc_mean_collapse(rctx: ReplicaBuildContext, hidden: TensorValue, hc_mult: int) -> tuple[LogicalOpNode, TensorValue]:
    tokens, width = hidden.layout.shape[0], rctx.model.hidden_size
    cap = _fe_common.build_capture_declaration(rctx.step, tokens, -1)
    b = LogicalGraphBuilder(prefix="", layer_idx=-1, role=rctx.role, stage=rctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent), )
    (collapsed,) = b.native_vector(((PortName("x"), hidden),), family=_fe_common.make_op_family("mhc"), output_dtype=Slot.of(hidden.dtype), native_call=_native_geom_call(hidden.dtype, (tokens, width)), name="hc_head_mean", capture=cap, )
    (node,) = b.emit_logical_nodes(stage=rctx.stage, requests=rctx.request_ids, layer_idx=-1)
    return replace(node, execution=replace(node.execution, pointwise=OpPointwiseContract(hc_mult=Slot.of(hc_mult)))), collapsed


_ITER_PRECISION_BY_DTYPE: Mapping[DTypeCode, ComputePrecision] = {
    DTypeCode.BF16: "bf16", DTypeCode.FP16: "fp16", DTypeCode.FP32: "fp32",
    DTypeCode.INT8: "int8", DTypeCode.INT4: "int4", DTypeCode.FP8_E4M3: "fp8_e4m3",
    DTypeCode.FP8_E5M2: "fp8_e5m2", DTypeCode.FP4_E2M1: "fp4_e2m1",
}


def _attach_iteration_resource_work(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    out: list[LogicalOpNode] = []
    for node in nodes:
        if node.semantic_kind in {"barrier", "event", "view"} or node.execution.lowering.resource_work.present:
            out.append(node)
            continue
        rb = float(sum(t.logical_bytes for t in node.logical_inputs))
        wb = float(sum(t.logical_bytes for t in node.logical_outputs))
        if node.semantic_kind in {"allreduce", "allgather", "reduce_scatter", "alltoall", "p2p", "transport"}:
            rw = ResourceWorkTerms(hccl_bytes=float(node.sharding.wire_bytes.value_or(max(rb, wb, 1.0))), hbm_read_bytes=rb, hbm_write_bytes=wb)
        elif node.semantic_kind in {"gemm", "grouped_gemm", "batched_gemm", "logits"} and node.logical_inputs and node.logical_outputs and node.logical_inputs[0].shape and node.logical_outputs[0].shape:
            m, k, n = max(1, prod(node.logical_inputs[0].shape[:-1])), max(1, node.logical_inputs[0].shape[-1]), max(1, node.logical_outputs[0].shape[-1])
            dt = node.logical_outputs[0].dtype
            if dt not in _ITER_PRECISION_BY_DTYPE:
                raise ModelingError(f"unsupported_iteration_gemm_dtype:{node.op_id}:{dt.value}")
            prec: ComputePrecision = _ITER_PRECISION_BY_DTYPE[dt]
            w_bytes = max(rb, float(k * n * 2))
            rw = ResourceWorkTerms(aic_flops=((prec, float(2 * m * n * k)),), mte2_aic_bytes=w_bytes, mte3_bytes=wb, hbm_read_bytes=w_bytes, hbm_write_bytes=wb)
        else:
            elems = float(max(1, sum(prod(t.shape) for t in node.logical_outputs if t.shape)))
            rw = ResourceWorkTerms(aiv_ops=elems, mte2_aiv_bytes=max(rb, 1.0), mte3_bytes=max(wb, 1.0), hbm_read_bytes=max(rb, 1.0), hbm_write_bytes=max(wb, 1.0))
        out.append(replace(node, execution=replace(node.execution, lowering=replace(node.execution.lowering, resource_work=Slot.of(rw)))))
    return tuple(out)


def _shard_deferred_sp_residual(
    lctx: LayerBuildContext, residual_in: TensorValue, target_rows: int,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Narrow unsharded deferred-SP residual to ``target_rows`` when entering the first SP MoE layer."""
    if not (len(residual_in.layout.shape) == 2 and residual_in.layout.shape[0] > target_rows):
        return (), residual_in
    rctx = lctx.replica_ctx
    vb = LogicalGraphBuilder(
        prefix=lctx.prefix, layer_idx=lctx.layer_idx, role=rctx.role, stage=lctx.stage,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )
    sharded = vb.materialize_view(vb.narrow(residual_in, axis=0, start=0, length=target_rows), name="sp_deferred_residual_shard")
    return vb.emit_logical_nodes(stage=lctx.stage, requests=rctx.request_ids, layer_idx=lctx.layer_idx), sharded


def _build_replica_graph(
    step: ResolvedStep, bridge: RuntimeBridgeBundle, replica: int, views: tuple[RequestView, ...], *, kv_pool_num_blocks: int, capture_intent: CaptureIntentSpec,
    explain: ExplainAccumulator, capsules: CapsuleDispatchRegistry, scope: Literal["body", "model"] = "model",
) -> tuple[LogicalOpNode, ...]:
    """[Cohesive-Pipeline] Build one DP replica's SSA logical graph across entry, layers, exit, and draft."""
    rctx = _make_replica_context(step, bridge, replica, views, kv_pool_num_blocks=kv_pool_num_blocks, capture_intent=capture_intent, )
    if step.phase == "denoise":
        return build_denoise_replica_graph(rctx, explain)
    nodes: list[LogicalOpNode] = []
    if scope == "body":
        embed_nodes: tuple[LogicalOpNode, ...] = ()
        hidden = TensorValue(
            producer="analysis_input", dtype=rctx.act_dtype,
            layout=TensorLayout.contiguous((rctx.active_tokens, rctx.model.hidden_size)),
            output="activation", layout_kind="ND",
        )
    else:
        embed_nodes, hidden = emit_vocab_embedding(rctx, explain)
        nodes.extend(embed_nodes)
    spmd = capsules.spmd
    spmd_plan = spmd.plan_spmd_sharding(step) if spmd is not None else None
    use_flashcomm1_sp = spmd is not None and spmd_plan is not None and spmd_plan.tp_comm_mode == "flashcomm1_sp"
    superkernel_on = bool(
        (is_set(rctx.scenario.spec.opt.enable_super_kernel) and rctx.scenario.spec.opt.enable_super_kernel)
        or (is_set(rctx.scenario.spec.opt.npugraph_ex) and rctx.scenario.spec.opt.npugraph_ex)
        or rctx.bundle.case.runtime.enable_npugraph_ex
    )
    if superkernel_on and spmd_plan is not None and spmd_plan.deferred_sp_layer > 0:
        spmd_plan = replace(spmd_plan, deferred_sp_layer=0)
    sp_policy = SequenceParallelPolicy.for_ffn_layers(use_flashcomm1_sp, ((p.ffn, p.hc_mult) for p in rctx.model.layer_plans))
    if use_flashcomm1_sp and spmd is not None:
        sc_nodes, hidden = spmd.emit_spmd_entry_scatter(rctx, hidden, prefix="entry", plan=spmd_plan, explain=explain)
        if scope == "body" and len(sc_nodes) == 1 and sc_nodes[0].op_id == "entry.sp_entry_scatter" and not sc_nodes[0].ports.materialized.value_or(False):
            sc0_raw = sc_nodes[0]
            sc0 = replace(
                sc0_raw,
                op_id="sp_shard",
                ports=replace(
                    sc0_raw.ports,
                    alias_of=Slot.of(NodeId("analysis_input")),
                    materialization=Slot.of("view"),
                    input_bindings=Slot.of((PortBindingRecord(NodeId("analysis_input"), PortName("output")),)),
                    source_layout=EMPTY_SLOT,
                    output_layout=EMPTY_SLOT,
                    tensor_inputs=(),
                    tensor_outputs=(),
                    affine_realizations=(),
                ),
            )
            sc_nodes = (sc0,)
            hidden = replace(hidden, producer="sp_shard")
        nodes.extend(sc_nodes)
    has_attn_res = any(p.residual_block_size > 0 for p in rctx.model.layer_plans)
    attn_res_state = (
        capsules.norm_residual.AttnResState.start(rctx, hidden)
        if has_attn_res and capsules.norm_residual is not None else None
    )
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
        residual_in = hidden
        attn_in = hidden
        attn_hc_aux: tuple[TensorValue, TensorValue] | None = None
        attn_tgr_down: TensorValue | None = None
        if is_mhc:
            hc_pre_nodes, attn_in, attn_hc_aux = _emit_mhc_pre(lctx, hidden, block="attention")
            nodes.extend(hc_pre_nodes)
        if is_tgr and capsules.norm_residual is not None:
            ar_nodes, attn_in = capsules.norm_residual.build_pre_norm_ops(lctx, hidden, explain, role="attention")
            nodes.extend(ar_nodes)
            exp_id = f"{lctx.prefix}.attention.hc_stream_expand"
            if any(n.op_id == exp_id for n in ar_nodes):
                residual_in = TensorValue(producer=exp_id, dtype=residual_in.dtype, layout=TensorLayout.contiguous((residual_in.layout.shape[0], plan.hc_mult * rctx.model.hidden_size)), output="output", layout_kind="ND")
            down_id = f"{lctx.prefix}.attention.hc_down_inject"
            down_node = next((n for n in ar_nodes if n.op_id == down_id and n.logical_outputs), None)
            if down_node is not None:
                d_spec = down_node.logical_outputs[0]
                attn_tgr_down = TensorValue(producer=down_id, dtype=d_spec.dtype, layout=TensorLayout.contiguous(d_spec.shape), output=d_spec.name, layout_kind="ND")
        if attn_res_state is not None and plan.residual_block_size > 0:
            ar_node, attn_in = attn_res_state.prepare(lctx, explain)
            nodes.append(ar_node)
        sp_pre_nodes: tuple[LogicalOpNode, ...] = ()
        emitted_sp_pre: tuple[LogicalOpNode, ...] = ()
        sp_sharded_in = attn_in
        if use_flashcomm1_sp and spmd is not None:
            sp_pre_nodes, attn_in = spmd.emit_spmd_pre_attn(lctx, attn_in, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
            if is_mhc or is_tgr or attn_res_state is not None:
                nodes.extend(sp_pre_nodes)
                emitted_sp_pre = sp_pre_nodes
                sp_pre_nodes = ()
        if plan.attention == "mla":
            attn_nodes, attn_out = build_mla_attention_layer(lctx, attn_in, explain)
        elif plan.attention in {"gdn", "kda", "mamba"}:
            attn_nodes, attn_out = build_linear_attention_layer(lctx, attn_in, explain)
        else:
            attn_nodes, attn_out = build_gqa_attention_layer(lctx, attn_in, explain)
        if attn_res_state is not None and plan.residual_block_size > 0:
            attn_nodes = _strip_redundant_attn_res_norm1(lctx, attn_nodes, attn_in, pre_nodes=emitted_sp_pre)
        if sp_pre_nodes:
            hoisted = _hoist_sp_pre_attn_norm(lctx, sp_pre_nodes, attn_nodes, sharded_in=sp_sharded_in)
            if hoisted is not None:
                nodes.extend(hoisted[0])
                attn_nodes = hoisted[1]
            else:
                nodes.extend(sp_pre_nodes)
        if use_flashcomm1_sp and spmd is not None:
            pa_nodes, pa_out = spmd.emit_spmd_post_attn(lctx, attn_out, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
            attn_nodes, attn_out = _replace_allreduce_with_sp(attn_nodes, f"{lctx.prefix}.attn_allreduce", pa_nodes, pa_out, fallback_out=attn_out, )
        nodes.extend(attn_nodes)
        if is_tgr and capsules.norm_residual is not None:
            tp_nodes, residual_in = capsules.norm_residual.build_post_norm_residual_ops(lctx, residual_in, attn_out, explain, role="attention", aux_handle=attn_tgr_down)
            nodes.extend(tp_nodes)
        if is_mhc and attn_hc_aux is not None:
            hp_nodes, after_attn = _emit_mhc_post(lctx, attn_out, residual_in, attn_hc_aux, block="attention")
            nodes.extend(hp_nodes)
            eng_nodes, after_attn = _emit_layer_engram_ops(lctx, after_attn, explain)
            nodes.extend(eng_nodes)
            fpre_nodes, ffn_in, ffn_hc_aux = _emit_mhc_pre(lctx, after_attn, block="ffn")
            nodes.extend(fpre_nodes)
            local_toks = ffn_in.layout.shape[0]
            if use_flashcomm1_sp and plan.num_experts == 0 and sp_policy.replicated_sp_dense_ffn:
                rep_scen = replace(rctx.scenario, parallel=replace(rctx.scenario.parallel, tp=1))
                ffn_lctx = replace(lctx, replica_ctx=replace(rctx, scenario=rep_scen, active_tokens=local_toks))
                ffn_nodes, ffn_out = build_ffn_layer(ffn_lctx, ffn_in, ffn_in, explain)
            elif use_flashcomm1_sp and plan.num_experts > 0:
                ffn_lctx = replace(lctx, replica_ctx=replace(rctx, active_tokens=local_toks))
                ffn_nodes, ffn_out = build_ffn_layer(ffn_lctx, ffn_in, ffn_in, explain)
            elif use_flashcomm1_sp and spmd is not None:
                pf_nodes, ffn_g = spmd.emit_spmd_pre_ffn(lctx, ffn_in, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
                nodes.extend(pf_nodes)
                ffn_nodes, ffn_out = build_ffn_layer(lctx, ffn_g, ffn_g, explain)
                sf_nodes, sf_out = spmd.emit_spmd_post_ffn(lctx, ffn_out, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
                ffn_nodes, ffn_out = _replace_allreduce_with_sp(ffn_nodes, f"{lctx.prefix}.ffn_allreduce", sf_nodes, sf_out, fallback_out=ffn_out, sharded_residual=ffn_in)
                ffn_in = ffn_g
            else:
                ffn_nodes, ffn_out = build_ffn_layer(lctx, ffn_in, ffn_in, explain)
            ffn_nodes, ffn_branch = _adapt_ffn_for_mhc(ffn_nodes, lctx.prefix, ffn_in, ffn_out)
            nodes.extend(ffn_nodes)
            fpost_nodes, hidden = _emit_mhc_post(lctx, ffn_branch, after_attn, ffn_hc_aux, block="ffn")
            nodes.extend(fpost_nodes)
        elif attn_res_state is not None and plan.residual_block_size > 0:
            ffn_ar_node, ffn_ar_out = attn_res_state.attention_added(lctx, attn_out, explain)
            if use_flashcomm1_sp and spmd is not None and plan.num_experts > 0:
                sp_rctx = replace(rctx, active_tokens=ffn_ar_out.layout.shape[0])
                ffn_nodes, ffn_out = build_ffn_layer(replace(lctx, replica_ctx=sp_rctx), attn_out, ffn_ar_out, explain)
                ffn_nodes, ffn_branch = _adapt_ffn_for_attn_res(ffn_nodes, lctx.prefix, ffn_ar_node, ffn_out)
            elif use_flashcomm1_sp and spmd is not None:
                nodes.append(ffn_ar_node)
                pf_nodes, ffn_g = spmd.emit_spmd_pre_ffn(lctx, ffn_ar_out, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
                nodes.extend(pf_nodes)
                ffn_lctx = replace(lctx, replica_ctx=replace(rctx, active_tokens=ffn_g.layout.shape[0]))
                ffn_nodes, ffn_out = build_ffn_layer(ffn_lctx, ffn_g, ffn_g, explain)
                ffn_nodes = tuple(n for n in ffn_nodes if n.op_id != f"{lctx.prefix}.ffn.attn_res_fwd")
                ffn_nodes = tuple(
                    replace(n, data_deps=tuple(ffn_g.producer if d == f"{lctx.prefix}.ffn.attn_res_fwd" else d for d in n.data_deps),
                            input_producers=tuple((i, ffn_g.producer, str(ffn_g.output)) if p == f"{lctx.prefix}.ffn.attn_res_fwd" else (i, p, pn) for i, p, pn in n.input_producers),
                            logical_inputs=tuple(replace(s, name=str(ffn_g.output)) if any(p == f"{lctx.prefix}.ffn.attn_res_fwd" and i == idx for i, p, _ in n.input_producers) else s for idx, s in enumerate(n.logical_inputs)))
                    if f"{lctx.prefix}.ffn.attn_res_fwd" in n.data_deps else n for n in ffn_nodes
                )
                sf_nodes, sf_out = spmd.emit_spmd_post_ffn(lctx, ffn_out, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
                ffn_nodes, ffn_out = _replace_allreduce_with_sp(ffn_nodes, f"{lctx.prefix}.ffn_allreduce", sf_nodes, sf_out, fallback_out=ffn_out, sharded_residual=ffn_ar_out)
                add_id = f"{lctx.prefix}.ffn_residual_add"
                ffn_branch = sf_out
                kept_ffn: list[LogicalOpNode] = []
                for n in ffn_nodes:
                    if n.op_id == add_id:
                        if n.input_producers and n.logical_inputs:
                            _, prod, port = n.input_producers[0]
                            spec0 = n.logical_inputs[0]
                            ffn_branch = TensorValue(producer=prod, dtype=spec0.dtype, layout=TensorLayout.contiguous(spec0.shape), output=port, layout_kind="ND")
                    else:
                        kept_ffn.append(n)
                ffn_nodes = tuple(kept_ffn)
            else:
                ffn_nodes, ffn_out = build_ffn_layer(lctx, attn_out, ffn_ar_out, explain)
                ffn_nodes, ffn_branch = _adapt_ffn_for_attn_res(ffn_nodes, lctx.prefix, ffn_ar_node, ffn_out)
            nodes.extend(ffn_nodes)
            attn_res_state.defer_mlp(ffn_branch)
            hidden = ffn_branch
        elif use_flashcomm1_sp and spmd is not None and plan.num_experts > 0:
            eng_nodes, residual_in = _emit_layer_engram_ops(lctx, residual_in, explain)
            nodes.extend(eng_nodes)
            sh_nodes, residual_in = _shard_deferred_sp_residual(lctx, residual_in, attn_out.layout.shape[0])
            nodes.extend(sh_nodes)
            sp_rctx = replace(rctx, active_tokens=attn_out.layout.shape[0])
            ffn_nodes, hidden = build_ffn_layer(replace(lctx, replica_ctx=sp_rctx), attn_out, residual_in, explain)
            if superkernel_on:
                ffn_nodes = _align_superkernel_moe_entry(lctx, ffn_nodes)
            if capsules.norm_residual is not None:
                ffn_nodes = adapt_parallel_dense_moe_norms(lctx, ffn_nodes, explain)
            nodes.extend(ffn_nodes)
        elif use_flashcomm1_sp and spmd is not None:
            eng_nodes, residual_in = _emit_layer_engram_ops(lctx, residual_in, explain)
            nodes.extend(eng_nodes)
            pf_nodes, ffn_attn = spmd.emit_spmd_pre_ffn(lctx, attn_out, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
            ffn_nodes, ffn_out = build_ffn_layer(lctx, ffn_attn, attn_in, explain)
            sf_nodes, sf_out = spmd.emit_spmd_post_ffn(lctx, ffn_out, layer_idx=layer_idx, prefix=lctx.prefix, plan=spmd_plan, explain=explain)
            ffn_nodes, hidden = _replace_allreduce_with_sp(ffn_nodes, f"{lctx.prefix}.ffn_allreduce", sf_nodes, sf_out, fallback_out=ffn_out, sharded_residual=residual_in, )
            if superkernel_on:
                hoisted_ffn = _hoist_sp_pre_ffn_norm(lctx, pf_nodes, ffn_nodes, sharded_attn=attn_out, sharded_residual=residual_in)
                if hoisted_ffn is not None:
                    nodes.extend(hoisted_ffn[0])
                    ffn_nodes = hoisted_ffn[1]
                else:
                    nodes.extend(pf_nodes)
            else:
                nodes.extend(pf_nodes)
            if capsules.norm_residual is not None:
                ffn_nodes = adapt_parallel_dense_moe_norms(lctx, ffn_nodes, explain)
            nodes.extend(ffn_nodes)
        else:
            eng_nodes, residual_in = _emit_layer_engram_ops(lctx, residual_in, explain)
            nodes.extend(eng_nodes)
            ffn_nodes, hidden = build_ffn_layer(lctx, attn_out, residual_in, explain)
            if capsules.norm_residual is not None:
                ffn_nodes = adapt_parallel_dense_moe_norms(lctx, ffn_nodes, explain)
            nodes.extend(ffn_nodes)
    exit_ctx = replace(rctx, stage=prev_stage) if prev_stage != rctx.stage else rctx
    if scope != "body":
        hc_plans = [p for p in rctx.model.layer_plans if p.hyper_connections and p.hc_mult > 1]
        hc_mean_mult = next((p.hc_mult for p in hc_plans if p.hc_lowrank == 0 and p.hc_final_collapse == "mean"), 0)
        hc_needs_full_stream = any(p.hc_lowrank > 0 or (p.hc_final_collapse or "learned").strip().lower() == "learned" for p in hc_plans)
        if hc_mean_mult > 1:
            mean_node, hidden = _emit_mhc_mean_collapse(exit_ctx, hidden, hc_mean_mult)
            nodes.append(mean_node)
        elif not hc_needs_full_stream and hidden.layout.shape[-1] != rctx.model.hidden_size:
            hc_view_b = LogicalGraphBuilder(prefix=f"s{exit_ctx.stage}.hc_exit", layer_idx=max(0, len(rctx.model.layer_plans) - 1), role=exit_ctx.role, stage=exit_ctx.stage, requests=exit_ctx.request_ids, replica=exit_ctx.replica, capture_intent=Slot.of(exit_ctx.capture_intent))
            (hidden,) = hc_view_b.native_vector(((PortName("x"), hidden),), family=_fe_common.make_op_family("copy"), output_dtype=Slot.of(hidden.dtype), native_call=_native_geom_call(hidden.dtype, (hidden.layout.shape[0], rctx.model.hidden_size)), name="hc_stream0")
            nodes.extend(hc_view_b.emit_logical_nodes(stage=exit_ctx.stage, requests=exit_ctx.request_ids, layer_idx=max(0, len(rctx.model.layer_plans) - 1)))
        if attn_res_state is not None:
            final_ar_node, hidden = attn_res_state.final(exit_ctx, explain)
            nodes.append(final_ar_node)
    if use_flashcomm1_sp and spmd is not None:
        cl_nodes, hidden = spmd.emit_spmd_close_sp(exit_ctx, hidden, prefix="exit", plan=spmd_plan, explain=explain)
        nodes.extend(cl_nodes)
        if cl_nodes and cl_nodes[-1].logical_outputs and cl_nodes[-1].logical_outputs[0].shape != hidden.layout.shape:
            hidden = replace(hidden, layout=TensorLayout.contiguous(cl_nodes[-1].logical_outputs[0].shape))
    if scope != "body":
        logits_out = emit_logits_and_sampling_exit(exit_ctx, hidden, explain)
        exit_nodes = _strip_placeholder_final_attn_res(logits_out.nodes, hidden) if attn_res_state is not None else logits_out.nodes
        exit_nodes = _normalize_hc_exit_nodes(exit_ctx, exit_nodes)
        nodes.extend(exit_nodes)
        verify_step_boundary_ownership((*embed_nodes, *exit_nodes))
        resolved_draft = resolve_effective_draft_spec(exit_ctx)
        draft_nodes = _ensure_draft_gqa_indexer_planes(
            emit_speculative_accept_and_draft(exit_ctx, logits_out.logits, explain), resolved_draft,
        )
        nodes.extend(draft_nodes)
    out_nodes: tuple[LogicalOpNode, ...] = _canonicalize_router_gemms(tuple(nodes))
    if capsules.norm_residual is not None:
        out_nodes = capsules.norm_residual.canonicalize_norm_residual_graph(
            out_nodes, model=rctx.model, arch_family=rctx.scenario.hardware.arch_family,
            static_quant_roles=_extract_static_act_quant_roles(bridge),
            allow_norm_quant_fusion=bridge.case.runtime.enable_torch_compile and not bridge.case.runtime.stack_context.raw_eager,
        )
    if rctx.scenario.hardware.arch_family == "A5":
        out_nodes = _fe_common.expand_a5_clipped_swiglu(out_nodes)
    if scope == "body":
        out_nodes = tuple(
            replace(n, input_producers=tuple(ip for ip in n.input_producers if ip[1] != "analysis_input"))
            if any(ip[1] == "analysis_input" for ip in n.input_producers) else n
            for n in out_nodes
        )
        if out_nodes:
            out_nodes = (*out_nodes[:-1], replace(out_nodes[-1], is_component_exit=True))
    return out_nodes


def _align_explicit_float_bridge(step: ResolvedStep, bridge: RuntimeBridgeBundle) -> RuntimeBridgeBundle:
    """Keep explicit float precision & SuperKernel option overrides aligned with backend contracts."""
    opt, q, model = step.scenario.spec.opt, step.scenario.quant, bridge.case.model
    if is_set(opt.enable_super_kernel):
        req_mech = bridge.scenario_contract.stack_options.requested_mechanisms
        if not any(k == "enable_super_kernel" for k, _ in req_mech):
            new_opts = replace(
                bridge.scenario_contract.stack_options,
                requested_mechanisms=(*req_mech, ("enable_super_kernel", bool(opt.enable_super_kernel))),
            )
            bridge = replace(bridge, scenario_contract=replace(bridge.scenario_contract, stack_options=new_opts))
        if (
            bool(opt.enable_super_kernel) and is_set(opt.npugraph_ex) and bool(opt.npugraph_ex)
            and step.capture_mode != "eager" and not bridge.case.runtime.enable_npugraph_ex
        ):
            bridge = replace(
                bridge, case=replace(bridge.case, runtime=replace(bridge.case.runtime, enable_npugraph_ex=True)),
            )
    if not (is_set(opt.quant) and q.quant_method.strip().lower() in {"fp16", "float16", "bf16", "bfloat16"} and model.quant.present):
        return bridge
    mq = model.quant.value
    kv_dt = q.kv_cache_dtype if (not is_set(opt.kv_cache_dtype) and mq.kv_dtype.strip().lower() in {"bf16", "bfloat16", "fp16", "float16"}) else mq.kv_dtype
    if mq.native_format == q.activation_dtype and mq.kv_dtype == kv_dt:
        return bridge
    new_model = replace(model, quant=Slot.of(replace(mq, native_format=q.activation_dtype, kv_dtype=kv_dt)), kv_dtype=kv_dt)
    return replace(bridge, case=replace(bridge.case, model=new_model))


def build_logical_graph(step: ResolvedStep, *, kv_pool_num_blocks: int | None = None, iteration_plans: Mapping[int, IterationPlan] | None = None, scope: Literal["body", "model"] = "model") -> FrontendBuildResult:
    """Build pure clean-sheet SSA logical graph + detached explain trace (no self-certification)."""
    bridge = _align_explicit_float_bridge(step, bridge_step_to_runtime(step))
    _validate_scoped_tp_contract(step, bridge.case.model)
    capsules = resolve_capsule_registry()
    if (step.phase == "denoise" and capsules.diffusion is not None and bridge.case.model.lowering_hints.dit_config.present and iteration_plans is None ):
        return capsules.diffusion.build_diffusion_graph(step, bridge)
    if iteration_plans is not None:
        views_by_replica: Mapping[int, tuple[RequestView, ...]] = {
            replica: plan.requests for replica, plan in sorted(iteration_plans.items()) if plan.requests
        }
        bridge = replace(bridge, request_views=views_by_replica, request=replace(bridge.request, requests=tuple(v for vs in views_by_replica.values() for v in vs), requests_by_replica=tuple(sorted(views_by_replica.items())), sequences=sum(len(vs) for vs in views_by_replica.values()), ), )
    else:
        views_by_replica = bridge.request_views
        if step.scenario.parallel.dp > 1 and any(not vs for vs in views_by_replica.values()):
            tmpl = next((v for vs in views_by_replica.values() for v in vs), None)
            if tmpl is not None:
                filled: dict[int, tuple[RequestView, ...]] = {
                    rep: vs if vs else (replace(tmpl, request_id=f"pad_r{rep}", q_len=1, context=max(1, tmpl.context), padding=True, samples=False),)
                    for rep, vs in sorted(views_by_replica.items())
                }
                views_by_replica = filled
                bridge = replace(
                    bridge, request_views=views_by_replica,
                    request=replace(
                        bridge.request,
                        requests=tuple(v for vs in views_by_replica.values() for v in vs),
                        requests_by_replica=tuple(sorted(views_by_replica.items())),
                        sequences=tuple(len(vs) for _, vs in sorted(views_by_replica.items())),
                    ),
                )
    capture_intent = _fe_common.build_step_capture_intent(step)
    all_views = tuple(v for vs in views_by_replica.values() for v in vs if not v.padding)
    all_seq_lens = tuple(_effective_query_len(v, step) + v.context for v in all_views)
    pool_blocks = (kv_pool_num_blocks if kv_pool_num_blocks is not None else _fe_common.default_kv_pool_num_blocks(step.scenario, all_seq_lens, step.allocator_block_size) )
    if pool_blocks < 1:
        raise ModelingError(f"kv_pool_num_blocks_must_be_positive:{pool_blocks}")
    folding = plan_layer_group_folding(bridge.case.model, step.scenario.parallel.pp_layer_partition)
    explain = ExplainAccumulator()
    _seed_spec_and_policy_explain(step, explain, folding=folding, capsules=capsules)
    ranked_nodes: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
    resolved_draft_slot: Slot[DraftSpec] = EMPTY_SLOT
    for replica, views in sorted(views_by_replica.items()):
        if not views:
            continue
        if not resolved_draft_slot.present:
            probe_ctx = _make_replica_context(step, bridge, replica, views, kv_pool_num_blocks=pool_blocks, capture_intent=capture_intent)
            if (eff_draft := resolve_effective_draft_spec(probe_ctx)) is not None:
                resolved_draft_slot = Slot.of(eff_draft)
        nodes = _build_replica_graph(step, bridge, replica, views, kv_pool_num_blocks=pool_blocks, capture_intent=capture_intent, explain=explain, capsules=capsules, scope=scope, )
        ranked_nodes.append((replica, nodes))
    iter_tuple = tuple(sorted(iteration_plans.items())) if iteration_plans is not None else ()
    return FrontendBuildResult(step=step, bridge=bridge, nodes_by_rank=tuple(ranked_nodes), explain_trace=explain.freeze(), capture_intent=capture_intent, kv_pool_num_blocks=pool_blocks, layer_group_schedule=folding, iteration_plans=iter_tuple, resolved_draft=resolved_draft_slot, )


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
    memo: dict[tuple[str, int | None, str], FrontendBuildResult] = {}
    entries: list[IterationStepEntry] = []
    explain = ExplainAccumulator()
    total_effective = 0
    for idx, (step, repeat_n, iter_map) in enumerate(zip(steps, counts, plans_seq, strict=True)):
        plan_digest = canonical_sha256(tuple(sorted(iter_map.items()))) if iter_map is not None else ""
        cache_key = (step.resolved_digest, kv_pool_num_blocks, plan_digest)
        built = memo.get(cache_key)
        if built is None:
            built = (build_iteration_graph(step, iter_map, kv_pool_num_blocks=kv_pool_num_blocks) if iter_map is not None else build_logical_graph(step, kv_pool_num_blocks=kv_pool_num_blocks) )
            memo[cache_key] = built
        iter_pairs = tuple(sorted(iter_map.items())) if iter_map is not None else ()
        entries.append(IterationStepEntry(idx, step, iter_pairs, built, repeat_n))
        explain.add_node(f"policy:iteration_{idx}", "policy_decision", f"iter={idx} phase={step.phase} repeat={repeat_n}", (("repeat_count", str(repeat_n)), ("phase", step.phase)), )
        total_effective += repeat_n
    return MultiStepAssemblyPlan(entries=tuple(entries), total_effective_steps=total_effective, unique_built_steps=len(memo), layer_group_schedule=entries[0].build_result.layer_group_schedule, explain_trace=explain.freeze(), )


def _build_parallel_topology(bridge: RuntimeBridgeBundle, env: ResolvedStepEnvironment) -> ParallelTopology:
    par = bridge.case.runtime.parallel
    placement = bridge.case.machine.validate_placement(par)
    groups: list[tuple[int, ...]] = []
    assigned: set[int] = set()
    for replica in range(par.external_dp * par.dp):
        for stage in range(par.pp):
            for lane, rank in enumerate(placement.stage_ranks(replica, stage)):
                if rank not in assigned:
                    group = tuple(map(int, placement.ep_group_ranks(replica, stage, lane=lane)))
                    assigned.update(group)
                    groups.append(group)
    return par.resolve_topology(sp=env.feature_plan.parallel.sp_enabled, rank_table=tuple(groups), pp_layer_partition=bridge.scenario.parallel.pp_layer_partition, )


def _stamp_audited_capture_modes(nodes: tuple[LogicalOpNode, ...], scope: str) -> tuple[LogicalOpNode, ...]:
    out: list[LogicalOpNode] = []
    for node in nodes:
        cap = node.capture.value_or(_EMPTY_CAPTURE_DECL)
        captured = cap.graph_captured.value_or(False)
        eff_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"] = ("aclgraph_full" if captured and scope == "full" else "aclgraph_piecewise" if captured else "eager" )
        cap = replace(cap, mode=Slot.of(eff_mode), segment=cap.segment if captured else EMPTY_SLOT,
                      graph_replay_scope=Slot.of(parse_graph_replay_scope(scope if captured else "none")))
        out.append(replace(node, capture=Slot.of(cap)))
    return tuple(out)


def _bind_logical_capture_program(
    verified_program: VerifiedLogicalProgram, bridge: RuntimeBridgeBundle,
) -> VerifiedLogicalProgram:
    """Bind GraphPolicy capture segments onto admitted SSA nodes prior to SuperKernel lowering."""
    policy, runtime = GraphPolicy(), bridge.case.runtime
    if not runtime.splitting_ops.present:
        runtime = replace(runtime, splitting_ops=Slot.of(("attention", "gqa", "mla", "gdn", "kda", "mamba", "attention_qk", "attention_pv", "attention_softmax", "attention_merge")))
    updated: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
    changed = False
    for replica, rank_nodes in verified_program.graph.nodes_by_rank:
        views = v if (v := bridge.request_views.get(replica)) is not None else ()
        bucket, scope = policy.select(views, runtime)
        if scope == "none" or not views:
            updated.append((replica, rank_nodes))
            continue
        active_rows = sum(
            v.verify_query_len if (v.phase == "decode" and v.draft_proposal_tokens > 0) else v.q_len
            for v in views if not v.padding
        ) or 1
        phys_rows = max(active_rows, bucket or active_rows)
        annotated = annotate_geometry(rank_nodes, active_rows=active_rows, physical_rows=phys_rows)
        phases = {v.phase for v in views}
        single_phase = views[0].phase if len(phases) == 1 else None
        applied = policy.apply(
            annotated, scope, runtime, pool_key=f"{single_phase or 'mixed'}:{phys_rows}",
            invocation_id=",".join(v.request_id for v in views) or f"r{replica}", phase=single_phase,
        )
        updated.append((replica, _stamp_audited_capture_modes(applied, scope)))
        changed = True
    if not changed:
        return verified_program
    return replace(verified_program, graph=replace(verified_program.graph, nodes_by_rank=tuple(updated)))


def audit_post_lowering_capture(
    *, capture_intent: CaptureIntentSpec, verified_program: VerifiedLogicalProgram,
    physical_plan: PhysicalKernelPlan, bridge: RuntimeBridgeBundle, env: ResolvedStepEnvironment,
) -> tuple[PhysicalKernelPlan, PostLoweringCaptureAudit]:
    """Audit effective capture boundaries and segment counts strictly post-ABI & post-lowering."""
    policy, runtime = GraphPolicy(), bridge.case.runtime
    if not runtime.splitting_ops.present:
        runtime = replace(runtime, splitting_ops=Slot.of(("attention", "gqa", "mla", "gdn", "kda", "mamba", "attention_qk", "attention_pv", "attention_softmax", "attention_merge", )))
    policy_breaks: tuple[CaptureBreakReason, ...] = env.feature_plan.essence.capture.break_reasons
    selected_bucket: int | None = None
    effective_scope: Literal["none", "full", "piecewise"] = "none"
    audited_logical_rows: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
    for replica, rank_nodes in verified_program.graph.nodes_by_rank:
        views = v if (v := bridge.request_views.get(replica)) is not None else ()
        bucket, scope = policy.select(views, runtime)
        if scope == "none" or not views:
            cleared = tuple(replace(node, capture=Slot.of(replace(node.capture.value_or(_EMPTY_CAPTURE_DECL), graph_captured=Slot.of(False), mode=Slot.of("eager"), segment=EMPTY_SLOT, graph_replay_scope=Slot.of(parse_graph_replay_scope("none")), ))) for node in rank_nodes )
            audited_logical_rows.append((replica, cleared))
            continue
        selected_bucket = bucket if selected_bucket is None else max(selected_bucket, bucket or 0)
        if scope == "full" and effective_scope != "piecewise":
            effective_scope = "full"
        elif scope == "piecewise":
            effective_scope = "piecewise"
        active_rows = sum(
            v.verify_query_len if (v.phase == "decode" and v.draft_proposal_tokens > 0) else v.q_len
            for v in views if not v.padding
        ) or 1
        phys_rows = max(active_rows, bucket or active_rows)
        annotated = annotate_geometry(rank_nodes, active_rows=active_rows, physical_rows=phys_rows)
        phases = {v.phase for v in views}
        single_phase = views[0].phase if len(phases) == 1 else None
        applied = policy.apply(annotated, scope, runtime, pool_key=f"{single_phase or 'mixed'}:{phys_rows}", invocation_id=",".join(v.request_id for v in views) or f"r{replica}", phase=single_phase, )
        audited_logical_rows.append((replica, _stamp_audited_capture_modes(applied, scope)))
    audited_logical_ranks = tuple(audited_logical_rows)
    has_superkernel = any(op.family == "super_kernel" for _, ops in physical_plan.kernels_by_rank for op in ops)
    if effective_scope == "none":
        audited_kbr = tuple((rank, tuple(replace(op, capture_mode="eager") if op.capture_mode != "eager" else op for op in ops)) for rank, ops in physical_plan.kernels_by_rank )
        audited_segs: tuple[tuple[OccurrenceKey, CaptureSegmentKey], ...] = ()
    elif has_superkernel:
        audited_kbr, audited_segs = physical_plan.kernels_by_rank, physical_plan.capture_segments
    else:
        audited_kbr, audited_segs = CanonicalOriginSpine.project_capture_regions(physical_plan.kernels_by_rank, audited_logical_ranks, model=bridge.case.model, arch_family=bridge.case.machine.arch_family, )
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
    audited_plan = CanonicalOriginSpine.bind_capture_replay(replace(physical_plan, kernels_by_rank=audited_kbr, capture_segments=audited_segs), bridge.case, audited_logical_ranks, )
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
    bridge = build_res.bridge
    prim_slot = Slot.of(bridge.primitive_table) if bridge.primitive_table.sku == bridge.case.machine.sku else EMPTY_SLOT
    spine = CanonicalOriginSpine(bridge.case, primitive_table=prim_slot, resource_fusion=True)
    env = spine.resolve_environment_from_contracts(bridge.request, bridge.scenario_contract, bridge.quant_plan, bridge.lowering_plan, )
    req = bridge.request
    count = req.sequences if isinstance(req.sequences, int) else sum(req.sequences)
    batch = sum(len(g) for g in bridge.request_views.values()) or count
    parallel_topo = _build_parallel_topology(bridge, env)
    role_raw = env.stack_policy.role
    dep_role: Literal["colocated", "pd_prefill", "pd_decode"] = ("pd_prefill" if role_raw == "pd_prefill" else "pd_decode" if role_raw == "pd_decode" else "colocated" )
    sp = step.scenario.speculation
    spec_method: Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"] = ("eagle3" if sp.method == "eagle" else sp.method )
    spec_contract = (SpeculativeContract(spec_method, sp.proposal_tokens, sp.expected_acceptance_length) if spec_method != "none" and sp.proposal_tokens > 0 else SpeculativeContract("none", 0, 1.0) )
    graph_phase: StepPhase = ("denoise" if req.phase == "denoise_step" else "prefill" if req.phase == "prefill" else "decode" )
    raw_graph = LogicalModelGraph(model_id=bridge.case.model.name, checkpoint_quant=env.checkpoint_quant, parallel=parallel_topo, phase=graph_phase, role=dep_role, batch_size=batch, prompt_tokens=req.tokens, context_tokens=req.context, speculative=spec_contract, nodes_by_rank=build_res.nodes_by_rank, lowering_binding_sha256=canonical_sha256((req, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan)), )
    src_boundary = StepBoundary(req.phase, req.tokens, req.context, count, req.scope)
    src_ctx = replace(
        ObligationDerivationContext.from_runtime(bridge.case.runtime),
        folded_mqsmla=env.feature_plan.fusions.mqsmla_dsl_544_320, sample_prefill_logits=True,
        iterations=build_res.iteration_plans,
        draft=build_res.resolved_draft if build_res.resolved_draft.present else EMPTY_SLOT,
    )
    ledger_req = replace(req, requests=(), requests_by_replica=tuple(sorted(bridge.request_views.items())))
    source_ledger = derive_source_ledger(bridge.case.model, env.checkpoint_quant, src_ctx, ledger_req, src_boundary)
    packed = {
        (replica, node.op_id): tuple(p.port for p in node.ports.packed_projection_slices)
        for replica, nodes in raw_graph.nodes_by_rank for node in nodes if node.ports.packed_projection_slices
    }
    bound_graph = bind_logical_boundary(raw_graph, bridge.case.model, src_ctx, ledger_req, src_boundary, packed_projection_ports=packed)
    verified_program = admit_logical_graph(bound_graph, source_ledger, materialized_boundary=True)
    compile_program = (
        _bind_logical_capture_program(verified_program, bridge)
        if "enable_super_kernel" in env.feature_plan.enabled_feature_ids else verified_program
    )
    use_fusion = env.feature_plan.fusions.resource_fusion
    raw_physical_plan = spine.compile_logical_program(compile_program, environment=env, request=req, request_views=bridge.request_views, resource_fusion=use_fusion, )
    physical_plan, capture_audit = audit_post_lowering_capture(capture_intent=build_res.capture_intent, verified_program=verified_program, physical_plan=raw_physical_plan, bridge=bridge, env=env, )
    compiled_trace = build_compiled_explain_trace(build_res.explain_trace, physical_plan, capture_audit)
    realized_sha = _fe_common.compute_realized_execution_sha256(physical_plan, step.effective_table_sha256)
    return FrontendCompiledStep(build_result=build_res, environment=env, source_ledger=source_ledger, verified_program=verified_program, physical_plan=physical_plan, evaluated_origin=EMPTY_SLOT, realized_execution_sha256=realized_sha, capture_audit=Slot.of(capture_audit), compiled_explain_trace=compiled_trace, )


def compile_iteration_step(step: ResolvedStep, plans_by_replica: Mapping[int, IterationPlan], *, kv_pool_num_blocks: int | None = None) -> FrontendCompiledStep:
    """Compile a serving iteration from per-replica ``IterationPlan`` schedules."""
    if not plans_by_replica:
        raise ModelingError("compile_iteration_step_requires_nonempty_plans")
    return compile_logical_step(step, kv_pool_num_blocks=kv_pool_num_blocks, iteration_plans=plans_by_replica)


def evaluate_compiled_step(compiled: FrontendCompiledStep) -> FrontendCompiledStep:
    """Replay a sealed ``PhysicalKernelPlan`` on the real ``prediction/runtime/Engine``."""
    if compiled.evaluated_origin.present:
        return compiled
    bridge = compiled.build_result.bridge
    prim_slot = Slot.of(bridge.primitive_table) if bridge.primitive_table.sku == bridge.case.machine.sku else EMPTY_SLOT
    spine = CanonicalOriginSpine(bridge.case, primitive_table=prim_slot, resource_fusion=True)
    receipt = spine.evaluate(compiled.physical_plan, scope=bridge.request.scope, reuse_periodic_lowering=True)
    return replace(compiled, evaluated_origin=Slot.of(receipt))


def admit_and_compile_step(step: ResolvedStep, *, kv_pool_num_blocks: int | None = None, evaluate: bool = True) -> FrontendCompiledStep:
    """End-to-end clean-sheet frontend pipeline: build -> admit -> compile -> audit -> Engine."""
    compiled = compile_logical_step(step, kv_pool_num_blocks=kv_pool_num_blocks)
    return evaluate_compiled_step(compiled) if evaluate else compiled


_compute_realized_execution_sha256 = _fe_common.compute_realized_execution_sha256


def _spine_compile_program(
    spine: CanonicalOriginSpine, request: StepRequest, environment: ResolvedStepEnvironment,
    scenario: ScenarioContract, quant_plan: RuntimeQuantPlan, lowering: StackLoweringPlan, *,
    boundary: StepBoundary | FullComponentStepBoundary | LayerSliceBoundary | SyntheticMicroGraphBoundary | None = None,
    iterations: tuple[tuple[int, IterationPlan], ...] = (),
) -> tuple[VerifiedLogicalProgram, Mapping[int, tuple[RequestView, ...]]]:
    del scenario, quant_plan, lowering
    step = _fe_common.case_request_to_resolved_step(spine.case, request)
    iter_map: Mapping[int, IterationPlan] | None = (dict(iterations) if iterations else {r: IterationPlan(vs, 0) for r, vs in request.requests_by_replica if vs} if request.requests_by_replica else {0: IterationPlan(request.requests, 0)} if request.requests else None )
    if iter_map is None and request.phase in {"prefill", "decode"}:
        # Bind the same case-derived analysis views (ids + prefix identity) that Stage-E admission re-derives.
        view_case = _bind_case_execution_policy(spine.case, environment.feature_plan.essence) if environment.requested_essence.specified else spine.case
        sp_in = view_case.runtime.speculative_input
        if sp_in.draft_accept_tokens.present and sp_in.draft_accept_tokens.value > sp_in.declared_proposal_tokens.value_or(0):
            view_case = replace(view_case, runtime=replace(view_case.runtime, speculative_input=replace(sp_in, draft_accept_tokens=EMPTY_SLOT)))
        effective = _effective_step_request(spine.case, request)
        implicit = implicit_analysis_views(view_case, request.phase, effective.tokens, request.context, request.sequences, request.scope, draft_prepare=request.draft_prepare)
        iter_map = {r: IterationPlan(vs, 0) for r, vs in implicit.items() if vs}
    built = build_logical_graph(step, iteration_plans=iter_map, scope=request.scope)
    sp = step.scenario.speculation
    spec_method: Literal["none", "mtp", "eagle3", "dflash", "dflash2", "dspark", "ngram", "draft_model"] = ("eagle3" if sp.method == "eagle" else sp.method )
    spec_contract = (SpeculativeContract(spec_method, sp.proposal_tokens, sp.expected_acceptance_length) if spec_method != "none" and sp.proposal_tokens > 0 else SpeculativeContract("none", 0, 1.0) )
    prog = spine._admit_verified_program(spine.case, request, environment, built.nodes_by_rank, request_views=built.bridge.request_views, boundary=boundary, iterations=iterations, speculative=spec_contract, lowering_binding_sha256=canonical_sha256((request, environment.quant_plan_digest, environment.lowering_plan_digest, environment.feature_plan)), )
    return prog, built.bridge.request_views


class _FrontendIterationLowerer:
    """Clean-sheet serving iteration lowerer registered onto ``CanonicalOriginSpine``."""
    def lower_iteration_logical(self, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware, /, **kwargs: _KwargT) -> LogicalIterationWork:
        replica_val = kwargs.get("replica")
        replica = replica_val if isinstance(replica_val, int) else 0
        cohort_views = kwargs.get("cohort_views_by_replica")
        plans_by_replica: dict[int, IterationPlan] = {}
        if isinstance(cohort_views, Mapping):
            for r_key, vs_raw in cohort_views.items():
                if isinstance(r_key, int) and isinstance(vs_raw, Sequence):
                    typed_vs = tuple(v for v in vs_raw if isinstance(v, RequestView))
                    if typed_vs:
                        plans_by_replica[r_key] = IterationPlan(typed_vs, plan.iteration)
        if not plans_by_replica:
            plans_by_replica = {replica: plan}
        phase: Literal["prefill", "decode"] = ("prefill" if plan.requests and all(v.phase == "prefill" for v in plan.requests if not v.padding) else "decode" )
        case = Case(machine=machine, model=model, workload=WorkloadSpec(()), runtime=runtime)
        req = StepRequest(phase=phase, requests=plan.requests, requests_by_replica=tuple(sorted((r, p.requests) for r, p in plans_by_replica.items())))
        built = build_logical_graph(_fe_common.case_request_to_resolved_step(case, req), iteration_plans=plans_by_replica)
        nodes = _attach_iteration_resource_work(next((ns for r, ns in built.nodes_by_rank if r == replica), built.nodes_by_rank[0][1] if built.nodes_by_rank else ()))
        valid = sum(v.q_len for v in plan.requests if not v.padding)
        bucket, scope = GraphPolicy().select(plan.requests, runtime)
        return LogicalIterationWork(nodes=nodes, plan=plan, stage_count=runtime.parallel.pp, valid_tokens=valid, padded_tokens=max(valid, bucket or valid), graph_bucket=Slot.of(bucket) if bucket is not None else EMPTY_SLOT, mode=phase, replay_scope=scope, )


CanonicalOriginSpine.register_step_hooks(compile_program=_spine_compile_program, serving_lowerer=_FrontendIterationLowerer(), )


__all__ = [
    "AuditedCaptureSegment", "CapsuleDispatchRegistry", "FrontendBuildResult", "FrontendCompiledStep",
    "IterationStepEntry", "LayerGroupFoldingSchedule", "LayerGroupScheduleEntry", "MultiStepAssemblyPlan",
    "PostLoweringCaptureAudit", "admit_and_compile_step", "assemble_multi_step_repeat",
    "audit_post_lowering_capture", "build_compiled_explain_trace", "build_iteration_graph",
    "build_logical_graph", "compile_iteration_step", "compile_logical_step", "evaluate_compiled_step",
    "plan_layer_group_folding", "resolve_capsule_registry",
]
