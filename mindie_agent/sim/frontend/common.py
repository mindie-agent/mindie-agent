# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared clean-sheet L5 frontend context, explain-trace records, and typed IR helpers.

[Role] Hold frozen per-layer build context, detached L5 explain trace records
  (never written into ``LogicalOpNode.provenance``), dtype/shape helpers,
  embedding and lm_head builders, and structural zero-kernel annotation for
  cross-stream event and state-transaction control nodes.
[Invariants] Strictly L5 (never imports L6 ``explain/`` or L7 ``agent/``);
  zero model-name branching (AG014); never self-certifies source obligations;
  zero ``OpSpec`` or parallel shape fields (AG025).
[Timeouts & Locks] Pure in-memory SSA construction; no I/O or locks.
[Side-Effect Policy] Appends only to caller-owned builder/trace accumulators.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil, prod
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.checkpoint_reader import bits_per_elem
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.qwen4_exp import lower_ple_logical
from mindie_agent.sim.catalog.weights import is_ple_engram
from mindie_agent.sim.hub.lowering import companion_parent_id
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    OccurrenceKey,
    PortName,
    canonical_sha256,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.feature_plan import (
    CaptureBreakReason,
    CaptureRegion,
    CaptureSegmentKey,
    CoreCaptureMode,
)
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    LogicalOpNode,
    LogicalRole,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import PhysicalCaptureDeclaration, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import ProgramKind, StateObligationPlane, parse_graph_replay_scope
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorTermBinding
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.runtime_bridge import RuntimeBridgeBundle
from mindie_agent.sim.resolve.scenario import ResolvedScenario, resolve_scenario
from mindie_agent.sim.resolve.stack_solvers import select_capture_bucket
from mindie_agent.sim.resolve.step import ResolvedStep, resolve_step
from mindie_agent.sim.schema.model import ModelSpec, QuantSpec
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.overrides import UNSET, Maybe
from mindie_agent.sim.spec.types import (
    AdmissionTier,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    FeatureTrackKind,
    GraphCaptureMode,
    HardwareTarget,
    MoeCommModeKind,
    OptimizationSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    StepWorkloadRequest,
)
from mindie_agent.sim.spec.types import ParallelSpec as SpecParallelSpec
from mindie_agent.sim.spec.types import WorkloadSpec as SpecWorkloadSpec

ExplainLayerName = Literal["spec_field", "policy_decision", "logical_op"]
CompiledExplainStage = Literal["spec_field", "policy_decision", "logical_op", "physical_kernel"]
CompiledExplainRelation = Literal["triggers", "lowers_to", "fuses_into", "expands_to"]
_BITS_PER_BYTE = 8
_BYTE_ROUND_UP = 7


@dataclass(frozen=True, slots=True)
class FrontendExplainNode:
    """Detached L5 causality node materialized into L6 ``CausalExplainMap`` by L7."""

    node_id: str
    layer: ExplainLayerName
    label: str
    payload_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class FrontendExplainLink:
    """Directed causality link between detached explain nodes."""

    src_id: str
    dst_id: str
    relation: str


@dataclass(frozen=True, slots=True)
class FrontendExplainTrace:
    """Immutable L5 causality trace kept strictly out of ``LogicalOpNode.provenance``."""

    nodes: tuple[FrontendExplainNode, ...] = ()
    links: tuple[FrontendExplainLink, ...] = ()


@dataclass(frozen=True, slots=True)
class CompiledExplainNode:
    """Post-lowering detached L5 node across Spec -> Policy -> LogicalOp -> PhysicalKernel."""

    stage: CompiledExplainStage
    node_id: str
    label: str
    kernel_symbol: str = ""
    stream_id: int | None = None
    payload_pairs: tuple[tuple[str, str], ...] = ()

    @property
    def key(self) -> tuple[CompiledExplainStage, str]:
        return (self.stage, self.node_id)


@dataclass(frozen=True, slots=True)
class CompiledExplainLink:
    """Directed forward causal link in post-lowering L5 ``CompiledExplainTrace``."""

    src_stage: CompiledExplainStage
    src_id: str
    dst_stage: CompiledExplainStage
    dst_id: str
    relation: CompiledExplainRelation = "triggers"


@dataclass(frozen=True, slots=True)
class CompiledExplainTrace:
    """Detached 4-stage post-lowering causal index kept strictly outside IR provenance."""

    nodes: tuple[CompiledExplainNode, ...] = ()
    links: tuple[CompiledExplainLink, ...] = ()

    def kernels_for_logical_op(self, op_id: str) -> tuple[CompiledExplainNode, ...]:
        by_key = {node.key: node for node in self.nodes}
        out, seen = [], set()
        for link in self.links:
            if link.src_stage == "logical_op" and link.src_id == op_id and link.dst_stage == "physical_kernel" and link.dst_id not in seen:
                node = by_key.get((link.dst_stage, link.dst_id))
                if node is not None:
                    seen.add(link.dst_id)
                    out.append(node)
        return tuple(out)

    def logical_ops_for_kernel(self, kernel_id: str) -> tuple[CompiledExplainNode, ...]:
        by_key = {node.key: node for node in self.nodes}
        out, seen = [], set()
        for link in self.links:
            if link.dst_stage == "physical_kernel" and link.dst_id == kernel_id and link.src_stage == "logical_op" and link.src_id not in seen:
                node = by_key.get((link.src_stage, link.src_id))
                if node is not None:
                    seen.add(link.src_id)
                    out.append(node)
        return tuple(out)

    def forward_from_spec(self, spec_field: str) -> dict[CompiledExplainStage, tuple[CompiledExplainNode, ...]]:
        by_key = {node.key: node for node in self.nodes}
        start: tuple[CompiledExplainStage, str] = ("spec_field", spec_field)
        stages: tuple[CompiledExplainStage, ...] = ("spec_field", "policy_decision", "logical_op", "physical_kernel")
        if start not in by_key:
            return {st: () for st in stages}
        adj: dict[tuple[CompiledExplainStage, str], list[tuple[CompiledExplainStage, str]]] = {}
        for link in self.links:
            adj.setdefault((link.src_stage, link.src_id), []).append((link.dst_stage, link.dst_id))
        visited, queue = {start}, [start]
        grouped: dict[CompiledExplainStage, list[CompiledExplainNode]] = {st: [] for st in stages}
        while queue:
            cur = queue.pop(0)
            for nxt in adj.get(cur, ()):
                if nxt not in visited and nxt in by_key:
                    visited.add(nxt)
                    grouped[nxt[0]].append(by_key[nxt])
                    queue.append(nxt)
        return {st: tuple(items) for st, items in grouped.items()}


class ExplainAccumulator:
    """Mutable builder-local collector for detached ``FrontendExplainTrace`` records."""

    def __init__(self) -> None:
        self._nodes: dict[str, FrontendExplainNode] = {}
        self._links: list[FrontendExplainLink] = []
        self._seen_links: set[tuple[str, str, str]] = set()

    def add_node(
        self, node_id: str, layer: ExplainLayerName, label: str,
        payload_pairs: tuple[tuple[str, str], ...] = (),
    ) -> str:
        if node_id not in self._nodes:
            self._nodes[node_id] = FrontendExplainNode(node_id, layer, label, payload_pairs)
        return node_id

    def link(self, src_id: str, dst_id: str, relation: str) -> None:
        key = (src_id, dst_id, relation)
        if key not in self._seen_links:
            self._seen_links.add(key)
            self._links.append(FrontendExplainLink(src_id, dst_id, relation))

    def freeze(self) -> FrontendExplainTrace:
        return FrontendExplainTrace(tuple(self._nodes.values()), tuple(self._links))


@dataclass(frozen=True, slots=True)
class ReplicaBuildContext:
    """Immutable per-replica dimensions and policies shared across all layers."""

    scenario: ResolvedScenario
    step: ResolvedStep
    bundle: RuntimeBridgeBundle
    model: ModelSpec
    replica: int
    stage: int
    role: LogicalRole
    views: tuple[RequestView, ...]
    request_ids: tuple[str, ...]
    active_tokens: int
    padded_tokens: int
    logit_rows: int
    q_lens: tuple[int, ...]
    context_lens: tuple[int, ...]
    seq_lens: tuple[int, ...]
    sequence_pairs: tuple[SequenceLengthPair, ...]
    act_dtype: DTypeCode
    kv_dtype: DTypeCode
    index_dtype: DTypeCode
    block_size: int
    kernel_block_size: int
    kv_pool_num_blocks: int
    capture_intent: CaptureIntentSpec
    capture_decl: Slot[PhysicalCaptureDeclaration]


@dataclass(frozen=True, slots=True)
class LayerBuildContext:
    """Immutable per-layer geometry context passed to attention/FFN/speculation builders."""

    replica_ctx: ReplicaBuildContext
    layer_idx: int
    plan: LayerPlan
    stage: int
    prefix: str


def resolve_dtype_code(raw: str, fallback: DTypeCode = DTypeCode.BF16) -> DTypeCode:
    text = raw.strip().lower()
    if not text:
        return fallback
    aliases = {
        "bfloat16": "bf16",
        "float16": "fp16",
        "float32": "fp32",
        "fp8": "fp8_e4m3",
        "c8": "int8",
        "turboquant_4bit_nc": "int4",
    }
    mapped = aliases.get(text)
    return parse_dtype_code(mapped if mapped is not None else text)


def tensor_bytes(shape: Sequence[int], dtype: DTypeCode) -> int:
    elems = prod(shape) if shape else 0
    return (elems * bits_per_elem(dtype.value) + _BYTE_ROUND_UP) // _BITS_PER_BYTE


def default_kv_pool_num_blocks(
    scenario: ResolvedScenario,
    seq_lens: tuple[int, ...],
    block_size: int,
) -> int:
    """Derive a realistic resident KV pool block count >= active blocks for all sequences."""
    active_blocks = sum(ceil(length / block_size) for length in seq_lens if length > 0)
    max_seq_blocks = ceil(scenario.capacity.max_model_len / block_size)
    return max(active_blocks * 2, max_seq_blocks, 64)


def patch_node_in_list(
    nodes: list[LogicalOpNode], op_id: str, *,
    linear_role: Slot[OpFamilyId] = EMPTY_SLOT, projection_role: Slot[OpFamilyId] = EMPTY_SLOT,
    state_obligation_planes: tuple[StateObligationPlane, ...] = (), zero_kernel: bool = False,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, attention_sequences: tuple[SequenceLengthPair, ...] = (),
    kv_heads: Slot[int] = EMPTY_SLOT, page_size: Slot[int] = EMPTY_SLOT,
    kv_lora_rank: Slot[int] = EMPTY_SLOT, rotary_dim: Slot[int] = EMPTY_SLOT,
    program_kind: Slot[ProgramKind] = EMPTY_SLOT,
) -> None:
    """Apply typed IR attributes onto an already-emitted ``LogicalOpNode`` by ``op_id``."""
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        attrs, ex = node.logical_attrs, node.execution
        low, attn = ex.lowering, ex.attention
        if linear_role.present:
            attrs, low = replace(attrs, linear_role=linear_role), replace(low, linear_role=linear_role)
        if projection_role.present:
            attrs = replace(attrs, projection_role=projection_role)
        if state_obligation_planes:
            attrs = replace(attrs, state_obligation_planes=state_obligation_planes)
        if zero_kernel:
            low = replace(low, launch_count=Slot.of(0))
        if program_kind.present:
            attrs, low = replace(attrs, program_kind=program_kind), replace(low, program_kind=program_kind)
        if attention_sequences:
            attn = replace(attn, sequences=attention_sequences)
        if kv_heads.present:
            attn = replace(attn, kv_heads=kv_heads)
        if page_size.present:
            attn = replace(attn, page_size=page_size, kv_block_size=page_size)
        if kv_lora_rank.present:
            attn = replace(attn, kv_lora_rank=kv_lora_rank)
        if rotary_dim.present:
            attn = replace(attn, rotary_dim=rotary_dim)
        if low is not ex.lowering or attn is not ex.attention:
            ex = replace(ex, lowering=low, attention=attn)
        nodes[idx] = replace(node, logical_attrs=attrs, execution=ex, capture=capture if capture.present else node.capture)
        return


def mark_structural_control_nodes_zero_kernel(nodes: list[LogicalOpNode]) -> None:
    """Mark structural ``event`` and ``state_publish`` nodes zero-kernel for backend contraction."""
    for idx, node in enumerate(nodes):
        if node.semantic_kind in {"event", "state_publish"}:
            low = replace(node.execution.lowering, launch_count=Slot.of(0))
            nodes[idx] = replace(node, execution=replace(node.execution, lowering=low))


def emit_embedding_node(ctx: ReplicaBuildContext, explain: ExplainAccumulator) -> tuple[LogicalOpNode, TensorValue]:
    """Emit the global token embedding lookup node (``layer_idx=-1``)."""
    hidden, tokens = ctx.model.hidden_size, ctx.active_tokens
    out_shape = (tokens, hidden)
    in_spec = TensorSpec("input_ids", (tokens,), DTypeCode.INT64, tensor_bytes((tokens,), DTypeCode.INT64))
    out_spec = TensorSpec("out", out_shape, ctx.act_dtype, tensor_bytes(out_shape, ctx.act_dtype))
    attrs = LogicalOpAttributes(linear_role=Slot.of(OpFamilyId("embedding")), vocab_size=Slot.of(ctx.model.vocab_size), hidden_size=Slot.of(hidden), num_tokens=Slot.of(tokens))
    node = LogicalOpNode(
        op_id="embedding", semantic_kind="embedding", layer_idx=-1, role=ctx.role,
        logical_inputs=(in_spec,), logical_outputs=(out_spec,), data_deps=(), control_deps=(),
        quant_role="embedding", stage=ctx.stage, requests=ctx.request_ids, logical_attrs=attrs,
        capture=ctx.capture_decl, capture_intent=Slot.of(ctx.capture_intent),
    )
    explain.add_node("op:embedding", "logical_op", "embedding", (("tokens", str(tokens)), ("hidden_size", str(hidden))))
    explain.link("policy:model_structure", "op:embedding", "emits_entry")
    return node, TensorValue(producer="embedding", dtype=ctx.act_dtype, layout=TensorLayout.contiguous(out_shape), output="out", layout_kind="ND")


def emit_final_norm_and_lm_head(
    ctx: ReplicaBuildContext, hidden_in: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit global ``final_norm`` and ``lm_head`` exit node publishing ``logits``."""
    builder = LogicalGraphBuilder(
        prefix="", layer_idx=-1, role=ctx.role, stage=ctx.stage,
        requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(ctx.capture_intent),
    )
    normed = builder.norm(hidden_in, kind="rmsnorm", eps=Slot.of(ctx.model.norm_eps), has_weight=True, name="final_norm").normed
    rows, hidden, vocab = ctx.logit_rows, ctx.model.hidden_size, ctx.model.vocab_size
    logits_input = normed if normed.layout.shape[0] == rows else builder.narrow(normed, axis=0, start=0, length=rows)
    logits_shape = (rows, vocab)
    lm_out = builder.matmul(logits_input, weight_shape=(vocab, hidden), transpose_b=True, name="lm_head", capture=ctx.capture_decl)
    logits_view = TensorGeometry(
        port=PortName("logits"), shape=Slot.of(logits_shape), dtype=Slot.of(ctx.act_dtype),
        layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(logits_shape), storage_shape=Slot.of(logits_shape), strides=(vocab, 1), offset=0, storage_elements=Slot.of(rows * vocab))),
    )
    emitted = list(builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1))
    for idx in range(len(emitted) - 1, -1, -1):
        if emitted[idx].op_id == lm_out.producer:
            node = emitted[idx]
            out_spec = TensorSpec("logits", logits_shape, ctx.act_dtype, tensor_bytes(logits_shape, ctx.act_dtype))
            updated_ports = replace(
                node.ports, primary_output=Slot.of(PortName("logits")),
                tensor_outputs=tuple(replace(p, port=PortName("logits")) if p_idx == 0 else p for p_idx, p in enumerate(node.ports.tensor_outputs)),
            )
            emitted[idx] = replace(
                node, logical_outputs=(out_spec,), ports=updated_ports, is_component_exit=True,
                logical_attrs=replace(
                    node.logical_attrs, linear_role=Slot.of(OpFamilyId("lm_head")), projection_role=Slot.of(OpFamilyId("logits")),
                    vocab_size=Slot.of(vocab), hidden_size=Slot.of(hidden), num_tokens=Slot.of(rows),
                    source_views=(*node.logical_attrs.source_views, logits_view),
                ),
            )
            break
    explain.add_node("op:final_norm", "logical_op", "final_norm")
    explain.add_node("op:lm_head", "logical_op", "lm_head", (("logit_rows", str(rows)), ("vocab_size", str(vocab))))
    explain.link("policy:model_structure", "op:final_norm", "emits_exit")
    explain.link("policy:model_structure", "op:lm_head", "emits_exit")
    return tuple(emitted), TensorValue(producer="lm_head", dtype=ctx.act_dtype, layout=TensorLayout.contiguous(logits_shape), output="logits", layout_kind="ND")


def emit_layer_ple_ops(
    lctx: LayerBuildContext,
    hidden_in: TensorValue,
    explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit per-layer PLE (Per-Layer Embedding) subgraph via ``catalog.qwen4_exp.lower_ple_logical``."""
    rctx = lctx.replica_ctx
    if not (lctx.plan.engram and rctx.model.engram.present and is_ple_engram(rctx.model.engram.value)):
        return (), hidden_in
    engram = rctx.model.engram.value
    if not any(t.layer_id == lctx.plan.index for t in engram.tables):
        return (), hidden_in
    tokens = hidden_in.layout.shape[0]
    eff_quant = rctx.model.quant.value if rctx.model.quant.present else QuantSpec(name=rctx.model.weight_dtype)
    if "ple_proj" not in eff_quant.exclusions:
        eff_quant = replace(eff_quant, exclusions=(*eff_quant.exclusions, "ple_proj"))
    eff_runtime = (
        replace(rctx.bundle.case.runtime, engram_cpu_offload=True)
        if not rctx.bundle.case.runtime.engram_cpu_offload and engram.storage_mode == "device_bf16"
        else rctx.bundle.case.runtime
    )
    raw_nodes, last_id = lower_ple_logical(
        prefix=lctx.prefix, plan=lctx.plan, stage=lctx.stage, deps=hidden_in.producer,
        model=rctx.model, parallel=eff_runtime.parallel, quant=eff_quant,
        mode=rctx.role, padded_tokens=tokens, views=rctx.views,
        runtime=Slot.of(eff_runtime),
    )
    cap_intent = Slot.of(rctx.capture_intent)
    tagged = tuple(
        replace(n, capture_intent=cap_intent if not n.capture_intent.present else n.capture_intent)
        for n in raw_nodes
    )
    hc_mult = max(1, int(lctx.plan.hc_mult or 1))
    out_shape = (tokens, hc_mult * rctx.model.hidden_size)
    explain.add_node(f"op:{last_id}", "logical_op", f"L{lctx.layer_idx} PLE gate/conv")
    explain.link("policy:model_structure", f"op:{last_id}", "emits_ple")
    return tagged, TensorValue(producer=last_id, dtype=hidden_in.dtype, layout=TensorLayout.contiguous(out_shape), output="output", layout_kind="ND")


def make_op_family(name: str) -> OpFamilyId:
    return OpFamilyId(name)


def replica_padded_tokens(step: ResolvedStep, active_tokens: int) -> int:
    """Resolve per-replica padded token count using capture bucket when ``dp > 1``."""
    if step.scenario.parallel.dp > 1:
        rep_padded, _ = select_capture_bucket(step.scenario.capture, step.phase, active_tokens)
        return max(active_tokens, rep_padded)
    return max(active_tokens, step.padded_tokens)


def build_capture_declaration(step: ResolvedStep, active_tokens: int, layer_idx: int) -> Slot[PhysicalCaptureDeclaration]:
    """Build typed ``PhysicalCaptureDeclaration`` from resolved capture policy."""
    mode = step.capture_mode
    if mode in {"none", "eager", "piecewise"} or step.phase not in {"decode", "verify"}:
        return EMPTY_SLOT
    phys_rows = replica_padded_tokens(step, active_tokens)
    return Slot.of(PhysicalCaptureDeclaration(
        graph_captured=Slot.of(True), mode=Slot.of("aclgraph_full"),
        graph_replay_scope=Slot.of(parse_graph_replay_scope("full")),
        graph_active_query_rows=Slot.of(active_tokens), graph_physical_query_rows=Slot.of(phys_rows),
        layer=Slot.of(layer_idx) if layer_idx >= 0 else EMPTY_SLOT,
    ))


def build_step_capture_intent(step: ResolvedStep) -> CaptureIntentSpec:
    mode = step.capture_mode
    if mode in {"none", "eager"}:
        return CaptureIntentSpec(capture_mode="eager")
    if mode == "piecewise":
        return CaptureIntentSpec(capture_mode="aclgraph_piecewise")
    if mode == "full_and_piecewise":
        return CaptureIntentSpec(capture_mode="full_and_piecewise")
    if mode == "full":
        return CaptureIntentSpec(capture_mode="aclgraph_full")
    return CaptureIntentSpec(capture_mode="decode_only_graph_capture")


def _make_node_id(prefix: str, stem: str) -> NodeId:
    return NodeId(f"{prefix}.{stem}" if prefix else stem)


@dataclass(frozen=True, slots=True)
class LayerGroupScheduleEntry:
    """One structural layer-group equivalence class folded across identical layers."""

    group_id: str
    representative_layer_idx: int
    member_layer_indices: tuple[int, ...]
    stage: int
    attention_kind: str
    ffn_kind: str
    repeat_count: int


@dataclass(frozen=True, slots=True)
class LayerGroupFoldingSchedule:
    """Deterministic structural layer-group schedule derived strictly from layer traits."""

    total_layers: int = 0
    groups: tuple[LayerGroupScheduleEntry, ...] = ()
    unique_group_count: int = 0


@dataclass(frozen=True, slots=True)
class AuditedCaptureSegment:
    """Post-lowering verified capture segment mapped to physical kernel occurrences."""

    rank: int
    segment_key: CaptureSegmentKey
    mode: CoreCaptureMode
    captured: bool
    kernel_occurrences: tuple[OccurrenceKey, ...]
    logical_op_ids: tuple[str, ...]
    break_reasons: tuple[CaptureBreakReason, ...] = ()


@dataclass(frozen=True, slots=True)
class PostLoweringCaptureAudit:
    """Post-ABI-expansion capture boundary verification receipt (RFC v2.1 §4.3)."""

    declared_intent: CaptureIntentSpec
    effective_scope: Literal["none", "full", "piecewise"]
    selected_bucket: int | None
    segments: tuple[AuditedCaptureSegment, ...]
    captured_segment_count: int
    eager_segment_count: int
    captured_kernel_count: int
    eager_kernel_count: int
    total_kernel_count: int
    capture_regions: tuple[CaptureRegion, ...]
    verified_post_lowering: Literal[True] = True


def stage_for_layer(layer_idx: int, partition: tuple[int, ...]) -> int:
    offset = 0
    for stage, count in enumerate(partition):
        if layer_idx < offset + count:
            return stage
        offset += count
    return max(0, len(partition) - 1)


@dataclass(frozen=True, slots=True)
class _LayerGroupSignature:
    stage: int
    attention: str
    ffn: str
    window: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    num_shared_experts: int
    shared_intermediate_size: int
    hc_mult: int
    residual_block_size: int
    owns_kv: bool
    owns_index_k: bool
    has_engram: bool
    has_hyper_connections: bool


def _layer_group_signature(plan: LayerPlan, stage: int) -> _LayerGroupSignature:
    return _LayerGroupSignature(
        stage, plan.attention, plan.ffn, plan.window, plan.num_heads, plan.num_kv_heads,
        plan.head_dim, plan.intermediate_size, plan.num_experts, plan.top_k,
        plan.moe_intermediate_size, plan.num_shared_experts, plan.shared_intermediate_size,
        plan.hc_mult, plan.residual_block_size, plan.kv_owner_layer_id == plan.index,
        plan.index_k_owner_layer_id == plan.index, bool(plan.engram), bool(plan.hyper_connections),
    )


def plan_layer_group_folding(model: ModelSpec, pp_layer_partition: tuple[int, ...]) -> LayerGroupFoldingSchedule:
    """Fold structurally identical model layers into deterministic equivalence groups."""
    buckets: dict[_LayerGroupSignature, list[int]] = {}
    for layer_idx, plan in enumerate(model.layer_plans):
        sig = _layer_group_signature(plan, stage_for_layer(layer_idx, pp_layer_partition))
        buckets.setdefault(sig, []).append(layer_idx)
    entries = tuple(
        LayerGroupScheduleEntry(
            group_id=f"lg{idx}:s{sig.stage}:{sig.attention}:{sig.ffn}",
            representative_layer_idx=members[0], member_layer_indices=tuple(members),
            stage=sig.stage, attention_kind=sig.attention, ffn_kind=sig.ffn, repeat_count=len(members),
        )
        for idx, (sig, members) in enumerate(buckets.items())
    )
    return LayerGroupFoldingSchedule(len(model.layer_plans), entries, len(entries))


def _normalize_explain_id(stage: CompiledExplainStage, raw_id: str) -> str:
    if stage == "spec_field":
        return raw_id.removeprefix("spec:")
    if stage == "logical_op":
        return raw_id.removeprefix("op:")
    return raw_id


def build_compiled_explain_trace(
    base_trace: FrontendExplainTrace,
    physical_plan: PhysicalKernelPlan,
    capture_audit: PostLoweringCaptureAudit,
) -> CompiledExplainTrace:
    """Assemble detached 4-stage ``Spec -> Policy -> LogicalOp -> PhysicalKernel`` explain map."""
    nodes: dict[tuple[CompiledExplainStage, str], CompiledExplainNode] = {}
    links: list[CompiledExplainLink] = []
    seen_links: set[tuple[CompiledExplainStage, str, CompiledExplainStage, str, CompiledExplainRelation]] = set()
    raw_to_key: dict[str, tuple[CompiledExplainStage, str]] = {}

    def _put_node(node: CompiledExplainNode) -> None:
        if node.key not in nodes:
            nodes[node.key] = node

    def _put_link(
        src_st: CompiledExplainStage, src_id: str, dst_st: CompiledExplainStage,
        dst_id: str, rel: CompiledExplainRelation,
    ) -> None:
        sig = (src_st, src_id, dst_st, dst_id, rel)
        if sig not in seen_links:
            seen_links.add(sig)
            links.append(CompiledExplainLink(src_st, src_id, dst_st, dst_id, rel))

    for item in base_trace.nodes:
        stage: CompiledExplainStage = item.layer
        norm_id = _normalize_explain_id(stage, item.node_id)
        raw_to_key[item.node_id] = (stage, norm_id)
        _put_node(CompiledExplainNode(stage, norm_id, item.label, payload_pairs=item.payload_pairs))

    for edge in base_trace.links:
        src, dst = raw_to_key.get(edge.src_id), raw_to_key.get(edge.dst_id)
        if src is not None and dst is not None and src[0] != dst[0]:
            _put_link(src[0], src[1], dst[0], dst[1], "triggers")

    audit_id = "policy:capture_audit"
    _put_node(CompiledExplainNode(
        "policy_decision", audit_id,
        f"post_lowering_capture scope={capture_audit.effective_scope} "
        f"captured_segs={capture_audit.captured_segment_count} eager_segs={capture_audit.eager_segment_count}",
        payload_pairs=(
            ("effective_scope", capture_audit.effective_scope),
            ("captured_segments", str(capture_audit.captured_segment_count)),
            ("eager_segments", str(capture_audit.eager_segment_count)),
            ("captured_kernels", str(capture_audit.captured_kernel_count)),
            ("eager_kernels", str(capture_audit.eager_kernel_count)),
        ),
    ))
    if ("spec_field", "opt.graph_capture") in nodes:
        _put_link("spec_field", "opt.graph_capture", "policy_decision", audit_id, "triggers")

    seg_by_occ = dict(physical_plan.capture_segments)
    has_struct = ("policy_decision", "policy:model_structure") in nodes
    for _, rank_ops in physical_plan.kernels_by_rank:
        for op in rank_ops:
            occ = op.occurrence_key
            kid = f"r{occ[0]}:s{occ[1]}:i{occ[2]}:{occ[3]}"
            sym = op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id
            seg = seg_by_occ.get(occ)
            pairs: tuple[tuple[str, str], ...] = (
                ("family", op.family), ("capture_mode", op.capture_mode),
                *((("capture_segment", seg.stable_id),) if seg is not None else ()),
            )
            _put_node(CompiledExplainNode("physical_kernel", kid, f"{op.family}:{sym}", sym, op.stream_id, pairs))
            sources = op.source_logical_ids or (companion_parent_id(op),)
            rel: CompiledExplainRelation = "fuses_into" if len(sources) > 1 else "expands_to"
            for src_op in sources:
                if ("logical_op", src_op) not in nodes:
                    _put_node(CompiledExplainNode("logical_op", src_op, src_op))
                    if has_struct:
                        _put_link("policy_decision", "policy:model_structure", "logical_op", src_op, "triggers")
                _put_link("logical_op", src_op, "physical_kernel", kid, rel)
            if op.capture_mode != "eager":
                _put_link("policy_decision", audit_id, "physical_kernel", kid, "lowers_to")
    return CompiledExplainTrace(tuple(nodes.values()), tuple(links))


def seed_spec_and_policy_explain(
    step: ResolvedStep, explain: ExplainAccumulator, *, folding: LayerGroupFoldingSchedule,
    spmd_available: bool, norm_available: bool, diffusion_available: bool,
) -> None:
    """Seed detached Spec -> Policy explain nodes for one resolved step."""
    scen = step.scenario
    spec, par, mc, cap, sp = scen.spec, scen.parallel, scen.moe_comm, scen.capture, scen.speculation
    explain.add_node("spec:model", "spec_field", f"model={spec.model}", (("value", spec.model),))
    explain.add_node("spec:hardware.sku", "spec_field", f"hardware.sku={scen.hardware.sku}", (("sku", scen.hardware.sku), ("num_devices", str(scen.hardware.num_devices))))
    explain.add_node("spec:parallel.tp", "spec_field", f"parallel.tp={par.tp}", (("tp", str(par.tp)), ("dp", str(par.dp)), ("ep", str(par.ep)), ("pp", str(par.pp))))
    explain.add_node("spec:opt.graph_capture", "spec_field", f"opt.graph_capture={cap.capture_mode}", (("capture_mode", cap.capture_mode), ("bucket", str(step.capture_bucket))))
    explain.add_node("spec:opt.fused_mc2", "spec_field", f"opt.fused_mc2={mc.requested_fused_mc2}", (("requested", str(mc.requested_fused_mc2)), ("effective", str(mc.effective_fused_mc2))))
    explain.add_node("spec:opt.multistream_shared_expert", "spec_field", f"opt.multistream_shared_expert={mc.multistream_shared_expert}", (("effective", str(mc.multistream_shared_expert)),))
    explain.add_node("spec:workload.block_size", "spec_field", f"workload.block_size={step.allocator_block_size}", (("allocator_block_size", str(step.allocator_block_size)), ("kernel_block_size", str(step.kernel_block_size))))
    explain.add_node("spec:speculation.method", "spec_field", f"speculation.method={sp.method}", (("proposal_tokens", str(sp.proposal_tokens)), ("recover_ssm", str(sp.recover_ssm))))
    explain.add_node("policy:model_structure", "policy_decision", f"layers={scen.model_spec.layers} groups={folding.unique_group_count}", (("unique_layer_groups", str(folding.unique_group_count)),))
    explain.add_node("policy:parallel", "policy_decision", f"tp={par.tp} dp={par.dp} ep={par.ep} pp={par.pp}", (("spmd_capsule", str(spmd_available)), ("norm_capsule", str(norm_available)), ("diffusion_capsule", str(diffusion_available))))
    explain.add_node("policy:capture", "policy_decision", f"capture={step.capture_mode} bucket={step.capture_bucket}")
    explain.add_node("policy:moe_comm", "policy_decision", f"effective_fused_mc2={mc.effective_fused_mc2} mso={mc.multistream_shared_expert}")
    explain.add_node("policy:block_geometry", "policy_decision", f"allocator_block={step.allocator_block_size} kernel_block={step.kernel_block_size}")
    explain.add_node("policy:speculation", "policy_decision", f"method={sp.method} verify_width={step.verify_width} recover_ssm={sp.recover_ssm}")
    for src, dst, rel in (
        ("spec:model", "policy:model_structure", "selects_architecture"), ("spec:parallel.tp", "policy:parallel", "resolves_sharding"),
        ("spec:hardware.sku", "policy:parallel", "bounds_world_size"), ("spec:opt.graph_capture", "policy:capture", "selects_capture_policy"),
        ("spec:opt.fused_mc2", "policy:moe_comm", "resolves_moe_comm"), ("spec:opt.multistream_shared_expert", "policy:moe_comm", "resolves_mso_overlap"),
        ("spec:workload.block_size", "policy:block_geometry", "resolves_paged_blocks"), ("spec:speculation.method", "policy:speculation", "resolves_speculation"),
    ):
        explain.link(src, dst, rel)


def compute_realized_execution_sha256(plan: PhysicalKernelPlan, effective_table_sha256: str) -> str:
    """Compute canonical execution hash purely from realized physical kernels & hardware env."""
    payload = tuple(
        (replica, tuple((op.occurrence_key, op.family, op.stream_id, op.capture_mode, op.abi_binding, op.spec, op.hccl_group, op.input_ports, op.output_ports, op.stream_overlap) for op in kernels))
        for replica, kernels in plan.kernels_by_rank
    )
    return canonical_sha256((payload, plan.hardware_env.canonical_sku, effective_table_sha256, plan.capture_segments, plan.stack_id))


def partition_rank_capture_segments(
    rank: int, kernels: tuple[PhysicalKernelOp, ...],
    seg_by_occ: Mapping[OccurrenceKey, CaptureSegmentKey], policy_breaks: tuple[CaptureBreakReason, ...],
) -> tuple[list[AuditedCaptureSegment], list[CaptureRegion], int, int]:
    segments, regions = [], []
    cap_count = eager_count = eager_ord = 0
    cur_key: CaptureSegmentKey | None = None
    cur_captured = False
    cur_mode: CoreCaptureMode = "eager"
    cur_occs: list[OccurrenceKey] = []
    cur_ops: list[str] = []

    def _emit(sk: CaptureSegmentKey, sm: CoreCaptureMode, sc: bool, occs: list[OccurrenceKey], ops: list[str]) -> None:
        uniq = tuple(dict.fromkeys(ops, True))
        brks: tuple[CaptureBreakReason, ...] = () if sc else policy_breaks
        segments.append(AuditedCaptureSegment(rank, sk, sm, sc, tuple(occs), uniq, brks))
        regions.append(CaptureRegion(sk, uniq, sm, brks))

    for op in kernels:
        occ_seg = seg_by_occ.get(op.occurrence_key)
        is_cap = op.capture_mode != "eager" and occ_seg is not None
        if is_cap and occ_seg is not None:
            cap_count += 1
            next_mode: CoreCaptureMode = "full" if op.capture_mode == "aclgraph_full" else "piecewise"
            next_key = occ_seg
        else:
            eager_count += 1
            next_mode = "eager"
            next_key = cur_key if (cur_key is not None and not cur_captured) else CaptureSegmentKey(f"eager:r{rank}", f"rank_{rank}", eager_ord)
            if cur_key is None or cur_captured:
                eager_ord += 1
        if cur_occs and cur_key is not None and (is_cap != cur_captured or next_key != cur_key):
            _emit(cur_key, cur_mode, cur_captured, cur_occs, cur_ops)
            cur_occs, cur_ops = [], []
        cur_key, cur_captured, cur_mode = next_key, is_cap, next_mode
        cur_occs.append(op.occurrence_key)
        cur_ops.append(companion_parent_id(op))
    if cur_occs and cur_key is not None:
        _emit(cur_key, cur_mode, cur_captured, cur_occs, cur_ops)
    return segments, regions, cap_count, eager_count


def expand_a5_clipped_swiglu(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
    """Expand standalone A5 ``clipped_swiglu`` SSA nodes into the 9-kernel chain."""
    out: list[LogicalOpNode] = []
    for node in nodes:
        sem = node.semantics.value if node.semantics.present else None
        shape = node.logical_outputs[0].shape if node.logical_outputs else ()
        if (node.semantic_kind != "swiglu" or node.source_boundary or not isinstance(sem, NormPointwiseSemantics)
                or sem.activation.kind != "clipped_swiglu" or not sem.activation.clamp_limit.present
                or len(shape) != 2 or min(shape) <= 0):
            out.append(node)
            continue
        rows, width = shape
        dtype, act, limit = node.logical_outputs[0].dtype, sem.activation, sem.activation.clamp_limit.value
        b = LogicalGraphBuilder(prefix="", layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests)
        prod_id = NodeId(node.data_deps[0]) if node.data_deps else None
        prod_port = PortName(node.input_producers[0][2]) if node.input_producers else PortName("output")
        if node.ports.input_bindings.present and len(node.ports.input_bindings.value) == 1:
            prod_id, prod_port = node.ports.input_bindings.value[0].producer, node.ports.input_bindings.value[0].port
        packed = b.input("packed", (rows, 2 * width), dtype, producer=prod_id, port=prod_port)
        vals: dict[str, TensorValue] = {
            "gate": b.narrow(packed, axis=1, start=0, length=width, shared_temporary=f"{node.op_id}.gate"),
            "up": b.narrow(packed, axis=1, start=width, length=width, shared_temporary=f"{node.op_id}.up"),
        }
        last_v: TensorValue | None = None
        for sym, kern, terms, term_flag in (
            (cann_symbols.Clamp, "ClipByValueV2", (VectorTermBinding("gate_clamp", "binary", "min", ("gate", limit), shape, dtype),), False),
            (cann_symbols.Clamp, "ClipByValueV2", (VectorTermBinding("up_clamp_lo", "binary", "max", ("up", -limit), shape, dtype), VectorTermBinding("up_clamp", "binary", "min", ("up_clamp_lo", limit), shape, dtype)), False),
            (cann_symbols.Muls, "Muls", (VectorTermBinding("gate_muls", "binary", "mul", ("gate_clamp", act.alpha), shape, dtype),), False),
            (cann_symbols.Sigmoid, "Sigmoid", (VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate_muls",), shape, dtype),), False),
            (cann_symbols.Mul, "Mul", (VectorTermBinding("gate_mul", "binary", "mul", ("gate_clamp", "gate_sigmoid"), shape, dtype),), False),
            (cann_symbols.Adds, "Add", (VectorTermBinding("up_add", "binary", "add", ("up_clamp", act.beta), shape, dtype),), False),
            (cann_symbols.Mul, "Mul", (VectorTermBinding("prod_mul", "binary", "mul", ("gate_mul", "up_add"), shape, dtype),), True),
        ):
            res_name, internal, refs = terms[-1].result, {t.result for t in terms}, list[str]()
            for t in terms:
                for a in t.operands:
                    if isinstance(a, str) and a not in internal and a not in refs:
                        refs.append(a)
            n_in = tuple((PortName(r), vals[r]) for r in refs)
            out_bind = ((PortName(res_name), PortName(node.logical_outputs[0].name)),) if term_flag else ()
            em = b.vector_ssa(terms, n_in, output_bindings=out_bind, name=node.op_id if term_flag else f"{node.op_id}.{res_name}", family=OpFamilyId("elementwise"), native_call=Slot.of(NativeCallDeclaration(abi_id=Slot.of(sym), native_kinds=(kern,))), stream=node.stream, capture=node.capture)
            if last_v is not None and last_v.producer not in {v.producer for _, v in n_in}:
                b.add_control_dep(em, last_v)
            vals[res_name] = last_v = em
        emitted = b.emit_logical_nodes(stage=node.stage, requests=node.requests, layer_idx=node.layer_idx)
        for i, st in enumerate(emitted):
            is_last = i == len(emitted) - 1
            ports = replace(st.ports, control_edges=Slot.of((*node.ports.control_edges.value, *st.ports.control_edges.value_or(())))) if i == 0 and node.ports.control_edges.present else st.ports
            out.append(replace(st, ports=ports, execution=replace(st.execution, moe=node.execution.moe) if is_last else st.execution, sharding=node.sharding))
    return tuple(out)


def case_request_to_resolved_step(case: Case, request: StepRequest) -> ResolvedStep:
    """Convert a typed backend ``(Case, StepRequest)`` into a clean-sheet ``ResolvedStep``."""
    par = case.runtime.parallel
    dcp = par.dcp if par.dcp > 1 else par.cp
    sku, num_devices = case.machine.sku or case.machine.name, max(1, len(case.machine.dies))
    cat = load_model(case.model.name)
    cat_qname = cat.quant.value.name if cat.quant.present else ""
    qname = case.model.quant.value.name if case.model.quant.present else ""
    quant_val = qname if qname and qname != cat_qname else UNSET
    kv_dt = case.model.quant.value.kv_dtype if case.model.quant.present and case.model.quant.value.kv_dtype else UNSET
    raw_cap = case.runtime.graph_capture_mode
    cap_mode: GraphCaptureMode | None = (
        "eager" if (case.runtime.stack_context.raw_eager or raw_cap == "none")
        else "piecewise" if raw_cap == "piecewise"
        else "full_and_piecewise" if raw_cap == "full_and_piecewise"
        else "full" if raw_cap == "full" else None
    )
    layers_ov = case.model.layers if case.model.layers != cat.layers else UNSET
    exp_ov = case.model.num_experts if case.model.num_experts > 0 and case.model.num_experts != cat.num_experts else UNSET
    topk_ov = case.model.top_k if case.model.top_k > 0 and case.model.top_k != cat.top_k else UNSET
    is_cert = (
        all(v is UNSET for v in (layers_ov, exp_ov, topk_ov))
        and request.admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
        and case.runtime.admission.stage_e_admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
    )
    tier: AdmissionTier = "certified_shipping" if is_cert else "structural_probe"
    role_raw = case.runtime.stack_context.deployment_role
    role: Literal["colocated", "pd_prefill", "pd_decode"] = (
        "pd_prefill" if role_raw in {"prefill", "pd_prefill"}
        else "pd_decode" if role_raw in {"decode", "pd_decode"} else "colocated"
    )
    views = tuple(v for _, vs in request.requests_by_replica for v in vs) if request.requests_by_replica else request.requests
    seqs = len(views) if views else (request.sequences if isinstance(request.sequences, int) else sum(request.sequences))
    bs = max(1, seqs)
    req_tokens = max((v.q_len for v in views), default=max(1, request.tokens))
    req_ctx = max((v.context for v in views), default=max(0, request.context))
    prompt_len = max(1, req_tokens if request.phase == "prefill" else req_ctx)
    sp_on = "sequence_parallel" in case.runtime.kernels or case.runtime.sharding_overrides.enable_flashcomm1
    req_opts = case.runtime.spine_contract.value.requested_options if case.runtime.spine_contract.present else None
    sh = case.runtime.sharding_overrides
    env_decl = case.runtime.environment_declaration
    raw_track = case.runtime.stack_context.feature_track.strip().lower()
    track_opt: Maybe[FeatureTrackKind] = (
        "eager" if raw_track == "eager"
        else "shipping" if raw_track == "shipping"
        else "proposed" if raw_track == "proposed"
        else "target" if raw_track == "target"
        else UNSET
    )
    fused_mc2_opt: Maybe[int] = (
        req_opts.enable_fused_mc2.value
        if (req_opts is not None and req_opts.enable_fused_mc2.present)
        else case.runtime.resolved_moe_comm.value.enable_fused_mc2
        if case.runtime.resolved_moe_comm.present
        else UNSET
    )
    raw_comm = ((req_opts.moe_comm_mode if req_opts is not None else "") or sh.moe_comm_mode).strip().lower()
    comm_opt: Maybe[MoeCommModeKind] = (
        "auto" if raw_comm in {"auto", "dynamic"}
        else "allgather" if raw_comm == "allgather"
        else "alltoall" if raw_comm == "alltoall"
        else "alltoallv" if raw_comm == "alltoallv"
        else "ep_alltoall" if raw_comm == "ep_alltoall"
        else "mc2" if raw_comm == "mc2"
        else UNSET
    )
    force_eplb_opt: Maybe[bool] = (
        req_opts.enable_force_eplb.value
        if (req_opts is not None and req_opts.enable_force_eplb.present)
        else True
        if sh.force_eplb_mode not in {"", "off"}
        else UNSET
    )
    shared_dp_opt: Maybe[bool] = (
        req_opts.enable_shared_expert_dp.value
        if (req_opts is not None and req_opts.enable_shared_expert_dp.present)
        else True
        if sh.enable_shared_expert_dp
        else UNSET
    )
    providers_opt: Maybe[frozenset[str]] = (
        frozenset(env_decl.installed_providers)
        if (env_decl.installed_providers_declared or env_decl.installed_providers)
        else UNSET
    )
    provider_ev_opt: Maybe[tuple[tuple[str, str], ...]] = (
        tuple((k, str(v)) for k, v in env_decl.packages.provider_evidence)
        if env_decl.packages.provider_evidence
        else UNSET
    )
    sk_opt: Maybe[bool] = (
        req_opts.enable_super_kernel.value
        if (req_opts is not None and req_opts.enable_super_kernel.present)
        else UNSET
    )
    sp_in = case.runtime.speculative_input
    sp_prop = sp_in.declared_proposal_tokens.value_or(0)
    sp_method = sp_in.spec_method.strip()
    if (sp_method and sp_method.lower() != "none") or sp_prop > 0:
        acc_val = (
            sp_in.draft_accept_tokens.value
            if sp_in.draft_accept_tokens.present
            else case.runtime.mtp_acceptance_length.value
            if case.runtime.mtp_acceptance_length.present
            else UNSET
        )
        spec_opt = SpeculationSpec(
            method=sp_method if (sp_method and sp_method.lower() != "none") else "mtp",
            draft_model=sp_in.draft_model_key or sp_in.draft_model_name or UNSET,
            proposal_tokens=sp_prop if sp_prop > 0 else UNSET,
            acceptance_length=acc_val,
            draft_max_model_len=sp_in.draft_max_model_len if sp_in.draft_max_model_len > 0 else UNSET,
            draft_enforce_eager=sp_in.draft_enforce_eager.value if sp_in.draft_enforce_eager.present else UNSET,
            recover_ssm=True if (sp_in.async_recover_ssm_commit or sp_in.recover_ssm_readiness) else UNSET,
            allow_synthetic_gqa_draft=True if sp_in.allow_synthetic_gqa_draft else UNSET,
        )
    else:
        spec_opt = SpeculationSpec()
    spec = SimulationSpec(
        model=case.model.name, hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=SpecParallelSpec(tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, pcp=par.pcp, dcp=dcp, sp=True if sp_on else UNSET, shared_expert_dp=shared_dp_opt, pp_layer_partition=case.runtime.pp_layer_partition.value if case.runtime.pp_layer_partition.present else UNSET),
        env=RuntimeEnv(stack=case.runtime.stack_impl if case.runtime.stack_impl else UNSET, installed_providers=providers_opt, provider_evidence=provider_ev_opt),
        opt=OptimizationSpec(quant=quant_val, kv_cache_dtype=kv_dt, graph_capture=cap_mode if cap_mode is not None else UNSET, torch_compile=case.runtime.enable_torch_compile, enable_super_kernel=sk_opt, fused_mc2=fused_mc2_opt, force_eplb=force_eplb_opt, moe_comm_mode=comm_opt, multistream_shared_expert=case.runtime.multistream_overlap_shared_expert, feature_track=track_opt),
        speculation=spec_opt,
        workload=SpecWorkloadSpec(prompt_tokens=prompt_len, concurrency=bs, role=role, max_num_seqs=max(bs, case.runtime.max_num_seqs), max_num_batched_tokens=max(prompt_len * bs, case.runtime.max_num_batched_tokens), max_model_len=max(prompt_len + req_tokens + 64, case.runtime.max_model_len), block_size=case.runtime.kv_block_size if not case.runtime.kv_block_size_defaulted else UNSET),
        expert=ExpertOverrides(layers=layers_ov, n_routed_experts=exp_ov, num_experts_per_tok=topk_ov),
        admission_tier=tier,
    )
    scenario = resolve_scenario(spec, enforce_production_admission=is_cert)
    prefill_len = max((v.q_len for v in views if v.phase == "prefill"), default=max(1, req_tokens))
    prefill_ctx = max((v.context for v in views if v.phase == "prefill"), default=max(0, request.context))
    wreq: StepWorkloadRequest = (
        PrefillRequest(bs=bs, prompt_len=max(1, prefill_len), prefix_len=min(max(0, prefill_ctx), max(0, prefill_len - 1))) if request.phase == "prefill"
        else DenoiseRequest(bs=bs, latent_tokens=max(1, req_tokens)) if request.phase == "denoise_step"
        else DecodeRequest(bs=bs, ctx=max(1, req_ctx))
    )
    return resolve_step(scenario, wreq)
