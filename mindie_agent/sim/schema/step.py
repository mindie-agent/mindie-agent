# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure immutable domain result and request records for the unified sim SDK.

[Role] Define typed request/evaluation value objects (``StepEvaluation``,
  ``ThreeTierEvaluation``, ``AlignedSequenceTable``, ``FusedPipelineSpec``,
  ``FusedPipelineDescriptor``, ``WaveBreakdown``, SLA/sweep/structure records)
  and deterministic recursive JSON freezing/materialization helpers.
[Invariants] Zero Excel/OOXML or Perfetto serialization code resides here.
  All public result dataclasses are frozen, slotted and finite-number checked.
  ``FusedPipelineSpec`` stays on ``OperatorPlan`` and never enters C11
  ``Stage`` metadata.
[Timeouts & Locks] Pure in-memory value construction and bounded recursive
  JSON projection; no I/O or locks.
[Side-Effect Policy] Never mutates caller mappings or input records.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias

from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef, datapath_for_die
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonMapping,
    JsonObject,
    JsonValue,
    freeze_json,
    json_payload,
)
from mindie_agent.sim.schema.json_codec import (
    freeze_json_dedup as freeze_json_dedup,
)
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    OpSpec,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import ReshardAction
from mindie_agent.sim.schema.scenario import (
    BOUND_SCOPES,
    BoundScope,
    DualTrackBoundSummary,
    ExecutionStage,
    ScenarioContract,
)
from mindie_agent.sim.schema.stack import (
    STACK_TRACKS,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackTrack,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from .physical_mechanisms import MAIN_STREAM, StreamId, StreamPlan, validate_stream_id

if TYPE_CHECKING:
    from mindie_agent.sim.schema.memory import ResidentMemoryReceipt

class StackIdentity(Protocol):
    @property
    def name(self) -> str: ...


Phase = Literal["prefill", "decode"]
Scope = Literal["body", "model"]
Tier = Literal["unmerge", "mainline", "should_achieve"]
WorkUnit = Literal["bytes", "flop", "op", "instruction"]
OriginKind = Literal["caller", "stack_profile", "body_default"]
DEFAULT_STACK_NAME = "vllm-ascend"
NS_PER_MS = 1_000_000
MS_PER_SECOND = 1_000
NS_PER_SECOND = MS_PER_SECOND * NS_PER_MS
BINARY64_ULP_SHIFT = 52
C11_ULP_GUARD_FACTOR = 8
ENDPOINT_ROUND_GUARD_NS = 2
BARRIER_EPS_US = 1e-3
_STEP_EVAL_SEAM_META_LEN = 8
ARCH35_TOKENS = frozenset({"A5", "ARCH35", "DAV_3510", "NPU_ARCH_3510"})
ARCH22_TOKENS = frozenset({"A3", "ARCH22"})
ARCH20_TOKENS = frozenset({"A2", "ARCH20"})
ACCEPTANCE_ANCHOR_FAMILIES = frozenset({"acceptance", "sampling"})
TAIL_COMMIT_FAMILIES = frozenset({"token_commit", "recover_ssm_commit"})


def inward_floor_ns(d_ns: Fraction) -> int:
    """Floor rational nanoseconds inward by the C11 binary64 ULP + endpoint guard."""
    if d_ns <= 0:
        return 0
    d_int = d_ns.numerator // d_ns.denominator
    eps = ENDPOINT_ROUND_GUARD_NS + (
        (C11_ULP_GUARD_FACTOR * d_int + (1 << BINARY64_ULP_SHIFT) - 1) >> BINARY64_ULP_SHIFT
    )
    return max(0, d_int - eps)


def resolve_arch_family_tag(case: Case) -> str:
    """Return canonical architecture family tag (``Arch35``, ``Arch22``, ``Arch20``)."""
    die = case.machine.dies[0] if case.machine.dies else None
    raw_arch = case.machine.arch_family.strip().upper()
    if raw_arch in ARCH35_TOKENS:
        return "Arch35"
    if raw_arch in ARCH22_TOKENS:
        return "Arch22"
    if raw_arch in ARCH20_TOKENS:
        return "Arch20"
    if die is not None:
        dpath = datapath_for_die(die)
        if dpath.has_l0c_to_ub:
            return "Arch35"
        if case.machine.dies_per_package >= 2:
            return "Arch22"
    if not raw_arch:
        raise ModelingError("arch_family_unspecified")
    return raw_arch


def _record_meta(rec: Mapping[str, object]) -> Mapping[str, object]:
    spec = rec.get("spec")
    if isinstance(spec, OpSpec) and spec.metadata:
        return dict(spec.metadata)
    raw = rec.get("metadata")
    return dict(raw) if isinstance(raw, Mapping) else {}


def is_draft_record(rec: Mapping[str, object]) -> bool:
    """True when a timeline/occurrence record belongs to speculative draft scope."""
    oid = str(rec.get("op_id") or "")
    if oid.startswith("draft"):
        return True
    meta = _record_meta(rec)
    for key in ("layer_scope", "producer_scope", "model_scope", "structure_model_scope"):
        if str(meta.get(key) or "").strip().lower() == "draft":
            return True
    if bool(int(meta.get("is_draft_model", 0) or 0)):  # type: ignore[arg-type]
        return True
    return any(str(rec.get(k) or "").strip().lower() == "draft" for k in ("layer_scope", "producer_scope", "model_scope"))


def is_acceptance_commit_record(rec: Mapping[str, object]) -> bool:
    """True when ``rec`` is an acceptance-bound per-layer state commit (e.g. recover_ssm_commit)."""
    if is_draft_record(rec):
        return False
    meta = _record_meta(rec)
    if str(meta.get("acceptance_boundary") or "").strip().lower() == "sampling_acceptance":
        return True
    if str(meta.get("recover_ssm_stage") or "").strip().lower() == "commit":
        return True
    return str(rec.get("family") or "").strip().lower() == "recover_ssm_commit"


def compute_acceptance_tail_closure(
    records: Sequence[Mapping[str, object]],
) -> frozenset[OpOccurrence]:
    """Compute exact causal ``target_tail`` closure on the full DAG BEFORE layer folding."""
    if not records:
        return frozenset()
    occ_by_op_key: dict[tuple[int, str], OpOccurrence] = {}
    is_draft_occ: dict[OpOccurrence, bool] = {}
    preds_by_occ: dict[OpOccurrence, list[OpOccurrence]] = {}
    occ_order: list[OpOccurrence] = []

    for rec in records:
        occ = rec["occurrence"]
        assert isinstance(occ, OpOccurrence)
        oid = str(rec.get("op_id") or occ.op_id)
        occ_by_op_key[(occ.replica, oid)] = occ
        is_draft_occ[occ] = is_draft_record(rec)
        occ_order.append(occ)

    closure: set[OpOccurrence] = set()
    for rec in records:
        occ = rec["occurrence"]
        assert isinstance(occ, OpOccurrence)
        if is_draft_occ.get(occ, False):
            preds_by_occ[occ] = []
            continue
        oid = str(rec.get("op_id") or occ.op_id)
        fam = str(rec.get("family") or "").strip().lower()
        if (
            oid in {"accept", "token_commit"}
            or fam in ACCEPTANCE_ANCHOR_FAMILIES
            or fam in TAIL_COMMIT_FAMILIES
            or is_acceptance_commit_record(rec)
        ):
            closure.add(occ)
        preds: list[OpOccurrence] = list(rec.get("predecessors") or ())  # type: ignore[arg-type]
        spec = rec.get("spec")
        if isinstance(spec, OpSpec):
            for dep in spec.deps:
                dep_occ = occ_by_op_key.get((occ.replica, str(dep)))
                if dep_occ is not None:
                    preds.append(dep_occ)
        preds_by_occ[occ] = preds

    changed = True
    while changed:
        changed = False
        for occ in occ_order:
            if occ in closure or is_draft_occ.get(occ, False):
                continue
            if any(pred in closure for pred in preds_by_occ.get(occ, ())):
                closure.add(occ)
                changed = True
    return frozenset(closure)


def resolve_barrier_predecessors(
    records: Sequence[Mapping[str, object]],
    *,
    barrier_eps_us: float = BARRIER_EPS_US,
    protected_occurrences: frozenset[OpOccurrence] = frozenset(),
) -> list[dict[str, object]]:
    """Filter zero-duration barriers while transitively preserving ALL upstream predecessors."""
    del protected_occurrences
    removed_preds: dict[OpOccurrence, tuple[OpOccurrence, ...]] = {}
    kept_raw: list[dict[str, object]] = []
    for rec in records:
        occ = rec["occurrence"]
        assert isinstance(occ, OpOccurrence)
        oid = str(rec.get("op_id") or occ.op_id)
        dur = max(0.0, float(rec["end_us"]) - float(rec["start_us"]))  # type: ignore[arg-type]
        fam = str(rec.get("family") or "").strip().lower()
        if fam == "barrier" and dur <= barrier_eps_us and oid not in {"accept", "token_commit"}:
            removed_preds[occ] = tuple(rec.get("predecessors") or ())  # type: ignore[arg-type]
            continue
        kept_raw.append(dict(rec))

    if not removed_preds:
        return kept_raw

    resolved_cache: dict[OpOccurrence, tuple[OpOccurrence, ...]] = {}

    def _expand(occ: OpOccurrence, visiting: set[OpOccurrence]) -> tuple[OpOccurrence, ...]:
        if occ not in removed_preds:
            return (occ,)
        if occ in resolved_cache:
            return resolved_cache[occ]
        if occ in visiting:
            return ()
        visiting.add(occ)
        out: list[OpOccurrence] = []
        for pred in removed_preds[occ]:
            out.extend(_expand(pred, visiting))
        visiting.discard(occ)
        dedup = tuple(dict.fromkeys(out))
        resolved_cache[occ] = dedup
        return dedup

    for rec in kept_raw:
        rewired: list[OpOccurrence] = []
        for pred in rec.get("predecessors") or ():  # type: ignore[union-attr]
            rewired.extend(_expand(pred, set()))
        occ = rec["occurrence"]
        assert isinstance(occ, OpOccurrence)
        rec["predecessors"] = tuple(dict.fromkeys(p for p in rewired if p != occ))
    return kept_raw


CANONICAL_STAGE_IDS: tuple[str, ...] = (
    "before_merged",
    "stage1_ops_config",
    "stage2_unmerged_pr",
    "stage3_target_after",
)
CANONICAL_STAGE_DELTA_COUNT = len(CANONICAL_STAGE_IDS) - 1
StageId = Literal[
    "before_merged",
    "stage1_ops_config",
    "stage2_unmerged_pr",
    "stage3_target_after",
]
STAGE_COMMIT_STATUSES: frozenset[str] = frozenset({
    "committed", "infeasible", "rejected_by_policy", "skipped",
})
StageCommitStatus = Literal["committed", "infeasible", "rejected_by_policy", "skipped"]
COMPARISON_POLICIES: frozenset[str] = frozenset({
    "monotonic_optimization", "diagnostic_unconstrained", "simulation_only",
})
ComparisonPolicy = Literal["monotonic_optimization", "diagnostic_unconstrained", "simulation_only"]

CaseInput: TypeAlias = Case | Mapping[str, object]
ModelInput: TypeAlias = str | Path | Mapping[str, object]
HardwareInput: TypeAlias = str | Mapping[str, object]



_LAZY_STRUCTURE: Any = object()


class _LazyStructureCell:
    """Private thread-safe lazy cache for deferred ``graph_id`` and frozen ``structure_payload``."""

    __slots__ = ("_lock", "_builder", "_graph_id", "_payload", "_has_graph_id", "_has_payload")

    def __init__(
        self,
        builder: Callable[[bool], tuple[str, JsonObject | None]],
        /,
    ) -> None:
        self._lock = threading.Lock()
        self._builder: Callable[[bool], tuple[str, JsonObject | None]] | None = builder
        self._graph_id: str = ""
        self._payload: JsonObject | None = None
        self._has_graph_id = False
        self._has_payload = False

    def cached_graph_id(self) -> str | None:
        return self._graph_id if self._has_graph_id else None

    def graph_id(self) -> str:
        if self._has_graph_id:
            return self._graph_id
        with self._lock:
            if not self._has_graph_id:
                builder = self._builder
                assert builder is not None
                gid, _ = builder(False)
                self._graph_id = gid
                self._has_graph_id = True
                if self._has_payload:
                    self._builder = None
            return self._graph_id

    def structure_payload(self) -> JsonObject | None:
        if self._has_payload:
            return self._payload
        with self._lock:
            if not self._has_payload:
                builder = self._builder
                assert builder is not None
                gid, payload = builder(True)
                self._graph_id = gid
                self._has_graph_id = True
                self._payload = payload
                self._has_payload = True
                self._builder = None
            return self._payload


@dataclass(frozen=True, slots=True)
class _StepRequestFields:

    phase: Phase
    tokens: int = 1
    context: int = 0
    sequences: int | tuple[int, ...] = 1
    scope: Scope = "body"
    media_tokens_per_sequence: int | None = None
    draft_prepare: bool = False
    requests: tuple[RequestView, ...] = ()
    padded_tokens: int = 0
    layout: str = ""


@dataclass(frozen=True, slots=True, init=False)
class StepRequest(_StepRequestFields):
    """Fixed-geometry step evaluation request."""

    def __init__(
        self, phase: Phase, tokens: int = 1, context: int = 0,
        sequences: int | tuple[int, ...] = 1, scope: Scope = "body",
        media_tokens_per_sequence: int | None = None, draft_prepare: bool = False,
        requests: Sequence[RequestView] = (), padded_tokens: int = 0, layout: str = "",
    ) -> None:
        _StepRequestFields.__init__(
            self, phase, tokens, context, sequences, scope, media_tokens_per_sequence,
            draft_prepare, tuple(requests), padded_tokens, layout,
        )


@dataclass(frozen=True, slots=True)
class ReplayOptions:
    """Execution replay controls for step and service evaluations."""

    include_submission: bool = False
    isolated: bool = False
    event_limit: int = 0
    deadline_mono: float | None = None


@dataclass(frozen=True, slots=True)
class OpOccurrence:
    """Unique execution-graph occurrence coordinates."""

    replica: int
    stage: int
    rank: int | None
    op_id: str


@dataclass(frozen=True, slots=True)
class WorkItem:
    """Typed single-resource physical work entry."""

    resource: str
    unit: WorkUnit
    amount: float
    dtype: str | None = None


@dataclass(frozen=True, slots=True)
class PipelinePhase:
    """One named stage inside a fused or composite operator pipeline."""

    phase_id: str
    after: tuple[str, ...]
    work: tuple[WorkItem, ...]
    cohort: Literal[0, 1] | None = None
    slot: int | None = None


@dataclass(frozen=True, slots=True)
class FusedPipelineSpec:
    """Pre-lowering pipeline structure attached directly to ``OperatorPlan``."""

    family: str
    implementation: str
    phases: tuple[PipelinePhase, ...]
    sources: tuple[SourceRef, ...] = ()
    repeats: int = 1


@dataclass(frozen=True, slots=True)
class FusedPipelineDescriptor:
    """Evaluated occurrence-bound pipeline descriptor for downstream inspection."""

    owner: OpOccurrence
    family: str
    implementation: str
    member_op_ids: tuple[str, ...]
    absorbed_source_op_ids: tuple[str, ...]
    phases: tuple[PipelinePhase, ...]
    sources: tuple[SourceRef, ...]
    repeats: int = 1
    member_occurrences: tuple[OpOccurrence, ...] = ()


@dataclass(frozen=True, slots=True)
class WaveBreakdown:
    """Exposed critical-path clocks and wave occupancy summary."""

    waves: int
    active_owners: int
    total_owners: int
    tail_owners: int
    cube_ms: float
    vector_ms: float
    memory_ms: float
    communication_ms: float
    control_ms: float
    overlap_ratio: float


@dataclass(frozen=True, slots=True)
class OperatorSequenceRow:
    """One executed operator occurrence on the realized step timeline."""

    occurrence: OpOccurrence
    ordinal: int
    family: str
    implementation: str
    predecessors: tuple[OpOccurrence, ...]
    stream: StreamId
    shape: tuple[int, ...]
    dtype: str
    work: tuple[WorkItem, ...]
    ready_ms: float | None
    start_ms: float | None
    end_ms: float | None
    isolated_ms: float | None = None
    wave: WaveBreakdown | None = None
    kernel_binding: KernelBinding | None = None
    precision_abi: TensorPrecisionABI | None = None
    recipe: str = ""
    op_spec: OpSpec | None = field(
        default=None, repr=False, compare=False, metadata={"wire": False},
    )
    sources: tuple[SourceRef, ...] = field(
        default=(), repr=False, compare=False, metadata={"wire": False},
    )
    transport_obligations: JsonObject | None = field(
        default=None, repr=False, compare=False, metadata={"wire": False},
    )
    reshard_action: ReshardAction | None = field(
        default=None, repr=False, compare=False, metadata={"wire": False},
    )
    transport_bound_ms: float | None = field(
        default=None, repr=False, compare=False, metadata={"wire": False},
    )


@dataclass(frozen=True, slots=True)
class AlignedSequenceTable:
    """Ordered operator sequence table aligned across evaluated tiers."""

    graph_id: str
    phase: Phase
    rows: tuple[OperatorSequenceRow, ...]
    tier_spans_ms: tuple[tuple[Tier, float], ...] = ()


@dataclass(frozen=True, slots=True)
class StepEvaluation:
    """Authoritative single-tier step evaluation from ``runtime.Engine``."""

    graph_id: str
    request: StepRequest
    tier: Tier
    span_ms: float
    operators: tuple[OperatorSequenceRow, ...]
    pipelines: tuple[FusedPipelineDescriptor, ...]
    wave_breakdown: WaveBreakdown | None = None
    accel_backend: str = ""
    native_steps: int = 0
    primitive_table: object | None = field(
        default=None, repr=False, compare=False, kw_only=True, metadata={"wire": False},
    )
    streams: tuple[StreamPlan, ...] = field(
        default=(), repr=False, compare=False, kw_only=True, metadata={"wire": False},
    )
    execution_stage: ExecutionStage | None = field(
        default=None, kw_only=True, metadata={"wire": False},
    )
    stack_id: str = field(
        default="", kw_only=True, metadata={"wire": False},
    )
    scenario_digest: str = field(
        default="", kw_only=True, metadata={"wire": False},
    )
    quant_plan_digest: str = field(
        default="", kw_only=True, metadata={"wire": False},
    )
    lowering_plan_digest: str = field(
        default="", kw_only=True, metadata={"wire": False},
    )
    primitive_table_digest: str = field(
        default="", kw_only=True, metadata={"wire": False},
    )
    effective_case: Case | None = field(
        default=None, repr=False, compare=False, kw_only=True, metadata={"wire": False},
    )
    transport_obligations: JsonObject = field(
        default_factory=FrozenJsonMapping, repr=False, compare=False, kw_only=True, metadata={"wire": False},
    )
    _lazy_graph_id: _LazyStructureCell | None = field(
        default=None, repr=False, compare=False, kw_only=True, metadata={"wire": False},
    )

    def __getattribute__(self, name: str) -> object:
        value = object.__getattribute__(self, name)
        if name == "graph_id" and value is _LAZY_STRUCTURE:
            cell = object.__getattribute__(self, "_lazy_graph_id")
            if cell is not None:
                return cell.graph_id()
        return value

    def __reduce__(self):
        wire_args = (
            self.graph_id, self.request, self.tier, self.span_ms,
            self.operators, self.pipelines, self.wave_breakdown,
            self.accel_backend, self.native_steps,
        )
        seam_meta = (
            self.execution_stage,
            self.stack_id,
            self.scenario_digest,
            self.quant_plan_digest,
            self.lowering_plan_digest,
            self.primitive_table_digest,
            self.effective_case,
            self.transport_obligations,
        )
        return (_unpickle_step_evaluation, (wire_args, self.streams, self.primitive_table, seam_meta))


def _unpickle_step_evaluation(
    wire_args: tuple[object, ...],
    streams: tuple[StreamPlan, ...],
    pt_state: object,
    seam_meta: tuple[object, ...] = (None, "", "", "", "", "", None, FrozenJsonMapping()),
) -> StepEvaluation:
    if len(seam_meta) >= _STEP_EVAL_SEAM_META_LEN:
        stage, stack_id, scen_dig, quant_dig, low_dig, pt_dig, eff_case, trans_obs = seam_meta[:_STEP_EVAL_SEAM_META_LEN]
    else:
        stage, stack_id, scen_dig, quant_dig, low_dig, pt_dig, eff_case = seam_meta
        trans_obs = FrozenJsonMapping()
    return StepEvaluation(
        *wire_args,
        primitive_table=pt_state,
        streams=streams,
        execution_stage=stage,  # type: ignore[arg-type]
        stack_id=str(stack_id),
        scenario_digest=str(scen_dig),
        quant_plan_digest=str(quant_dig),
        lowering_plan_digest=str(low_dig),
        primitive_table_digest=str(pt_dig),
        effective_case=eff_case,  # type: ignore[arg-type]
        transport_obligations=trans_obs if isinstance(trans_obs, Mapping) else FrozenJsonMapping(),  # type: ignore[arg-type]
    )


@dataclass(frozen=True, slots=True)
class ThreeTierEvaluation:
    """Aligned three-tier (unmerge / mainline / should_achieve) causal evaluation."""

    unmerge: StepEvaluation
    mainline: StepEvaluation
    should_achieve: StepEvaluation
    certified_lower_bound_ms: float = 0.0
    aligned_table: AlignedSequenceTable | None = None


ThreeTierComparison = ThreeTierEvaluation


@dataclass(frozen=True, slots=True)
class ServiceEvaluation:
    """Whole-service simulation outcome."""

    summary: JsonObject
    completed_requests: int
    emitted_tokens: int
    span_ms: float


@dataclass(frozen=True, slots=True)
class SlaRequest:
    """SLA concurrency sizing request."""

    step: StepRequest
    latency_ms: float
    max_sequences_per_dp: int
    output_budget: int


@dataclass(frozen=True, slots=True)
class SlaCandidate:
    """One feasible or infeasible SLA sizing candidate."""

    hardware: str
    sequences_per_dp: int
    span_ms: float
    throughput_tokens_s: float
    fits_memory: bool


@dataclass(frozen=True, slots=True)
class SlaEvaluation:
    """SLA solver output with best feasible candidate and full candidate set."""

    best: SlaCandidate | None
    candidates: tuple[SlaCandidate, ...]


@dataclass(frozen=True, slots=True)
class SweepRequest:
    """Topology or P/D disaggregation Pareto sweep request."""

    sla: SlaRequest
    device_counts: tuple[int, ...]
    mode: Literal["topology", "pd"] = "topology"


@dataclass(frozen=True, slots=True)
class TopologyPoint:
    """One Pareto-evaluated parallel deployment point."""

    device_count: int
    parallel: tuple[tuple[str, int], ...]
    decode_parallel: tuple[tuple[str, int], ...] | None
    span_ms: float
    throughput_tokens_s: float
    fits_memory: bool


@dataclass(frozen=True, slots=True)
class TopologySweepResult:
    """Pareto frontier over evaluated topology candidates."""

    evaluated_count: int
    frontier: tuple[TopologyPoint, ...]


@dataclass(frozen=True, slots=True)
class StructureRequest:
    """Pure structural export request without executing timing replay."""

    step: StepRequest
    replicas: tuple[int, ...] | None = None
    expand_calls: bool = True
    native_evidence: bool = False
    source: JsonObject | None = None


@dataclass(frozen=True, slots=True)
class StructureExport:
    """Canonical hashed structure export sealed by ``graph_id``."""

    graph_id: str
    payload: JsonObject


def coerce_stream(value: str | None) -> StreamId:
    """Return a validated stream label, defaulting empty values to ``main``."""
    if value is None or value == "":
        return MAIN_STREAM
    return validate_stream_id(value, "stream")


@dataclass(frozen=True, slots=True)
class RankOps:
    """One replica's immutable operator sequence."""

    replica: int
    ops: tuple[OpSpec, ...]


@dataclass(frozen=True, slots=True)
class LoweringRequest:
    """Unified lowering input covering fixed step, serving iterations, or explicit ops."""

    step: StepRequest | None = None
    iterations: tuple[tuple[int, IterationPlan], ...] = ()
    declared_ops: tuple[RankOps, ...] = ()
    tier: Tier = "mainline"
    apply_body_defaults: bool = True
    production_capture: bool = False
    stack: str | None = None
    scenario_contract: ScenarioContract | None = None
    runtime_quant_plan: RuntimeQuantPlan | None = None
    stack_lowering_plan: StackLoweringPlan | None = None

    def __post_init__(self) -> None:
        active = int(self.step is not None) + int(bool(self.iterations)) + int(bool(self.declared_ops))
        if active != 1:
            raise ModelingError(f"lowering_request_requires_exactly_one_input:{active}")
        if self.tier not in {"unmerge", "mainline", "should_achieve"}:
            raise ModelingError(f"lowering_request_invalid_tier:{self.tier}")
        if self.scenario_contract is not None and not isinstance(self.scenario_contract, ScenarioContract):
            raise ModelingError("lowering_request_invalid_scenario_contract")
        if self.runtime_quant_plan is not None and not isinstance(self.runtime_quant_plan, RuntimeQuantPlan):
            raise ModelingError("lowering_request_invalid_runtime_quant_plan")
        if self.stack_lowering_plan is not None and not isinstance(self.stack_lowering_plan, StackLoweringPlan):
            raise ModelingError("lowering_request_invalid_stack_lowering_plan")
        if (
            self.scenario_contract is not None
            and self.runtime_quant_plan is not None
            and self.scenario_contract.quant_plan.plan_digest != self.runtime_quant_plan.plan_digest
        ):
            raise ModelingError("lowering_request_quant_plan_mismatch")
        if (
            self.scenario_contract is not None
            and self.stack_lowering_plan is not None
            and self.scenario_contract.lowering_plan.plan_digest != self.stack_lowering_plan.plan_digest
        ):
            raise ModelingError("lowering_request_lowering_plan_mismatch")


@dataclass(frozen=True, slots=True)
class ResolvedBase:
    """Resolved immutable case, stack binding, and provenance ready for rewrite."""

    case: Case
    request: LoweringRequest
    stack: StackIdentity | None
    recipe_origins: tuple[tuple[str, OriginKind], ...]
    sources: tuple[SourceRef, ...]
    scenario_contract: ScenarioContract | None = None
    runtime_quant_plan: RuntimeQuantPlan | None = None
    stack_lowering_plan: StackLoweringPlan | None = None


def _exact_int(value: object, code: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(f"{code}:{value!r}")
    if minimum is not None and value < minimum:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _req_nonempty_str(value: object, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(code)
    return value.strip()


@dataclass(frozen=True, slots=True)
class _SubStageReceiptFields:

    substage_id: str
    owner: str
    exposed_ns: int
    stream: StreamId = MAIN_STREAM


@dataclass(frozen=True, slots=True, init=False)
class SubStageReceipt(_SubStageReceiptFields):
    """One named sub-stage exposed-time attribution entry inside a ``StageReceipt``."""

    def __init__(
        self, substage_id: str, owner: str, exposed_ns: int, stream: StreamId = MAIN_STREAM,
    ) -> None:
        _SubStageReceiptFields.__init__(
            self,
            _req_nonempty_str(substage_id, "substage_receipt_id_required"),
            _req_nonempty_str(owner, "substage_receipt_owner_required"),
            _exact_int(exposed_ns, "substage_receipt_exposed_ns_invalid", minimum=0),
            coerce_stream(stream),
        )


@dataclass(frozen=True, slots=True)
class _StageReceiptFields:
    stage_id: StageId
    stack_track: StackTrack
    start_tick_ns: int
    end_tick_ns: int
    span_ns: int
    l_star_ns: int
    l_star_valid: bool
    execution_key_sha256: str
    plan_sha256: str
    idle_or_wait_ns: int
    exposed_ns_by_occ: tuple[tuple[str, int], ...] = ()
    committed_case_digest: str = ""
    status: StageCommitStatus = "committed"
    primitive_table_digest: str = ""
    step_eval: StepEvaluation | None = None
    memory_receipt: ResidentMemoryReceipt | None = None
    sub_stage_receipts: tuple[SubStageReceipt, ...] = ()
    rejection_reason: str = ""
    bound_scope: BoundScope = "current_op"


@dataclass(frozen=True, slots=True, init=False)
class StageReceipt(_StageReceiptFields):
    """Exact integer-nanosecond execution and conservation receipt for one canonical stage."""

    def __init__(
        self, stage_id: StageId, stack_track: StackTrack, start_tick_ns: int, end_tick_ns: int,
        span_ns: int, l_star_ns: int, l_star_valid: bool, execution_key_sha256: str,
        plan_sha256: str, idle_or_wait_ns: int, exposed_ns_by_occ: Sequence[tuple[str, int]] = (),
        committed_case_digest: str = "", status: StageCommitStatus = "committed",
        primitive_table_digest: str = "", step_eval: StepEvaluation | None = None,
        memory_receipt: ResidentMemoryReceipt | None = None,
        sub_stage_receipts: Sequence[SubStageReceipt] = (), rejection_reason: str = "",
        bound_scope: BoundScope = "current_op",
    ) -> None:
        occ_rows = tuple(
            (_req_nonempty_str(occ_id, "stage_receipt_occ_id_required"),
             _exact_int(ns, "stage_receipt_occ_ns_invalid", minimum=0))
            for occ_id, ns in exposed_ns_by_occ
        )
        _StageReceiptFields.__init__(
            self, stage_id, stack_track, start_tick_ns, end_tick_ns, span_ns, l_star_ns,
            l_star_valid, execution_key_sha256, plan_sha256, idle_or_wait_ns, occ_rows,
            committed_case_digest, status, primitive_table_digest, step_eval, memory_receipt,
            tuple(sub_stage_receipts), rejection_reason, bound_scope,
        )
        self._validate()

    def _validate(self) -> None:
        if self.bound_scope not in BOUND_SCOPES:
            raise ModelingError(f"stage_receipt_bound_scope_invalid:{self.bound_scope!r}")
        if self.stage_id not in CANONICAL_STAGE_IDS:
            raise ModelingError(f"stage_receipt_stage_id_invalid:{self.stage_id!r}")
        if self.stack_track not in STACK_TRACKS:
            raise ModelingError(f"stage_receipt_stack_track_invalid:{self.stack_track!r}")
        if self.status not in STAGE_COMMIT_STATUSES:
            raise ModelingError(f"stage_receipt_status_invalid:{self.status!r}")
        start_ns = _exact_int(self.start_tick_ns, "stage_receipt_start_tick_invalid", minimum=0)
        end_ns = _exact_int(self.end_tick_ns, "stage_receipt_end_tick_invalid", minimum=0)
        span_ns = _exact_int(self.span_ns, "stage_receipt_span_ns_invalid", minimum=0)
        l_star_ns = _exact_int(self.l_star_ns, "stage_receipt_l_star_ns_invalid", minimum=0)
        idle_ns = _exact_int(self.idle_or_wait_ns, "stage_receipt_idle_ns_invalid", minimum=0)
        if not isinstance(self.l_star_valid, bool):
            raise ModelingError("stage_receipt_l_star_valid_flag_invalid")
        if end_ns < start_ns or span_ns != end_ns - start_ns:
            raise ModelingError(
                f"stage_receipt_tick_span_mismatch:start={start_ns}:end={end_ns}:span={span_ns}"
            )
        if not all(isinstance(row, SubStageReceipt) for row in self.sub_stage_receipts):
            raise ModelingError("stage_receipt_sub_stage_receipts_invalid")
        if self.step_eval is not None and not isinstance(self.step_eval, StepEvaluation):
            raise ModelingError("stage_receipt_step_eval_invalid")
        if self.status == "committed":
            _req_nonempty_str(self.execution_key_sha256, "stage_receipt_execution_key_required")
            _req_nonempty_str(self.primitive_table_digest, "stage_receipt_primitive_table_digest_required")
            if (
                self.step_eval is not None
                and self.step_eval.primitive_table_digest != self.primitive_table_digest
            ):
                raise ModelingError("stage_receipt_primitive_table_digest_mismatch")
            if not self.l_star_valid:
                raise ModelingError(f"stage_receipt_committed_requires_valid_l_star:{self.stage_id}")
            if l_star_ns > span_ns:
                raise ModelingError(
                    f"stage_receipt_l_star_exceeds_span:l_star={l_star_ns}>span={span_ns}"
                )
            accounted = sum(ns for _, ns in self.exposed_ns_by_occ) + idle_ns
            if accounted != span_ns:
                raise ModelingError(
                    f"stage_receipt_observer_conservation_failed:stage={self.stage_id}:"
                    f"accounted={accounted}!=span={span_ns}:residual={span_ns - accounted}"
                )
        else:
            if (
                self.step_eval is not None
                and self.step_eval.primitive_table_digest
                and self.primitive_table_digest
                and self.step_eval.primitive_table_digest != self.primitive_table_digest
            ):
                raise ModelingError("stage_receipt_primitive_table_digest_mismatch")
            if not isinstance(self.rejection_reason, str) or not self.rejection_reason.strip():
                raise ModelingError(f"stage_receipt_non_committed_requires_reason:{self.stage_id}:{self.status}")

    @property
    def span_ms(self) -> float:
        return self.span_ns / float(NS_PER_MS)

    @property
    def l_star_ms(self) -> float:
        return self.l_star_ns / float(NS_PER_MS)

    @property
    def headroom_ns(self) -> int:
        return self.span_ns - self.l_star_ns


def validate_dual_track_bound_chains(
    bounds: DualTrackBoundSummary,
    *,
    require_positive_global: bool = False,
) -> bool:
    """Verify both canonical dual-track chains without clamping.

    Enforces ``0 < L_g <= L_cur,ship <= U_cur <= T_sim`` and
    ``0 < L_g <= L_cur,fused <= U_fused <= U_cur <= T_sim`` (with ``0 <= L_g``
    when ``require_positive_global`` is False).
    """
    if not isinstance(bounds, DualTrackBoundSummary):
        raise ModelingError(f"dual_track_bounds_invalid:{type(bounds).__name__}")
    if require_positive_global and bounds.l_global_ns <= 0:
        raise ModelingError(f"dual_track_global_bound_nonpositive:{bounds.l_global_ns}")
    if not (bounds.l_global_ns <= bounds.l_cur_ship_ns <= bounds.u_cur_ns <= bounds.t_sim_ns):
        raise ModelingError("dual_track_left_chain_violated")
    if not (bounds.l_global_ns <= bounds.l_cur_fused_ns <= bounds.u_fused_ns <= bounds.u_cur_ns <= bounds.t_sim_ns):
        raise ModelingError("dual_track_right_chain_violated")
    return True


def _validate_engine_bounds(
    scope: BoundScope, bounds: DualTrackBoundSummary | None,
) -> None:
    if scope not in BOUND_SCOPES:
        raise ModelingError(f"engine_receipt_bound_scope_invalid:{scope!r}")
    if bounds is not None:
        if not isinstance(bounds, DualTrackBoundSummary):
            raise ModelingError("engine_receipt_dual_track_bounds_invalid")
        validate_dual_track_bound_chains(bounds)


def _validate_engine_stages(
    stages: tuple[StageReceipt, ...], primitive_digest: str, policy: ComparisonPolicy,
) -> None:
    if not stages or not all(isinstance(stage, StageReceipt) for stage in stages):
        raise ModelingError("engine_receipt_stages_invalid")
    stage_ids = [stage.stage_id for stage in stages]
    if len(set(stage_ids)) != len(stage_ids):
        raise ModelingError("engine_receipt_duplicate_stage_id")
    order_indices = [CANONICAL_STAGE_IDS.index(stage_id) for stage_id in stage_ids]
    if order_indices != sorted(order_indices) or stage_ids[0] != CANONICAL_STAGE_IDS[0]:
        raise ModelingError(f"engine_receipt_stage_order_invalid:{stage_ids!r}")
    for stage in stages:
        committed = stage.status == "committed"
        if (committed or stage.primitive_table_digest) and stage.primitive_table_digest != primitive_digest:
            raise ModelingError(f"engine_receipt_shared_primitive_table_violated:{stage.stage_id}")
        if stage.step_eval is not None:
            actual = stage.step_eval.primitive_table_digest
            if (committed or actual) and actual != primitive_digest:
                raise ModelingError(f"engine_receipt_step_eval_primitive_table_violated:{stage.stage_id}")
        if policy == "simulation_only" and committed and stage.stage_id == "stage3_target_after":
            raise ModelingError("engine_receipt_simulation_forbids_committed_stage3_target")


def _engine_endpoints(
    stages: tuple[StageReceipt, ...], deltas: Sequence[int], endpoints: Sequence[tuple[str, int]],
    final_bound_ns: int,
) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...], int]:
    base = stages[0]
    if base.status != "committed":
        raise ModelingError("engine_receipt_before_merged_must_be_committed")
    by_id = {stage.stage_id: stage for stage in stages}
    spans = [base.span_ns]
    last_committed = base
    for stage_id in CANONICAL_STAGE_IDS[1:]:
        stage = by_id.get(stage_id)
        if stage is not None and stage.status == "committed":
            last_committed = stage
        spans.append(last_committed.span_ns)
    expected_deltas = tuple(before - after for before, after in pairwise(spans))
    if deltas:
        provided = tuple(_exact_int(delta, "engine_receipt_delta_invalid") for delta in deltas)
        if provided != expected_deltas:
            raise ModelingError(f"engine_receipt_telescoping_mismatch:got={provided}:expected={expected_deltas}")
    if sum(expected_deltas) != spans[0] - spans[-1]:
        raise ModelingError("engine_receipt_telescoping_sum_mismatch")
    expected_endpoints = tuple((stage.stage_id, stage.span_ns) for stage in stages)
    if endpoints:
        provided_endpoints = tuple(
            (_req_nonempty_str(key, "engine_receipt_endpoint_key_invalid"),
             _exact_int(value, "engine_receipt_endpoint_ns_invalid", minimum=0))
            for key, value in endpoints
        )
        if provided_endpoints != expected_endpoints:
            raise ModelingError(
                f"engine_receipt_endpoints_mismatch:got={provided_endpoints}:expected={expected_endpoints}"
            )
    bound = _exact_int(final_bound_ns, "engine_receipt_final_bound_invalid", minimum=0)
    if last_committed.l_star_ns > 0:
        if bound and bound != last_committed.l_star_ns:
            raise ModelingError(
                f"engine_receipt_final_bound_mismatch:bound={bound}!=l_star={last_committed.l_star_ns}"
            )
        bound = last_committed.l_star_ns
    if bound > last_committed.span_ns:
        raise ModelingError(
            f"engine_receipt_final_bound_exceeds_span:bound={bound}>span={last_committed.span_ns}"
        )
    return expected_deltas, expected_endpoints, bound


@dataclass(frozen=True, slots=True)
class _EngineStepReceiptFields:

    scenario_digest: str
    primitive_table_digest: str
    comparison_policy: ComparisonPolicy
    stages: tuple[StageReceipt, ...]
    telescoping_deltas_ns: tuple[int, ...] = ()
    endpoints: tuple[tuple[str, int], ...] = ()
    final_bound_ns: int = 0
    bound_scope: BoundScope = "current_op"
    dual_track_bounds: DualTrackBoundSummary | None = None


@dataclass(frozen=True, slots=True, init=False)
class EngineStepReceipt(_EngineStepReceiptFields):
    """Single-Engine 4-stage causal waterfall receipt with exact 0 ns integer telescoping."""

    def __init__(
        self, scenario_digest: str, primitive_table_digest: str, comparison_policy: ComparisonPolicy,
        stages: Sequence[StageReceipt], telescoping_deltas_ns: Sequence[int] = (),
        endpoints: Sequence[tuple[str, int]] = (), final_bound_ns: int = 0,
        bound_scope: BoundScope = "current_op", dual_track_bounds: DualTrackBoundSummary | None = None,
    ) -> None:
        _validate_engine_bounds(bound_scope, dual_track_bounds)
        scenario_digest = _req_nonempty_str(scenario_digest, "engine_receipt_scenario_digest_required")
        primitive_table_digest = _req_nonempty_str(
            primitive_table_digest, "engine_receipt_primitive_digest_required",
        )
        if comparison_policy not in COMPARISON_POLICIES:
            raise ModelingError(f"engine_receipt_comparison_policy_invalid:{comparison_policy!r}")
        stages = tuple(stages)
        _validate_engine_stages(stages, primitive_table_digest, comparison_policy)
        deltas, endpoints, bound = _engine_endpoints(
            stages, telescoping_deltas_ns, endpoints, final_bound_ns,
        )
        _EngineStepReceiptFields.__init__(
            self, scenario_digest, primitive_table_digest, comparison_policy,
            stages, deltas, endpoints, bound, bound_scope, dual_track_bounds,
        )
        self.assert_zero_ns_empty_identity()
        if comparison_policy == "monotonic_optimization":
            self.assert_stage_monotonicity()

    def stage_for(self, stage_id: StageId) -> StageReceipt | None:
        for stage in self.stages:
            if stage.stage_id == stage_id:
                return stage
        return None

    def assert_stage_monotonicity(self) -> bool:
        """Verify non-increasing integer span_ns across committed stages and valid L* bounds."""
        committed = [s for s in self.stages if s.status == "committed"]
        for prev, curr in pairwise(committed):
            if curr.span_ns > prev.span_ns:
                raise ModelingError(
                    f"engine_receipt_stage_monotonicity_violated:"
                    f"{prev.stage_id}({prev.span_ns})<{curr.stage_id}({curr.span_ns})"
                )
        for stage in committed:
            if not stage.l_star_valid or stage.l_star_ns > stage.span_ns:
                raise ModelingError(f"engine_receipt_stage_l_star_invalid:{stage.stage_id}")
        return True

    def assert_zero_ns_empty_identity(self) -> bool:
        """Verify identical execution keys and plans yield an exact 0 ns span delta."""
        committed = [s for s in self.stages if s.status == "committed"]
        for prev, curr in pairwise(committed):
            same_key = prev.execution_key_sha256 == curr.execution_key_sha256
            same_plan = prev.plan_sha256 == curr.plan_sha256
            if same_key and same_plan and prev.span_ns != curr.span_ns:
                raise ModelingError(
                    f"engine_receipt_empty_identity_nonzero_delta:"
                    f"{prev.stage_id}({prev.span_ns})!={curr.stage_id}({curr.span_ns})"
                )
        return True


def aligned_table_for(
    step: StepEvaluation,
    *,
    tier_spans: Sequence[tuple[Tier, float]] = (),
) -> AlignedSequenceTable:
    """Build an ``AlignedSequenceTable`` anchored to one step evaluation."""
    return AlignedSequenceTable(
        graph_id=step.graph_id,
        phase=step.request.phase,
        rows=step.operators,
        tier_spans_ms=tuple(tier_spans),
    )


__all__ = [
    "AlignedSequenceTable",
    "CANONICAL_STAGE_DELTA_COUNT",
    "CANONICAL_STAGE_IDS",
    "COMPARISON_POLICIES",
    "CaseInput",
    "ComparisonPolicy",
    "DEFAULT_STACK_NAME",
    "EngineStepReceipt",
    "FrozenJsonMapping",
    "FusedPipelineDescriptor",
    "FusedPipelineSpec",
    "HardwareInput",
    "JsonObject",
    "JsonValue",
    "LoweringRequest",
    "ModelInput",
    "NS_PER_MS",
    "OpOccurrence",
    "OperatorSequenceRow",
    "OriginKind",
    "Phase",
    "PipelinePhase",
    "RankOps",
    "ReplayOptions",
    "ResolvedBase",
    "STAGE_COMMIT_STATUSES",
    "Scope",
    "ServiceEvaluation",
    "SlaCandidate",
    "SlaEvaluation",
    "SlaRequest",
    "StageCommitStatus",
    "StageId",
    "StageReceipt",
    "StepEvaluation",
    "StepRequest",
    "StructureExport",
    "StructureRequest",
    "SubStageReceipt",
    "SweepRequest",
    "ThreeTierComparison",
    "ThreeTierEvaluation",
    "Tier",
    "TopologyPoint",
    "TopologySweepResult",
    "WaveBreakdown",
    "WorkItem",
    "WorkUnit",
    "aligned_table_for",
    "coerce_stream",
    "freeze_json",
    "json_payload",
    "validate_dual_track_bound_chains",
]


@dataclass(frozen=True, slots=True)
class LayerCohortSpec:
    """One structural cohort of native body layers preserving exact ``0..L-1`` indices."""

    cohort_index: int
    stage: int
    representative_layer: int
    layer_indices: tuple[int, ...]
    representative_plan: LayerPlan
    signature: tuple[Any, ...]

    @property
    def count(self) -> int:
        return len(self.layer_indices)


@dataclass(frozen=True, slots=True)
class LayerCohortPlan:
    """Canonical non-destructive structural cohort plan over native layers ``0..L-1``."""

    cohorts: tuple[LayerCohortSpec, ...]
    cohort_by_layer: Mapping[int, int]
    stage_counts: tuple[int, ...]
    total_target_layers: int
    total_draft_layers: int

    def layer_weights_by_rep(self) -> dict[int, int]:
        return {c.representative_layer: c.count for c in self.cohorts}
