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
from dataclasses import dataclass, field, replace
from enum import StrEnum
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypedDict

from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.ir.types import DeploymentRole
from mindie_agent.contracts.ir.types import Phase as Phase
from mindie_agent.contracts.stage_e_admission import (
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
)
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_execution_contracts import OpMemoryContract
from mindie_agent.sim.ir.op_extended_contracts import RegionTensorObligation
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    LookupResult,
    Metric,
    Slot,
)
from mindie_agent.sim.ir.total_values import (
    JsonObject as CanonicalJsonObject,
)
from mindie_agent.sim.ir.total_values import (
    JsonValue as WireJsonValue,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef, datapath_for_die
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonMapping,
    freeze_json,
    json_payload,
)
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonObject as JsonObject,
)
from mindie_agent.sim.schema.json_codec import (
    FrozenJsonValue as JsonValue,
)
from mindie_agent.sim.schema.json_codec import (
    freeze_json_dedup as freeze_json_dedup,
)
from mindie_agent.sim.schema.json_wire import JsonObject as WireJsonObject
from mindie_agent.sim.schema.json_wire import WireEncoder, is_wire_null
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import ReshardAction
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.scenario_contracts import (
    BOUND_SCOPES,
    BoundScope,
    DualTrackBoundSummary,
    ExecutionStage,
    ScenarioContract,
)
from mindie_agent.sim.schema.stack_contracts import (
    STACK_TRACKS,
    RuntimeQuantPlan,
    StackLoweringPlan,
    StackTrack,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from .physical_mechanisms import MAIN_STREAM, StreamId, StreamPlan, validate_stream_id

if TYPE_CHECKING:
    from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
    from mindie_agent.sim.ir.pipeline_schedule import KernelPipelineSchedule
    from mindie_agent.sim.schema.memory import ResidentMemoryReceipt


class StackIdentity(Protocol):
    @property
    def name(self) -> str: ...


class PrimitiveTableLike(Protocol):
    """Identity of the calibration table carried by a step evaluation."""

    @property
    def envelope_sha256(self) -> str: ...


Scope = Literal["body", "model"]
Tier = Literal["unmerge", "mainline", "should_achieve"]
WorkUnit = Literal["bytes", "flop", "op", "instruction"]
OriginKind = Literal["caller", "stack_profile", "body_default"]
NS_PER_MS = 1_000_000
MS_PER_SECOND = 1_000
NS_PER_SECOND = MS_PER_SECOND * NS_PER_MS
BINARY64_ULP_SHIFT = 52
C11_ULP_GUARD_FACTOR = 8
ENDPOINT_ROUND_GUARD_NS = 2
BARRIER_EPS_US = 1e-3
ARCH35_TOKENS = frozenset({"A5", "ARCH35", "DAV_3510", "NPU_ARCH_3510"})
ARCH22_TOKENS = frozenset({"A3", "ARCH22"})
ARCH20_TOKENS = frozenset({"A2", "ARCH20"})
_HIDDEN_WIRE: Mapping[str, bool] = MappingProxyType({"wire": False})
ACCEPTANCE_ANCHOR_FAMILIES = frozenset({"acceptance", "sampling"})
TAIL_COMMIT_FAMILIES = frozenset({"token_commit", "recover_ssm_commit"})


def inward_floor_ns(d_ns: Fraction) -> int:
    """Floor rational nanoseconds inward by the C11 binary64 ULP + endpoint guard."""
    if type(d_ns) is Fraction:
        if d_ns.numerator <= 0:
            return 0
    elif d_ns <= 0:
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


@dataclass(frozen=True, slots=True)
class OccurrenceTopology:
    occurrence: OpOccurrence
    op_id: str
    family: str
    predecessors: tuple[OpOccurrence, ...]
    declared_dependencies: tuple[str, ...]
    start_us: float
    end_us: float
    draft: bool
    acceptance_commit: bool


def is_draft_record(record: OccurrenceTopology) -> bool:
    return record.draft


def is_acceptance_commit_record(record: OccurrenceTopology) -> bool:
    return not record.draft and record.acceptance_commit


def compute_acceptance_tail_closure(
    records: Sequence[OccurrenceTopology],
) -> frozenset[OpOccurrence]:
    """Compute exact causal ``target_tail`` closure on the full DAG BEFORE layer folding."""
    if not records:
        return frozenset()
    occ_by_op_key: dict[tuple[int, str], OpOccurrence] = {}
    is_draft_occ: dict[OpOccurrence, bool] = {}
    preds_by_occ: dict[OpOccurrence, list[OpOccurrence]] = {}
    occ_order: list[OpOccurrence] = []

    for rec in records:
        occ = rec.occurrence
        oid = rec.op_id
        occ_by_op_key[(occ.replica, oid)] = occ
        is_draft_occ[occ] = is_draft_record(rec)
        occ_order.append(occ)

    closure: set[OpOccurrence] = set()
    for rec in records:
        occ = rec.occurrence
        if is_draft_occ.get(occ, False):
            preds_by_occ[occ] = []
            continue
        oid = rec.op_id
        fam = rec.family.strip().lower()
        if (
            oid in {"accept", "token_commit"}
            or fam in ACCEPTANCE_ANCHOR_FAMILIES
            or fam in TAIL_COMMIT_FAMILIES
            or is_acceptance_commit_record(rec)
        ):
            closure.add(occ)
        preds = list(rec.predecessors)
        for dep in rec.declared_dependencies:
            dep_occ = occ_by_op_key.get((occ.replica, dep))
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
    records: Sequence[OccurrenceTopology],
    *,
    barrier_eps_us: float = BARRIER_EPS_US,
    protected_occurrences: frozenset[OpOccurrence] = frozenset(),
) -> list[OccurrenceTopology]:
    """Filter zero-duration barriers while transitively preserving ALL upstream predecessors."""
    del protected_occurrences
    removed_preds: dict[OpOccurrence, tuple[OpOccurrence, ...]] = {}
    kept_raw: list[OccurrenceTopology] = []
    for rec in records:
        occ = rec.occurrence
        oid = rec.op_id
        dur = max(0.0, rec.end_us - rec.start_us)
        fam = rec.family.strip().lower()
        if fam == "barrier" and dur <= barrier_eps_us and oid not in {"accept", "token_commit"}:
            removed_preds[occ] = rec.predecessors
            continue
        kept_raw.append(rec)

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
        dedup = tuple(dict.fromkeys(out, True))
        resolved_cache[occ] = dedup
        return dedup

    kept: list[OccurrenceTopology] = []
    for rec in kept_raw:
        rewired: list[OpOccurrence] = []
        for pred in rec.predecessors:
            rewired.extend(_expand(pred, set()))
        occ = rec.occurrence
        kept.append(replace(rec, predecessors=tuple(dict.fromkeys((p for p in rewired if p != occ), True))))
    return kept


class CanonicalStepStage(StrEnum):
    """Frozen canonical 4-stage engine waterfall identifier."""

    BEFORE_MERGED = "before_merged"
    STAGE1_OPS_CONFIG = "stage1_ops_config"
    STAGE2_UNMERGED_PR = "stage2_unmerged_pr"
    STAGE3_TARGET_AFTER = "stage3_target_after"


CANONICAL_STAGE_IDS: tuple[CanonicalStepStage, ...] = tuple(CanonicalStepStage)
_CANONICAL_STAGE_ORDER: Mapping[CanonicalStepStage, int] = MappingProxyType(
    {stage: index for index, stage in enumerate(CANONICAL_STAGE_IDS)},
)
_CANONICAL_STAGE_BY_VALUE: Mapping[str, CanonicalStepStage] = MappingProxyType(
    {stage.value: stage for stage in CANONICAL_STAGE_IDS},
)
CANONICAL_STAGE_DELTA_COUNT = len(CANONICAL_STAGE_IDS) - 1
StageId: TypeAlias = CanonicalStepStage | Literal[
    "before_merged",
    "stage1_ops_config",
    "stage2_unmerged_pr",
    "stage3_target_after",
]


def _coerce_canonical_stage(value: StageId) -> CanonicalStepStage:
    if isinstance(value, CanonicalStepStage):
        return value
    parsed = _CANONICAL_STAGE_BY_VALUE.get(value)
    if parsed is not None:
        return parsed
    raise ModelingError(f"stage_receipt_stage_id_invalid:{value!r}")
STAGE_COMMIT_STATUSES: frozenset[str] = frozenset({
    "committed", "infeasible", "rejected_by_policy", "skipped",
})
StageCommitStatus = Literal["committed", "infeasible", "rejected_by_policy", "skipped"]
COMPARISON_POLICIES: frozenset[str] = frozenset({
    "monotonic_optimization", "diagnostic_unconstrained", "simulation_only",
})
ComparisonPolicy = Literal["monotonic_optimization", "diagnostic_unconstrained", "simulation_only"]

CaseInput: TypeAlias = Case | Mapping[str, WireJsonValue]
ModelInput: TypeAlias = str | Path | Mapping[str, WireJsonValue]
HardwareInput: TypeAlias = str | Mapping[str, WireJsonValue]



class _LazyStructureCell:
    """Private thread-safe lazy cache for deferred ``graph_id`` and frozen ``structure_payload``."""

    __slots__ = ("_lock", "_builder", "_graph_id", "_payload", "_has_graph_id", "_has_payload")

    def __init__(
        self,
        builder: Callable[[bool], tuple[str, Slot[JsonObject]]],
        /,
    ) -> None:
        self._lock = threading.Lock()
        self._builder = Slot.of(builder)
        self._graph_id: str = ""
        self._payload: Slot[JsonObject] = EMPTY_SLOT
        self._has_graph_id = False
        self._has_payload = False

    def graph_id(self) -> str:
        if self._has_graph_id:
            return self._graph_id
        with self._lock:
            if not self._has_graph_id:
                builder = self._builder.value
                gid, _ = builder(False)
                self._graph_id = gid
                self._has_graph_id = True
                if self._has_payload:
                    self._builder = EMPTY_SLOT
            return self._graph_id

    def structure_payload(self) -> Slot[JsonObject]:
        if self._has_payload:
            return self._payload
        with self._lock:
            if not self._has_payload:
                builder = self._builder.value
                gid, payload = builder(True)
                self._graph_id = gid
                self._has_graph_id = True
                self._payload = payload
                self._has_payload = True
                self._builder = EMPTY_SLOT
            return self._payload


@dataclass(frozen=True, slots=True)
class _StepRequestFields:

    phase: Phase
    tokens: int = 1
    context: int = 0
    sequences: int | tuple[int, ...] = 1
    scope: Scope = "body"
    media_tokens_per_sequence: Slot[int] = EMPTY_SLOT
    draft_prepare: bool = False
    requests: tuple[RequestView, ...] = ()
    padded_tokens: int = 0
    layout: str = ""
    requests_by_replica: tuple[tuple[int, tuple[RequestView, ...]], ...] = ()
    chunk_id: int = 0
    pp_microbatch_id: int = 0
    overlap_cohort_id: int = 0
    state_version: int = 0
    workload_profile_sha256: str = ""
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING


class _SequenceContext(TypedDict):
    requests: tuple[RequestView, ...]
    padded_tokens: int
    layout: str


@dataclass(frozen=True, slots=True, init=False)
class StepRequest(_StepRequestFields):
    """Fixed-geometry step evaluation request."""

    def __init__(
        self, phase: Phase, tokens: int = 1, context: int = 0,
        sequences: int | tuple[int, ...] = 1, scope: Scope = "body",
        media_tokens_per_sequence: Slot[int] = EMPTY_SLOT, draft_prepare: bool = False,
        requests: Sequence[RequestView] = (), padded_tokens: int = 0, layout: str = "",
        *, requests_by_replica: tuple[tuple[int, tuple[RequestView, ...]], ...] = (),
        chunk_id: int = 0, pp_microbatch_id: int = 0, overlap_cohort_id: int = 0,
        state_version: int = 0, workload_profile_sha256: str = "",
        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    ) -> None:
        _StepRequestFields.__init__(
            self, phase, tokens, context, sequences, scope, media_tokens_per_sequence,
            draft_prepare, tuple(requests), padded_tokens, layout,
            requests_by_replica, chunk_id, pp_microbatch_id, overlap_cohort_id,
            state_version, workload_profile_sha256, admission_mode,
        )

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> CanonicalJsonObject:
        return {
            "admission_mode": encode(self.admission_mode),
            "chunk_id": encode(self.chunk_id),
            "context": encode(self.context),
            "draft_prepare": encode(self.draft_prepare),
            "layout": encode(self.layout),
            "media_tokens_per_sequence": encode(self.media_tokens_per_sequence),
            "overlap_cohort_id": encode(self.overlap_cohort_id),
            "padded_tokens": encode(self.padded_tokens),
            "phase": encode(self.phase),
            "pp_microbatch_id": encode(self.pp_microbatch_id),
            "requests": encode(self.requests),
            "requests_by_replica": encode(self.requests_by_replica),
            "scope": encode(self.scope),
            "sequences": encode(self.sequences),
            "state_version": encode(self.state_version),
            "tokens": encode(self.tokens),
            "workload_profile_sha256": encode(self.workload_profile_sha256),
        }


@dataclass(frozen=True, slots=True)
class ResolvedStepRequest:
    """Effective step geometry and its origin for a prediction receipt."""

    request: StepRequest
    selection_basis: Literal["explicit_geometry", "declared_scenario", "observed_window"]
    step_id: Slot[str] = EMPTY_SLOT
    scenario: Slot[str] = EMPTY_SLOT
    production_prediction: bool = True

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "request": encode(self.request),
            "selection_basis": encode(self.selection_basis),
            "step_id": encode(self.step_id),
            "scenario": encode(self.scenario),
            "production_prediction": encode(self.production_prediction),
        }


@dataclass(frozen=True, slots=True)
class ProfileStepEvidence:
    production: bool = True
    diagnostic_gaps: tuple[str, ...] = ()
    geometry: Slot[CanonicalJsonObject] = EMPTY_SLOT

    @classmethod
    def from_software(cls, software: Software) -> ProfileStepEvidence:
        admission = software.admission
        production = admission.production_prediction is not False and admission.diagnostic_mode is not True
        geometry: Slot[CanonicalJsonObject] = EMPTY_SLOT
        if software.profiler_provenance.present and software.profiler_provenance.value.profile_step_geometry.present:
            geometry = Slot.of(software.profiler_provenance.value.profile_step_geometry.value.to_wire_dict())
        return cls(production, admission.diagnostic_gaps, geometry)


def _select_profile_step(value: Slot[CanonicalJsonObject], step_id: Slot[str]) -> CanonicalJsonObject:
    if not value.present:
        raise ModelingError("step_geometry_required: supply --phase, --tokens, --context and --sequences")
    record = value.value
    candidates = record.get("steps", [record])
    if not isinstance(candidates, list) or not candidates:
        raise ModelingError("profile_step_requires_nonempty_steps")
    indexed: dict[str, CanonicalJsonObject] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ModelingError("profile_step_requires_step_object")
        identity = candidate.get("step_id", JsonNull.NULL)
        if is_wire_null(identity) and len(candidates) == 1:
            if step_id.present:
                raise ModelingError(f"profile_step_unknown_step_id:{step_id.value}:step_has_no_id")
            return candidate
        identity = _req_nonempty_str(identity, "profile_step_id_required")
        if identity in indexed:
            raise ModelingError(f"profile_step_duplicate_id:{identity}")
        indexed[identity] = candidate
    if not step_id.present:
        if len(indexed) != 1:
            raise ModelingError("profile_step_requires_--step-id:" + ",".join(indexed))
        return next(iter(indexed.values()))
    if step_id.value not in indexed:
        raise ModelingError(f"profile_step_unknown_step_id:{step_id.value}:available={','.join(indexed)}")
    return indexed[step_id.value]


def _profile_axis(value: WireJsonValue, name: str, count: int, minimum: int) -> tuple[int, ...]:
    values = value if isinstance(value, list) else [value] * count
    if len(values) != count:
        raise ModelingError(f"profile_step_{name}_must_match_sequences")
    return tuple(_exact_int(item, f"profile_step_invalid_{name}", minimum=Slot.of(minimum)) for item in values)


def _decode_profile_step(
    step: CanonicalJsonObject, dp: int, *, media_override: Slot[int], draft_prepare: bool,
) -> StepRequest:
    raw_phase, raw_scope = step.get("phase"), step.get("scope")
    if raw_phase not in ("prefill", "decode") or raw_scope not in ("model", "body"):
        raise ModelingError("profile_step_invalid_phase_or_scope")
    phase: Phase = "prefill" if raw_phase == "prefill" else "decode"
    scope: Scope = "body" if raw_scope == "body" else "model"
    sequences = step.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ModelingError("profile_step_requires_active_sequences")
    query = _profile_axis(step.get("query_tokens", JsonNull.NULL), "query_tokens", len(sequences), 1)
    context = _profile_axis(step.get("context_tokens", JsonNull.NULL), "context_tokens", len(sequences), 0)
    views = []
    for sequence, q, ctx in zip(sequences, query, context, strict=True):
        if not isinstance(sequence, dict):
            raise ModelingError("profile_step_requires_sequence_object")
        views.append(RequestView.from_profile_sequence(sequence, phase=phase, query=q, context=ctx))
    ids = {view.request_id for view in views}
    if len(ids) != len(views):
        raise ModelingError("profile_step_duplicate_request_id")
    assignment = step.get("replica_assignment")
    if not isinstance(assignment, dict) or ids != assignment.keys():
        raise ModelingError("profile_step_requires_replica_assignment_for_every_request")
    groups: list[list[RequestView]] = [[] for _ in range(dp)]
    for view in views:
        replica = _exact_int(assignment[view.request_id], "profile_step_invalid_replica", minimum=Slot.of(0))
        if replica >= dp:
            raise ModelingError(f"profile_step_replica_out_of_range:{replica}:dp={dp}")
        groups[replica].append(view)
    raw_media = step.get("media_tokens_per_sequence", JsonNull.NULL)
    media = media_override
    if not media.present and not is_wire_null(raw_media):
        media = Slot.of(_exact_int(raw_media, "profile_step_invalid_media_tokens", minimum=Slot.of(1)))
    if media.present:
        _exact_int(media.value, "profile_step_invalid_media_tokens", minimum=Slot.of(1))
    if phase == "prefill" and not is_wire_null(step.get("image_size", JsonNull.NULL)) and not media.present:
        raise ModelingError("profile_step_processor_evidence_required: supply processor grid or --media-tokens-per-sequence")
    chunk = _exact_int(step["chunk_id"], "profile_step_invalid_chunk_id", minimum=Slot.of(0)) if "chunk_id" in step else 0
    counts = len(groups[0]) if dp == 1 else tuple(map(len, groups))
    return StepRequest(
        phase=phase, tokens=max(query), context=max(context), sequences=counts, scope=scope,
        media_tokens_per_sequence=media, draft_prepare=draft_prepare, requests=views,
        requests_by_replica=tuple((index, tuple(group)) for index, group in enumerate(groups)),
        chunk_id=chunk,
    )


_DEFAULT_PROFILE_STEP_EVIDENCE = ProfileStepEvidence()


def resolve_step_request(
    case: Case, *, phase: Slot[Phase] = EMPTY_SLOT, tokens: Slot[int] = EMPTY_SLOT,
    context: Slot[int] = EMPTY_SLOT, sequences: Slot[int] = EMPTY_SLOT, scope: Slot[Scope] = EMPTY_SLOT,
    step_id: Slot[str] = EMPTY_SLOT, media_tokens_per_sequence: Slot[int] = EMPTY_SLOT,
    draft_prepare: bool = False, allow_diagnostic: bool = False,
    evidence: ProfileStepEvidence = _DEFAULT_PROFILE_STEP_EVIDENCE,
) -> ResolvedStepRequest:
    """Resolve explicit geometry or decode a saved profiler step."""
    production = evidence.production
    if not production and not allow_diagnostic:
        raise ModelingError("profile_step_nonproduction_case:" + ",".join(evidence.diagnostic_gaps))
    if scope.present and scope.value not in ("model", "body"):
        raise ModelingError(f"step_invalid_scope:{scope.value}")
    geometry = (phase, tokens, context, sequences)
    if any(value.present for value in geometry):
        if step_id.present or any(not value.present for value in geometry):
            raise ModelingError("explicit_step_requires_all_geometry_flags_without_--step-id")
        request = StepRequest(
            phase=phase.value, tokens=_exact_int(tokens.value, "step_tokens", minimum=Slot.of(1)),
            context=_exact_int(context.value, "step_context", minimum=Slot.of(0)),
            sequences=_exact_int(sequences.value, "step_sequences", minimum=Slot.of(1)),
            scope=scope.value if scope.present else "model", media_tokens_per_sequence=media_tokens_per_sequence,
            draft_prepare=draft_prepare,
        )
        return ResolvedStepRequest(request, "explicit_geometry", production_prediction=production)
    step = _select_profile_step(evidence.geometry, step_id)
    basis = step.get("selection_basis")
    if basis != "observed_window" and basis != "declared_scenario":
        raise ModelingError("profile_step_invalid_selection_basis")
    effective = {**step, "scope": scope.value} if scope.present else step
    request = _decode_profile_step(
        effective, case.runtime.parallel.dp,
        media_override=media_tokens_per_sequence, draft_prepare=draft_prepare,
    )
    identity, scenario = step.get("step_id"), step.get("scenario")
    return ResolvedStepRequest(
        request, "observed_window" if basis == "observed_window" else "declared_scenario",
        Slot.of(identity) if isinstance(identity, str) else EMPTY_SLOT,
        Slot.of(scenario) if isinstance(scenario, str) else EMPTY_SLOT, production,
    )


@dataclass(frozen=True, slots=True)
class ReplayOptions:
    """Execution replay controls for step and service evaluations."""

    include_submission: bool = False
    isolated: bool = False
    event_limit: int = 0
    deadline_mono: Slot[float] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "include_submission": encode(self.include_submission),
            "isolated": encode(self.isolated),
            "event_limit": encode(self.event_limit),
            "deadline_mono": encode(self.deadline_mono),
        }


@dataclass(frozen=True, slots=True)
class OpOccurrence:
    """Unique execution-graph occurrence coordinates."""

    replica: int
    stage: int
    rank: Slot[int]
    op_id: str

    @classmethod
    def from_rank_key(cls, key: tuple[int, int, int, str]) -> OpOccurrence:
        replica, stage, rank, op_id = key
        return cls(replica, stage, Slot.of(rank), op_id)

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "replica": encode(self.replica),
            "stage": encode(self.stage),
            "rank": encode(self.rank),
            "op_id": encode(self.op_id),
        }


@dataclass(frozen=True, slots=True)
class WorkItem:
    """Typed single-resource physical work entry."""

    resource: str
    unit: WorkUnit
    amount: float
    dtype: Slot[str] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "resource": encode(self.resource),
            "unit": encode(self.unit),
            "amount": encode(self.amount),
            "dtype": encode(self.dtype),
        }


@dataclass(frozen=True, slots=True)
class PipelinePhase:
    """One named stage inside a fused or composite operator pipeline."""

    phase_id: str
    after: tuple[str, ...]
    work: tuple[WorkItem, ...]
    cohort: Slot[Literal[0, 1]] = EMPTY_SLOT
    slot: Slot[int] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "phase_id": encode(self.phase_id),
            "after": encode(self.after),
            "work": encode(self.work),
            "cohort": encode(self.cohort),
            "slot": encode(self.slot),
        }


@dataclass(frozen=True, slots=True)
class FusedPipelineSpec:
    """Pre-lowering pipeline structure attached directly to ``OperatorPlan``."""

    family: str
    implementation: str
    phases: tuple[PipelinePhase, ...]
    sources: tuple[SourceRef, ...] = ()
    repeats: int = 1

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "family": encode(self.family),
            "implementation": encode(self.implementation),
            "phases": encode(self.phases),
            "sources": encode(self.sources),
            "repeats": encode(self.repeats),
        }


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

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "owner": encode(self.owner),
            "family": encode(self.family),
            "implementation": encode(self.implementation),
            "member_op_ids": encode(self.member_op_ids),
            "absorbed_source_op_ids": encode(self.absorbed_source_op_ids),
            "phases": encode(self.phases),
            "sources": encode(self.sources),
            "repeats": encode(self.repeats),
            "member_occurrences": encode(self.member_occurrences),
        }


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
class ReplayMemoryContract(OpMemoryContract):
    """Exact live-in and live-out coverage for a replayed occurrence."""

    reads: tuple[RegionTensorObligation, ...] = ()
    writes: tuple[RegionTensorObligation, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> CanonicalJsonObject:
        fields = OpMemoryContract.canonical_fields(self, encode)
        fields["reads"] = encode(self.reads)
        fields["writes"] = encode(self.writes)
        return fields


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
    ready_ms: Metric[float]
    start_ms: Metric[float]
    end_ms: Metric[float]
    isolated_ms: Metric[float] = Metric.unobserved()
    wave: Slot[WaveBreakdown] = EMPTY_SLOT
    kernel_binding: Slot[KernelBinding] = EMPTY_SLOT
    precision_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT
    recipe: str = ""  # TEMP_B4_BRIDGE: legacy display label; prefer implementation
    sources: tuple[SourceRef, ...] = field(default=(), repr=False, metadata=_HIDDEN_WIRE)
    transport_obligations: Slot[JsonObject] = field(default_factory=Slot.empty, repr=False, metadata=_HIDDEN_WIRE)
    reshard_action: Slot[ReshardAction] = field(default_factory=Slot.empty, repr=False, metadata=_HIDDEN_WIRE)
    transport_bound_ms: Metric[float] = field(default_factory=Metric.unobserved, repr=False, metadata=_HIDDEN_WIRE)
    logical_op: Slot[LogicalOpNode] = field(default_factory=Slot.empty, repr=False, metadata=_HIDDEN_WIRE)

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "occurrence": encode(self.occurrence),
            "ordinal": encode(self.ordinal),
            "family": encode(self.family),
            "implementation": encode(self.implementation),
            "predecessors": encode(self.predecessors),
            "stream": encode(self.stream),
            "shape": encode(self.shape),
            "dtype": encode(self.dtype),
            "work": encode(self.work),
            "ready_ms": encode(self.ready_ms),
            "start_ms": encode(self.start_ms),
            "end_ms": encode(self.end_ms),
            "isolated_ms": encode(self.isolated_ms),
            "wave": encode(self.wave),
            "kernel_binding": encode(self.kernel_binding),
            "precision_abi": encode(self.precision_abi),
            "recipe": encode(self.recipe),  # TEMP_B4_BRIDGE: legacy wire label
        }


@dataclass(frozen=True, slots=True)
class AlignedSequenceTable:
    """Ordered operator sequence table aligned across evaluated tiers."""

    graph_id: str
    phase: Phase
    rows: tuple[OperatorSequenceRow, ...]
    tier_spans_ms: tuple[tuple[Tier, float], ...] = ()

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "graph_id": encode(self.graph_id),
            "phase": encode(self.phase),
            "rows": encode(self.rows),
            "tier_spans_ms": encode(self.tier_spans_ms),
        }


@dataclass(frozen=True, slots=True)
class StepEvaluation:
    """Authoritative single-tier step evaluation from ``runtime.Engine``."""

    graph_id: str
    request: StepRequest
    tier: Tier
    span_ms: float
    operators: tuple[OperatorSequenceRow, ...]
    pipelines: tuple[FusedPipelineDescriptor, ...]
    wave_breakdown: Slot[WaveBreakdown] = EMPTY_SLOT
    accel_backend: str = ""
    native_steps: int = 0
    primitive_table: Slot[PrimitiveTableLike] = field(
        default_factory=Slot.empty, repr=False, kw_only=True, metadata=_HIDDEN_WIRE,
    )
    streams: tuple[StreamPlan, ...] = field(
        default=(), repr=False, kw_only=True, metadata=_HIDDEN_WIRE,
    )
    execution_stage: Slot[ExecutionStage] = field(
        default_factory=Slot.empty, kw_only=True, metadata=_HIDDEN_WIRE,
    )
    stack_id: str = field(
        default="", kw_only=True, metadata=_HIDDEN_WIRE,
    )
    scenario_digest: str = field(
        default="", kw_only=True, metadata=_HIDDEN_WIRE,
    )
    quant_plan_digest: str = field(
        default="", kw_only=True, metadata=_HIDDEN_WIRE,
    )
    lowering_plan_digest: str = field(
        default="", kw_only=True, metadata=_HIDDEN_WIRE,
    )
    primitive_table_digest: str = field(
        default="", kw_only=True, metadata=_HIDDEN_WIRE,
    )
    effective_case: Slot[Case] = field(
        default_factory=Slot.empty, repr=False, kw_only=True, metadata=_HIDDEN_WIRE,
    )
    transport_obligations: JsonObject = field(
        default_factory=FrozenJsonMapping, repr=False, kw_only=True, metadata=_HIDDEN_WIRE,
    )
    provenance_tier: ProvenanceTier = ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    five_tuple_key: Slot[FiveTupleKey] = EMPTY_SLOT
    scope_sha256: str = ""
    ledger_sha256: str = ""

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "graph_id": encode(self.graph_id),
            "request": encode(self.request),
            "tier": encode(self.tier),
            "span_ms": encode(self.span_ms),
            "operators": encode(self.operators),
            "pipelines": encode(self.pipelines),
            "wave_breakdown": encode(self.wave_breakdown),
            "accel_backend": encode(self.accel_backend),
            "native_steps": encode(self.native_steps),
            "provenance_tier": encode(self.provenance_tier.value),
            "admission_mode": encode(self.admission_mode.value),
            "five_tuple_key": encode(self.five_tuple_key.value.canonical_dict()) if self.five_tuple_key.present else JsonNull.NULL,
            "scope_sha256": encode(self.scope_sha256),
            "ledger_sha256": encode(self.ledger_sha256),
        }


@dataclass(frozen=True, slots=True)
class OriginStepRow(OperatorSequenceRow):
    evaluated_kernel: EvaluatedKernelReceipt = field(kw_only=True, repr=False, metadata=_HIDDEN_WIRE)
    physical_kernel: PhysicalKernelOp = field(kw_only=True, repr=False, metadata=_HIDDEN_WIRE)

    @property
    def abi_invocation(self) -> AbiInvocationSpec | None:
        invocation = self.evaluated_kernel.abi_invocation
        return invocation.value if invocation.present else None

    @property
    def capture_segment_id(self) -> str:
        segment = self.evaluated_kernel.capture_segment_key
        return segment.value.stable_id if segment.present else ""

    @property
    def pipeline_schedule(self) -> KernelPipelineSchedule | None:
        schedule = self.evaluated_kernel.pipeline_schedule
        return schedule.value if schedule.present else None


@dataclass(frozen=True, slots=True)
class OriginStepEvaluation(StepEvaluation):
    evaluated_origin: EvaluatedOriginReceipt = field(kw_only=True, repr=False, metadata=_HIDDEN_WIRE)
    physical_plan: PhysicalKernelPlan = field(kw_only=True, repr=False, metadata=_HIDDEN_WIRE)
    deployment_role: DeploymentRole = field(kw_only=True, metadata=_HIDDEN_WIRE)
    applied_rewrite_digest: str = field(kw_only=True, default="", metadata=_HIDDEN_WIRE)

    @property
    def plan_sha256(self) -> str:
        return self.applied_rewrite_digest

    @property
    def scenario_sha256(self) -> str:
        return self.scenario_digest

    @property
    def kernel_pipeline_schedules(self) -> tuple[KernelPipelineSchedule, ...]:
        return tuple(kernel.pipeline_schedule.value for kernel in self.evaluated_origin.kernels
                     if kernel.pipeline_schedule.present)

    def __reduce__(self) -> tuple[Callable[[_OriginStepState], OriginStepEvaluation], tuple[_OriginStepState]]:
        return _restore_origin_step, ({
            "graph_id": self.graph_id,
            "request": self.request,
            "tier": self.tier,
            "span_ms": self.span_ms,
            "operators": self.operators,
            "pipelines": self.pipelines,
            "wave_breakdown": self.wave_breakdown,
            "accel_backend": self.accel_backend,
            "native_steps": self.native_steps,
            "primitive_table": self.primitive_table,
            "streams": self.streams,
            "execution_stage": self.execution_stage,
            "stack_id": self.stack_id,
            "scenario_digest": self.scenario_digest,
            "quant_plan_digest": self.quant_plan_digest,
            "lowering_plan_digest": self.lowering_plan_digest,
            "primitive_table_digest": self.primitive_table_digest,
            "effective_case": self.effective_case,
            "transport_obligations": self.transport_obligations,
            "provenance_tier": self.provenance_tier,
            "admission_mode": self.admission_mode,
            "five_tuple_key": self.five_tuple_key,
            "scope_sha256": self.scope_sha256,
            "ledger_sha256": self.ledger_sha256,
            "evaluated_origin": self.evaluated_origin,
            "physical_plan": self.physical_plan,
            "deployment_role": self.deployment_role,
            "applied_rewrite_digest": self.applied_rewrite_digest,
        },)


class _OriginStepState(TypedDict):
    graph_id: str
    request: StepRequest
    tier: Tier
    span_ms: float
    operators: tuple[OperatorSequenceRow, ...]
    pipelines: tuple[FusedPipelineDescriptor, ...]
    wave_breakdown: Slot[WaveBreakdown]
    accel_backend: str
    native_steps: int
    primitive_table: Slot[PrimitiveTableLike]
    streams: tuple[StreamPlan, ...]
    execution_stage: Slot[ExecutionStage]
    stack_id: str
    scenario_digest: str
    quant_plan_digest: str
    lowering_plan_digest: str
    primitive_table_digest: str
    effective_case: Slot[Case]
    transport_obligations: JsonObject
    provenance_tier: ProvenanceTier
    admission_mode: SimulationAdmissionMode
    five_tuple_key: Slot[FiveTupleKey]
    scope_sha256: str
    ledger_sha256: str
    evaluated_origin: EvaluatedOriginReceipt
    physical_plan: PhysicalKernelPlan
    deployment_role: DeploymentRole
    applied_rewrite_digest: str


def _restore_origin_step(values: _OriginStepState) -> OriginStepEvaluation:
    return OriginStepEvaluation(**values)


@dataclass(frozen=True, slots=True)
class ThreeTierEvaluation:
    """Aligned three-tier (unmerge / mainline / should_achieve) causal evaluation."""

    unmerge: StepEvaluation
    mainline: StepEvaluation
    should_achieve: StepEvaluation
    ideal_graph_floor_us: float = 0.0
    aligned_table: Slot[AlignedSequenceTable] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "unmerge": encode(self.unmerge),
            "mainline": encode(self.mainline),
            "should_achieve": encode(self.should_achieve),
            "ideal_graph_floor_us": encode(self.ideal_graph_floor_us),
            "aligned_table": encode(self.aligned_table),
        }


ThreeTierComparison = ThreeTierEvaluation


@dataclass(frozen=True, slots=True)
class ServiceEvaluation:
    """Whole-service simulation outcome."""

    summary: JsonObject
    completed_requests: int
    emitted_tokens: int
    span_ms: float

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "summary": encode(self.summary),
            "completed_requests": encode(self.completed_requests),
            "emitted_tokens": encode(self.emitted_tokens),
            "span_ms": encode(self.span_ms),
        }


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

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "hardware": encode(self.hardware),
            "sequences_per_dp": encode(self.sequences_per_dp),
            "span_ms": encode(self.span_ms),
            "throughput_tokens_s": encode(self.throughput_tokens_s),
            "fits_memory": encode(self.fits_memory),
        }


@dataclass(frozen=True, slots=True)
class SlaEvaluation:
    """SLA solver output with best feasible candidate and full candidate set."""

    best: Slot[SlaCandidate]
    candidates: tuple[SlaCandidate, ...]

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "best": encode(self.best),
            "candidates": encode(self.candidates),
        }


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
    decode_parallel: Slot[tuple[tuple[str, int], ...]]
    span_ms: float
    throughput_tokens_s: float
    fits_memory: bool

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "device_count": encode(self.device_count),
            "parallel": encode(self.parallel),
            "decode_parallel": encode(self.decode_parallel),
            "span_ms": encode(self.span_ms),
            "throughput_tokens_s": encode(self.throughput_tokens_s),
            "fits_memory": encode(self.fits_memory),
        }


@dataclass(frozen=True, slots=True)
class TopologySweepResult:
    """Pareto frontier over evaluated topology candidates."""

    evaluated_count: int
    frontier: tuple[TopologyPoint, ...]

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "evaluated_count": encode(self.evaluated_count),
            "frontier": encode(self.frontier),
        }


@dataclass(frozen=True, slots=True)
class StructureRequest:
    """Pure structural export request without executing timing replay."""

    step: StepRequest
    replicas: Slot[tuple[int, ...]] = EMPTY_SLOT
    expand_calls: bool = True
    native_evidence: bool = False
    source: Slot[JsonObject] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "step": encode(self.step),
            "replicas": encode(self.replicas),
            "expand_calls": encode(self.expand_calls),
            "native_evidence": encode(self.native_evidence),
            "source": encode(self.source),
        }


@dataclass(frozen=True, slots=True)
class StructureExport:
    """Canonical hashed structure export sealed by ``graph_id``."""

    graph_id: str
    payload: JsonObject


def coerce_stream(value: Slot[str]) -> StreamId:
    """Return a validated stream label, defaulting empty values to ``main``."""
    if not value.present or value.value == "":
        return MAIN_STREAM
    return validate_stream_id(value.value, "stream")


@dataclass(frozen=True, slots=True)
class LoweringRequest:
    """Unified lowering input covering fixed step, serving iterations, or explicit logical ops."""

    step: Slot[StepRequest] = EMPTY_SLOT
    iterations: tuple[tuple[int, IterationPlan], ...] = ()
    tier: Tier = "mainline"
    apply_body_defaults: bool = True
    production_capture: bool = False
    stack: Slot[str] = EMPTY_SLOT
    scenario_contract: Slot[ScenarioContract] = EMPTY_SLOT
    runtime_quant_plan: Slot[RuntimeQuantPlan] = EMPTY_SLOT
    stack_lowering_plan: Slot[StackLoweringPlan] = EMPTY_SLOT
    declared_logical_ops: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...] = ()

    def __post_init__(self) -> None:
        active = (
            int(self.step.present) + int(bool(self.iterations))
            + int(bool(self.declared_logical_ops))
        )
        if active != 1:
            raise ModelingError(f"lowering_request_requires_exactly_one_input:{active}")
        if self.tier not in {"unmerge", "mainline", "should_achieve"}:
            raise ModelingError(f"lowering_request_invalid_tier:{self.tier}")
        if self.scenario_contract.present and not isinstance(self.scenario_contract.value, ScenarioContract):
            raise ModelingError("lowering_request_invalid_scenario_contract")
        if self.runtime_quant_plan.present and not isinstance(self.runtime_quant_plan.value, RuntimeQuantPlan):
            raise ModelingError("lowering_request_invalid_runtime_quant_plan")
        if (
            self.scenario_contract.present
            and self.runtime_quant_plan.present
            and self.scenario_contract.value.quant_plan.plan_digest != self.runtime_quant_plan.value.plan_digest
        ):
            raise ModelingError("lowering_request_quant_plan_mismatch")
        if (
            self.scenario_contract.present
            and self.stack_lowering_plan.present
            and self.scenario_contract.value.lowering_plan.plan_digest != self.stack_lowering_plan.value.plan_digest
        ):
            raise ModelingError("lowering_request_lowering_plan_mismatch")


@dataclass(frozen=True, slots=True)
class ResolvedBase:
    """Resolved immutable case, stack binding, and provenance ready for rewrite."""

    case: Case
    request: LoweringRequest
    stack: Slot[StackIdentity]
    recipe_origins: tuple[tuple[str, OriginKind], ...]
    sources: tuple[SourceRef, ...]
    scenario_contract: Slot[ScenarioContract] = EMPTY_SLOT
    runtime_quant_plan: Slot[RuntimeQuantPlan] = EMPTY_SLOT
    stack_lowering_plan: Slot[StackLoweringPlan] = EMPTY_SLOT


def _exact_int(value: WireJsonValue, code: str, *, minimum: Slot[int] = EMPTY_SLOT) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(f"{code}:{value!r}")
    if minimum.present and value < minimum.value:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _req_nonempty_str(value: WireJsonValue, code: str) -> str:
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
            _exact_int(exposed_ns, "substage_receipt_exposed_ns_invalid", minimum=Slot.of(0)),
            coerce_stream(Slot.of(stream)),
        )

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "substage_id": encode(self.substage_id),
            "owner": encode(self.owner),
            "exposed_ns": encode(self.exposed_ns),
            "stream": encode(self.stream),
        }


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
    step_eval: Slot[StepEvaluation] = EMPTY_SLOT
    memory_receipt: Slot[ResidentMemoryReceipt] = EMPTY_SLOT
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
        primitive_table_digest: str = "", step_eval: Slot[StepEvaluation] = EMPTY_SLOT,
        memory_receipt: Slot[ResidentMemoryReceipt] = EMPTY_SLOT,
        sub_stage_receipts: Sequence[SubStageReceipt] = (), rejection_reason: str = "",
        bound_scope: BoundScope = "current_op",
    ) -> None:
        occ_rows = tuple(
            (_req_nonempty_str(occ_id, "stage_receipt_occ_id_required"),
             _exact_int(ns, "stage_receipt_occ_ns_invalid", minimum=Slot.of(0)))
            for occ_id, ns in exposed_ns_by_occ
        )
        canonical_stage = _coerce_canonical_stage(stage_id)
        _StageReceiptFields.__init__(
            self, canonical_stage, stack_track, start_tick_ns, end_tick_ns, span_ns, l_star_ns,
            l_star_valid, execution_key_sha256, plan_sha256, idle_or_wait_ns, occ_rows,
            committed_case_digest, status, primitive_table_digest, step_eval, memory_receipt,
            tuple(sub_stage_receipts), rejection_reason, bound_scope,
        )
        self._validate()

    def _validate(self) -> None:
        if self.bound_scope not in BOUND_SCOPES:
            raise ModelingError(f"stage_receipt_bound_scope_invalid:{self.bound_scope!r}")
        if not isinstance(self.stage_id, CanonicalStepStage):
            raise ModelingError(f"stage_receipt_stage_id_invalid:{self.stage_id!r}")
        if self.stack_track not in STACK_TRACKS:
            raise ModelingError(f"stage_receipt_stack_track_invalid:{self.stack_track!r}")
        if self.status not in STAGE_COMMIT_STATUSES:
            raise ModelingError(f"stage_receipt_status_invalid:{self.status!r}")
        start_ns = _exact_int(self.start_tick_ns, "stage_receipt_start_tick_invalid", minimum=Slot.of(0))
        end_ns = _exact_int(self.end_tick_ns, "stage_receipt_end_tick_invalid", minimum=Slot.of(0))
        span_ns = _exact_int(self.span_ns, "stage_receipt_span_ns_invalid", minimum=Slot.of(0))
        l_star_ns = _exact_int(self.l_star_ns, "stage_receipt_l_star_ns_invalid", minimum=Slot.of(0))
        idle_ns = _exact_int(self.idle_or_wait_ns, "stage_receipt_idle_ns_invalid", minimum=Slot.of(0))
        if not isinstance(self.l_star_valid, bool):
            raise ModelingError("stage_receipt_l_star_valid_flag_invalid")
        if end_ns < start_ns or span_ns != end_ns - start_ns:
            raise ModelingError(
                f"stage_receipt_tick_span_mismatch:start={start_ns}:end={end_ns}:span={span_ns}"
            )
        if not all(isinstance(row, SubStageReceipt) for row in self.sub_stage_receipts):
            raise ModelingError("stage_receipt_sub_stage_receipts_invalid")
        if self.step_eval.present and not isinstance(self.step_eval.value, StepEvaluation):
            raise ModelingError("stage_receipt_step_eval_invalid")
        if self.status == "committed":
            _req_nonempty_str(self.execution_key_sha256, "stage_receipt_execution_key_required")
            _req_nonempty_str(self.primitive_table_digest, "stage_receipt_primitive_table_digest_required")
            if (
                self.step_eval.present
                and self.step_eval.value.primitive_table_digest != self.primitive_table_digest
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
                self.step_eval.present
                and self.step_eval.value.primitive_table_digest
                and self.primitive_table_digest
                and self.step_eval.value.primitive_table_digest != self.primitive_table_digest
            ):
                raise ModelingError("stage_receipt_primitive_table_digest_mismatch")
            if not isinstance(self.rejection_reason, str) or not self.rejection_reason.strip():
                raise ModelingError(f"stage_receipt_non_committed_requires_reason:{self.stage_id}:{self.status}")

    @property
    def canonical_stage(self) -> CanonicalStepStage:
        return _coerce_canonical_stage(self.stage_id)

    @property
    def span_ms(self) -> float:
        return self.span_ns / float(NS_PER_MS)

    @property
    def l_star_ms(self) -> float:
        return self.l_star_ns / float(NS_PER_MS)

    @property
    def headroom_ns(self) -> int:
        return self.span_ns - self.l_star_ns

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "stage_id": encode(self.stage_id),
            "stack_track": encode(self.stack_track),
            "start_tick_ns": encode(self.start_tick_ns),
            "end_tick_ns": encode(self.end_tick_ns),
            "span_ns": encode(self.span_ns),
            "l_star_ns": encode(self.l_star_ns),
            "l_star_valid": encode(self.l_star_valid),
            "execution_key_sha256": encode(self.execution_key_sha256),
            "plan_sha256": encode(self.plan_sha256),
            "idle_or_wait_ns": encode(self.idle_or_wait_ns),
            "exposed_ns_by_occ": encode(self.exposed_ns_by_occ),
            "committed_case_digest": encode(self.committed_case_digest),
            "status": encode(self.status),
            "primitive_table_digest": encode(self.primitive_table_digest),
            "step_eval": encode(self.step_eval),
            "memory_receipt": encode(self.memory_receipt),
            "sub_stage_receipts": encode(self.sub_stage_receipts),
            "rejection_reason": encode(self.rejection_reason),
            "bound_scope": encode(self.bound_scope),
        }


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
    scope: BoundScope, bounds: Slot[DualTrackBoundSummary],
) -> None:
    if scope not in BOUND_SCOPES:
        raise ModelingError(f"engine_receipt_bound_scope_invalid:{scope!r}")
    if bounds.present:
        if not isinstance(bounds.value, DualTrackBoundSummary):
            raise ModelingError("engine_receipt_dual_track_bounds_invalid")
        validate_dual_track_bound_chains(bounds.value)


def _validate_engine_stages(
    stages: tuple[StageReceipt, ...], primitive_digest: str, policy: ComparisonPolicy,
) -> None:
    if not stages or not all(isinstance(stage, StageReceipt) for stage in stages):
        raise ModelingError("engine_receipt_stages_invalid")
    stage_ids = [stage.canonical_stage for stage in stages]
    if len(set(stage_ids)) != len(stage_ids):
        raise ModelingError("engine_receipt_duplicate_stage_id")
    order_indices = [_CANONICAL_STAGE_ORDER[stage_id] for stage_id in stage_ids]
    if order_indices != sorted(order_indices) or stage_ids[0] is not CanonicalStepStage.BEFORE_MERGED:
        raise ModelingError(f"engine_receipt_stage_order_invalid:{stage_ids!r}")
    for stage in stages:
        committed = stage.status == "committed"
        if (committed or stage.primitive_table_digest) and stage.primitive_table_digest != primitive_digest:
            raise ModelingError(f"engine_receipt_shared_primitive_table_violated:{stage.stage_id}")
        if stage.step_eval.present:
            actual = stage.step_eval.value.primitive_table_digest
            if (committed or actual) and actual != primitive_digest:
                raise ModelingError(f"engine_receipt_step_eval_primitive_table_violated:{stage.stage_id}")
        if policy == "simulation_only" and committed and stage.canonical_stage is CanonicalStepStage.STAGE3_TARGET_AFTER:
            raise ModelingError("engine_receipt_simulation_forbids_committed_stage3_target")


def _engine_endpoints(
    stages: tuple[StageReceipt, ...], deltas: Sequence[int], endpoints: Sequence[tuple[str, int]],
    final_bound_ns: int,
) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...], int]:
    base = stages[0]
    if base.status != "committed":
        raise ModelingError("engine_receipt_before_merged_must_be_committed")
    by_id: dict[CanonicalStepStage, StageReceipt] = {stage.canonical_stage: stage for stage in stages}
    spans = [base.span_ns]
    last_committed = base
    for stage_key in CANONICAL_STAGE_IDS[1:]:
        stage = by_id.get(stage_key)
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
             _exact_int(value, "engine_receipt_endpoint_ns_invalid", minimum=Slot.of(0)))
            for key, value in endpoints
        )
        if provided_endpoints != expected_endpoints:
            raise ModelingError(
                f"engine_receipt_endpoints_mismatch:got={provided_endpoints}:expected={expected_endpoints}"
            )
    bound = _exact_int(final_bound_ns, "engine_receipt_final_bound_invalid", minimum=Slot.of(0))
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
    telescoping_deltas_ns: tuple[int, ...]
    endpoints: tuple[tuple[str, int], ...] = ()
    final_bound_ns: int = 0
    bound_scope: BoundScope = "current_op"
    dual_track_bounds: Slot[DualTrackBoundSummary] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False)
class EngineStepReceipt(_EngineStepReceiptFields):
    """Single-Engine 4-stage causal waterfall receipt with exact 0 ns integer telescoping."""

    def __init__(
        self, scenario_digest: str, primitive_table_digest: str, comparison_policy: ComparisonPolicy,
        stages: Sequence[StageReceipt], telescoping_deltas_ns: Sequence[int] = (),
        endpoints: Sequence[tuple[str, int]] = (), final_bound_ns: int = 0,
        bound_scope: BoundScope = "current_op", dual_track_bounds: Slot[DualTrackBoundSummary] = EMPTY_SLOT,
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

    def stage_for(self, stage_id: StageId) -> LookupResult[StageReceipt]:
        target = stage_id if isinstance(stage_id, CanonicalStepStage) else _CANONICAL_STAGE_BY_VALUE.get(stage_id)
        if target is None:
            return LookupResult.miss()
        for stage in self.stages:
            if stage.canonical_stage is target:
                return LookupResult.hit(stage)
        return LookupResult.miss()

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

    def wire_fields(self, encode: WireEncoder) -> WireJsonObject:
        return {
            "scenario_digest": encode(self.scenario_digest),
            "primitive_table_digest": encode(self.primitive_table_digest),
            "comparison_policy": encode(self.comparison_policy),
            "stages": encode(self.stages),
            "telescoping_deltas_ns": encode(self.telescoping_deltas_ns),
            "endpoints": encode(self.endpoints),
            "final_bound_ns": encode(self.final_bound_ns),
            "bound_scope": encode(self.bound_scope),
            "dual_track_bounds": encode(self.dual_track_bounds),
        }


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


__all__ = (
    "AlignedSequenceTable",
    "CANONICAL_STAGE_DELTA_COUNT",
    "CANONICAL_STAGE_IDS",
    "COMPARISON_POLICIES",
    "CanonicalStepStage",
    "CaseInput",
    "ComparisonPolicy",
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
    "ProvenanceTier",
    "ReplayOptions",
    "ResolvedBase",
    "STAGE_COMMIT_STATUSES",
    "Scope",
    "ServiceEvaluation",
    "SlaCandidate",
    "SlaEvaluation",
    "SlaRequest",
    "SimulationAdmissionMode",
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
)


@dataclass(frozen=True, slots=True)
class LayerCohortSpec:
    """One structural cohort of native body layers preserving exact ``0..L-1`` indices."""

    cohort_index: int
    stage: int
    representative_layer: int
    layer_indices: tuple[int, ...]
    representative_plan: LayerPlan
    signature: tuple[JsonValue, ...]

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
