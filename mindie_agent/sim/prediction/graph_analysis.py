# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Execution graph lowering, caching, verification and cost analysis.

[Role] Parse analysis inputs, cache/project execution graphs, verify physical
  work conservation, and evaluate graph costs on the canonical Engine.
[Invariants] Exact work/byte conservation and deterministic graph caching.
[Timeouts & Locks] Honors ReplayOptions.deadline_mono; no locks.
[Side-Effect Policy] Pure simulation."""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence, Sized
from copy import copy
from dataclasses import Field, dataclass, fields, is_dataclass, replace
from graphlib import CycleError, TopologicalSorter
from inspect import isclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Generic,
    Literal,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    Unpack,
    runtime_checkable,
)

from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir.bindings import domain_id_text, is_empty_canonical_default
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.physical_plan import PhysicalCaptureDeclaration
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    LookupResult,
    Slot,
)
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_primary_dtype,
)
from mindie_agent.sim.prediction.values.iteration_work import (
    is_structural_iteration_node,
    iteration_resource_work,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import StarsSpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    decode_json_object,
    normalize_json,
    parse_json,
    plain_json_value,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.runtime_contracts import Case, RuntimeExecutionOverrides
from mindie_agent.sim.schema.workload import IterationPlan, RecoverSsmBoundary, RequestView

from .execution.cohort import CollectiveParticipant, DedupCohort, _replica_mapping
from .execution.cohort_traffic import (
    bind_cohort_traffic_logical,
    collective_participant_replicas_logical,
)
from .execution.dispatch import (
    _GroupOptions as _GroupOptions,
)
from .execution.dispatch import (
    _MemoryBindingInput as _MemoryBindingInput,
)
from .execution.dispatch import (
    _StateAccessRow,
    cohorts,
)
from .execution.dispatch import (
    _StateAccessRows as _StateAccessRows,
)
from .execution.dispatch import (
    _StateBindingValue as _StateBindingValue,
)
from .execution.operator_replay import OperatorProgramReplay, clear_cohort_bindings
from .execution.serving_io import ServingIO
from .execution.streams import (
    _NO_REV_OPS_CACHE,
    _CollectivePlanBinding,
    collective_native_basis_logical,
    mark_no_rev_collective_logical,
)
from .implementation_selection import op_capture_segment
from .native_binding import project_native_call
from .network.resource_attribution import realized_clock_dag
from .network.step_metrics import StepSummary
from .runtime.engine import Allocation, Engine, Event, Resource
from .runtime.engine_types import (
    TaskSubmissionFields,
    _AllocationBinding,
    _MemoryBindingField,
    _project_memory_value,
    _snapshot_memory_value,
)
from .runtime.exposed_clocks import (
    CLOCK_GAP_ABS_FLOOR_MS,
    CLOCK_GAP_LIMIT_FRACTION,
    ExposedBreakdown,
    advance_clocks,
    communication_clocks,
    control_clocks,
    cube_clocks,
    finish_breakdown,
    memory_clocks,
    vector_clocks,
)
from .runtime.exposed_clocks import (
    unavailable_breakdown as unavailable_clock_breakdown,
)
from .runtime.host_submission import (
    DispatchInterval,
    ScheduledIteration,
    StarsDescriptorQueue,
    StarsDescriptorRecord,
    SubmissionPolicy,
    _calibrated_stars_spec,
    _stars_is_noop_placeholder,
    is_zero_kernel_view,
    requires_pre_replay_sync,
    submission_policy_for,
)
from .runtime.split_barrier import (
    DEFAULT_SPLIT_DTYPE_BYTES,
    EagerSplitBarrier,
    SplitBarrierSpec,
)
from .structure import parse_case

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from mindie_agent.sim.ir.bindings import DispatchEnvelopeSpec
    from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt

    from .capacity import Memory
    from .capacity.contracts import MemoryPolicy
    from .collectives.directed_obligations import DirectedTransportProjection
    from .collectives.launch import Mc2LaunchView
    from .collectives.protocol import LoweredCollective
    from .collectives.topology import Topology
    from .evaluation import EvaluationContext, ExecutionBindings, ExecutionProgramSelection
    from .execution.cohort import (
        _JointObservation,
        _ReadinessObservation,
        _UnresolvedReadiness,
    )
    from .execution.cohort_native import _NativeGroupSummary
    from .execution.context import StageProfile
    from .execution.operator_replay import _CohortCostReport, _CohortCostSummary
    from .execution.streams import _LedgerBoundCost, _MetadataValue
    from .native_binding import _NativeValue
    from .network.cost import CostLedger, CostModel
    from .offload import StateAccess
    from .program.binding import Recipe, RecipeContext
    from .program.primitives import PrimitiveStore
    from .results import _OperatorCostRow, _TransportRecord, _TransportValue
    from .runtime.engine_types import _MemoryBindings, _MemoryField
    from .runtime.exposed_observer import ExposedObserver
    from .runtime.state import _AllocationTraceRecord, _TaskTraceRecord
    from .structure_types import LogicalIterationWork, _DenoisingCost

    class _RebindRecord(DataclassInstance, Protocol):
        """State supplied by frozen slotted and non-slotted dataclasses on Python 3.11+."""

        def __getstate__(self) -> list[_RebindValue] | Mapping[str, _RebindValue]: ...


_StageKey: TypeAlias = tuple[int, int]
_GraphInput: TypeAlias = Sequence[LogicalOpNode] | Mapping[int, Sequence[LogicalOpNode]]
_LogicalGraphs: TypeAlias = dict[int, tuple[LogicalOpNode, ...]]
_ParticipantCache: TypeAlias = dict[tuple[int, int, OpShardingContract], tuple[int, ...]]
_LogicalObserver: TypeAlias = Callable[[LogicalOpNode, int, str, Event, Event], None]
_LayerEvents: TypeAlias = dict[int, dict[Hashable, list[tuple[int, Event, Event]]]]
_NonBodyEvents: TypeAlias = dict[int, list[tuple[Event, Event]]]
_TrackedEvents: TypeAlias = dict[tuple[int, str], tuple[Event, Event]]
_ProbeOrder: TypeAlias = Sequence[tuple[Hashable, Hashable | None]]
_LayerOp: TypeAlias = tuple[int, str, LogicalOpNode, str]
_StarsState: TypeAlias = tuple[str, int, float, int, tuple[float, ...], bool]


class _AccelStatus(TypedDict):
    accel_backend: JsonValue | None
    native_steps: int
    python_steps: int
    fallback_reason: JsonValue | None
    mode: JsonValue | None
    enabled: bool


@dataclass(frozen=True, slots=True)
class _IsolatedRow:
    """Identity needed by the graph, with its original replay receipt for export."""

    op_id: str
    family: str
    stage: int
    layer: int
    stream: str
    replica: Slot[int]
    physical_id: str
    occurrences: int
    total_ms: float
    receipt: _OperatorCostRow

    @classmethod
    def from_receipt(cls, row: _OperatorCostRow) -> _IsolatedRow:
        payload = row["operator"]
        op_id, family = payload["op_id"], payload["family"]
        stage, layer = payload["stage"], payload["layer"]
        stream = "main"
        if "stream" in payload:
            stream_id = payload["stream"]
            if not isinstance(stream_id, str):
                raise TypeError("graph_operator_stream_invalid")
            stream = stream_id
        if not (isinstance(op_id, str) and isinstance(family, str) and isinstance(stage, int) and isinstance(layer, int)):
            raise TypeError("graph_isolated_operator_identity_invalid")
        return cls(
            op_id, family, stage, layer, stream, Slot.of(row["replica"]) if "replica" in row else EMPTY_SLOT,
            row["physical_id"], row["occurrences"], row["total_ms"], row,
        )

    @property
    def key(self) -> str:
        if self.replica.present:
            return f"r{self.replica.value}:{self.op_id}"
        return f"{self.receipt['cohort_id']}:{self.op_id}"


@dataclass(frozen=True, slots=True)
class _StageRates:
    hbm: float
    vector: float
    link: float
    compute_peaks: dict[str, float]


_StageRatesByKey: TypeAlias = dict[_StageKey, _StageRates]


@dataclass(frozen=True, slots=True)
class _Isolation:
    duration_ms: float
    precedence_ms: Slot[float] = EMPTY_SLOT
    cohort_id: Slot[str] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _GraphRecord:
    id: str
    op: LogicalOpNode
    replica: int
    program: str
    predecessors: tuple[str, ...]
    ready: Event
    complete: Event
    collective_algorithm: str | None
    collective_ready_ms: Slot[float] = EMPTY_SLOT
    collective: Literal["local", "joint", "native", "rendezvous"] = "local"
    isolation: Slot[_Isolation] = EMPTY_SLOT

    @property
    def ready_ms(self) -> float:
        if self.collective_ready_ms.present:
            return self.collective_ready_ms.value
        return _event_ms(self.ready.time)

    @property
    def complete_ms(self) -> float:
        return _event_ms(self.complete.time)


_GraphInterval: TypeAlias = tuple[float, float, _GraphRecord]


@dataclass(frozen=True, slots=True)
class _ExposedCounts:
    operator_intervals: int
    realized_edges: int
    communication_rendezvous_ms: float
    control_dispatch_ms: float

    def add(self, delta: _ExposedCounts, count: int) -> _ExposedCounts:
        return _ExposedCounts(
            self.operator_intervals + count * delta.operator_intervals,
            self.realized_edges + count * delta.realized_edges,
            self.communication_rendezvous_ms + count * delta.communication_rendezvous_ms,
            self.control_dispatch_ms + count * delta.control_dispatch_ms,
        )


@dataclass(frozen=True, slots=True)
class _MeasuredClock:
    source: ExposedBreakdown
    replica: int
    host_launch_ms: float
    duration_ms: float


@dataclass(frozen=True, slots=True)
class _MissingClock:
    reason: str
    boundary: str


@dataclass(frozen=True, slots=True)
class _GraphExposedBreakdown:
    milliseconds: Slot[dict[str, float]]
    percentages: Slot[dict[str, float]]
    origin: _MeasuredClock | _MissingClock
    counts: Slot[_ExposedCounts] = EMPTY_SLOT

    @property
    def available(self) -> bool:
        return self.counts.present

    def basis(self) -> _WireRecord:
        origin = self.origin
        if isinstance(origin, _MissingClock):
            report = unavailable_clock_breakdown(origin.reason, boundary=origin.boundary)
            return _plain_operator(wire_mapping(
                report["exposed_breakdown_basis"], "graph_exposed_breakdown_basis_invalid",
            ))
        counts = self.counts.value
        return {
            **_plain_operator(origin.source["exposed_breakdown_basis"]),
            "replica": origin.replica, "host_launch_ms": origin.host_launch_ms,
            "duration_ms": origin.duration_ms, "method": "four_clock_service_attribution_v3",
            "service_basis": "executed_interval_assigned_to_declared_dominant_physical_class_plus_attributed_causal_wait",
            "declared_edges": True, "operator_intervals": counts.operator_intervals,
            "realized_edges": counts.realized_edges,
            "causal_wait_ms": {
                "communication_rendezvous": counts.communication_rendezvous_ms,
                "control_dispatch": counts.control_dispatch_ms,
            },
        }

    def expanded(self, totals: dict[str, float], duration_ms: float, counts: _ExposedCounts) -> _GraphExposedBreakdown:
        if isinstance(self.origin, _MissingClock):
            raise ModelingError("cannot_expand_unavailable_clocks")
        percentages = {c: 100.0 * v / duration_ms if duration_ms > 0.0 else 0.0 for c, v in totals.items()}
        return _GraphExposedBreakdown(
            Slot.of(totals), Slot.of(percentages), replace(self.origin, duration_ms=duration_ms), Slot.of(counts),
        )


class _PrecedenceBound(TypedDict):
    duration_ms: float
    operators: list[str]
    basis: str


@dataclass(frozen=True, slots=True)
class _EngineSnapshot:
    l2_fp: str
    stars_timing_active: bool
    stars_state: tuple[_StarsState, ...]
    serviced: dict[str, float]
    busy_ms: dict[str, float]
    completed_tasks: int
    work: dict[str, float]
    recipes: dict[str, int]


@dataclass(frozen=True, slots=True)
class _ReplicaSnapshot:
    now: float
    die_l2_fp: str


_ReplicaSnapshots: TypeAlias = dict[tuple[int, Hashable], _ReplicaSnapshot]
_GlobalSnapshots: TypeAlias = dict[Hashable, _EngineSnapshot]


class _LayerDelta(TypedDict):
    prev_key: Hashable
    fp_before: str
    fp_after: str
    l2_steady: bool
    stars_steady: bool
    aligned: bool
    active_rep_count: int
    serviced: dict[str, float]
    busy_ms: dict[str, float]
    work: dict[str, float]
    recipes: dict[str, int]
    completed_tasks: int
    exposed_breakdown_ms: NotRequired[dict[str, float]]
    exposed_breakdown_basis: NotRequired[_WireRecord]
    exposed_available: NotRequired[bool]


@dataclass(frozen=True, slots=True)
class _LayerSample:
    prev_key: Hashable
    fp_before: str
    fp_after: str
    l2_steady: bool
    stars_steady: bool
    aligned: bool
    active_rep_count: int
    serviced: dict[str, float]
    busy_ms: dict[str, float]
    work: dict[str, float]
    recipes: dict[str, int]
    completed_tasks: int
    exposure: Slot[_GraphExposedBreakdown] = EMPTY_SLOT

    def to_wire(self) -> _LayerDelta:
        result: _LayerDelta = {
            "prev_key": self.prev_key, "fp_before": self.fp_before, "fp_after": self.fp_after,
            "l2_steady": self.l2_steady, "stars_steady": self.stars_steady, "aligned": self.aligned,
            "active_rep_count": self.active_rep_count, "serviced": self.serviced, "busy_ms": self.busy_ms,
            "work": self.work, "recipes": self.recipes, "completed_tasks": self.completed_tasks,
        }
        if self.exposure.present:
            eb = self.exposure.value
            result.update({
                "exposed_breakdown_ms": eb.milliseconds.value_or({}),
                "exposed_breakdown_basis": eb.basis(), "exposed_available": eb.available,
            })
        return result


_LayerDeltas: TypeAlias = dict[Hashable, _LayerSample]


def _event_ms(time: float | None) -> float:
    if time is None:
        raise TypeError("graph_event_unresolved")
    return time


_EAGER_MOE_DISPATCH_ROLES = frozenset({
    Slot.of("expert_dispatch"), Slot.of("expert_quantized_dispatch"),
})


def _declared_group_axis(op: LogicalOpNode) -> str:
    axis = op.sharding.group_axis
    return axis.value.value if axis.present else ""


def _node_deps(node: LogicalOpNode) -> tuple[str, ...]:
    if not node.control_deps:
        return node.data_deps
    seen = set(node.data_deps)
    return (*node.data_deps, *(dep for dep in node.control_deps if dep not in seen))


def _op_family(op: LogicalOpNode) -> str:
    sem = op.execution.lowering.semantic_family
    return sem.value.value if sem.present else op.semantic_kind


_GroupOptT = TypeVar("_GroupOptT", bound="_StateAccessRows | _MemoryBindingInput")


class _ReplicaSelector(Generic[_GroupOptT]):
    """Resolve either a shared option or an integer-indexed replica map."""

    __slots__ = ()

    def _indexed(
        self, value: _GroupOptT | Mapping[int, _GroupOptT] | None,
    ) -> TypeGuard[Mapping[int, _GroupOptT]]:
        if not value or isinstance(value, Sequence):
            return False
        candidate = next((key for key in value if isinstance(key, int)), None)
        if candidate is None:
            return False
        if not _replica_mapping(value, candidate) or not all(type(key) is int for key in value):
            raise ValueError("mixed_replica_option_keys")
        return True

    def _shared(
        self, value: _GroupOptT | Mapping[int, _GroupOptT] | None,
    ) -> TypeGuard[_GroupOptT | None]:
        return not self._indexed(value)

    def select(
        self, value: _GroupOptT | Mapping[int, _GroupOptT] | None, replicas: Iterable[int],
    ) -> Mapping[int, _GroupOptT | None]:
        if self._indexed(value):
            return value
        if TYPE_CHECKING:
            assert self._shared(value)
        return {replica: value for replica in replicas}


_memory_for_replica = _ReplicaSelector[_MemoryBindingInput]().select
_accesses_for_replica = _ReplicaSelector[_StateAccessRows]().select


def _node_work_scalars(
    node: LogicalOpNode,
) -> tuple[float, float, float, float, float, float, tuple[tuple[str, float], ...]]:
    """Read FLOPs, vector ops, HBM, link, MTE2, MTE3 and precision from one logical operation."""
    t = iteration_resource_work(node)
    return (
        float(t.total_aic_flops), float(t.total_aiv_ops), float(t.total_hbm_bytes),
        float(t.hccl_bytes), float(t.mte2_aic_bytes + t.mte2_aiv_bytes),
        float(t.mte3_bytes), tuple((dt, float(amt)) for dt, amt in t.aic_flops),
    )


_GDN_HEAD_DIM_K = 128
_GDN_RECURRENT_RECIPE = "ascend_recurrent_gdn_fp32_state"


def _node_program_label(node: LogicalOpNode, fallback: str = "") -> str:
    low = node.execution.lowering
    if (
        node.semantic_kind == "recurrent_vector"
        and low.implementation == Slot.of("arch35_fp32")
        and node.execution.kernels.present
        and node.execution.kernels.value.recurrent.present
    ):
        rec = node.execution.kernels.value.recurrent.value
        if rec.gdn.present and rec.gdn.value.dk == rec.gdn.value.dv == _GDN_HEAD_DIM_K:
            return _GDN_RECURRENT_RECIPE
    for text in (
        low.kernel.value.value if low.kernel.present else "",
        low.implementation.value if low.implementation.present else "",
        low.native_kind.value.value if low.native_kind.present else "",
        low.aclnn_symbol.value.value if low.aclnn_symbol.present else "",
        low.caller.value if low.caller.present else "",
        low.semantic_family.value.value if low.semantic_family.present else "",
    ):
        if text:
            return text
    return fallback or node.semantic_kind


def _is_routed_expert_node_logical(node: LogicalOpNode) -> bool:
    if node.layer_idx < 0:
        return False
    m = node.execution.matrix
    return (
        node.semantic_kind == "grouped_gemm" or node.execution.moe.expert_slot_weight_kind.present
        or (m.present and m.value.quant_category.present and m.value.quant_category.value.value == "routed_expert")
        or any(p.family.present and p.family.value.value == "grouped_gemm" for p in node.execution.fusion.fusion_phases)
    )


def _is_eager_moe_dispatch_logical(node: LogicalOpNode, *, phase: str = "") -> bool:
    return (
        (phase or node.role).strip().lower() == "prefill"
        and node.execution.moe.ffn_role in _EAGER_MOE_DISPATCH_ROLES
        and not node.sharding.ep_alltoall_overlap_branch.value_or(False)
    )


def _collective_telemetry_overrides(
    overrides: RuntimeExecutionOverrides,
) -> tuple[JsonObject | None, Slot[JsonValue]]:
    readiness_raw = overrides.collective_readiness.strip()
    profile_raw = overrides.collective_participant_profile.strip()
    report: JsonObject | None = None
    if readiness_raw:
        try:
            report = decode_json_object(readiness_raw)
        except ValueError as exc:
            raise TypeError("graph_collective_readiness_report_invalid") from exc
    profile: Slot[JsonValue] = EMPTY_SLOT
    if profile_raw:
        try:
            profile = Slot.of(parse_json(profile_raw))
        except ValueError as exc:
            raise ModelingError("collective_participant_profile_must_be_mapping") from exc
    return report, profile


def _json_int(value: JsonValue) -> int:
    if isinstance(value, (str, int, float)):
        return int(value)
    raise TypeError(f"graph_integer_invalid:{value}")



NO_PROPOSALS = 0
DECODE_BASE_ROWS = 1
FIRST_PARTICIPANT = 0
UNIFORM_COUNT_CARDINALITY = 1
GRAPH_TASK_UPDATE_DIVISOR = 4


class _RequestViewFields(TypedDict, total=False):
    prefix_tokens: int
    priority: int
    padding: bool
    semantic_phase: str
    execution_mode: str
    media_encoded: bool
    draft_verify: bool
    draft_prepare: bool
    draft_acceptance_resolved: bool
    prompt_tokens: int
    global_q_len: int
    query_ranges: tuple[tuple[int, int], ...]
    padded_q_len: int
    padded_seq_len: int
    state_version: int
    state_slot: Slot[int]
    state_generation: int
    previous_state_publication: str
    mamba_block_table: tuple[int, ...]
    recover_ssm_boundary: Slot[RecoverSsmBoundary]
    prefix_cache_key: str
    prefix_generation: int


class _AnalysisViewFields(_RequestViewFields, total=False):
    draft_proposal_tokens: int
    draft_accepted_tokens: int
    draft_advanced_tokens: int
    next_draft_proposal_tokens: int | None


def _request_view_fields(options: _AnalysisViewFields) -> _RequestViewFields:
    return options


def analysis_view(case: Case, request_id: str, tokens: int, context: int, scope: str, phase: str, *,
                  index: int = 0, samples: bool | None = None,
                  remaining_output_tokens: int | None = None,
                  **fields: Unpack[_AnalysisViewFields]) -> RequestView:
    """Represent verification rows and committed tokens as separate fields."""
    proposal, advanced = NO_PROPOSALS, NO_PROPOSALS
    next_proposal: int | None = 0 if remaining_output_tokens == 1 else None
    if scope == "model" and phase == "decode" and tokens > DECODE_BASE_ROWS:
        from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens

        requests = case.workload.requests
        spec = requests[index % len(requests)] if requests else None
        req_id = spec.request_id if spec else request_id
        configured, policy_mean = _resolve_speculative_tokens(
            case, output_budget=None, tokens_per_seq=None, emitted_tokens_per_seq=None, request_id=req_id,
        )
        if tokens <= configured:
            proposal = tokens - DECODE_BASE_ROWS
            mean = min(float(tokens), max(1.0, policy_mean)) if policy_mean is not None else None
            remaining = remaining_output_tokens
            if remaining is None and spec is not None and spec.request_id != "__structure_probe__":
                remaining = max(tokens, spec.output_tokens - max(1, context - spec.prompt_tokens + 1))
            if remaining is not None:
                _, mean = _resolve_speculative_tokens(
                    case, output_budget=remaining, tokens_per_seq=tokens, emitted_tokens_per_seq=None, request_id=req_id,
                )
                next_proposal = remaining
            if mean is not None:
                advanced = math.floor((index + DECODE_BASE_ROWS) * mean) - math.floor(index * mean)
                if next_proposal is not None:
                    next_proposal = min(configured - 1, max(0, next_proposal - advanced - 1))
            else:
                next_proposal = None
    draft_options = fields.copy()
    declared_proposal = draft_options.pop("next_draft_proposal_tokens", next_proposal)
    proposal = draft_options.pop("draft_proposal_tokens", proposal)
    advanced_option = draft_options.pop("draft_advanced_tokens", advanced)
    accepted = draft_options.pop("draft_accepted_tokens", max(0, advanced - 1))
    view_options = _request_view_fields(draft_options)
    if any(layer.attention in {"kda", "gdn"} for layer in case.model.layer_plans):
        view_options.setdefault("state_slot", Slot.of(index))
    return RequestView.create(
        request_id, tokens - proposal, context, (scope == "model") if samples is None else bool(samples), phase,
        draft_proposal_tokens=proposal, draft_advanced_tokens=advanced_option, draft_accepted_tokens=accepted,
        next_draft_proposal_tokens=Slot.of(declared_proposal) if declared_proposal is not None else EMPTY_SLOT,
        **view_options)


_RebindValue: TypeAlias = "str | int | float | bool | None | DataclassInstance | Hashable | tuple[_RebindValue, ...]"
_RebindFieldNames: TypeAlias = dict[Hashable, tuple[tuple[int, str], ...]]
_ReplicaKey = TypeVar("_ReplicaKey", bound=Hashable)


def _rebind_dataclass(value: _RebindValue) -> TypeGuard[_RebindRecord]:
    return is_dataclass(value) and not isclass(value)


def _rebind_field_values(value: _RebindRecord, cache: _RebindFieldNames) -> Iterable[tuple[str, _RebindValue]]:
    # Frozen slotted records serialize in field order, including init=False
    # fields. Keep the original ordinal, but replace only constructor fields.
    kind = type(value)
    names = cache.get(kind)
    if names is None:
        declared_fields: tuple[Field[_RebindValue], ...] = fields(value)
        names = tuple((i, field.name) for i, field in enumerate(declared_fields) if field.init)
        cache[kind] = names
    state = value.__getstate__()
    if isinstance(state, list):
        for index, name in names:
            yield name, state[index]
    else:
        for _, name in names:
            yield name, state[name]


_REBIND_ATOMIC_TYPES = (int, float, bool, type(None))


def _longest_common_prefix(keys: Sequence[str]) -> str:
    prefix = keys[0]
    for key in keys[1:]:
        while prefix and not key.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _require_immutable(item: _RebindValue) -> None:
    if not isinstance(item, Hashable):
        raise ModelingError(f"rebind_requires_immutable_value:{type(item).__name__}")


def _scan_prefix_presence(root: _RebindValue, prefix: str, dc_fields: _RebindFieldNames) -> dict[int, bool]:
    """Memoize which subtrees contain ``prefix`` so untouched branches skip traversal."""
    has_pfx: dict[int, bool] = {}

    def scan(item: _RebindValue) -> bool:
        if item is EMPTY_SLOT or is_empty_canonical_default(item) or type(item) in _REBIND_ATOMIC_TYPES:
            return False
        if type(item) is str:
            return prefix in item
        if type(item) is Slot:
            match item:
                case Slot(entries=entries):
                    if not entries:
                        return False
                    inner: _RebindValue = entries[0]
                    return (prefix in inner) if type(inner) is str else (type(inner) not in _REBIND_ATOMIC_TYPES and scan(inner))
        oid = id(item)
        if (cached := has_pfx.get(oid)) is not None:
            return cached
        found = False
        if isinstance(item, tuple):
            for part in item:
                if (prefix in part) if type(part) is str else (type(part) not in _REBIND_ATOMIC_TYPES and scan(part)):
                    found = True
        elif _rebind_dataclass(item):
            for _, val in _rebind_field_values(item, dc_fields):
                if (prefix in val) if type(val) is str else (type(val) not in _REBIND_ATOMIC_TYPES and scan(val)):
                    found = True
        elif isinstance(item, str):
            found = prefix in item
        else:
            _require_immutable(item)
        has_pfx[oid] = found
        return found

    scan(root)
    return has_pfx


def _rebind_with_binding(
    value: _RebindValue, binding: Mapping[str, str], prefix: str, pattern: re.Pattern[str],
    dc_fields: _RebindFieldNames, has_pfx: Mapping[int, bool] | None = None,
) -> _RebindValue:
    memo: dict[int, _RebindValue] = {}

    def _sub(match: re.Match[str]) -> str:
        return binding[match.group()]

    def visit(item: _RebindValue) -> _RebindValue:
        if type(item) in _REBIND_ATOMIC_TYPES:
            return item
        if type(item) is str:
            return item if (prefix and prefix not in item) else pattern.sub(_sub, item)
        oid = id(item)
        if has_pfx is not None and oid in has_pfx and not has_pfx[oid]:
            return item
        if oid in memo:
            return memo[oid]
        memo[oid] = out = transform(item)
        return out

    def transform(item: _RebindValue) -> _RebindValue:
        if isinstance(item, str):
            return item if (prefix and prefix not in item) else pattern.sub(_sub, item)
        if type(item) is tuple:
            changed, out_list = False, []
            for part in item:
                if type(part) in _REBIND_ATOMIC_TYPES or (has_pfx is not None and (pid := id(part)) in has_pfx and not has_pfx[pid] and type(part) is not str):
                    after = part
                elif type(part) is str:
                    after = pattern.sub(_sub, part) if (not prefix or prefix in part) else part
                else:
                    after = visit(part)
                changed = changed or (after is not part)
                out_list.append(after)
            return tuple(out_list) if changed else item
        if _rebind_dataclass(item):
            updates: dict[str, _RebindValue] = {}
            for name, before in _rebind_field_values(item, dc_fields):
                if type(before) in _REBIND_ATOMIC_TYPES:
                    continue
                if type(before) is str:
                    if prefix and prefix not in before:
                        continue
                    after = pattern.sub(_sub, before)
                elif has_pfx is not None and id(before) in has_pfx and not has_pfx[id(before)]:
                    continue
                else:
                    after = visit(before)
                if after is not before:
                    updates[name] = after
            return replace(item, **updates) if updates else item
        if isinstance(item, tuple):
            parts: tuple[_RebindValue, ...] = item
            result = tuple(visit(part) for part in parts)
            return item if all(a is b for a, b in zip(parts, result, strict=True)) else result
        _require_immutable(item)
        return item

    return visit(value)


class AnalysisRequestRebinder:
    """Share an immutable program's request search across replica rebindings."""

    def __init__(self, value: _RebindValue, source_ids: tuple[str, ...]) -> None:
        self.value = value
        self.source_ids = source_ids
        self.prefix = _longest_common_prefix(source_ids) if source_ids else ""
        self.pattern = re.compile(
            r"(?<![\w@])(?:" + "|".join(
                re.escape(key) for key in sorted(set(source_ids), key=len, reverse=True))
            + r")(?![\w@])")
        self.fields: _RebindFieldNames = {}
        self.presence = _scan_prefix_presence(value, self.prefix, self.fields) if self.prefix else None

    def bind(self, views: Iterable[RequestView]) -> _RebindValue:
        binding = {src: view.request_id for src, view in zip(self.source_ids, views, strict=True)}
        if not binding:
            return self.value
        return _rebind_with_binding(
            self.value, binding, self.prefix, self.pattern, self.fields, has_pfx=self.presence,
        )


def rebind_analysis_requests_many(
    value: tuple[LogicalOpNode, ...], source_views: Iterable[RequestView],
    target_views_by_key: Mapping[_ReplicaKey, Iterable[RequestView]],
) -> dict[_ReplicaKey, tuple[LogicalOpNode, ...]]:
    """Rebind one canonical replica graph to many target replicas sharing one prefix scan."""
    source_ids = tuple(v.request_id for v in source_views)
    if not source_ids or not target_views_by_key:
        return {k: value for k in target_views_by_key}
    rebinder = AnalysisRequestRebinder(value, source_ids)
    out: dict[_ReplicaKey, tuple[LogicalOpNode, ...]] = {}
    for k, views in target_views_by_key.items():
        item = rebinder.bind(views)
        if not _is_logical_graph(item):
            raise ModelingError("rebound_graph_requires_operator_occurrences")
        out[k] = item
    return out


def _is_logical_graph(value: _RebindValue) -> TypeGuard[tuple[LogicalOpNode, ...]]:
    return isinstance(value, tuple) and all(isinstance(member, LogicalOpNode) for member in value)



def bounded_event_profile(engine: Engine) -> dict[str, int]:
    """Separate completed physical events from optional debug-trace retention."""
    retained = len(engine.trace)
    return {
        "completed_physical_events": engine.completed_count,
        "completed_tasks": engine.completed_count,
        "trace_retained": retained,
        "trace_dropped": engine.trace_dropped,
        "trace_events": retained + engine.trace_dropped,
    }


def accel_status(view: JsonObject) -> _AccelStatus:
    """Project the Engine's counters, including an explicitly disabled accelerator."""
    return _accel_fields(**view)


def _accel_fields(
    *, accel_backend: JsonValue, native_steps: JsonValue, python_steps: JsonValue, fallback_reason: JsonValue,
    mode: JsonValue | None = None, enabled: JsonValue = False, **_telemetry: JsonValue,
) -> _AccelStatus:
    return {
        "accel_backend": accel_backend, "native_steps": _json_int(native_steps),
        "python_steps": _json_int(python_steps), "fallback_reason": fallback_reason,
        "mode": mode, "enabled": bool(enabled),
    }


_InputValue = TypeVar("_InputValue")


def _plain_operator(row: JsonObject) -> _WireRecord:
    return {key: plain_json_value(value) for key, value in row.items()}


#: A multi-layer graph that amortizes eager callback-free native adoption.
EAGER_GRAPH_MIN_OPS = 16
RECONCILE_FRACTION = 1e-3
RECONCILE_MIN_MS = 1.0
ROLE_CUBE = "cube"
ROLE_VECTOR = "vector"
ROLE_MEMORY = "memory"
ROLE_COMMUNICATION = "communication"
ROLE_CONTROL = "control"
_DTYPE_PEAK_ALIASES = MappingProxyType({"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"})


def _cube_service_seconds_logical(
    node: LogicalOpNode, flops: float, phases: Sequence[tuple[str, float]],
    peaks: Mapping[str, float],
) -> float | None:
    dtype = node_primary_dtype(node).value.strip().lower()
    total_sec, accounted_flops = 0.0, 0.0
    for fmt, amount in phases:
        if amount <= 0.0:
            continue
        name = str(fmt).strip().lower()
        rate = peaks.get(LookupResult.find(_DTYPE_PEAK_ALIASES, name).value_or(name))
        if rate is None or rate <= 0.0 or not math.isfinite(rate):
            return None
        total_sec += amount / rate
        accounted_flops += amount
    residual = max(0.0, flops - accounted_flops)
    if residual > 0.0:
        rate = peaks.get(LookupResult.find(_DTYPE_PEAK_ALIASES, dtype).value_or(dtype))
        if rate is None or rate <= 0.0 or not math.isfinite(rate):
            return None
        total_sec += residual / rate
    return total_sec


def _role_time(role: tuple[str, float]) -> float:
    return role[1]


def _dominant_role(
    node: LogicalOpNode, *, stage_rates: _StageRates | None = None,
    priced_cube_ms: float | None = None,
) -> str | None:
    """Dominant physical service role of one SSA node occurrence by roofline argmax."""
    if is_structural_iteration_node(node):
        return ROLE_CONTROL
    flops, vec, hbm, link, mte2, mte3, phases = _node_work_scalars(node)
    if hbm <= 0.0:
        hbm = mte2 + mte3 + node.execution.memory.mte1_bytes.value_or(0.0) + node.quant.fixpipe_bytes.value_or(0.0)
    if stage_rates is not None:
        peaks = stage_rates.compute_peaks
        cube_time = (
            _cube_service_seconds_logical(node, flops, phases, peaks)
            if priced_cube_ms is None else priced_cube_ms / 1000.0
        )
        if cube_time is None:
            return None
        vec_rate, hbm_rate, link_rate = stage_rates.vector, stage_rates.hbm, stage_rates.link
        times = (
            (ROLE_COMMUNICATION, (link / link_rate) if (link > 0.0 and link_rate > 0.0) else (float("inf") if link > 0.0 else 0.0)),
            (ROLE_CUBE, cube_time),
            (ROLE_VECTOR, (vec / vec_rate) if (vec > 0.0 and vec_rate > 0.0) else 0.0),
            (ROLE_MEMORY, (hbm / hbm_rate) if (hbm > 0.0 and hbm_rate > 0.0) else 0.0),
        )
        best_role, best_time = max(times, key=_role_time)
        if best_time > 0.0:
            return best_role
    if link > 0:
        return ROLE_COMMUNICATION
    if flops > 0 or bool(phases):
        return ROLE_CUBE
    if vec > 0:
        return ROLE_VECTOR
    return ROLE_MEMORY if hbm > 0 else ROLE_CONTROL


def _stage_role_rates(execution: DeclaredGraphReplay) -> _StageRatesByKey:
    """Extract per-(replica, stage) physical peak rates for dominant-role classification."""
    out: _StageRatesByKey = {}
    link_rates = [
        float(res.rate) * 1000.0
        for name, res in execution.engine.resources.items()
        if str(name).startswith("link") and float(res.rate) > 0.0
    ]
    link_rate = max(link_rates, default=0.0)
    for (replica, stage), profile in execution.stage_profiles.items():
        rates = profile.rates
        out[replica, stage] = _StageRates(
            hbm=rates["hbm"][0] * 1000.0 if "hbm" in rates else 0.0,
            vector=rates["vector"][0] * 1000.0 if "vector" in rates else 0.0,
            link=link_rate, compute_peaks={k.lower(): v for k, v in profile.compute_peaks.items()},
        )
    return out


def unavailable_breakdown(reason: str, *, boundary: str) -> _GraphExposedBreakdown:
    return _GraphExposedBreakdown(EMPTY_SLOT, EMPTY_SLOT, _MissingClock(reason, boundary))


def _exposed_breakdown(
    records: Sequence[_GraphRecord], duration_ms: float, input_ready_ms: float, replica: int,
    stage_rates_by_key: _StageRatesByKey | None = None,
    cube_ms_by_occurrence: Mapping[tuple[int, str], float] | None = None,
) -> _GraphExposedBreakdown:
    """Reduce executed occurrence service clocks onto the device-step boundary."""
    intervals: list[_GraphInterval] = []
    for record in records:
        if record.replica != replica:
            continue
        start = max(0.0, record.ready_ms - float(input_ready_ms))
        intervals.append((start, max(start, record.complete_ms - float(input_ready_ms)), record))
    if not any(_op_family(rec.op) != "barrier" for _, _, rec in intervals):
        return unavailable_breakdown("exposed_operator_intervals_missing", boundary="device_step")
    first_start = min(s for s, _, _ in intervals)
    span_end = max(e for _, e, _ in intervals)
    if abs(span_end - float(duration_ms)) > RECONCILE_FRACTION * max(RECONCILE_MIN_MS, float(duration_ms)):
        return unavailable_breakdown("unreconciled_execution_boundary", boundary="device_step")
    identifiers = [rec.id for _, _, rec in intervals]
    if len(set(identifiers)) != len(identifiers):
        return unavailable_breakdown("exposed_occurrence_identity_duplicate", boundary="device_step")
    dependencies = {rec.id: rec.predecessors for _, _, rec in intervals}
    local, waits = {}, {ROLE_COMMUNICATION: 0.0, ROLE_CONTROL: 0.0}
    for (_, _, record), node, (wait, elapsed) in zip(
        intervals, identifiers, _causal_wait_ms(intervals, identifiers, dependencies), strict=True,
    ):
        op = record.op
        role = (
            ROLE_CONTROL if _op_family(op) == "barrier"
            else _dominant_role(
                op, stage_rates=stage_rates_by_key.get((replica, op.stage)) if stage_rates_by_key is not None else None,
                priced_cube_ms=cube_ms_by_occurrence.get((replica, op.op_id)) if cube_ms_by_occurrence is not None else None,
            )
        )
        if role is None:
            return unavailable_breakdown(f"cube_service_rate_unresolved:{op.op_id}", boundary="device_step")
        service = _ROLE_CLOCKS[role](elapsed)
        wait_role = ROLE_COMMUNICATION if role == ROLE_COMMUNICATION else ROLE_CONTROL
        waits[wait_role] += wait
        local[node] = advance_clocks((_ROLE_CLOCKS[wait_role](wait),), service)
    _clocks, terminal = realized_clock_dag(local, dependencies, allow_external_predecessors=True)
    expected = float(duration_ms)
    if terminal.all_ms <= 0.0 and expected > 0.0:
        return unavailable_breakdown("service_clocks_missing", boundary="device_step")
    if abs(expected - terminal.all_ms) > max(expected * CLOCK_GAP_LIMIT_FRACTION, CLOCK_GAP_ABS_FLOOR_MS):
        return unavailable_breakdown("unreconciled_service_clock_boundary", boundary="device_step")
    result = finish_breakdown(terminal, duration_ms=expected, boundary="device_step", control_ms=waits[ROLE_CONTROL])
    counts = _ExposedCounts(
        sum(_op_family(rec.op) != "barrier" for _, _, rec in intervals),
        sum(len(preds) for preds in dependencies.values()),
        waits[ROLE_COMMUNICATION], waits[ROLE_CONTROL],
    )
    return _GraphExposedBreakdown(
        Slot.of(result["exposed_breakdown_ms"]), Slot.of(result["exposed_breakdown_pct"]),
        _MeasuredClock(result, replica, first_start, expected), Slot.of(counts),
    )


_ROLE_CLOCKS = MappingProxyType({
    ROLE_COMMUNICATION: communication_clocks, ROLE_CUBE: cube_clocks,
    ROLE_VECTOR: vector_clocks, ROLE_MEMORY: memory_clocks,
    ROLE_CONTROL: control_clocks,
})


def _causal_wait_ms(
    intervals: Sequence[_GraphInterval], identifiers: Sequence[str],
    dependencies: Mapping[str, tuple[str, ...]],
) -> list[tuple[float, float]]:
    """Per-occurrence ``(causal wait, executed service)`` split of its span.

    The wait runs from the latest in-DAG predecessor completion (roots: the
    replica's input boundary, i.e. host launch) to readiness; service runs from
    the later of readiness and that floor to completion.  With this split the
    realized ``all`` clock of every node equals its completion, so the terminal
    telescopes exactly to the executed device-step boundary.
    """
    complete = {node: end for (_start, end, _record), node in zip(intervals, identifiers, strict=True)}
    split = []
    for (start, end, _record), node in zip(intervals, identifiers, strict=True):
        floor = max((complete[pred] for pred in dependencies[node] if pred in complete),
                    default=0.0)
        split.append((max(0.0, start - floor), max(0.0, end - max(start, floor))))
    return split


def _name(replica: int, identifier: str) -> str:
    return f"r{replica}:{identifier}"


def _validate_graph(ops: Iterable[LogicalOpNode], external: Iterable[str]) -> None:
    available = set(external)
    for op in ops:
        if op.op_id in available:
            raise ValueError(f"graph_duplicate_node_or_input:{op.op_id}")
        deps = _node_deps(op)
        if missing := set(deps) - available:
            raise ValueError(f"graph_dependency_unavailable:{op.op_id}:{','.join(sorted(missing))}")
        available.add(op.op_id)


def _precedence_bound(
    rows: Sequence[_GraphRecord], external: Mapping[str, float], start: float,
) -> _PrecedenceBound:
    """Longest admissible path over realized finish-to-start dependencies."""
    ends = {key: max(0, value - start) for key, value in external.items()}
    parents: dict[str, str | None] = {}
    waiting: dict[str, int] = {}
    successors: dict[str, list[str]] = {}
    indexed = {row.id: row for row in rows}
    dependencies = {
        key: tuple(dep for dep in row.predecessors
                   if dep not in indexed or indexed[dep].complete_ms <= row.ready_ms)
        for key, row in indexed.items()
    }
    for key, deps in dependencies.items():
        waiting[key] = sum(dep not in ends for dep in deps)
        for dep in deps:
            successors.setdefault(dep, []).append(key)
    ready = deque(key for key, count in waiting.items() if not count)
    while ready:
        key = ready.popleft()
        row = indexed[key]
        predecessor = max(dependencies[key], key=ends.__getitem__, default=None)
        parents[key] = predecessor
        # A cold or independently warmed replay can miss reuse observed in the actual run.
        realized_ms = row.complete_ms - row.ready_ms
        timing = row.isolation.value
        admissible_ms = min(timing.precedence_ms.value_or(timing.duration_ms), realized_ms)
        ends[key] = (ends[predecessor] if predecessor is not None else 0) + admissible_ms
        for successor in successors.get(key, ()):
            waiting[successor] -= 1
            if not waiting[successor]:
                ready.append(successor)
    if len(parents) != len(rows):
        raise ValueError("graph_stream_or_collective_dependency_cycle")
    leaf = max(indexed, key=ends.__getitem__, default=None)
    path, cursor = [], leaf
    while cursor is not None and cursor in parents:
        path.append(cursor)
        cursor = parents[cursor]
    return {
        "duration_ms": ends[leaf] if leaf is not None else 0,
        "operators": list(reversed(path)),
        "basis": "admissible_costs_on_realized_finish_to_start_dependencies",
    }


def _merge_replica_groups(
    groups: Sequence[tuple[int, ...]],
    extra_groups: Sequence[tuple[int, ...]],
) -> list[tuple[int, ...]]:
    """Merge replica groups into connected components closed under ``extra_groups``."""
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        ra, rb = find(left), find(right)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for grp in (*groups, *extra_groups):
        if not grp:
            continue
        first = int(grp[0])
        parent.setdefault(first, first)
        for member in grp[1:]:
            node = int(member)
            parent.setdefault(node, node)
            union(first, node)
    buckets: dict[int, list[int]] = {}
    for node in sorted(parent):
        buckets.setdefault(find(node), []).append(node)
    return [tuple(members) for members in buckets.values()]


_COHORT_ERRORS = MappingProxyType({
    "ep": "graph_expert_collective_requires_complete_cohort",
    "local_tp": "graph_local_tp_collective_requires_complete_cohort",
    "cp": "graph_cp_collective_requires_complete_cohort",
    "dcp_dp": "graph_cp_collective_requires_complete_cohort",
    "dcp_a2a": "graph_cp_collective_requires_complete_cohort",
})


def _prepare_graphs(
    case: Case, ops: Mapping[int, tuple[LogicalOpNode, ...]], book: ExecutionProgramSelection, replay_scope: str | None,
    external: Mapping[str, float], *, topology: Topology | None,
    participant_cache: _ParticipantCache, expanded: bool = False,
) -> tuple[_LogicalGraphs, dict[int, str], str, Sequence[tuple[int, ...]]]:
    from .evaluation import expand_programs_logical
    from .execution.operator_replay import _replay_scope_logical
    from .network.unmodeled_gate import assert_timing_supported
    from .sharding.local_tp import (
        local_projection_policy,
        lower_local_projection_tp_cohort_logical,
    )

    policy: PerLinearShardingPolicy | None = local_projection_policy(case.runtime)
    raw_l = {
        r: nodes if expanded else expand_programs_logical(book, nodes) for r, nodes in ops.items()
    }
    graphs: _LogicalGraphs = bind_cohort_traffic_logical(case, raw_l)
    if len(graphs) > 1 or policy is not None:
        graphs = lower_local_projection_tp_cohort_logical(
            graphs, model=case.model, runtime=case.runtime, machine=case.machine, policy=policy,
        )
    scopes: dict[int, str] = {r: str(_replay_scope_logical(items, replay_scope)) for r, items in graphs.items()}
    if any(value not in {"none", "full", "piecewise"} for value in scopes.values()):
        raise ValueError("graph_replay_scope_invalid")
    replay_scope = next(iter(set(scopes.values()))) if len(set(scopes.values())) == 1 else "mixed"
    if any(r not in range(case.runtime.parallel.dp) for r in graphs):
        raise ValueError("graph_replica_outside_declared_placement")
    for items in graphs.values():
        assert_timing_supported(case, items, entry="graph_costs")
        _validate_graph(items, external)
    groups: Sequence[tuple[int, ...]] = cohorts(case.runtime.parallel, case.machine)
    cross_dp_links: set[tuple[int, ...]] = set()
    for r, items in graphs.items():
        for op in items:
            if not (axis := _declared_group_axis(op)):
                continue
            if topology is None:
                from .collectives.topology import Topology
                topology = Topology(case.machine, case.runtime.parallel)
            participants = collective_participant_replicas_logical(topology, op, r, cache=participant_cache)
            if len(participants) <= 1:
                continue
            if set(participants) - graphs.keys():
                raise ValueError(_COHORT_ERRORS.get(axis) or "graph_collective_requires_complete_cohort")
            cross_dp_links.add(participants)
    if cross_dp_links:
        groups = _merge_replica_groups(groups, sorted(cross_dp_links))
    return graphs, scopes, replay_scope, groups


def _make_fast_layer_observer(
    body_key_by_op: Mapping[str, Hashable],
    track_op_ids: Iterable[str] = (),
) -> tuple[
    _LogicalObserver, _LayerEvents, _NonBodyEvents, _TrackedEvents,
]:
    events_by_replica: _LayerEvents = {}
    non_body_by_replica: _NonBodyEvents = {}
    tracked = frozenset(track_op_ids) if track_op_ids else frozenset()
    tracked_by_replica: _TrackedEvents = {}

    def _observe(op: LogicalOpNode, replica: int, _program: str, ready: Event, complete: Event) -> None:
        rep_i = int(replica)
        key = body_key_by_op.get(op.op_id)
        if key is not None:
            events_by_replica.setdefault(rep_i, {}).setdefault(key, []).append(
                (int(op.stage), ready, complete),
            )
        else:
            non_body_by_replica.setdefault(rep_i, []).append((ready, complete))
        if tracked and op.op_id in tracked:
            tracked_by_replica[(rep_i, op.op_id)] = (ready, complete)

    return _observe, events_by_replica, non_body_by_replica, tracked_by_replica


def _l2_residency_digest(engine: Engine) -> str:
    attached = engine.admission_memory_view
    fn = attached.value.residency_fingerprint if attached.present else None
    return str(fn()) if callable(fn) else ""


def _replica_l2_digest(engine: Engine, die_ids: Sequence[int]) -> str:
    attached = engine.admission_memory_view
    fn = attached.value.residency_fingerprint if attached.present else None
    if not callable(fn):
        return ""
    if not die_ids:
        return str(fn())
    return "|".join(f"{int(d)}:{fn(Slot.of(int(d)))}" for d in sorted(set(die_ids)))


def _stars_scope(entry: _StarsState) -> str:
    return entry[0]


def _stars_boundary_state(engine: Engine, execution: DeclaredGraphReplay | None = None) -> tuple[bool, tuple[_StarsState, ...]]:
    """Capture STARS descriptor queue state and whether timed STARS issue is active."""
    queues_map = execution.stars_queues if execution is not None else None
    if not queues_map:
        return False, ()
    seen, entries, timing_active = set(), [], False
    allocated, busy_ms = engine.allocated or {}, engine.busy_ms or {}
    for stage_entries in queues_map.values():
        for _, queue in stage_entries:
            if (qid := id(queue)) in seen:
                continue
            seen.add(qid)
            spec = queue.spec
            q_timed = float(spec.issue_interval_us) > 0.0 or float(spec.first_issue_us) > 0.0 or str(spec.release_policy) != "descriptor_ready"
            timing_active = timing_active or q_timed
            entries.append((
                str(queue.scope_key), len(queue._active_records or ()),
                round(float(allocated.get(queue.credit_pool) or 0.0), 6),
                len(queue._replay_first_charged or ()),
                tuple(round(float(busy_ms.get(lane) or 0.0), 9) for lane in queue.lane_names), q_timed,
            ))
    entries.sort(key=_stars_scope)
    return timing_active, tuple(entries)


def _capture_engine_snapshot(engine: Engine, execution: DeclaredGraphReplay | None = None) -> _EngineSnapshot:
    stars_timing_active, stars_state = _stars_boundary_state(engine, execution)
    return _EngineSnapshot(
        l2_fp=_l2_residency_digest(engine), stars_timing_active=stars_timing_active, stars_state=stars_state,
        serviced=dict(engine.serviced), busy_ms=dict(engine.busy_ms), completed_tasks=engine.completed_count,
        work=dict(execution.work) if execution is not None else {},
        recipes=dict(execution.recipes_used) if execution is not None else {},
    )


def _layer_op_accounting_delta(
    execution: DeclaredGraphReplay, layer_ops: Sequence[_LayerOp], dedup_mult: Mapping[int, int],
) -> tuple[dict[str, float], dict[str, int]]:
    """Compute exact per-layer work and recipe totals from executed operators."""
    op_acct, prep_nodes = execution._op_accounting or {}, execution.prepared_nodes or {}
    flops = vector_ops = hbm_bytes = link_bytes = 0.0
    recipes_acc: dict[str, int] = {}
    for rep_i, op_id, orig_op, prog_name in layer_ops:
        mult = int(dedup_mult.get(rep_i, 1))
        if (acct := op_acct.get((rep_i, op_id))) is not None:
            rec_name, fl, vo, hb, lb = acct
        else:
            p_op = lookup_or(prep_nodes, (rep_i, op_id), orig_op)
            fl, vo, hb, lb, _, _, _ = _node_work_scalars(p_op)
            rec_name = _node_program_label(p_op, prog_name)
        recipes_acc[rec_name] = recipes_acc.get(rec_name, 0) + mult
        flops += fl * mult
        vector_ops += vo * mult
        hbm_bytes += hb * mult
        link_bytes += lb * mult
    work = {"flops": flops, "vector_ops": vector_ops, "hbm_bytes": hbm_bytes, "link_bytes": link_bytes}
    return {k: v for k, v in work.items() if v}, {k: v for k, v in recipes_acc.items() if v}


def _float_map_delta(after: Mapping[str, float], before: Mapping[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, raw in after.items():
        cur, prev = float(raw), float(before[k]) if k in before else 0.0
        if cur != prev:
            out[k] = cur - prev
    return out


def _finalize_cohort_layer_deltas(
    execution: DeclaredGraphReplay, engine: Engine, cohort_probe_order: _ProbeOrder,
    replica_snaps: Mapping[tuple[int, Hashable], _ReplicaSnapshot],
    global_snaps: Mapping[Hashable, _EngineSnapshot],
    observed_reps: Sequence[int], *, fast_span_only: bool,
    layer_ops_seen: Mapping[Hashable, Sequence[_LayerOp]] | None = None,
) -> _LayerDeltas:
    """Build per-representative-layer L2/STARS invariance and work deltas from boundary probes."""
    if not cohort_probe_order:
        return {}
    dedup_meta = execution._dedup_cohorts
    dedup_mult = {int(entry["canonical"]): 1 + len(entry["peers"]) for entry in dedup_meta}
    has_eager_acct, eps = bool(execution._op_accounting), 1e-9
    deltas: _LayerDeltas = {}
    for rep_key, prev_key in cohort_probe_order:
        if prev_key is None:
            continue
        rep_present = [r for r in observed_reps if (r, rep_key) in replica_snaps and (r, prev_key) in replica_snaps]
        if not rep_present:
            continue
        prev_times = [float(replica_snaps[(r, prev_key)].now) for r in rep_present]
        rep_times = [float(replica_snaps[(r, rep_key)].now) for r in rep_present]
        aligned = len(rep_present) <= 1 or ((max(prev_times) - min(prev_times)) <= eps and (max(rep_times) - min(rep_times)) <= eps)
        after_g, before_g = global_snaps.get(rep_key), global_snaps.get(prev_key)
        serviced_delta: dict[str, float] = {}
        busy_delta: dict[str, float] = {}
        work_delta: dict[str, float] = {}
        recipes_delta: dict[str, int] = {}
        completed_delta = 0
        seen_ops = layer_ops_seen[rep_key] if (layer_ops_seen is not None and rep_key in layer_ops_seen) else ()
        if aligned and after_g is not None and before_g is not None:
            fp_before, fp_after = str(before_g.l2_fp), str(after_g.l2_fp)
            l2_steady = bool(fp_before) and fp_before == fp_after
            stars_steady = (
                not bool(before_g.stars_timing_active) and not bool(after_g.stars_timing_active)
                and before_g.stars_state == after_g.stars_state
            )
            serviced_delta = _float_map_delta(after_g.serviced, before_g.serviced)
            busy_delta = _float_map_delta(after_g.busy_ms, before_g.busy_ms)
            work_delta = _float_map_delta(after_g.work, before_g.work)
            before_rec = before_g.recipes
            recipes_delta = {
                k: int(v) - prev_c for k, v in after_g.recipes.items()
                if int(v) != (prev_c := int(before_rec[k]) if k in before_rec else 0)
            }
            if seen_ops and (has_eager_acct or (not work_delta and not recipes_delta)):
                op_work_d, op_rec_d = _layer_op_accounting_delta(execution, seen_ops, dedup_mult)
                work_delta = op_work_d if (op_work_d or not work_delta) else work_delta
                recipes_delta = op_rec_d if (op_rec_d or not recipes_delta) else recipes_delta
            completed_delta = int(after_g.completed_tasks) - int(before_g.completed_tasks)
            if not fast_span_only and dedup_meta:
                from .runtime.dp_cohort_dedup import _mirror_replica_resources
                pp, proxy = max(1, int(execution.case.runtime.parallel.pp)), copy(engine)
                proxy.serviced = {k: float(serviced_delta[k]) if k in serviced_delta else 0.0 for k in engine.serviced}
                proxy.busy_ms = {k: float(busy_delta[k]) if k in busy_delta else 0.0 for k in engine.busy_ms}
                for entry in dedup_meta:
                    _mirror_replica_resources(proxy, execution.topology, entry["canonical"], entry["peers"], pp, mirror_links=entry["mirror_links"])
                serviced_delta = {k: v for k, v in proxy.serviced.items() if v}
                busy_delta = {k: v for k, v in proxy.busy_ms.items() if v}
        else:
            l2_steady = all(
                bool(replica_snaps[(r, prev_key)].die_l2_fp)
                and replica_snaps[(r, prev_key)].die_l2_fp == replica_snaps[(r, rep_key)].die_l2_fp
                for r in rep_present
            )
            fp_before = "|".join(str(replica_snaps[(r, prev_key)].die_l2_fp) for r in rep_present)
            fp_after = "|".join(str(replica_snaps[(r, rep_key)].die_l2_fp) for r in rep_present)
            stars_steady = not _stars_boundary_state(engine, execution)[0]
            if seen_ops:
                work_delta, recipes_delta = _layer_op_accounting_delta(execution, seen_ops, dedup_mult)
        deltas[rep_key] = _LayerSample(
            prev_key=prev_key, fp_before=fp_before, fp_after=fp_after, l2_steady=l2_steady,
            stars_steady=stars_steady, aligned=aligned, active_rep_count=len(rep_present),
            serviced=serviced_delta, busy_ms=busy_delta, work=work_delta,
            recipes=recipes_delta, completed_tasks=completed_delta,
        )
    return deltas


def _build_cohort_probe_observer(
    execution: DeclaredGraphReplay,
    body_id_map: Mapping[str, Hashable],
    cohort_probe_order: _ProbeOrder,
    cohort_probe_sinks: Mapping[Hashable, frozenset[str]] | None = None,
) -> tuple[
    Callable[[], None], _ReplicaSnapshots, _GlobalSnapshots, dict[Hashable, list[_LayerOp]],
]:
    """Wrap ``on_operator`` to snapshot L2, STARS & work counters at exact layer exit boundaries."""
    probe_keys = {k for pair in cohort_probe_order for k in pair if k is not None}
    base_observer = execution.on_logical_operator
    engine = execution.engine
    active = False

    def activate() -> None:
        nonlocal active
        active = True

    pending_rep: dict[tuple[int, Hashable], int] = {}
    pending_global: dict[Hashable, int] = {}
    replica_die_ids: dict[int, set[int]] = {}
    replica_snaps: _ReplicaSnapshots = {}
    global_snaps: _GlobalSnapshots = {}
    layer_ops_seen: dict[Hashable, list[_LayerOp]] = {}

    def _on_op(op: LogicalOpNode, replica: int, program: str, ready: Event, complete: Event) -> None:
        if base_observer is not None:
            base_observer(op, replica, program, ready, complete)
        lk = body_id_map.get(op.op_id)
        if lk is None or lk not in probe_keys:
            return
        rep_i = int(replica)
        layer_ops_seen.setdefault(lk, []).append((rep_i, str(op.op_id), op, str(program)))
        die_set = replica_die_ids.setdefault(rep_i, set())
        die_set.update(int(d) for d in execution.topology.ranks(rep_i, int(op.stage)))
        sink_ids = cohort_probe_sinks.get(lk) if cohort_probe_sinks is not None else None
        if sink_ids is not None and op.op_id not in sink_ids:
            return
        rk = (rep_i, lk)
        pending_rep[rk] = pending_rep.get(rk, 0) + 1
        pending_global[lk] = pending_global.get(lk, 0) + 1

        def _on_done(_ev: Event, _rep_i: int = rep_i, _lk: Hashable = lk, _rk: tuple[int, Hashable] = rk) -> None:
            pending_rep[_rk] -= 1
            if pending_rep[_rk] == 0 and active:
                replica_snaps[_rk] = _ReplicaSnapshot(
                    now=float(engine.now),
                    die_l2_fp=_replica_l2_digest(engine, tuple(replica_die_ids.get(_rep_i, ()))),
                )
            pending_global[_lk] -= 1
            if pending_global[_lk] == 0 and active:
                global_snaps[_lk] = _capture_engine_snapshot(engine, execution)

        engine.on_complete(complete, _on_done, native_hook=True)

    execution.on_logical_operator = _on_op
    return activate, replica_snaps, global_snaps, layer_ops_seen


def _finalize_run_graph_artifacts(
    execution: DeclaredGraphReplay, engine: Engine, records: list[_GraphRecord], graphs: _LogicalGraphs,
    *, fast_span_only: bool, timeline_replicas: frozenset[int] | None,
    layer_events_by_replica: _LayerEvents | None, non_body_by_replica: _NonBodyEvents | None,
    tracked_by_replica: _TrackedEvents | None, cohort_probe_order: _ProbeOrder,
    replica_snaps: _ReplicaSnapshots, global_snaps: _GlobalSnapshots,
    cohort_layer_deltas_out: _LayerDeltas | None, layer_ops_seen: Mapping[Hashable, Sequence[_LayerOp]] | None = None,
) -> int:
    skipped_occurrences, dedup_cohorts = 0, execution._dedup_cohorts
    if not fast_span_only and dedup_cohorts:
        from .runtime.dp_cohort_dedup import _mirror_replica_resources

        by_replica = _replica_records(records)
        pp = max(1, int(execution.case.runtime.parallel.pp))
        for entry in dedup_cohorts:
            canonical, peers = entry["canonical"], entry["peers"]
            _mirror_replica_resources(engine, execution.topology, canonical, peers, pp, mirror_links=entry["mirror_links"])
            if not (base_records := by_replica.get(canonical)):
                continue
            base_non_barrier, prefix = sum(_op_family(rec.op) != "barrier" for rec in base_records), f"r{canonical}:"
            for peer in peers:
                if timeline_replicas is not None and peer not in timeline_replicas:
                    skipped_occurrences += base_non_barrier
                    continue
                peer_ops: dict[str, LogicalOpNode] = {op.op_id: op for op in graphs.get(peer, ())}
                for record in base_records:
                    op: LogicalOpNode = lookup_or(peer_ops, record.op.op_id, record.op)
                    records.append(replace(
                        record, id=_name(peer, op.op_id), op=op, replica=peer,
                        predecessors=tuple(
                            _name(peer, p[len(prefix):]) if p.startswith(prefix) else p
                            for p in record.predecessors
                        ),
                    ))
    if dedup_cohorts and layer_events_by_replica is not None:
        for entry in dedup_cohorts:
            r0 = int(entry["canonical"])
            r0_layers = layer_events_by_replica.get(r0)
            r0_nb = non_body_by_replica.get(r0) if non_body_by_replica is not None else None
            r0_tracked = {oid: pair for (rep_k, oid), pair in tracked_by_replica.items() if rep_k == r0} if tracked_by_replica else {}
            for peer_i in map(int, entry["peers"]):
                if r0_layers is not None:
                    layer_events_by_replica.setdefault(peer_i, r0_layers)
                if non_body_by_replica is not None and r0_nb is not None:
                    non_body_by_replica.setdefault(peer_i, r0_nb)
                if tracked_by_replica is not None:
                    for oid, pair in r0_tracked.items():
                        tracked_by_replica.setdefault((peer_i, oid), pair)
    if cohort_probe_order and cohort_layer_deltas_out is not None:
        cohort_layer_deltas_out.update(_finalize_cohort_layer_deltas(
            execution, engine, cohort_probe_order, replica_snaps, global_snaps,
            sorted({r for r, _ in replica_snaps}), fast_span_only=fast_span_only, layer_ops_seen=layer_ops_seen,
        ))
    return skipped_occurrences


_CACHE_STORAGE_PREFIXES = ("kv:", "kv/", "gqa_kv", "draft_kv", "mla_kv", "paged_latent_kv", "index_pool_tail")


_StageEvents: TypeAlias = dict[_StageKey, list[Event]]
_Span: TypeAlias = tuple[tuple[int, ...], ...]
_RequestViews: TypeAlias = Sequence[RequestView] | Mapping[int, Sequence[RequestView]]
_StreamPlans: TypeAlias = Mapping[int, StreamPlan] | Sequence[StreamPlan]
_ReplicaSteps: TypeAlias = dict[int, ScheduledIteration]
_ReplicaInputs: TypeAlias = Mapping[int, Mapping[str, Event]]
_CaptureKey: TypeAlias = tuple[int, CaptureSegmentKey | None]
_DescriptorReplayKey: TypeAlias = tuple[_StageKey, Literal["graph"], _CaptureKey] | tuple[_StageKey, Literal["eager"], str]
_CountsAllGatherKey: TypeAlias = tuple[tuple[int, ...], str, int, int]
_CountsAllGatherOccurrence: TypeAlias = tuple[int, tuple[int, ...], str, int]
_CountsAllGatherResult: TypeAlias = tuple[dict[int, Event] | None, Mapping[int, Event]]
_PendingCountsAllGather: TypeAlias = (
    "tuple[tuple[int, ...], tuple[int, ...], _CountsAllGatherOccurrence, int, "
    "_CountsAllGatherKey, _CountsAllGatherResult | None, LoweredCollective | None]"
)
_RecipePrograms: TypeAlias = "ExecutionProgramSelection | Mapping[str, Recipe]"
_CacheFingerprints: TypeAlias = tuple[str, str]
_JoinKey: TypeAlias = tuple[tuple[int, ...], str]
_Joins: TypeAlias = dict[_JoinKey, list[int]]
_DurationKey: TypeAlias = tuple[int, int, str, str]
_Durations: TypeAlias = dict[_DurationKey, float]
_CohortSignature: TypeAlias = tuple[tuple[int, int, str], ...]
_CohortCosts: TypeAlias = "dict[_CohortSignature, _CohortCostReport]"


_ReadyRef: TypeAlias = str | Event


@dataclass(frozen=True, slots=True)
class _BoundStateAccess:
    """Bind the physical access and only the three edges read by the scheduler."""

    access: StateAccess
    source_ready: Slot[_ReadyRef] = EMPTY_SLOT
    grant_ready: Slot[_ReadyRef] = EMPTY_SLOT
    decision_event: Slot[_ReadyRef] = EMPTY_SLOT

    def mandatory_edges(self, ids: Mapping[str, Event]) -> tuple[Event, ...]:
        access = self.access
        edges: dict[Event, None] = {}
        for ref in (self.source_ready, self.grant_ready, self.decision_event):
            if ref.present:
                value = ref.value
                if isinstance(value, Event):
                    edges[value] = None
                elif value in ids:
                    edges[ids[value]] = None
                else:
                    raise ModelingError(f"state_access_missing_ready_event:{access.occurrence}:{value}")
        # State identities may refer to a producer outside this local graph.
        for identifier in (access.source, access.grant, access.decision):
            if identifier and identifier in ids:
                edges[ids[identifier]] = None
        if not access.source and not self.source_ready.present and access.producer in ids:
            edges[ids[access.producer]] = None
        return tuple(edges)


def _ready_ref(value: _StateBindingValue) -> Slot[_ReadyRef]:
    if value is None or value is JsonNull.NULL:
        return EMPTY_SLOT
    if isinstance(value, Event) or (isinstance(value, str) and value):
        return Slot.of(value)
    raise ModelingError("state_access_event_reference_invalid")


def _state_text(value: _StateBindingValue, name: str, default: str = "") -> str:
    if value is None or value is JsonNull.NULL:
        return default
    if isinstance(value, str):
        return value
    raise ModelingError(f"state_access_text_invalid:{name}")


def _state_integer(value: _StateBindingValue, name: str) -> int:
    match value:
        case bool():
            raise ModelingError(f"state_access_index_invalid:{name}")
        case int() | str():
            return int(value)
        case float() if value.is_integer():
            return int(value)
        case _:
            raise ModelingError(f"state_access_index_invalid:{name}")


def _state_number(value: _StateBindingValue, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ModelingError(f"state_access_number_invalid:{name}")
    return float(value)


def _span_sequence(raw: _StateBindingValue) -> _Span:
    """Read the single-span shorthand or nested declaration. StateAccess validates the format."""
    if raw is None or raw is JsonNull.NULL:
        return ()
    if not isinstance(raw, (tuple, list)):
        raise ValueError("state_access_span_range_invalid")
    rows = (raw,) if raw and isinstance(raw[0], int) else raw
    spans: list[tuple[int, ...]] = []
    for row in rows:
        if not isinstance(row, (tuple, list)):
            raise ValueError("state_access_span_range_invalid")
        spans.append(tuple(_state_integer(part, "span") for part in row))
    return tuple(spans)


def _state_request(
    op: LogicalOpNode, work: LogicalIterationWork, request: str, declared: _StateBindingValue = None,
) -> str:
    if request not in ("", "*"):
        return request
    valid = tuple(view.request_id for view in work.plan.requests if not view.padding)
    if len(valid) == 1:
        return valid[0]
    requests = op.requests
    if not requests and declared is not None and declared is not JsonNull.NULL:
        if isinstance(declared, str):
            requests = (declared,)
        elif isinstance(declared, (tuple, list)):
            requests = tuple(_state_text(item, "requests") for item in declared)
        else:
            raise ModelingError("state_access_requests_invalid")
    if not requests:
        return "*"
    padding = {view.request_id for view in work.plan.requests if view.padding}
    return next((item for item in requests if item not in padding), requests[0])


def _state_storage(op: LogicalOpNode, cache_kind: str) -> str:
    return op.execution.recurrent.state_layout.text_or("kv" if cache_kind else "state")


def _state_position(storage: str, cache_kind: str) -> str:
    low = storage.strip().lower()
    return "cache" if cache_kind or low == "kv" or low.startswith(_CACHE_STORAGE_PREFIXES) else "local"


# Allocation-only declarations never become scheduling dependencies.
_ALLOCATION_ATTRIBUTES = frozenset({
    "stage", "layer", "row_stride", "line_bytes", "line_segments", "byte_segments",
    "ranges_complete", "coverage_bytes", "purpose", "action", "port", "owner",
    "representation", "tier", "request_slot", "physical_key", "generation", "host_bytes", "last_use_event",
})


def _declared_access(
    op: LogicalOpNode, work: LogicalIterationWork, /, *,
    occurrence: _StateBindingValue = None, producer: _StateBindingValue = None,
    request: _StateBindingValue = None, requests: _StateBindingValue = None,
    direction: _StateBindingValue = "read", storage: _StateBindingValue = None,
    output: _StateBindingValue = None, position: _StateBindingValue = None,
    state_version: _StateBindingValue = None, rank: _StateBindingValue = None,
    scope: _StateBindingValue = "target", temporary: _StateBindingValue = False,
    persistent: _StateBindingValue = None, source: _StateBindingValue = None,
    reader: _StateBindingValue = None, grant: _StateBindingValue = None,
    decision: _StateBindingValue = None, last_use: _StateBindingValue = None,
    source_ready: _StateBindingValue = None, grant_ready: _StateBindingValue = None,
    decision_event: _StateBindingValue = None, bytes: _StateBindingValue = None,
    write_bytes: _StateBindingValue = None, read_bytes: _StateBindingValue = None,
    rows: _StateBindingValue = None, row_bytes: _StateBindingValue = None,
    span: _StateBindingValue = None, row_span: _StateBindingValue = None,
    byte_span: _StateBindingValue = None, span_format: _StateBindingValue = "half_open",
    byte_span_format: _StateBindingValue = None, unit: _StateBindingValue = None,
    span_unit: _StateBindingValue = None, **allocation_fields: _StateBindingValue,
) -> _BoundStateAccess:
    """Decode a producer's external access declaration directly into the offload contract."""
    from .offload import StateAccess

    if unexpected := allocation_fields.keys() - _ALLOCATION_ATTRIBUTES:
        raise ModelingError(f"state_access_unexpected_fields:{sorted(unexpected)}")
    mode = _state_text(direction, "direction")
    size = bytes
    if size is None:
        size = write_bytes if mode == "write" else read_bytes
    if size is not None:
        volume = _state_number(size, "bytes")
    elif row_bytes is not None:
        if rows is None:
            raise ModelingError("state_access_row_count_required")
        volume = _state_number(row_bytes, "row_bytes") * _state_integer(rows, "rows")
    elif mode == "write":
        volume = op.execution.recurrent.state_write_bytes.value_or(0.0)
    else:
        volume = sum(a.bytes for a in op.execution.memory.memory_accesses if a.direction in {"read", "readwrite"})

    fmt = _state_text(span_format, "span_format")
    byte_fmt = _state_text(byte_span_format, "byte_span_format", fmt)
    logical, physical = _span_sequence(span), _span_sequence(byte_span)
    default_unit = ""
    if not logical and row_span is not None:
        logical = _span_sequence(row_span)
        default_unit = "rows"
    if not logical and physical:
        logical, fmt, default_unit = physical, byte_fmt, "bytes"
    if persistent is None or persistent is JsonNull.NULL:
        persistent = not temporary
    if not isinstance(temporary, bool) or not isinstance(persistent, bool):
        raise ModelingError("state_access_lifetime_flag_invalid")
    kind = op.execution.attention.cache_kind.text_or("")
    store = _state_text(storage, "storage", _state_storage(op, kind))
    access = StateAccess(
        occurrence=_state_text(occurrence, "occurrence", op.op_id),
        producer=_state_text(producer, "producer", op.op_id),
        request=_state_request(op, work, _state_text(request, "request"), requests),
        stage=op.stage, layer=op.layer_idx, direction=mode,
        position=_state_text(position, "position", _state_position(store, kind)),
        output=_state_text(output, "output", kind), storage=store,
        state_version=None if state_version is None or state_version is JsonNull.NULL else _state_integer(state_version, "state_version"),
        span=logical, span_format=fmt, byte_span=physical, byte_span_format=byte_fmt,
        span_unit=_state_text(span_unit if unit is None else unit, "unit", default_unit),
        persistent=persistent, temporary=temporary,
        rank=None if rank is None or rank is JsonNull.NULL else _state_integer(rank, "rank"),
        scope=_state_text(scope, "scope"), bytes=volume, source=_state_text(source, "source"),
        reader=_state_text(reader, "reader"), grant=_state_text(grant, "grant"),
        decision=_state_text(decision, "decision"), last_use=_state_text(last_use, "last_use"),
    )
    return _BoundStateAccess(access, _ready_ref(source_ready), _ready_ref(grant_ready), _ready_ref(decision_event))


def _normalise_one(record: _StateAccessRow, op: LogicalOpNode, work: LogicalIterationWork) -> _BoundStateAccess:
    from .offload import StateAccess

    if not isinstance(record, StateAccess):
        return _declared_access(op, work, **record)
    # Dispatch already supplies StateAccess. Keep its identity when fully bound.
    kind = op.execution.attention.cache_kind.text_or("")
    request = _state_request(op, work, record.request)
    storage = record.storage or _state_storage(op, kind)
    output = record.output or kind
    position = record.position or _state_position(storage, kind)
    use_bytes = not record.span and bool(record.byte_span)
    if (request == record.request and storage == record.storage and output == record.output
            and position == record.position and op.stage == record.stage and op.layer_idx == record.layer and not use_bytes):
        return _BoundStateAccess(record)
    return _BoundStateAccess(replace(
        record, request=request, storage=storage, output=output, position=position,
        stage=op.stage, layer=op.layer_idx,
        span=record.byte_span if use_bytes else record.span,
        span_format=record.byte_span_format if use_bytes else record.span_format,
        span_unit="bytes" if use_bytes and not record.span_unit else record.span_unit,
    ))


_AccessIndex: TypeAlias = Mapping[str, tuple[_BoundStateAccess, ...]]


def _index_accesses(
    declarations: _StateAccessRows, work: LogicalIterationWork, nodes: Sequence[LogicalOpNode],
) -> _AccessIndex:
    """Freeze a shared iterable or named occurrence groups before the first engine submission."""
    match declarations:
        case Mapping():
            groups: Mapping[str, Iterable[_StateAccessRow] | None] = declarations
            # A named empty group suppresses derived accesses only for this occurrence.
            index: dict[str, tuple[_BoundStateAccess, ...]] = {}
            for op in nodes:
                if op.op_id in groups:
                    rows = groups[op.op_id]
                    index[op.op_id] = () if rows is None else tuple(_normalise_one(row, op, work) for row in rows)
            return index
        case _:
            shared = tuple(declarations)
            return {op.op_id: tuple(_normalise_one(row, op, work) for row in shared) for op in nodes}


def bind_op_accesses(
    work: LogicalIterationWork, op: LogicalOpNode, *, state_accesses: _AccessIndex | None = None,
) -> tuple[_BoundStateAccess, ...]:
    """Bind prevalidated access rows, producer declarations, or derived accesses."""
    if state_accesses is not None and op.op_id in state_accesses:
        return state_accesses[op.op_id]
    from .offload.accesses import _declared_memory_accesses

    if op.execution.memory.memory_accesses:
        return tuple(_BoundStateAccess(access) for access in _declared_memory_accesses(work, op))
    from .offload import _accesses_from_ops

    return tuple(_normalise_one(row, op, work) for row in _accesses_from_ops(work, (op,)))


_Allocations: TypeAlias = tuple[_AllocationBinding, ...]
_AllocationIndex: TypeAlias = Mapping[str, _Allocations]


def _allocation_fields(value: _StateBindingValue) -> Mapping[str, _StateBindingValue]:
    """An allocation has named fields. Scalars, ranges and event references are field values."""
    if value is None or isinstance(value, (int, float, str, tuple, list, Event, JsonNull)):
        raise TypeError("graph_memory_binding_fields_invalid")
    return value


def _memory_value(value: _StateBindingValue) -> _MemoryField:
    if isinstance(value, Event):
        return value
    if value is None:
        raise TypeError("graph_memory_bindings_invalid")
    if not isinstance(value, tuple):
        return normalize_json(value)
    if all(isinstance(item, str) for item in value):
        return tuple(item for item in value if isinstance(item, str))
    ranges: list[tuple[int, int]] = []
    for pair in value:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError("graph_memory_binding_range_invalid")
        start, end = pair
        if type(start) is not int or type(end) is not int:
            raise TypeError("graph_memory_binding_range_invalid")
        ranges.append((start, end))
    return tuple(ranges)


def _allocation(name: str, fields: Mapping[str, _StateBindingValue]) -> _AllocationBinding:
    if not name:
        raise ModelingError("graph_memory_allocation_name_required")
    return _AllocationBinding(name, tuple(
        _MemoryBindingField(key, _snapshot_memory_value(_memory_value(value)))
        for key, value in fields.items()
    ))


def _allocation_row(
    *, occurrence: _StateBindingValue = None, op_id: _StateBindingValue = None,
    allocation: _StateBindingValue = None, name: _StateBindingValue = None,
    **fields: _StateBindingValue,
) -> tuple[str, _AllocationBinding]:
    if occurrence is not None and op_id is not None and occurrence != op_id:
        raise ModelingError("graph_memory_occurrence_conflict")
    if allocation is not None and name is not None and allocation != name:
        raise ModelingError("graph_memory_allocation_conflict")
    owner = _state_text(op_id if occurrence is None else occurrence, "occurrence")
    buffer = _state_text(name if allocation is None else allocation, "allocation")
    return owner, _allocation(buffer, fields)


def _index_allocations(bindings: _MemoryBindingInput, nodes: Sequence[LogicalOpNode]) -> _AllocationIndex:
    """Resolve the producer's occurrence scope once, then snapshot the engine's allocation records."""
    op_ids = {op.op_id for op in nodes}
    match bindings:
        case Mapping():
            groups: Mapping[str, _StateBindingValue] = bindings
            if op_ids.intersection(groups):
                return {
                    owner: tuple(_allocation(name, _allocation_fields(row))
                                 for name, row in _allocation_fields(group).items())
                    for owner, group in groups.items() if owner in op_ids
                }
            shared = tuple(_allocation(name, _allocation_fields(row)) for name, row in groups.items())
            return dict.fromkeys(op_ids, shared)
        case _:
            rows: dict[str, dict[str, _AllocationBinding]] = {}
            for declaration in bindings:
                owner, binding = _allocation_row(**_allocation_fields(declaration))
                scoped = rows.setdefault(owner, {})
                if binding.allocation in scoped:
                    raise ModelingError(f"graph_memory_allocation_duplicate:{owner}:{binding.allocation}")
                scoped[binding.allocation] = binding
            common = rows.pop("", {})
            return {key: tuple((common | LookupResult.find(rows, key).value_or({})).values()) for key in op_ids}


def _engine_memory_bindings(allocations: _Allocations) -> _MemoryBindings:
    return {
        row.allocation: {field.name: _project_memory_value(field.value) for field in row.fields}
        for row in allocations
    }


_TRANSPORT_OBLIGATION_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul",
    "mc2_transport", "mc2_protocol",
})


def _stars_controller_id(spec: StarsSpec, replica: int, stage: int, die: Device) -> str:
    scope = spec.queue_scope or "die"
    return (
        f"die{int(die.rank)}" if scope == "die"
        else f"n{die.node}:pkg{die.package}" if scope == "package"
        else f"n{die.node}" if scope == "node"
        else f"r{int(replica)}" if scope == "replica"
        else f"r{int(replica)}:s{int(stage)}"
    )


def build_stars_queues(
    stage_profiles: Mapping[_StageKey, StageProfile], namespace: str, *, include_submission: bool = False,
) -> dict[tuple[int, int], tuple[tuple[int, StarsDescriptorQueue], ...]]:
    """Build per-die STARS queues for every active ``StarsSpec``."""
    by_controller: dict[str, StarsDescriptorQueue] = {}
    stage_queues: dict[tuple[int, int], tuple[tuple[int, StarsDescriptorQueue], ...]] = {}
    for (replica, stage), profile in stage_profiles.items():
        if profile.datapath is None or not profile.datapath.stars_spec.present:
            continue
        spec = profile.datapath.stars_spec.value
        if _stars_is_noop_placeholder(spec):
            if not include_submission or profile.dispatch_envelope is None:
                continue
            spec = _calibrated_stars_spec(spec, profile.dispatch_envelope)
        entries: list[tuple[int, StarsDescriptorQueue]] = []
        for die in profile.dies:
            die_rank = int(die.rank)
            ctrl = _stars_controller_id(spec, replica, stage, die)
            queue = by_controller.setdefault(ctrl, StarsDescriptorQueue(spec, die_id=die_rank, namespace=namespace, controller_id=ctrl))
            entries.append((die_rank, queue))
        stage_queues[(replica, stage)] = tuple(entries)
    return stage_queues


def build_stars_summary(execution: DeclaredGraphReplay) -> JsonObject:
    """Assemble per-stage and per-die STARS descriptor summaries."""
    out: JsonObject = {}
    for (replica, stage), entries in sorted(execution.stars_queues.items()):
        dies_out: JsonObject = {f"d{rk}": {**q.summary()} for rk, q in entries if q.descriptor_count > 0}
        if dies_out:
            seen_q = {id(q): q.summary() for _, q in entries if q.descriptor_count > 0}
            out[f"r{replica}:s{stage}"] = {
                **next(iter(seen_q.values())),
                "descriptor_count": sum(int(s["descriptor_count"]) for s in seen_q.values()),
                "total_descriptor_ns": sum(int(s["descriptor_union_ns"]) for s in seen_q.values()),
                "die_count": len(dies_out), "dies": dies_out,
            }
    return out


def _has_mixed_none_capture(work: LogicalIterationWork, physical_ops: Sequence[LogicalOpNode]) -> bool:
    """Return True when a ``scope == "none"`` step carries captured region ops."""
    is_declared = work.mode == "graph"
    return any(
        item.capture.present
        and item.capture.value.graph_captured.value_or(False)
        and (not is_declared or item.capture.value.graph_replay_scope.text_or("") == "none")
        for item in physical_ops
    )


def _collective_comm_groups(
    execution: DeclaredGraphReplay, op: LogicalOpNode, replica: int,
) -> tuple[tuple[int, ...], ...]:
    """Resolve an op's actual communicator rank group(s) on ``replica`` via SSA ports."""
    from .sharding.ports_projection import resolve_transport_rank_groups_logical

    return resolve_transport_rank_groups_logical(execution.topology, op, replica)


def _communicator_field(
    rank: int, /, *, communicator: JsonValue | None = None, group_name: JsonValue | None = None,
    **_operation: JsonValue,
) -> str | None:
    name = group_name if communicator is None or communicator is JsonNull.NULL else communicator
    if name is None or name is JsonNull.NULL:
        return None
    if not isinstance(name, str) or not name:
        raise ModelingError(f"collective_readiness_communicator_invalid:{rank}")
    return name


def _readiness_communicator(
    rank: int, expected_id: str, expected_name: str | None, /, *,
    call_id: JsonValue | PlainJsonValue = None, operation: JsonValue | PlainJsonValue = None,
    **_details: JsonValue | PlainJsonValue,
) -> str | None:
    """Validate the selected C7 call once, before grouping observed ranks."""
    if call_id != expected_id:
        raise ModelingError(f"collective_readiness_call_id_mismatch:{expected_id}:{rank}")
    if operation is None or operation is JsonNull.NULL:
        return expected_name
    fields = wire_mapping(normalize_json(operation), f"collective_readiness_operation_invalid:{rank}")
    name = _communicator_field(rank, **fields)
    if expected_name is not None and name != expected_name:
        raise ModelingError(f"collective_readiness_communicator_mismatch:{rank}")
    return name


def _select_readiness_groups(
    report: JsonObject,
    groups: tuple[tuple[int, ...], ...],
    *,
    call_id: str | None,
    connection_id: str | None,
    ordinal: int | None,
    communicator: str | None,
) -> list[tuple[tuple[int, ...], int, str | None]]:
    """Match ``groups`` to observed C7 calls without accepting mismatched communicators."""
    from .collectives.readiness import _select_calls

    if not call_id:
        raise ModelingError("collective_readiness_call_id_required")
    selected = _select_calls(
        report, call_id, connection_id=connection_id, ordinal=ordinal,
        communicator=communicator,
    )
    group_by_set = {frozenset(group): group for group in groups}
    by_comm: dict[str | None, set[int]] = {}
    for rank, call in selected.items():
        name = _readiness_communicator(rank, call_id, communicator, **call)
        by_comm.setdefault(name, set()).add(rank)
    if None in by_comm and len(by_comm) > 1:
        raise ModelingError("collective_readiness_communicator_ambiguous")
    result = []
    for name, ranks in by_comm.items():
        group = group_by_set.get(frozenset(ranks))
        if group is None:
            raise ModelingError(f"collective_readiness_group_mismatch:{sorted(ranks)}")
        result.append((group, len(group), name))
    return result


def observe_collective_readiness(execution: DeclaredGraphReplay, op: LogicalOpNode, replica: int, ready: Event) -> None:
    """Record pipeline readiness observations for a local collective op."""
    from .collectives.readiness import bind_pipeline_ready

    collective = op.execution.transport.value_or(TransportExecutionDeclaration()).collective.value_or(CollectiveExecutionDeclaration())
    report = execution.readiness_report
    if report is None:
        raise TypeError("graph_collective_readiness_report_invalid")
    call_id = collective.collective_call_id.value_or("")
    connection_id = collective.collective_connection_id.value if collective.collective_connection_id.present else None
    ordinal = collective.collective_call_ordinal.value if collective.collective_call_ordinal.present else None
    communicator = collective.collective_communicator.value.value if collective.collective_communicator.present else None
    try:
        targets = _select_readiness_groups(
            report, _collective_comm_groups(execution, op, replica),
            call_id=call_id, connection_id=connection_id, ordinal=ordinal, communicator=communicator,
        )
    except ModelingError as exc:
        execution.readiness_unresolved.append({"op_id": op.op_id, "replica": replica, "stage": op.stage, "reason": str(exc)})
    else:
        for grp, expected_group_size, grp_comm in targets:
            ready_by_rank = dict.fromkeys(grp, ready)
            expected_collective, expected_bytes, expected_dtype = collective_native_basis_logical(op, expected_group_size)
            try:
                if expected_dtype is not None and not isinstance(expected_dtype, str):
                    raise ModelingError("collective_readiness_dtype_invalid")
                readiness_context = bind_pipeline_ready(
                    report, ready_by_rank, expected_collective=expected_collective,
                    expected_bytes=int(expected_bytes) if expected_bytes is not None and expected_bytes.denominator == 1 else None,
                    expected_dtype=expected_dtype, expected_group_size=expected_group_size,
                    connection_id=connection_id, ordinal=ordinal, call_id=call_id, communicator=grp_comm,
                )
            except ModelingError as exc:
                execution.readiness_unresolved.append({"op_id": op.op_id, "replica": replica, "stage": op.stage, "reason": str(exc)})
            else:
                execution.readiness_observations.append({
                    "op_id": op.op_id, "replica": replica, "ready_by_rank": tuple(sorted(ready_by_rank)), "context": readiness_context,
                })


class _LayerOffload(Protocol):
    def __call__(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, stage: int, layer: int,
        work: LogicalIterationWork, input_ready: Event, consumer_deps: tuple[Event, ...],
        layer_entries: Mapping[int, Event], /, *, prev_kv_done: Event | None,
        state_accesses: tuple[StateAccess, ...], source_ready: Event | None,
    ) -> tuple[Event, ...]: ...


class _DraftWriteback(Protocol):
    def __call__(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, stage: int,
        work: LogicalIterationWork, producer_done: Event, /, *, state_accesses: tuple[StateAccess, ...],
    ) -> tuple[Event, ...]: ...


class _IterationOffload(Protocol):
    def __call__(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, work: LogicalIterationWork,
        input_ready: Event, physical_ops: tuple[LogicalOpNode, ...], ids: Mapping[str, Event], /, *,
        scheduled_layers: set[tuple[int, int]], state_accesses: tuple[StateAccess, ...],
        scheduled_accesses: None,
    ) -> tuple[Event, ...]: ...


def schedule_op_offload_reads(
    execution: DeclaredGraphReplay, op: LogicalOpNode, work: LogicalIterationWork, replica: int,
    prefix: str, name: str, input_ready: Event, deps: list[Event], ids: Mapping[str, Event],
    layer_entries: Mapping[int, Event], expert_layer_events: dict[_StageKey, Event | None],
    last_expert_done: Mapping[int, Event], kv_layer_events: _StageEvents,
    last_kv_done: Mapping[int, Event], state_accesses: _AccessIndex | None,
    all_bound_accesses: list[_BoundStateAccess],
) -> tuple[_BoundStateAccess, ...]:
    """Bind expert and KV read offloads before an operator starts."""
    policy = execution.offload_policy
    if policy is not None and policy.expert_ddr_ratio > 0.0:
        from .offload import is_routed_expert_entry_op, schedule_expert_layer_offload
        if is_routed_expert_entry_op(op):
            exp_key = (op.stage, op.layer_idx)
            if exp_key not in expert_layer_events:
                expert_ready: Event | None = schedule_expert_layer_offload(
                    execution, prefix, replica, op.stage, op.layer_idx, work.valid_tokens,
                    last_expert_done.get(op.stage, input_ready), op=op)
                expert_layer_events[exp_key] = expert_ready
            expert_ready = expert_layer_events[exp_key]
            if expert_ready is not None:
                deps.append(expert_ready)
    bound_accesses = (
        () if (policy is None and state_accesses is None)
        else bind_op_accesses(work, op, state_accesses=state_accesses))
    if bound_accesses:
        all_bound_accesses.extend(bound_accesses)
    if policy is not None and (policy.kvc_ddr_ratio + policy.kvc_ssd_ratio) > 0.0:
        from .offload import schedule_kv_layer_offload

        layer_offload: _LayerOffload = schedule_kv_layer_offload
        reads: dict[str, list[_BoundStateAccess]] = {}
        for bound in bound_accesses:
            access = bound.access
            if access.direction == "read" and access.bytes > 0.0:
                reads.setdefault(access.reader or op.op_id, []).append(bound)
        for reader, group in reads.items():
            accesses: tuple[StateAccess, ...] = tuple(bound.access for bound in group)
            edges = tuple({
                edge: None for bound in group
                for edge in bound.mandatory_edges(ids)
            })
            mandatory = (execution.engine.boundary(
                f"{name}:access_ready:{reader}", after=edges)
                if edges else None)
            copy_events = layer_offload(
                execution, prefix, replica, op.stage, op.layer_idx, work,
                input_ready, tuple(deps), layer_entries,
                prev_kv_done=last_kv_done.get(op.stage),
                state_accesses=accesses, source_ready=mandatory)
            if copy_events:
                deps.extend(copy_events)
                kv_layer_events.setdefault((op.stage, op.layer_idx), []).extend(copy_events)
    return bound_accesses


def schedule_op_offload_writes(
    execution: DeclaredGraphReplay, op: LogicalOpNode, work: LogicalIterationWork, replica: int,
    prefix: str, complete: Event, bound_accesses: Sequence[_BoundStateAccess],
    last_expert_done: dict[int, Event], last_kv_done: dict[int, Event],
    kv_writeback_events: list[Event], owned_offload: list[Event],
    last_draft_done: dict[int, Event], pending_draft: dict[int, list[StateAccess]],
) -> None:
    """Bind expert completion and KV/draft writebacks after an operator finishes."""
    policy = execution.offload_policy
    if policy is None:
        return
    if policy.expert_ddr_ratio > 0.0:
        from .offload import is_routed_expert_entry_op
        if is_routed_expert_entry_op(op) or _is_routed_expert_node_logical(op):
            last_expert_done[op.stage] = complete
    if (policy.kvc_ddr_ratio + policy.kvc_ssd_ratio) > 0.0:
        from .offload import schedule_kv_layer_writeback
        target_writes: tuple[StateAccess, ...] = tuple(
            bound.access for bound in bound_accesses
            if bound.access.direction == "write" and bound.access.bytes > 0.0
            and bound.access.scope != "draft" and bound.access.producer == op.op_id)
        if target_writes:
            last_kv_done[op.stage] = complete
            copy_events: Sequence[Event] = schedule_kv_layer_writeback(
                execution, prefix, replica, op.stage, op.layer_idx, work, complete,
                state_accesses=target_writes)
            if copy_events:
                kv_writeback_events.extend(copy_events)
                owned_offload.extend(copy_events)
        draft_writes = tuple(
            bound.access for bound in bound_accesses
            if bound.access.direction == "write" and bound.access.bytes > 0.0
            and bound.access.scope == "draft" and bound.access.producer == op.op_id)
        if draft_writes:
            last_draft_done[op.stage] = complete
            pending_draft.setdefault(op.stage, []).extend(draft_writes)


def schedule_step_offload_tails(
    execution: DeclaredGraphReplay, work: LogicalIterationWork, replica: int, prefix: str,
    input_ready: Event, physical_ops: Sequence[LogicalOpNode], ids: Mapping[str, Event],
    pending_draft: Mapping[int, list[StateAccess]], last_draft_done: Mapping[int, Event],
    all_bound_accesses: Sequence[_BoundStateAccess], kv_layer_events: _StageEvents,
    kv_writeback_layers: set[_StageKey], kv_writeback_events: list[Event],
    owned_offload: list[Event],
) -> None:
    """Flush remaining draft/iteration KV writebacks at step tail."""
    policy = execution.offload_policy
    if policy is None or (policy.kvc_ddr_ratio + policy.kvc_ssd_ratio) <= 0.0:
        return
    from .offload import schedule_draft_kv_writeback, schedule_kv_iteration_offload

    draft_writeback: _DraftWriteback = schedule_draft_kv_writeback
    iteration_offload: _IterationOffload = schedule_kv_iteration_offload
    for stage, writes in sorted(pending_draft.items()):
        producer_done = last_draft_done.get(stage)
        if producer_done is not None:
            copy_events = draft_writeback(
                execution, prefix, replica, stage, work, producer_done,
                state_accesses=tuple(writes))
            if copy_events:
                kv_writeback_events.extend(copy_events)
                owned_offload.extend(copy_events)
    access_union: tuple[StateAccess, ...] = tuple(bound.access for bound in all_bound_accesses)
    iteration_events = iteration_offload(
        execution, prefix, replica, work, input_ready, tuple(physical_ops), ids,
        scheduled_layers=set(kv_layer_events) | kv_writeback_layers,
        state_accesses=access_union, scheduled_accesses=None)
    if iteration_events:
        kv_writeback_events.extend(iteration_events)
        owned_offload.extend(iteration_events)


def finalize_step(
    execution: DeclaredGraphReplay, work: LogicalIterationWork, replica: int, release_ms: float, *,
    prefix: str, scope: str, input_ready: Event, physical_ops: Sequence[LogicalOpNode],
    ids: Mapping[str, Event], declared_commits: Mapping[str, Event],
    host_submits: Sequence[tuple[int, int, Event]], kv_layer_events: _StageEvents,
    forward_starts: Sequence[Event], dispatch_intervals: list[DispatchInterval],
    kv_writeback_events: Sequence[Event], emitted_tokens: Mapping[str, int] | None,
) -> ScheduledIteration:
    """Emit device completion, offload release, serving output, and step summary."""
    from .implementation_selection import graph_selections
    from .offload import release_offload_access

    engine, owner = execution.engine, f"replica:{replica}"
    offload_tails = tuple(ev for evs in kv_layer_events.values() for ev in evs) + tuple(kv_writeback_events)
    device_complete = engine.submit(
        prefix + ":device_complete", owner=owner,
        after=(tuple(ids[op.op_id] for op in physical_ops) + offload_tails) or (input_ready,),
    )
    def _release(_event: Event) -> None:
        release_offload_access(execution, work)

    offload_release = engine.submit(
        prefix + ":offload_release", after=(device_complete, *offload_tails), owner=owner, native_hook=True,
        on_complete=_release,
    )
    completion = engine.submit(
        prefix + ":complete", after=(device_complete,),
        latency=execution.submission.completion_ms if execution.include_submission else 0, owner=owner,
    )
    dispatch_intervals.append(DispatchInterval("host", completion))
    fallback_commits = {v.request_id: completion for v in work.plan.requests if v.request_id not in declared_commits}
    commits = {**fallback_commits, **declared_commits}
    emitted: Mapping[str, int] = emitted_tokens if emitted_tokens is not None else {
        v.request_id: int(v.draft_advanced_tokens or 1) for v in work.plan.requests if v.samples
    }
    serving_io = execution.serving_io
    recorder = (
        serving_io if isinstance(serving_io, ServingIO) and serving_io.enabled
        and emitted and "d2h" in execution.case.runtime.serving_io else None
    )
    recording = recorder.record_events if recorder is not None else False
    if recorder is not None:
        recorder.record_events = True
    try:
        host_results, clients, host_complete = serving_io.output(execution, prefix, replica, work, commits, completion, emitted)
    finally:
        if recorder is not None:
            recorder.record_events = recording
    if recorder is not None:
        batch = recorder.batch_events[prefix] if recording else recorder.pop_batch_events(prefix)
        if batch is None:
            raise ModelingError("obs_wall_d2h_events_missing")
        dispatch_intervals.append(DispatchInterval("d2h", batch["d2h_ready"], Slot.of((batch["output_ready"],))))
    if serving_io.enabled:
        dispatch_intervals.append(DispatchInterval("host", host_complete))
        completion = engine.submit(prefix + ":step_ready", after=(completion, host_complete), owner=owner)
    if work.selections:
        impl_selections: tuple[JsonObject, ...] = tuple(_selection_decision(sel) for sel in work.selections)
    elif work.mode == "graph":
        impl_selections = tuple({k: project_json(v) for k, v in sel.items()} for sel in graph_selections(physical_ops))
    else:
        impl_selections = ()
    step = ScheduledIteration(
        replica, work.plan.iteration, completion, release_ms, work.mode, work.valid_tokens, work.padded_tokens,
        work.graph_bucket, scope, len(physical_ops), commits, device_complete, host_results, clients,
        impl_selections, tuple({ev: None for ev in host_submits}), dict(declared_commits),
        dict(fallback_commits), Slot.of(offload_release), tuple(forward_starts), tuple(dispatch_intervals),
    )

    def _record_step(_event: Event) -> None:
        execution.step_summary.record(step)

    engine.submit(prefix + ":step_metrics", after=(completion,), on_complete=_record_step, native_hook=True)
    return step


def _selection_decision(sel: _od.NativeSelection) -> JsonObject:
    case_id = sel.selector_label or ("otherwise" if sel.implementation == "analytical" else "native")
    coverage = sel.selection_evidence or (
        "analytical_semantic_work" if sel.implementation == "analytical" else "declared_native"
    )
    return {
        "selector": sel.pass_id or sel.selector_label or sel.implementation,
        "case": case_id,
        "implementation": sel.implementation,
        "coverage": coverage,
        "model_scope": "target",
    }


def _stage_submission_entry(execution: DeclaredGraphReplay, stage_key: tuple[int, int]) -> JsonObject:
    replica, stage = stage_key
    envelope: DispatchEnvelopeSpec | None = execution.stage_profiles[stage_key].dispatch_envelope
    kernel_param = (
        f"{execution.submission_source}.kernel_launch_ms" if execution.submission.kernel_launch_ms.present
        else "primitive_table.P15_rts_stars.host_submit_ns" if envelope is not None and envelope.host_submit_ms
        else "machine.device.launch_us"
    )
    replay_param = (
        f"{execution.submission_source}.graph_replay_ms" if execution.submission.graph_replay_ms.present
        else "primitive_table.P15_rts_stars.npugraph_issue_ns" if envelope is not None and envelope.npugraph_issue_ms
        else "kernel_launch_parameter"
    )
    return {
        "replica": replica, "stage": stage,
        "kernel_launch_ms": execution._stage_launch_ms(stage_key, captured=False),
        "graph_replay_ms": execution._stage_launch_ms(stage_key, captured=True),
        "kernel_parameter": kernel_param, "replay_parameter": replay_param,
    }


def build_submission_summary(execution: DeclaredGraphReplay, *, isolated: bool = False) -> JsonObject:
    """Assemble the host submission summary block."""
    return {
        "included": execution.include_submission, **execution.submission_counts,
        "host_service_ms": sum(execution.engine.serviced.get(names["host"], 0) for names in execution.stage_names.values()),
        "stages": [] if isolated else [_stage_submission_entry(execution, sk) for sk in execution.stage_dies],
        "boundary": "host enqueue service; may overlap ready device work",
        "zero_parameter": "excludes undeclared host cost; not measured zero overhead",
    }


def _bind_eager_ag_ready(
    engine: Engine, barrier_entry: Event, ready_futures: Mapping[int, Event], local_ranks: Iterable[int],
) -> None:
    targets = tuple(ready_futures[rk] for rk in local_ranks if rk in ready_futures)
    if not targets:
        return

    def _resolve_local(_ev: Event, _targets: tuple[Event, ...] = targets) -> None:
        for fut in _targets:
            if fut.time is None:
                engine.resolve(fut)

    engine.on_complete(barrier_entry, _resolve_local, native_hook=True)


def _find_upstream_counts_allgather_event(
    op: LogicalOpNode,
    op_by_id: Mapping[str, LogicalOpNode] | None,
    ids: Mapping[str, Event],
) -> Event | None:
    if not op_by_id:
        return None
    queue: deque[str] = deque(_node_deps(op))
    visited: set[str] = {op.op_id}
    while queue:
        dep_id = queue.popleft()
        if dep_id in visited:
            continue
        visited.add(dep_id)
        cand = op_by_id.get(dep_id)
        if cand is None or cand.stage != op.stage or cand.layer_idx != op.layer_idx:
            continue
        if (
            cand.semantic_kind == "allgather"
            and domain_id_text(cand.sharding.group_axis) == "ep"
            and not cand.execution.moe.ffn_role.present
            and dep_id in ids
        ):
            return ids[dep_id]
        queue.extend(_node_deps(cand))
    return None


def _submit_eager_counts_allgather(
    execution: DeclaredGraphReplay, op: LogicalOpNode, replica: int, stage_dies: Sequence[Device], *,
    num_experts: int, dtype_bytes: int, name: str, deps: Sequence[Event],
    ids: Mapping[str, Event], owner: str, op_by_id: Mapping[str, LogicalOpNode] | None = None,
) -> tuple[Event, dict[int, Event], str]:
    """Validate every counts AllGather group before emitting any split tasks."""
    from .collectives.protocol import lower_collective, submit_lowered_collective

    topology, engine = execution.topology, execution.engine
    stage_ranks = tuple(int(die.rank) for die in stage_dies)
    histogram = _find_upstream_counts_allgather_event(op, op_by_id, ids)
    pending: list[_PendingCountsAllGather] = []
    if histogram is None:
        for group in topology.groups("ep", replica, op.stage, sharding=op.sharding):
            local_ranks = tuple(rank for rank in stage_ranks if rank in group)
            if not local_ranks or len(group) <= 1:
                continue
            occ_key = (replica, group, op.op_id, op.stage)
            occ = execution._eager_split_counts_occ.get(occ_key, 0)
            shared_key = (group, op.op_id, op.stage, occ)
            entry, lowered = execution._eager_split_counts_ag.get(shared_key), None
            if entry is None:
                try:
                    lowered = lower_collective(
                        "allgather", group, topology, float(num_experts * dtype_bytes),
                        communicator_id=f"{name}:counts_ag:g{group[0]}",
                    )
                except ModelingError as exc:
                    raise ModelingError(f"eager_split_counts_group_failed:{op.op_id}:{group}:{exc}") from exc
                execution._bind_route_resources(op, {r: t.wire_bytes for p in lowered.phases for t in p.transfers for r in t.resources})
            pending.append((group, local_ranks, occ_key, occ, shared_key, entry, lowered))
        if set(stage_ranks) != {rank for entry in pending for rank in entry[1]}:
            raise ModelingError(f"eager_split_counts_group_coverage_missing:{op.op_id}:{stage_ranks}")
    barrier_entry = engine.submit(f"{name}:eager_split:entry", after=tuple(deps), owner=owner)
    if histogram is not None:
        return barrier_entry, dict.fromkeys(stage_ranks, histogram), "op"
    hist_entry = engine.submit(f"{name}:eager_split:histogram_prep", after=(barrier_entry,), owner=owner)
    ag_by_rank: dict[int, Event] = {}
    dedup_replicas = execution._symmetric_dedup_replicas
    for group, local_ranks, occ_key, occ, shared_key, entry, lowered in pending:
        execution._eager_split_counts_occ[occ_key] = occ + 1
        if entry is None:
            if lowered is None:
                raise ModelingError(f"eager_split_counts_collective_not_lowered:{op.op_id}")
            collectives: dict[str, list[CollectiveParticipant]] | None = execution._collectives
            futures: dict[int, Event] | None = (
                {rank: engine.future(f"{name}:eager_split:counts_ag_ready:d{rank}") for rank in group}
                if len(local_ranks) != len(group) and collectives is not None and not dedup_replicas else None
            )
            done_map: Mapping[int, Event] = submit_lowered_collective(
                engine, f"{name}:eager_split:counts_ag:g{group[0]}", lowered,
                futures if futures is not None else dict.fromkeys(group, hist_entry), owner=owner,
            )
            execution._eager_split_counts_ag[shared_key] = (futures, done_map)
            if futures is not None:
                _bind_eager_ag_ready(engine, hist_entry, futures, local_ranks)
            ag_by_rank.update((rank, done_map[rank]) for rank in (group if dedup_replicas else local_ranks))
        else:
            futures, done_map = entry
            if futures is not None:
                _bind_eager_ag_ready(engine, hist_entry, futures, local_ranks)
                ag_by_rank.update((rank, done_map[rank]) for rank in local_ranks)
            else:
                for rank in local_ranks:
                    ag_by_rank[rank] = engine.submit(f"{name}:eager_split:counts_ag_join:d{rank}", after=(hist_entry, done_map[rank]), owner=owner)
    return barrier_entry, ag_by_rank, "lowered_collective"


def schedule_eager_moe_split_barrier(
    execution: DeclaredGraphReplay, op: LogicalOpNode, replica: int, scope: str,
    name: str, deps: list[Event], ids: Mapping[str, Event], dispatch_intervals: list[DispatchInterval],
    *, op_by_id: Mapping[str, LogicalOpNode] | None = None,
) -> Event | None:
    """Wire ``EagerSplitBarrier`` into host+device Prefill Eager MoE dispatch."""
    if not execution.include_submission or scope != "none" or not _is_eager_moe_dispatch_logical(op):
        return None
    collective = op.execution.transport.value_or(TransportExecutionDeclaration()).collective.value_or(CollectiveExecutionDeclaration())
    ep_size = op.sharding.ep.value_or(execution.case.runtime.parallel.ep or 1)
    machine = execution.case.machine
    stage_dies = execution.stage_dies.get((replica, op.stage), ())
    if ep_size <= 1 or not machine.host_solo_bw_gbps("d2h").present or not stage_dies:
        return None
    model = execution.case.model
    num_experts = op.execution.moe.num_experts.value_or(0) or (model.num_experts if model else 0) or ep_size
    num_local_experts = max(1, num_experts // ep_size)
    dtype_bytes = collective.split_dtype_bytes.value_or(DEFAULT_SPLIT_DTYPE_BYTES)
    spec = SplitBarrierSpec(
        ep_size=ep_size, num_local_experts=num_local_experts, split_dtype_bytes=dtype_bytes,
        pinned=collective.split_pinned.value_or(True), non_blocking=collective.split_non_blocking.value_or(True),
    )
    engine, owner = execution.engine, f"replica:{replica}"
    barrier_entry, ag_by_rank, ag_mode = _submit_eager_counts_allgather(
        execution, op, replica, stage_dies, num_experts=num_experts, dtype_bytes=dtype_bytes,
        name=name, deps=deps, ids=ids, owner=owner, op_by_id=op_by_id,
    )
    op_deps = _node_deps(op)
    indep_events = tuple(ev for oid, ev in ids.items() if oid not in op_deps) if spec.requires_explicit_device_sync else ()
    dedup_reps = execution._symmetric_dedup_replicas
    for rep_i in (dedup_reps if (dedup_reps and replica in dedup_reps) else (replica,)):
        rep_dies = stage_dies if rep_i == replica else execution.stage_dies.get((rep_i, op.stage), ())
        if not rep_dies:
            continue
        rep_owner = owner if rep_i == replica else f"replica:{rep_i}"
        rep_name = name if rep_i == replica else name.replace(f"r{replica}:", f"r{rep_i}:", 1)
        results = []
        all_d2h_resources: list[JsonValue] = []
        for die in rep_dies:
            die_rank = int(die.rank)
            ag_event = ag_by_rank.get(die_rank)
            res = EagerSplitBarrier.submit(
                engine, machine, die, spec, barrier_entry, name=f"{rep_name}:eager_split:d{die_rank}",
                namespace=execution.namespace, allgather_event=Slot.of(ag_event) if ag_event is not None else EMPTY_SLOT,
                independent_device_events=indep_events if rep_i == replica else (), owner=rep_owner,
            )
            results.append(res)
            if rep_i == replica:
                deps.append(res.dispatch_ready)
                dispatch_intervals.extend((
                    DispatchInterval("d2h", res.input_splits_d2h, Slot.of((res.histogram,))),
                    DispatchInterval("d2h", res.output_splits_d2h, Slot.of((res.allgather_counts,))),
                    DispatchInterval("host", res.host_consume),
                ))
                if res.explicit_device_sync.present:
                    dispatch_intervals.append(DispatchInterval("sync", res.explicit_device_sync.value))
            for rname in res.d2h_resources:
                if rname not in all_d2h_resources:
                    all_d2h_resources.append(rname)
        total_in, total_out = sum(r.input_splits_bytes for r in results), sum(r.output_splits_bytes for r in results)
        execution.eager_split_barriers.append({
            "op_id": op.op_id, "replica": rep_i, "stage": op.stage, "ep_size": ep_size,
            "num_local_experts": num_local_experts, "participating_ranks": [int(d.rank) for d in rep_dies],
            "input_splits_bytes": results[0].input_splits_bytes, "output_splits_bytes": results[0].output_splits_bytes,
            "total_input_splits_bytes": total_in, "total_output_splits_bytes": total_out,
            "total_d2h_bytes": total_in + total_out, "counts_allgather_mode": ag_mode,
            "explicit_device_sync": any(r.explicit_device_sync.present for r in results), "d2h_resources": all_d2h_resources,
        })
    return barrier_entry


def _native_group_count(execution: DeclaredGraphReplay) -> int:
    return len(execution.native_group_launches)


def _filter_engine_metric(table: Mapping[str, float], filter_quota: bool) -> dict[str, float]:
    return {
        k: v for k, v in table.items()
        if (not filter_quota or "stream_quota@" not in k) and not ("host_rc:" in k and v == 0) and not ("stars:" in k and v == 0)
    }


def _project_existing_transport_receipt(
    receipt: _TransportRecord,
    projected_fields: dict[tuple[str, int], tuple[_TransportValue, JsonValue]],
) -> JsonObject:
    projected_receipt: JsonObject = {}
    for field_key, field_val in receipt.items():
        val_type = type(field_val)
        if val_type is str or val_type is int or val_type is bool:
            if isinstance(field_val, (str, int, bool)):
                projected_receipt[field_key] = field_val
        elif val_type is dict or val_type is list or val_type is tuple:
            cache_key = (field_key, id(field_val))
            cached = projected_fields.get(cache_key)
            if cached is not None and cached[0] is field_val:
                projected_receipt[field_key] = cached[1]
            else:
                projected_val = project_json(field_val)
                projected_fields[cache_key] = (field_val, projected_val)
                projected_receipt[field_key] = projected_val
        else:
            projected_receipt[field_key] = project_json(field_val)
    return projected_receipt


@dataclass(frozen=True, slots=True)
class _ReplayExecution:
    """Additive engine counters and step totals before projection to the public receipt."""

    time_ms: float
    serviced: dict[str, float]
    busy_ms: dict[str, float]
    completed_tasks: int
    work: dict[str, float]
    recipes: dict[str, int]
    steps: StepSummary

    def to_wire(self, diagnostics: _ExecutionSummary) -> _ExecutionSummary:
        return {
            **diagnostics, "time_ms": self.time_ms, "serviced": self.serviced,
            "resource_busy_ms": self.busy_ms, "completed_tasks": self.completed_tasks,
            "work": self.work, "recipes": self.recipes, "step_summary": self.steps.to_dict(),
        }


def _graph_execution_summary(
    execution: DeclaredGraphReplay, native_groups: list[_NativeGroupSummary],
) -> tuple[_ReplayExecution, _ExecutionSummary]:
    """Capture exact counters before closing the Engine and its native arena."""
    engine = execution.engine
    filter_q = bool(execution.stream_quota_by_res)
    serviced = _filter_engine_metric(engine.serviced, filter_q)
    busy_ms = _filter_engine_metric(engine.busy_ms, filter_q)
    if len(serviced) == len(engine.serviced) and len(busy_ms) == len(engine.busy_ms):
        serviced = {k: v for k, v in serviced.items() if engine.resources[k].unit != "stage_fraction"}
        busy_ms = {k: v for k, v in busy_ms.items() if engine.resources[k].unit != "stage_fraction"}
    stars = execution.stars_summary()
    published_transport_obs: JsonObject = {}
    if raw_transport_obs := execution._transport_obligations:
        from .collectives.band_plan import (
            EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
            publish_evaluated_transport_receipt,
        )
        projected_fields: dict[tuple[str, int], tuple[_TransportValue, JsonValue]] = {}
        for (rep, oid), rec in sorted(raw_transport_obs.items()):
            existing = rec["receipt"]
            if existing is not None and "schema" in existing and existing["schema"] == EVALUATED_TRANSPORT_RECEIPT_SCHEMA:
                published_transport_obs[f"r{rep}:{oid}"] = _project_existing_transport_receipt(existing, projected_fields)
            else:
                published_transport_obs[f"r{rep}:{oid}"] = project_json(
                    publish_evaluated_transport_receipt(rec, op_id=str(oid), replica=int(rep)),
                )
    stats = execution.joint_collective_stats
    diagnostics: _ExecutionSummary = {
        **engine.summary(),
        **({"work_basis": "logical_and_analytical_reference; executed_service_is_in_serviced"} if execution.cost.joint_native else {}),
        "submission": execution.submission_summary(),
        **({"stars": stars} if stars else {}),
        **({"eager_split_barriers": list(execution.eager_split_barriers)} if execution.eager_split_barriers else {}),
        "serving_io": execution.serving_io.summary(),
        "rank_model": "representative_local_shard_per_stage",
        **({"native_group_count": _native_group_count(execution), "native_groups": native_groups} if native_groups else {}),
        **({"collective_readiness_observations": list(execution.readiness_observations),
            "collective_readiness_unresolved": list(execution.readiness_unresolved)}
           if (execution.readiness_observations or execution.readiness_unresolved) else {}),
        **({"joint_collective_observations": list(execution._joint_collective_trace.values()),
            "joint_collective_stats": {
                "observations": stats["observations"], "retained": stats["retained"],
                "max_ready_spread_ms": stats["max_ready_spread_ms"],
                "max_rendezvous_delay_ms": stats["max_rendezvous_delay_ms"], "critical_rank": stats["critical_rank"],
            }}
           if (execution._joint_collective_trace is not None and stats is not None and stats["observations"]) else {}),
        **({"transport_obligations": published_transport_obs} if published_transport_obs else {}),
    }
    return _ReplayExecution(
        engine.now, serviced, busy_ms, engine.completed_count,
        dict(execution.work), dict(execution.recipes_used), execution.step_summary,
    ), diagnostics


@runtime_checkable
class _CollectiveRecipe(Protocol):
    @property
    def algorithm(self) -> str: ...


def _graph_submission_order(
    nodes: tuple[LogicalOpNode, ...], external_inputs: Mapping[str, Event],
) -> tuple[LogicalOpNode, ...]:
    """Order explicit SSA data+control dependencies while preserving each stage stream."""
    if not nodes:
        return ()
    by_id = {item.op_id: item for item in nodes}
    if len(by_id) != len(nodes):
        raise ModelingError("execution_duplicate_operator_id")
    seen = set(external_inputs)
    for item in nodes:
        if not seen.issuperset(_node_deps(item)):
            break
        seen.add(item.op_id)
    else:
        return nodes
    dependencies: dict[str, tuple[str, ...]] = {}
    streams: dict[tuple[int, str], str] = {}
    for item in nodes:
        deps = _node_deps(item)
        if missing := set(deps).difference(by_id, external_inputs):
            raise ModelingError(f"execution_dependency_missing:{item.op_id}:{sorted(missing)}")
        stream = item.stage, item.stream or "main"
        prev = streams.get(stream)
        edges: tuple[str, ...] = tuple(dep for dep in deps if dep in by_id)
        dependencies[item.op_id] = edges if prev is None else (*edges, prev)
        streams[stream] = item.op_id
    try:
        return tuple(by_id[name] for name in TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ModelingError("execution_dependency_cycle") from exc


def _context_op(context: RecipeContext) -> LogicalOpNode:
    op = context.op
    if not isinstance(op, LogicalOpNode):
        raise TypeError("graph_recipe_context_op_invalid")
    return op


class _ServingIO(Protocol):
    enabled: bool
    client_delivery_ms: float | None
    client_tails: dict[str, Event]

    def resources(self) -> Sequence[Resource]: ...

    def input(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, schedule: Event, work: LogicalIterationWork,
    ) -> tuple[Event, Event]: ...

    def output(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, work: LogicalIterationWork,
        commits: Mapping[str, Event], body_complete: Event, emitted: Mapping[str, int],
    ) -> tuple[dict[str, Event], dict[str, Event], Event]: ...

    def summary(self) -> _WireRecord: ...


class DeclaredGraphReplay(OperatorProgramReplay):
    """Admit already-declared operator graphs to the shared runtime Engine."""

    lazy_frontier = False
    case: Case
    namespace: str
    recipes: ExecutionProgramSelection
    topology: Topology
    engine: Engine
    cost: _LedgerBoundCost
    stage_profiles: dict[_StageKey, StageProfile]
    stage_dies: dict[_StageKey, tuple[Device, ...]]
    stage_names: dict[_StageKey, dict[str, str]]
    stage_pools: dict[_StageKey, dict[str, str]]

    def __init__(
        self, case: Case, cost: CostModel, *, bindings: ExecutionBindings,
        recipes: ExecutionProgramSelection | None = None, ledger: CostLedger | None = None,
        evaluation: EvaluationContext | None = None, namespace: str = "", engine: Engine | None = None,
        trace_limit: int = 0, stream_plans: _StreamPlans | None = None, accel_eager_attach: bool = False,
        submission: SubmissionPolicy | None = None, include_submission: bool = True,
        on_operator: _LogicalObserver | None = None,
        on_logical_operator: _LogicalObserver | None = None,
        include_serving_io: bool = False,
        client_tails: dict[str, Event] | None = None, memory_policy: MemoryPolicy | None = None,
        memory: Memory | None = None,
    ) -> None:
        from .graph import normalise
        from .offload import offload_resources, resolve_case_offload_policy

        if engine is None and memory is not None and isinstance(memory.runtime_state, Engine):
            engine = memory.runtime_state
        super().__init__(
            case, cost, bindings=bindings, recipes=recipes, ledger=ledger, evaluation=evaluation,
            namespace=namespace, engine=engine, trace_limit=trace_limit, stream_plans=stream_plans,
            accel_eager_attach=accel_eager_attach,
        )
        self.submission = submission or submission_policy_for(case.runtime.submission)
        self.submission_source = "api.submission" if submission is not None else "runtime.submission"
        self.include_submission = include_submission
        self.on_operator: _LogicalObserver | None = on_operator
        self.on_logical_operator: _LogicalObserver | None = on_logical_operator
        make_serving_io: Callable[[JsonObject, str, int, dict[str, Event] | None], _ServingIO] = ServingIO
        self.serving_io = make_serving_io(case.runtime.serving_io if include_serving_io else {}, namespace, case.runtime.parallel.dp, client_tails)
        self.offload_policy = resolve_case_offload_policy(case, memory_policy)
        self._offload_memory = None
        self.memory: Memory | None = None
        if memory is not None and self.bind_memory(memory) is None:
            raise ModelingError("execution_memory_ledger_conflict")
        io_resources: Sequence[Resource] = self.serving_io.resources()
        offload: Sequence[Resource] = offload_resources(self.offload_policy, namespace, case.runtime.parallel.dp, case.runtime.parallel.pp)
        self.engine.extend((
            *io_resources, *offload,
            *(Resource(f"{namespace}scheduler@r{rep}", 1, "ms", "fifo") for rep in sorted({r for r, _ in self.stage_profiles})),
        ))
        self.engine.ensure_state_ledger()
        self.prepared: dict[int, Event] = {}
        self.schedules: dict[int, Event] = {}
        self.step_summary = StepSummary()
        self.streams: dict[tuple[int, int, str], Event] = {}
        self.hosts: dict[_StageKey, Event] = {}
        self.submission_counts = {"eager_invocations": 0, "graph_replays": 0}
        self._eager_split_counts_ag: dict[_CountsAllGatherKey, _CountsAllGatherResult] = {}
        self._eager_split_counts_occ: dict[_CountsAllGatherOccurrence, int] = {}
        self._dedup_cohorts: list[DedupCohort] = []
        self._op_accounting: dict[tuple[int, str], tuple[str, float, float, float, float]] = {}
        self._transport_obligations: dict[tuple[int, str], DirectedTransportProjection] = {}
        self._ep_transport_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] = {}
        self._collective_participant_cache: _ParticipantCache = {}
        self._preexpanded_graph_work, self._t15_submit_index = False, 0
        self.work = dict.fromkeys(("flops", "vector_ops", "hbm_bytes", "link_bytes"), 0.0)
        self.recipes_used: dict[str, int] = {}
        report, profile = _collective_telemetry_overrides(case.runtime.execution_overrides)
        self.readiness_report: JsonObject | None = report
        self.readiness_observations: list[_ReadinessObservation] = []
        self.readiness_unresolved: list[_UnresolvedReadiness] = []
        self._joint_collective_limit = max(0, int(trace_limit))
        self._joint_collective_trace = {} if self._joint_collective_limit else None
        self.joint_collective_stats = (
            {"observations": 0, "retained": 0, "max_ready_spread_ms": 0.0, "max_rendezvous_delay_ms": 0.0, "critical_rank": None}
            if self._joint_collective_trace is not None else None
        )
        self._joint_collective_ordinals = {}
        self.participant_profile = normalise(profile.value if profile.present else None)
        self._active_layout, self._priced_cube_service_ms = "", None
        self._symmetric_dedup_replicas: tuple[int, ...] = ()
        self.stars_queues = build_stars_queues(self.stage_profiles, namespace, include_submission=include_submission)
        for queue in {q: None for q_entries in self.stars_queues.values() for _, q in q_entries}:
            queue.ensure_engine_resources(self.engine)
        self._stars_replay_seq: dict[tuple[int, int], int] = {}
        self._stars_occ_seq = 0
        self._stars_issue_frontiers: dict[int, tuple[str, Event]] = {}
        self.eager_split_barriers: list[JsonObject] = []

    def _start_program(
        self, context: RecipeContext, recipe: Recipe, name: str, ready: Event, *,
        owner: str, local_ready: Event | None = None, peer_ready: Mapping[str, Event] | None = None,
        rank_index: int | None = None, launch: Mc2LaunchView | None = None,
        source_send: Mapping[str, Event] | None = None,
        send_placeholders: Mapping[str, Event] | None = None, replica: int | None = None,
        memory_ledger: Memory | None = None, memory_pools: Sequence[str] | None = None,
        memory_bindings: _Allocations = (),
    ) -> Event:
        """Lower at admission time so live allocation and residency bindings apply."""
        engine = self.engine
        entry = local_ready if local_ready is not None else ready
        completion = engine.future(name + ":program_complete")

        def admit(_event: Event) -> None:
            transport, key, compact, _ = self._program_inputs(context, recipe, engine, replica, _context_op(context), owner)
            with engine.memory_scope(
                Slot.of(memory_ledger) if memory_ledger is not None else EMPTY_SLOT,
                replica=0 if replica is None else replica, stage=_context_op(context).stage,
                pools=("hbm",) if memory_pools is None else memory_pools, bindings=_engine_memory_bindings(memory_bindings),
            ):
                (program, mappings, services), _ = self._lower_operator_program(context, recipe, engine, replica, name, key, compact)
                if (record_mapping := context.record_mapping) is not None:
                    for record in mappings:
                        record_mapping(record)
                if (record_service := context.record_service) is not None:
                    for curve, basis, capacity_limited in services:
                        record_service(curve, basis, capacity_limited=capacity_limited)
                self._record_single_native(context, program, replica, name, transport=transport)
                finished = self._start_engine_program(
                    program, engine, name, entry, owner, local_ready=local_ready, peer_ready=peer_ready,
                    rank_index=rank_index, launch=launch, source_send=source_send, send_placeholders=send_placeholders,
                    resource_names=self._native_resource_names(context, program), transport=transport,
                )
            def _resolve_completion(_finished: Event) -> None:
                engine.resolve(completion)

            engine.on_complete(finished, _resolve_completion, native_hook=True)

        engine.submit(name + ":begin", after=(entry,), owner=owner, on_complete=admit, native_hook=True)
        return completion

    def bind_memory(self, memory: Memory | None, *, replica: int = 0, stage: int = 0,
                    pools: Sequence[str] = ("hbm",)) -> Memory | None:
        """Idempotently bind this Execution's real T08 ledger."""
        if memory is None:
            return self.memory
        if self.memory is not None and self.memory is not memory:
            return None
        if not self.engine.bind_memory(memory, pools=pools):
            return None
        self.memory = memory
        return memory

    def _notify_operator_logical(
        self, original: LogicalOpNode, replica: int, prog_label: str, ready_ev: Event, complete: Event,
    ) -> None:
        if self.on_operator is not None:
            self.on_operator(original, replica, prog_label, ready_ev, complete)

    def add_group_logical(
        self, works: Mapping[int, LogicalIterationWork], release_ms: float, *,
        external_inputs: _ReplicaInputs | None = None,
        emitted_tokens: Mapping[int, Mapping[str, int]] | None = None,
        memory_bindings: _MemoryBindingInput | Mapping[int, _MemoryBindingInput] | None = None,
        state_accesses: _StateAccessRows | Mapping[int, _StateAccessRows] | None = None,
    ) -> _ReplicaSteps:
        """Compile an EP/local-TP cohort in pure SSA before releasing any collective events."""
        from .runtime.dp_cohort_dedup import evaluate_dp_cohort_dedup

        try:
            graphs = self._prepare_cohort_graphs_logical({r: work.nodes for r, work in works.items()})
            bound_works = {r: replace(work, nodes=graphs[r]) for r, work in works.items()}
            self._collectives = {}
            self._cohort_views = {
                int(rank): work.plan.requests
                for r, work in bound_works.items() if work.plan.requests or work.mode != "graph"
                for stage in range(max(1, int(self.case.runtime.parallel.pp)))
                for rank in self.topology.ranks(r, stage)
            }
            # Materialize one-shot iterables before checking dedup eligibility.
            # Every replica must see the same input after the eligibility check.
            if memory_bindings is not None and not isinstance(memory_bindings, Sized):
                memory_bindings = tuple(memory_bindings)
            if state_accesses is not None and not isinstance(state_accesses, Sized):
                state_accesses = tuple(state_accesses)
            dedup_elig = evaluate_dp_cohort_dedup(
                self, bound_works, external_inputs=external_inputs, emitted_tokens=emitted_tokens,
                memory_bindings=memory_bindings, state_accesses=state_accesses,
            )
            if dedup_elig.symmetric:
                return self._add_symmetric_group(
                    bound_works, release_ms, external_inputs=external_inputs,
                    requires_peer_collectives=dedup_elig.requires_peer_collectives,
                )
            steps: _ReplicaSteps = {}
            memory_by_replica = _memory_for_replica(memory_bindings, bound_works)
            accesses_by_replica = _accesses_for_replica(state_accesses, bound_works)
            for replica, work in bound_works.items():
                steps[replica] = self.add_logical(
                    work, replica, release_ms,
                    external_inputs=external_inputs.get(replica) if external_inputs is not None else None,
                    emitted_tokens=emitted_tokens.get(replica) if emitted_tokens is not None else None,
                    memory_bindings=memory_by_replica.get(replica),
                    state_accesses=accesses_by_replica.get(replica),
                )
            self._dispatch_cohort_collectives_for_works(tuple(bound_works))
            self._collectives = None
            self._cohort_views = None
            return steps
        finally:
            clear_cohort_bindings(self)

    def add_group(
        self, works: Mapping[int, LogicalIterationWork], release_ms: float,
        **options: Unpack[_GroupOptions],
    ) -> _ReplicaSteps:
        return self.add_group_logical(works, release_ms, **options)

    def _add_symmetric_group(
        self, works: Mapping[int, LogicalIterationWork], release_ms: float, *,
        external_inputs: _ReplicaInputs | None = None,
        requires_peer_collectives: bool = False,
    ) -> _ReplicaSteps:
        from .evaluation import expand_programs_logical

        ordered_works: dict[int, LogicalIterationWork] = {}
        for rep, work in works.items():
            ext_r = external_inputs.get(rep) if external_inputs is not None else None
            nodes = (
                work.nodes if self._preexpanded_graph_work and work.mode == "graph"
                else expand_programs_logical(self.recipes, work.nodes)
            )
            ordered_works[rep] = replace(work, nodes=_graph_submission_order(nodes, ext_r or {}))
        self._symmetric_dedup_replicas = tuple(sorted(int(r) for r in ordered_works))
        prev_preexpanded = self._preexpanded_graph_work
        self._preexpanded_graph_work = True
        try:
            steps: _ReplicaSteps = super()._add_symmetric_group(
                ordered_works, release_ms, external_inputs=external_inputs,
                requires_peer_collectives=requires_peer_collectives,
            )
            return steps
        finally:
            self._preexpanded_graph_work = prev_preexpanded
            self._symmetric_dedup_replicas = ()

    def handoff_hbm_port(self, replica: int, stage: int, rank: int) -> Resource:
        """Bind a transfer to its physical die's HBM bandwidth."""
        matches = [die for die in self.stage_dies.get((replica, stage), ()) if die.rank == rank]
        if len(matches) != 1:
            raise ModelingError(f"pd_hbm_port_requires_one_die:{replica}:{stage}:{rank}")
        die = matches[0]
        rate = next((rate for role, rate in die.rates if role == "hbm"), 0.0) / 1000.0
        if rate <= 0:
            raise ModelingError(f"pd_hbm_port_missing_rate:{rank}")
        return Resource(f"{self.namespace}die{rank}:hbm", rate, "bytes")

    def submit_isolated_step(
        self, plan: IterationPlan, view: RequestView, origin: EvaluatedOriginReceipt, replica: int = 0,
        *, after: Sequence[Event] = (),
    ) -> ScheduledIteration:
        """Replay the sealed wall around the die reservation and declared fabric work."""
        from mindie_agent.sim.schema.step import NS_PER_MS

        if not origin.memory.fits_hbm:
            raise ModelingError(f"pd_isolated_{view.phase}_capacity_exceeded")
        engine, prefix = self.engine, f"{self.namespace}r{replica}:{view.phase}:{plan.iteration}"
        start_ms, span_ns = engine.now, origin.summary.step_span_ns
        sealed = origin.summary.obs_wall
        if sealed.present and sealed.value.wall_ns != span_ns:
            sealed = EMPTY_SLOT
        forward_ns = sealed.value.forward_ns if sealed.present else span_ns
        dies = [die for (owner, _), stage_dies in self.stage_dies.items() if owner == replica for die in stage_dies]
        if not dies or len({die.rank for die in dies}) != len(dies):
            raise ModelingError(f"pd_isolated_physical_dies_invalid:{replica}")
        ports: dict[str, Resource] = {
            (k := f"{self.namespace}die{die.rank}:device_commit"): Resource(k, 1.0, "ms", "fifo") for die in dies
        }
        work = dict.fromkeys(ports, forward_ns / NS_PER_MS)
        for kernel in origin.kernels:
            if not kernel.issued_work.present:
                continue
            used: set[str] = set()
            for term in kernel.issued_work.value.fabric_work:
                key = term.port.engine_resource_name
                if not term.port.port_or_rail_id:
                    raise ModelingError("pd_isolated_missing_physical_port")
                if key in used:
                    raise ModelingError(f"pd_isolated_duplicate_physical_port:{key}")
                used.add(key)
                port = engine.resources.get(key) or ports.get(key)
                if port is None:
                    if not term.explicit_bytes_per_ms:
                        raise ModelingError(f"pd_isolated_missing_physical_port:{key}")
                    ports[key] = Resource(key, term.explicit_bytes_per_ms[0], "bytes")
                elif term.explicit_bytes_per_ms and port.rate != term.explicit_bytes_per_ms[0]:
                    raise ModelingError(f"pd_isolated_physical_port_rate_conflict:{key}")
                work[key] = work.get(key, 0.0) + term.byte_count
        if new_ports := tuple(port for key, port in ports.items() if key not in engine.resources):
            engine.extend(new_ports)
        scheduler_ms = self.submission.scheduler_ms if self.include_submission else 0.0
        completion_ms = self.submission.completion_ms if self.include_submission else 0.0
        scheduled = (engine.submit(prefix + ":schedule", latency=scheduler_ms, after=after),) if scheduler_ms else after
        before_ns = sealed.value.a_ns - sealed.value.s_ns if sealed.present else 0
        after_ns = sealed.value.w_ns - sealed.value.b_ns if sealed.present else 0
        forward_ready = (engine.submit(prefix + ":origin_entry", after=scheduled, latency=before_ns / NS_PER_MS),) if before_ns else scheduled
        forward = engine.submit(
            prefix + (":forward" if after_ns else ":device_commit"), after=forward_ready, work=work, coupled=True,
            metadata=TaskSubmissionFields({"boundary": f"isolated_{view.phase}_origin", "origin_sha256": origin.receipt_sha256}),
        )
        device_complete = engine.submit(prefix + ":device_commit", after=(forward,), latency=after_ns / NS_PER_MS) if after_ns else forward
        completion = engine.submit(prefix + ":complete", after=(device_complete,), latency=completion_ms) if completion_ms else device_complete
        commits = {view.request_id: device_complete}
        step = ScheduledIteration(
            replica, plan.iteration, completion, start_ms, view.phase, plan.valid_tokens, max(view.q_len, view.padded_q_len),
            EMPTY_SLOT, "none", len(origin.kernels), commits, device_complete, {}, {}, declared_commits=commits,
            dispatch_intervals=(
                *(DispatchInterval("host", event) for event in scheduled if scheduler_ms),
                *((DispatchInterval("host", completion),) if completion_ms else ()),
            ),
            priced_forward=Slot.of((sealed.value, forward)) if sealed.present else EMPTY_SLOT,
        )
        def _record_isolated_step(_event: Event) -> None:
            self.step_summary.record(step)

        engine.submit(prefix + ":step_metrics", after=(completion,), on_complete=_record_isolated_step, native_hook=True)
        return step

    def add_logical(
        self, work: LogicalIterationWork, replica: int, release_ms: float, *,
        external_inputs: Mapping[str, Event] | None = None, emitted_tokens: Mapping[str, int] | None = None,
        memory_bindings: _MemoryBindingInput | None = None, state_accesses: _StateAccessRows | None = None,
    ) -> ScheduledIteration:
        """[Cohesive-Pipeline] Admit a pure SSA ``LogicalIterationWork`` onto the shared replay clock."""
        from .evaluation import expand_programs_logical
        from .program.kernel_groups import KernelGroups, declaration

        work = self._prepare_iteration_work_logical(work, replica)
        engine, prefix = self.engine, f"{self.namespace}r{replica}:i{work.plan.iteration}"
        ids: dict[str, Event] = dict(external_inputs or {})
        declared_commits: dict[str, Event] = {}
        host_submits: list[tuple[int, int, Event]] = []
        forward_starts: list[Event] = []
        dispatch_intervals: list[DispatchInterval] = []
        physical_ops = _graph_submission_order(
            work.nodes
            if self._preexpanded_graph_work
            else expand_programs_logical(self.recipes, work.nodes),
            ids,
        )
        access_index = None if state_accesses is None else _index_accesses(state_accesses, work, physical_ops)
        allocation_index: _AllocationIndex = {} if memory_bindings is None else _index_allocations(memory_bindings, physical_ops)
        scope = work.replay_scope or ("full" if work.graph_bucket.present else "none")
        if self.include_submission and self.case.runtime.async_scheduling and replica in self.prepared:
            prep_sched = self.prepared.pop(replica)
            schedule = (
                prep_sched if (prep_sched.done and prep_sched.time is not None and float(prep_sched.time) >= float(release_ms))
                else engine.submit(prefix + ":schedule_release", after=(prep_sched,), release=release_ms, owner=f"replica:{replica}")
            )
        else:
            sched_ms = self.submission.scheduler_ms if self.include_submission else 0
            schedule = engine.submit(prefix + ":schedule", {f"{self.namespace}scheduler@r{replica}": sched_ms}, release=release_ms, owner=f"replica:{replica}")
            dispatch_intervals.append(DispatchInterval("host", schedule))
        self.schedules[replica] = schedule
        prepared, input_ready = self.serving_io.input(self, prefix, replica, schedule, work)
        if prepared is not schedule:
            dispatch_intervals.append(DispatchInterval("host", prepared))
        graph_launch: dict[tuple[int, CaptureSegmentKey | None], Event] = {}
        previous_submission: dict[int, bool] = {}
        mutable_layers: dict[tuple[int, CaptureSegmentKey | None], set[int]] = {}
        if self.include_submission:
            for op in physical_ops:
                cap = op.capture.value if op.capture.present else PhysicalCaptureDeclaration()
                if cap.requires_mutable_task_update.value_or(False) and cap.graph_captured.value_or(scope == "full"):
                    mutable_layers.setdefault((op.stage, op_capture_segment(op)), set()).add(op.layer_idx)
        layer_entries: dict[int, Event] = {}
        expert_layer_events: dict[tuple[int, int], Event | None] = {}
        last_expert_done: dict[int, Event] = {}
        kv_layer_events: dict[tuple[int, int], list[Event]] = {}
        last_kv_done: dict[int, Event] = {}
        kv_writeback_layers: set[tuple[int, int]] = set()
        kv_writeback_events: list[Event] = []
        all_bound_accesses: list[_BoundStateAccess] = []
        owned_offload: list[Event] = []
        pending_draft: dict[int, list[StateAccess]] = {}
        last_draft_done: dict[int, Event] = {}
        kernel_groups = KernelGroups(self, physical_ops, replica, prefix)
        step_replay_ids: dict[_DescriptorReplayKey, int] = {}
        allow_mixed_none = _has_mixed_none_capture(work, physical_ops)
        op_by_id = {item.op_id: item for item in physical_ops}
        owner = f"replica:{replica}"

        for original in physical_ops:
            op, recipe = self.prepare(original, replica)
            stage_key, name = (replica, op.stage), prefix + ":" + op.op_id
            names, deps = self.stage_names[stage_key], [input_ready, *(ids[key] for key in _node_deps(op))]
            bound_accesses = schedule_op_offload_reads(
                self, op, work, replica, prefix, name, input_ready, deps, ids,
                layer_entries, expert_layer_events, last_expert_done, kv_layer_events, last_kv_done, access_index, all_bound_accesses,
            )
            deps.extend(kernel_groups.entry_dependencies(op, ids))
            stream_key = replica, op.stage, op.stream or "main"
            if (stream_tail := kernel_groups.stream_tail(op, stream_key)) is not None:
                deps.append(stream_tail)
            context = replace(self._context(op, replica, scope, recipe=recipe), group_buffers=kernel_groups.buffer_scope(op))
            cap = op.capture.value if op.capture.present else PhysicalCaptureDeclaration()
            graph_captured, segment = cap.graph_captured, op_capture_segment(op)
            if scope == "full":
                captured, capture_key = graph_captured.value_or(True), (op.stage, segment)
            elif scope == "piecewise" or (scope == "none" and allow_mixed_none and graph_captured.present):
                captured, capture_key = graph_captured.value_or(False), (op.stage, segment)
            else:
                captured, capture_key = False, (op.stage, None)
            kernel_group = declaration(op)
            submit = kernel_group.entry if kernel_group is not None else bool(context.work or (isinstance(recipe, _CollectiveRecipe) and recipe.algorithm))
            host_launch = None
            if submit and self.include_submission:
                replay_sync = captured and scope == "full" and requires_pre_replay_sync(
                    self.case.runtime, "aclgraph_full", draft=cap.producer_scope == "draft",
                )
                host_launch = self._submit_eager_host_launch(
                    engine, stage_key, name, names, owner, prepared, deps, captured, capture_key, graph_launch,
                    host_submits, previous_submission, len(lookup_or(mutable_layers, capture_key, ())), dispatch_intervals,
                    synchronizes_host=cap.synchronizes_host or replay_sync,
                )
                deps.append(host_launch)
            stars_issued = self._issue_eager_descriptors(engine, op, stage_key, owner, submit, captured, capture_key, host_launch, prepared, deps, step_replay_ids)
            dispatch_intervals.extend(DispatchInterval("stars", record.issue_done_event.value) for _, record, _ in stars_issued)
            barrier_entry = schedule_eager_moe_split_barrier(
                self, op, replica, scope, name, deps, ids, dispatch_intervals, op_by_id=op_by_id,
            )
            ready = engine.submit(name + ":ready", after=tuple(deps) or (schedule,), owner=owner)
            cross_dp = len(collective_participant_replicas_logical(self.topology, op, replica, cache=self._collective_participant_cache)) > 1
            op_flops, op_vec, op_hbm, op_link, _, _, _ = _node_work_scalars(op)
            collectives: dict[str, list[CollectiveParticipant]] | None = self._collectives
            if (self.readiness_report and _op_family(op) in {"collective", "allgather", "reduce_scatter", "allreduce", "transport"}
                    and op_link > 0.0 and _declared_group_axis(op) not in {"ep", "local_tp"} and not (collectives is not None and cross_dp)):
                observe_collective_readiness(self, op, replica, ready)
            if op.layer_idx >= 0 and op.layer_idx not in layer_entries:
                layer_entries[op.layer_idx] = ready
            ready = kernel_groups.phase_ready(op, ready, name)
            if submit:
                forward_starts.append(barrier_entry if barrier_entry is not None else ready)
            recipe_name = _node_program_label(op, type(recipe).__name__)
            self.recipes_used[recipe_name] = self.recipes_used.get(recipe_name, 0) + 1
            self._op_accounting[(int(replica), str(op.op_id))] = (recipe_name, op_flops, op_vec, op_hbm, op_link)
            self._record_transport_obligation(op, replica, context)
            if cross_dp and isinstance(recipe, _CollectiveRecipe) and recipe.algorithm and collectives is None:
                raise ModelingError("joint_collective_requires_complete_cohort")
            if collectives is not None and cross_dp:
                complete = engine.future(name + ":collective")
                grp_ranks = op.sharding.group_ranks
                coll_key = f"{op.op_id}@{','.join(map(str, grp_ranks))}" if grp_ranks and _declared_group_axis(op) == "local_tp" else op.op_id
                collectives.setdefault(coll_key, []).append(CollectiveParticipant(replica, ready, context, recipe, name, complete))
            else:
                stage_pool = self.stage_pools[stage_key]
                # A die without an explicit HBM pool uses the engine's unscoped pool.
                memory_pools = None
                if "hbm" in stage_pool:
                    if not stage_pool["hbm"]:
                        raise ModelingError(f"graph_hbm_pool_invalid:{stage_key}")
                    memory_pools = (stage_pool["hbm"],)
                complete = self._start_program(
                    context, recipe, name, ready, owner=owner, replica=replica, memory_ledger=self.memory,
                    memory_pools=memory_pools, memory_bindings=LookupResult.find(allocation_index, op.op_id).value_or(()),
                )
            complete = kernel_groups.finish(op, context, recipe, complete, stream_key)
            if stars_issued:
                group = kernel_groups.group(op)
                physical_done = group.completion if group is not None else complete
                if physical_done is None:
                    raise ModelingError(f"graph_kernel_group_completion_missing:{op.op_id}")
                for s_queue, s_rec, s_alloc in stars_issued:
                    s_queue.bind_kernel_execution(engine, s_rec, s_alloc, kernel_start=ready, kernel_done=physical_done, owner=owner)
            ids[op.op_id] = complete
            schedule_op_offload_writes(
                self, op, work, replica, prefix, complete, bound_accesses, last_expert_done, last_kv_done,
                kv_writeback_events, owned_offload, last_draft_done, pending_draft,
            )
            if self.on_logical_operator is not None or self.on_operator is not None:
                prog_label = (
                    "JointNativeService" if context.joint_native_service is not None else type(recipe).__name__
                )
                ready_ev = barrier_entry if barrier_entry is not None else ready
                if self.on_logical_operator is not None:
                    self.on_logical_operator(original, replica, prog_label, ready_ev, complete)
                if self.on_operator is not None:
                    self.on_operator(original, replica, prog_label, ready_ev, complete)
            if op.semantic_kind == "token_commit":
                declared_commits.update((request, complete) for request in op.requests)
            self.work["flops"] += op_flops
            self.work["vector_ops"] += op_vec
            self.work["hbm_bytes"] += op_hbm
            self.work["link_bytes"] += op_link

        schedule_step_offload_tails(
            self, work, replica, prefix, input_ready, physical_ops, ids, pending_draft, last_draft_done,
            all_bound_accesses, kv_layer_events, kv_writeback_layers, kv_writeback_events, owned_offload,
        )
        return finalize_step(
            self, work, replica, release_ms, prefix=prefix, scope=scope, input_ready=input_ready, physical_ops=physical_ops,
            ids=ids, declared_commits=declared_commits, host_submits=host_submits, forward_starts=forward_starts,
            dispatch_intervals=dispatch_intervals, kv_layer_events=kv_layer_events, kv_writeback_events=kv_writeback_events,
            emitted_tokens=emitted_tokens,
        )

    def add(self, work: LogicalIterationWork, replica: int, release_ms: float, *,
            external_inputs: Mapping[str, Event] | None = None, emitted_tokens: Mapping[str, int] | None = None,
            memory_bindings: _MemoryBindingInput | None = None, state_accesses: _StateAccessRows | None = None) -> ScheduledIteration:
        """Admit a declared iteration to the shared clock."""
        return self.add_logical(
            work, replica, release_ms, external_inputs=external_inputs, emitted_tokens=emitted_tokens,
            memory_bindings=memory_bindings, state_accesses=state_accesses,
        )

    def _lower_local_tp_work_logical(self, work: LogicalIterationWork, replica: int) -> LogicalIterationWork:
        """Apply declared node-local dense placement to pure-SSA ``LogicalIterationWork``."""
        lowered = self._lower_local_tp_nodes_logical(work.nodes, work.plan.requests, work.mode, replica)
        return work if lowered == work.nodes else replace(work, nodes=lowered)

    def _prepare_iteration_work_logical(self, work: LogicalIterationWork, replica: int) -> LogicalIterationWork:
        no_reverse_ops_table = _NO_REV_OPS_CACHE.table()
        collectives: Mapping[str, Sequence[CollectiveParticipant]] | None = self._collectives
        if collectives is None and no_reverse_ops_table.get(id(work.nodes)) is not work.nodes:
            has_rev = any(
                node.sharding.reverse_of_collective.present
                or node.sharding.reverse_of_collective_parts
                for node in work.nodes
            )
            if has_rev:
                node_graphs = bind_cohort_traffic_logical(self.case, {replica: work.nodes})
                work = replace(work, nodes=node_graphs[replica])
            else:
                mark_no_rev_collective_logical(work.nodes)
        work = self._lower_local_tp_work_logical(work, replica)
        if work.mode != "source" and work.plan.requests:
            self._active_requests = work.plan.requests
        if work.padded_tokens:
            self._active_padded_tokens = work.padded_tokens
        return work

    def _stage_launch_ms(self, stage_key: tuple[int, int], *, captured: bool = False, burst: bool = False) -> float:
        policy = self.submission if self.include_submission else replace(self.submission, device_only=True)
        envelope: DispatchEnvelopeSpec | None = self.stage_profiles[stage_key].dispatch_envelope
        return policy.launch_ms(
            self.stage_dies[stage_key], captured=captured, burst=burst,
            envelope=Slot.of(envelope) if envelope is not None else EMPTY_SLOT,
        )

    def _submit_eager_host_launch(
        self, engine: Engine, stage_key: _StageKey, name: str, names: Mapping[str, str],
        owner: str, prepared: Event, deps: Sequence[Event], captured: bool, capture_key: _CaptureKey,
        graph_launch: dict[_CaptureKey, Event], host_submits: list[tuple[int, int, Event]],
        previous_submission: dict[int, bool], mutable_layers: int, dispatch_intervals: list[DispatchInterval],
        *, synchronizes_host: bool,
    ) -> Event:
        if captured and capture_key in graph_launch:
            return graph_launch[capture_key]
        stage = stage_key[1]
        previous = previous_submission.get(stage)
        prior_host = self.hosts.get(stage_key)
        burst = not captured and previous is False and prior_host is not None and not prior_host.done
        duration = self._stage_launch_ms(stage_key, captured=captured, burst=burst)
        envelope: DispatchEnvelopeSpec | None = self.stage_profiles[stage_key].dispatch_envelope
        if captured and envelope is not None and mutable_layers:
            update_ms = envelope.graph_task_update_ms or envelope.host_submit_ms / GRAPH_TASK_UPDATE_DIVISOR
            duration += mutable_layers * update_ms
        host_deps: tuple[Event, ...] = (prepared,) if prior_host is None else (prepared, prior_host)
        piecewise_sync = previous is not None and previous != captured and bool(self.submission.piecewise_sync_ms)
        if piecewise_sync or synchronizes_host:
            fence = engine.boundary(name + ":host_fence", after=deps)
            dispatch_intervals.append(DispatchInterval("sync", fence, Slot.of(host_deps)))
            host_deps += tuple(deps)
        if piecewise_sync:
            duration += self.submission.piecewise_sync_ms
        host_launch = engine.submit(name + ":submit", {names["host"]: duration},
                                    after=host_deps, owner=owner)
        self.hosts[stage_key] = host_launch
        previous_submission[stage] = captured
        self.submission_counts["graph_replays" if captured else "eager_invocations"] += 1
        if captured:
            graph_launch[capture_key] = host_launch
        start = engine.start_boundary(host_launch, name + ":host_submit")
        host_submits.append((*stage_key, start))
        dispatch_intervals.append(DispatchInterval("host", host_launch))
        return host_launch

    def _issue_eager_descriptors(
        self, engine: Engine, op: LogicalOpNode, stage_key: _StageKey, owner: str, submit: bool,
        captured: bool, capture_key: _CaptureKey, host_launch: Event | None, prepared: Event,
        deps: list[Event], step_replay_ids: dict[_DescriptorReplayKey, int],
    ) -> list[tuple[StarsDescriptorQueue, StarsDescriptorRecord, Allocation]]:
        stage_stars = self.stars_queues.get(stage_key, ())
        stars_issued: list[tuple[StarsDescriptorQueue, StarsDescriptorRecord, Allocation]] = []
        if not (stage_stars and submit and not is_zero_kernel_view(op)):
            return stars_issued
        replay_slot: _DescriptorReplayKey = (stage_key, "graph", capture_key) if captured else (stage_key, "eager", op.op_id)
        if replay_slot not in step_replay_ids:
            rep_id = seq if (seq := self._stars_replay_seq.get(stage_key)) is not None else 0
            self._stars_replay_seq[stage_key] = rep_id + 1
            step_replay_ids[replay_slot] = rep_id
        self._stars_occ_seq += 1
        desc_ready, stream = (host_launch if host_launch is not None else prepared), (op.stream or "main")
        for die_rank, s_queue in stage_stars:
            prev = self._stars_issue_frontiers.get(die_rank)
            die_ready = (
                engine.submit(f"{desc_ready.name}:stars_order:d{die_rank}:occ{self._stars_occ_seq}", after=(desc_ready, prev[1]), owner=owner)
                if prev is not None and prev[0] != stream else desc_ready
            )
            s_rec, s_alloc = s_queue.issue_descriptor(
                engine, replay=step_replay_ids[replay_slot], stream=stream,
                kernel_occurrence=self._stars_occ_seq, descriptor_ready=die_ready, owner=owner, die=Slot.of(die_rank),
            )
            self._stars_issue_frontiers[die_rank] = (stream, s_rec.issue_start_event.value)
            stars_issued.append((s_queue, s_rec, s_alloc))
            deps.append(s_rec.issue_done_event.value)
        return stars_issued

    def prepare_next(self, replica: int) -> None:
        if self.include_submission and self.case.runtime.async_scheduling:
            self.prepared[replica] = self.engine.submit(
                f"{self.namespace}r{replica}:prepare_next",
                {f"{self.namespace}scheduler@r{replica}": self.submission.scheduler_ms},
                after=(self.schedules[replica],), owner=f"replica:{replica}")

    def _record_transport_obligation(
        self, node: LogicalOpNode, replica: int, context: RecipeContext,
    ) -> None:
        _, _, _, link, _, _, _ = _node_work_scalars(node)
        if node.semantic_kind == "barrier" or not (
            link > 0.0 or node.semantic_kind in _TRANSPORT_OBLIGATION_FAMILIES
        ):
            return
        from .collectives.band_plan import BandCollectivePlan
        from .collectives.directed_obligations import resolve_directed_transport_obligation_logical

        binding = context.collective_plan
        plan = binding.plan if isinstance(binding, _CollectivePlanBinding) else None
        entry = resolve_directed_transport_obligation_logical(
            node, topology=self.topology, replica=replica,
            bound_plan=plan if isinstance(plan, BandCollectivePlan) else None,
            ep_projections=self._ep_transport_projections,
        )
        if entry is not None:
            self._transport_obligations[(replica, node.op_id)] = entry

    def transport_obligations(self) -> dict[tuple[int, str], DirectedTransportProjection]:
        """Return per-occurrence directed pair/port/die/switch transport obligations."""
        return dict(self._transport_obligations)

    def submission_summary(self, *, isolated: bool = False) -> JsonObject:
        return build_submission_summary(self, isolated=isolated)

    def stars_summary(self) -> JsonObject:
        """Return STARS descriptor/uncovered summaries per stage and die."""
        return build_stars_summary(self)

    def summary(self) -> _ExecutionSummary:
        counters, diagnostics = _graph_execution_summary(self, self.native_group_summary())
        return counters.to_wire(diagnostics)


def _submit_graph_steps_logical(
    execution: DeclaredGraphReplay, works: Mapping[int, LogicalIterationWork], groups: Sequence[tuple[int, ...]],
    input_ready_ms: float, inputs: _ReplicaInputs,
) -> _ReplicaSteps:
    steps: _ReplicaSteps = {}
    if len(works) > 1 and len(groups) > 1:
        from .runtime.dp_cohort_dedup import is_symmetric_dp_cohort
        if is_symmetric_dp_cohort(execution, works, external_inputs=inputs):
            steps.update(execution.add_group_logical(works, input_ready_ms, external_inputs=inputs))
    if not steps:
        for group in groups:
            selected = {r: works[r] for r in group if r in works}
            if len(selected) > 1:
                steps.update(execution.add_group_logical(selected, input_ready_ms, external_inputs=inputs))
            elif selected:
                r, work = next(iter(selected.items()))
                steps[r] = execution.add_logical(work, r, input_ready_ms, external_inputs=inputs[r])
    return steps


def _run_graph(
    case: Case, op_count: int, graphs: _LogicalGraphs, scopes: Mapping[int, str],
    groups: Sequence[tuple[int, ...]], ctx: EvaluationContext, book: ExecutionProgramSelection,
    external: Mapping[str, float], input_ready_ms: float, *, include_submission: bool,
    trace_limit: int, fast_span_only: bool, stream_plans: _StreamPlans | None,
    request_views: _RequestViews | None, participant_cache: _ParticipantCache,
    padded_tokens: int, sequence_layout: str, timeline_replicas: frozenset[int] | None = None,
    isolated: bool = False,
    fast_observer: _LogicalObserver | None = None,
    cohort_probe_order: _ProbeOrder = (), cohort_probe_sinks: Mapping[Hashable, frozenset[str]] | None = None,
    body_id_map: Mapping[str, Hashable] | None = None, layer_events_by_replica: _LayerEvents | None = None,
    non_body_by_replica: _NonBodyEvents | None = None, tracked_by_replica: _TrackedEvents | None = None,
    cohort_layer_deltas_out: _LayerDeltas | None = None,
) -> tuple[DeclaredGraphReplay, Engine, list[_GraphRecord], _ReplicaSteps, _StreamPlans | None, int, ExposedObserver, _CacheFingerprints]:
    from .evaluation import select_program_logical
    from .network.cost import CostLedger
    from .runtime.exposed_observer import ExposedObserver
    from .structure_types import LogicalIterationWork as _LogicalIterationWork

    records: list[_GraphRecord] = []
    streams: dict[tuple[int, int, str], str] = {}
    replica_observer = ExposedObserver()

    def observe(node: LogicalOpNode, replica: int, program: str, ready: Event, complete: Event) -> None:
        key, stream = _name(replica, node.op_id), (replica, node.stage, node.stream or "main")
        predecessors = [_name(replica, dep) for dep in _node_deps(node)]
        if stream in streams:
            predecessors.append(streams[stream])
        streams[stream] = key
        recipe = select_program_logical(book, node)
        records.append(_GraphRecord(
            key, node, replica, program, tuple({dep: None for dep in predecessors}), ready, complete,
            recipe.algorithm if isinstance(recipe, _CollectiveRecipe) else None,
        ))

    if stream_plans:
        from .streams import validate_stream_plan_ranks
        stream_plans = validate_stream_plan_ranks(
            tuple(stream_plans) if isinstance(stream_plans, Sequence) else stream_plans, set(graphs),
        )
    on_op: _LogicalObserver | None
    if fast_span_only:
        on_op = fast_observer
    elif fast_observer is not None:
        def on_op(op: LogicalOpNode, replica: int, program: str, ready: Event, complete: Event) -> None:
            fast_observer(op, replica, program, ready, complete)
            observe(op, replica, program, ready, complete)
    else:
        on_op = observe
    execution = DeclaredGraphReplay(
        case, ctx.cost, recipes=book, bindings=ctx.bindings, ledger=CostLedger(),
        include_submission=include_submission,
        on_operator=None,
        on_logical_operator=on_op,
        trace_limit=trace_limit,
        evaluation=ctx, accel_eager_attach=op_count >= EAGER_GRAPH_MIN_OPS, stream_plans=stream_plans,
    )
    execution._compact_step = execution.engine._compact_step = True
    execution._collective_participant_cache = participant_cache
    execution._priced_cube_service_ms = {} if not fast_span_only else None
    execution._preexpanded_graph_work = True
    if len(graphs) > 1:
        execution.engine._limit_periodic_graph_snapshots = True
    if request_views is None:
        views_by_replica: Mapping[int, Sequence[RequestView]] = {}
    elif isinstance(request_views, Sequence):
        views_by_replica = dict.fromkeys(graphs, request_views)
    else:
        views_by_replica = request_views
    eff_padded = int(padded_tokens or 0)
    execution._active_padded_tokens, execution._active_layout = eff_padded, str(sequence_layout or "")
    engine = execution.engine
    activate_probes: Callable[[], None] | None = None
    replica_snaps: _ReplicaSnapshots = {}
    global_snaps: _GlobalSnapshots = {}
    layer_ops_seen: dict[Hashable, list[_LayerOp]] = {}
    if cohort_probe_order and body_id_map is not None:
        activate_probes, replica_snaps, global_snaps, layer_ops_seen = _build_cohort_probe_observer(
            execution, body_id_map, cohort_probe_order, cohort_probe_sinks=cohort_probe_sinks,
        )
    fp_before = _l2_residency_digest(engine) if body_id_map is not None else ""
    engine.now = input_ready_ms
    inputs: dict[int, dict[str, Event]] = {}
    lworks: dict[int, LogicalIterationWork] = {}
    for replica, nodes in graphs.items():
        dependencies = {dep for node in nodes for dep in _node_deps(node)} if external else ()
        inputs[replica] = {
            key: engine.submit(_name(replica, "input:" + key), release=max(value, input_ready_ms))
            for key, value in external.items() if key in dependencies
        }
        views = tuple(LookupResult.find(views_by_replica, replica).value_or(()))
        lworks[replica] = _LogicalIterationWork(
            nodes=nodes, plan=IterationPlan(views), stage_count=case.runtime.parallel.pp,
            valid_tokens=sum(v.logical_q_len for v in views),
            padded_tokens=eff_padded or sum(v.q_len for v in views),
            graph_bucket=EMPTY_SLOT, mode="graph", replay_scope=scopes[replica],
        )
    steps = _submit_graph_steps_logical(execution, lworks, groups, input_ready_ms, inputs)
    if activate_probes is not None:
        activate_probes()
    engine.advance(until=tuple({step.completion: None for step in steps.values()}), first=False)
    fp_after = _l2_residency_digest(engine) if body_id_map is not None else ""
    skipped = _finalize_run_graph_artifacts(
        execution, engine, records, graphs, fast_span_only=fast_span_only,
        timeline_replicas=None if isolated else timeline_replicas,
        layer_events_by_replica=layer_events_by_replica, non_body_by_replica=non_body_by_replica,
        tracked_by_replica=tracked_by_replica, cohort_probe_order=cohort_probe_order,
        replica_snaps=replica_snaps, global_snaps=global_snaps,
        cohort_layer_deltas_out=cohort_layer_deltas_out, layer_ops_seen=layer_ops_seen,
    )
    return execution, engine, records, steps, stream_plans, skipped, replica_observer, (fp_before, fp_after)


def _bind_collective_readiness(
    case: Case, records: list[_GraphRecord], execution: DeclaredGraphReplay,
    replica_observer: ExposedObserver,
) -> _Joins:
    """Resolve participant readiness once and retain indices of jointly priced groups."""
    from .collectives.topology import Topology

    joins: _Joins = {}
    topology: Topology | None = execution.topology
    for index, record in enumerate(records):
        op = record.op
        if not (axis := _declared_group_axis(op)):
            continue
        if topology is None:
            topology = Topology(case.machine, case.runtime.parallel)
        participants = collective_participant_replicas_logical(
            topology, op, record.replica, cache=execution._collective_participant_cache,
        )
        if len(participants) <= 1:
            continue
        group = (op.sharding.group_ranks or participants) if axis == "local_tp" else participants
        joins.setdefault((group, op.op_id), []).append(index)
    joint: _Joins = {}
    for key, indices in joins.items():
        if all(records[i].collective_algorithm for i in indices):
            for i in indices:
                records[i] = replace(records[i], collective="joint")
            joint[key] = indices
        elif execution.native_group_launches.get(key[1]):
            for i in indices:
                records[i] = replace(records[i], collective="native")
        else:
            dependencies = tuple({dep: None for i in indices for dep in records[i].predecessors})
            ready_ms = max(records[i].ready_ms for i in indices)
            peer = replica_observer.collective_peer_ready_ms(key)
            if peer.present:
                ready_ms = max(ready_ms, peer.value)
            for i in indices:
                records[i] = replace(
                    records[i], collective="rendezvous", predecessors=dependencies, collective_ready_ms=Slot.of(ready_ms),
                )
    return joint


def _price_isolated_graph(
    case: Case, graphs: _LogicalGraphs, records: list[_GraphRecord], joins: _Joins, scopes: Mapping[int, str],
    book: ExecutionProgramSelection, primitives: PrimitiveStore | None, ctx: EvaluationContext,
    stream_plans: _StreamPlans | None,
) -> tuple[list[_IsolatedRow], _Durations, _Durations, float, _CohortCosts]:
    from .execution.operator_replay import (
        cohort_operator_costs_logical,
        operator_costs_logical,
        physical_id_logical,
    )

    costs: list[_IsolatedRow] = []
    durations: _Durations = {}
    warm_durations: _Durations = {}
    cohort_cache: _CohortCosts = {}
    cohorts: dict[_CohortSignature, list[list[int]]] = {}
    for indices in joins.values():
        signature = tuple(
            (records[i].replica, records[i].op.stage, physical_id_logical(records[i].op))
            for i in indices
        )
        cohorts.setdefault(signature, []).append(indices)
    for signature, occurrences in cohorts.items():
        nodes_by_rep = {records[i].replica: records[i].op for i in occurrences[0]}
        report = cohort_operator_costs_logical(
            case, nodes_by_rep, recipes=book, primitives=primitives,
            replay_scope=scopes, evaluation=ctx, stream_plans=stream_plans,
        )
        cohort_id = f"cohort{len(cohort_cache)}"
        report.update({"id": cohort_id, "occurrences": len(occurrences)})
        cohort_cache[signature] = report
        timings: list[_Isolation] = []
        for source in report["operators"]:
            cost = source.copy()
            duration = source["duration_ms"]
            cost.update({
                "cohort_id": cohort_id, "occurrences": len(occurrences),
                "total_ms": sum(duration for _ in occurrences),
            })
            costs.append(_IsolatedRow.from_receipt(cost))
            timings.append(_Isolation(duration, Slot.of(0.0), Slot.of(cohort_id)))
        for indices in occurrences:
            for i, timing in zip(indices, timings, strict=True):
                records[i] = replace(records[i], isolation=Slot.of(timing))
    joint_nodes = {(records[i].replica, records[i].op.op_id) for indices in joins.values() for i in indices}
    for r, nodes in graphs.items():
        local_report = operator_costs_logical(
            case, tuple(n for n in nodes if (r, n.op_id) not in joint_nodes),
            recipes=book, primitives=primitives, replay_scope=scopes[r], replica=r,
            evaluation=ctx, stream_plans=stream_plans, _compute_warm=True,
        )
        for source in local_report["operators"]:
            cost = source.copy()
            cost["replica"] = r
            row = _IsolatedRow.from_receipt(cost)
            costs.append(row)
            key = (r, row.stage, row.physical_id, row.stream if stream_plans else "")
            durations[key] = cost["duration_ms"]
            warm_durations[key] = durations[key]
            if "warm_duration_ms" in cost:
                warm_durations[key] = cost["warm_duration_ms"]
    return costs, durations, warm_durations, sum(row.total_ms for row in costs), cohort_cache


def _compulsory_cold_roots(records: Sequence[_GraphRecord]) -> frozenset[str]:
    """Return IDs of records guaranteed to start with cold die-local L2 cache."""
    by_stage: dict[tuple[int, int], list[_GraphRecord]] = {}
    for rec in records:
        by_stage.setdefault((int(rec.replica), int(rec.op.stage)), []).append(rec)
    cold_roots: set[str] = set()
    for group in by_stage.values():
        ids = {rec.id for rec in group}
        succ: dict[str, list[str]] = {rid: [] for rid in ids}
        roots: list[str] = []
        for rec in group:
            rid = rec.id
            preds = [p for p in rec.predecessors if p in ids]
            if not preds:
                roots.append(rid)
            for p in preds:
                succ[p].append(rid)
        if len(roots) != 1:
            continue
        root = roots[0]
        seen = {root}
        queue = deque([root])
        while queue:
            cur = queue.popleft()
            for nxt in succ.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        if len(seen) == len(ids):
            cold_roots.add(root)
    return frozenset(cold_roots)


@dataclass(frozen=True, slots=True)
class _EventWindow:
    count: int
    start_ms: float
    end_ms: float
    total_ms: float
    longest_ms: float
    isolated_ms: Slot[float]

    @classmethod
    def measure(cls, records: Sequence[_GraphRecord]) -> _EventWindow:
        start, end = records[0].ready_ms, records[0].complete_ms
        total = longest = isolated = 0.0
        priced = records[0].isolation.present
        for item in records:
            if priced != item.isolation.present:
                raise ModelingError("graph_incomplete_isolation")
            ready, complete = item.ready_ms, item.complete_ms
            start, end = min(start, ready), max(end, complete)
            total += complete - ready
            longest = max(longest, complete - ready)
            if priced:
                isolated += item.isolation.value.duration_ms
        return cls(len(records), start, end, total, longest, Slot.of(isolated) if priced else EMPTY_SLOT)

    def to_wire(self) -> _RankStats:
        return {
            "operator_events": self.count, "elapsed_ms": self.total_ms,
            "ready_ms": self.start_ms, "complete_ms": self.end_ms,
        }


def _replica_records(records: Sequence[_GraphRecord]) -> dict[int, list[_GraphRecord]]:
    groups: dict[int, list[_GraphRecord]] = {}
    for record in records:
        groups.setdefault(record.replica, []).append(record)
    return groups


def _compact_rank(records: Sequence[_GraphRecord]) -> _RankOperator:
    record = records[0]
    op = record.op
    window = _EventWindow.measure(records)
    rank: _RankOperator = {
        "operator_events": window.count, "elapsed_ms": window.total_ms,
        "ready_ms": window.start_ms, "complete_ms": window.end_ms,
        "family": _op_family(op), "layer": op.layer_idx,
        "stream": op.stream or "main", "phase": op.role, "recipe": _node_program_label(op),
        "program": record.program, "source_boundary": op.source_boundary,
    }
    _project_operator_sources(rank, op)
    if record.collective == "joint":
        rank["collective_algorithm"] = record.collective_algorithm
    if record.collective == "native":
        rank["native_local_ready_ms"] = record.ready.time
    if record.collective_ready_ms.present:
        rank["local_ready_ms"] = record.ready.time
        rank["rendezvous_wait_ms"] = max(r.ready_ms - _event_ms(r.ready.time) for r in records)
        rank["rendezvous_events"] = len(records)
    if window.isolated_ms.present:
        rank["isolated_ms"] = window.isolated_ms.value
        cohort = record.isolation.value.cohort_id
        if cohort.present:
            rank.update({"cohort_id": cohort.value, "isolation_boundary": "complete_collective_cohort"})
    return rank


def _compact_operator(records: Sequence[_GraphRecord]) -> _OperatorStats:
    window, op = _EventWindow.measure(records), records[0].op
    result: _OperatorStats = {
        "op_id": op.op_id, "stage": op.stage, "operator_events": window.count,
        "ready_ms": window.start_ms, "complete_ms": window.end_ms, "elapsed_ms": window.longest_ms,
        "elapsed_sum_ms": window.total_ms,
        "replicas": {r: _compact_rank(items) for r, items in _replica_records(records).items()},
    }
    if window.isolated_ms.present:
        result["isolated_ms"] = window.isolated_ms.value
    return result


def _compact_family(records: Sequence[_GraphRecord]) -> _FamilyStats:
    window = _EventWindow.measure(records)
    result: _FamilyStats = {
        "operator_events": window.count, "elapsed_ms": window.total_ms,
        "replicas": {r: _EventWindow.measure(items).to_wire() for r, items in _replica_records(records).items()},
    }
    if window.isolated_ms.present:
        result["isolated_ms"] = window.isolated_ms.value
    return result


def _compact_profile(records: Sequence[_GraphRecord], duration: float) -> _CompactProfile:
    families: dict[str, list[_GraphRecord]] = {}
    operators: dict[tuple[int, str], list[_GraphRecord]] = {}
    layers: dict[int, list[_GraphRecord]] = {}
    for record in records:
        op = record.op
        families.setdefault(_op_family(op), []).append(record)
        operators.setdefault((op.stage, op.op_id), []).append(record)
        layers.setdefault(op.layer_idx, []).append(record)
    return {
        "duration_ms": duration, "operator_events": len(records),
        "by_family": {name: _compact_family(group) for name, group in families.items()},
        "by_operator": {f"s{stage}:{op_id}": _compact_operator(group) for (stage, op_id), group in operators.items()},
        "by_rank": {r: _EventWindow.measure(group).to_wire() for r, group in _replica_records(records).items()},
        "by_layer": {
            layer: {"operator_events": len(group), "elapsed_ms": _EventWindow.measure(group).total_ms}
            for layer, group in layers.items()
        },
    }


def _annotate_isolated_precedence(
    records: list[_GraphRecord], durations: Mapping[_DurationKey, float],
    warm_durations: Mapping[_DurationKey, float], stream_plans: _StreamPlans | None,
) -> None:
    """Bind cold costs and admissible warm costs once for both views and the DAG."""
    from .execution.operator_replay import physical_id_logical

    cold_roots = _compulsory_cold_roots(records)
    for i, record in enumerate(records):
        if record.collective == "joint":
            if not record.isolation.present:
                raise ModelingError(f"joint_isolation_missing:{record.id}")
            continue
        op = record.op
        stream = (op.stream or "main") if stream_plans else ""
        key = (record.replica, op.stage, physical_id_logical(op), stream)
        barrier = _op_family(op) == "barrier"
        cold = 0.0 if barrier else durations[key]
        warm = cold if barrier or record.id in cold_roots else warm_durations[key]
        precedence: Slot[float] = Slot.of(warm) if warm + 1e-12 < cold else EMPTY_SLOT
        records[i] = replace(record, isolation=Slot.of(_Isolation(cold, precedence)))


@dataclass(frozen=True, slots=True)
class _TimelineEvent:
    id: str
    replica: int
    op: LogicalOpNode
    program: str
    physical_id: str
    predecessors: tuple[str, ...]
    ready_ms: float
    complete_ms: float
    elapsed_ms: float
    algorithm: Slot[str]
    local_ready_ms: Slot[float]
    isolation: Slot[_Isolation]

    @classmethod
    def capture(cls, record: _GraphRecord) -> _TimelineEvent:
        from .execution.operator_replay import physical_id_logical

        ready_ms, complete_ms = record.ready_ms, record.complete_ms
        return cls(
            record.id, record.replica, record.op, record.program, physical_id_logical(record.op),
            record.predecessors, ready_ms, complete_ms, complete_ms - ready_ms,
            Slot.of(record.collective_algorithm) if record.collective == "joint" and record.collective_algorithm else EMPTY_SLOT,
            Slot.of(_event_ms(record.ready.time)) if record.collective_ready_ms.present else EMPTY_SLOT,
            record.isolation,
        )

    @property
    def op_id(self) -> str:
        return self.op.op_id

    def to_wire(self) -> _TimelineRow:
        op = self.op
        row: _TimelineRow = {
            "id": self.id, "replica": self.replica, "op_id": op.op_id, "family": _op_family(op),
            "recipe": _node_program_label(op), "program": self.program, "stage": op.stage,
            "layer": op.layer_idx, "stream": op.stream or "main", "phase": op.role,
            "physical_id": self.physical_id, "source_boundary": op.source_boundary,
            "predecessors": list(self.predecessors),
            "ready_ms": self.ready_ms, "complete_ms": self.complete_ms, "elapsed_ms": self.elapsed_ms,
        }
        _project_operator_sources(row, op)
        if self.algorithm.present:
            row["collective_algorithm"] = self.algorithm.value
        if self.local_ready_ms.present:
            row["local_ready_ms"] = self.local_ready_ms.value
            row["rendezvous_wait_ms"] = self.ready_ms - self.local_ready_ms.value
        if self.isolation.present:
            timing = self.isolation.value
            row["isolated_ms"] = timing.duration_ms
            if timing.precedence_ms.present:
                row["precedence_ms"] = timing.precedence_ms.value
            if timing.cohort_id.present:
                row.update({"cohort_id": timing.cohort_id.value, "isolation_boundary": "complete_collective_cohort"})
        return row


def _isolated_operator_profile(costs: Sequence[_IsolatedRow]) -> _IsolatedProfile:
    families: dict[str, list[_IsolatedRow]] = {}
    operators: dict[str, list[_IsolatedRow]] = {}
    for row in costs:
        families.setdefault(row.family, []).append(row)
        operators.setdefault(row.key, []).append(row)
    by_operator: dict[str, _IsolatedOperatorStats] = {}
    for key, group in operators.items():
        item = group[0]
        by_operator[key] = {
            "replica": item.replica.value if item.replica.present else None,
            "op_id": item.op_id, "family": item.family, "stage": item.stage, "layer": item.layer,
            "physical_id": item.physical_id, "occurrences": sum(row.occurrences for row in group),
            "total_ms": sum(row.total_ms for row in group),
        }
    return {
        "by_operator": by_operator,
        "by_family": {
            name: {"occurrences": sum(row.occurrences for row in group), "total_ms": sum(row.total_ms for row in group)}
            for name, group in families.items()
        },
    }


@runtime_checkable
class _GraphMetadata(Protocol):
    @property
    def request_views(self) -> _RequestViews: ...
    @property
    def padded_tokens(self) -> int: ...
    @property
    def sequence_layout(self) -> str: ...


class _OperatorSources(TypedDict, total=False):
    fusion_role: str
    fusion_group_key: str
    native_kind: str
    source_role: str
    source_basis: str
    native_implementation: str | None
    physical_source_program: str | None
    native_call: dict[str, _NativeValue]


def _project_operator_sources(output: _OperatorSources, op: LogicalOpNode) -> None:
    fusion, lowering = op.execution.fusion, op.execution.lowering
    if fusion.fusion_role.present:
        output["fusion_role"] = fusion.fusion_role.value
    if fusion.fusion_group_key.present:
        output["fusion_group_key"] = fusion.fusion_group_key.value
    if lowering.native_kind.present:
        output["native_kind"] = lowering.native_kind.value.value
    if lowering.structure_role.present:
        output["source_role"] = lowering.structure_role.value
    if lowering.source.present:
        output["source_basis"] = lowering.source.value.name
    native_call = project_native_call(op)
    if native_call is not None:
        output["native_call"] = native_call.to_dict()
    if fusion.fusion_boundary.present:
        boundary = fusion.fusion_boundary.value
        if boundary.native.present:
            output["native_implementation"] = boundary.native.value.value
        if boundary.implementation.present:
            output["physical_source_program"] = boundary.implementation.value


class _OccurrenceStats(TypedDict):
    operator_events: int
    elapsed_ms: float


class _RankStats(_OccurrenceStats):
    ready_ms: float
    complete_ms: float


class _OccurrenceIsolation(TypedDict, total=False):
    isolated_ms: float
    cohort_id: str
    isolation_boundary: str


class _TimelineIdentity(TypedDict):
    family: str
    layer: int
    stream: str
    phase: str
    recipe: str
    program: str
    source_boundary: str


class _RankOperator(_RankStats, _OperatorSources, _TimelineIdentity, _OccurrenceIsolation):
    collective_algorithm: NotRequired[str | None]
    native_local_ready_ms: NotRequired[float | None]
    local_ready_ms: NotRequired[float | None]
    rendezvous_wait_ms: NotRequired[float]
    rendezvous_events: NotRequired[int]


class _OperatorStats(_RankStats):
    op_id: str
    stage: int
    replicas: dict[int, _RankOperator]
    isolated_ms: NotRequired[float]
    elapsed_sum_ms: NotRequired[float]


class _FamilyStats(_OccurrenceStats):
    replicas: dict[int, _RankStats]
    isolated_ms: NotRequired[float]


class _TimelineRow(_TimelineIdentity, _OperatorSources, _OccurrenceIsolation):
    rank: NotRequired[int | None]
    id: str
    replica: int
    op_id: str
    stage: int
    physical_id: str
    predecessors: list[str]
    ready_ms: float
    complete_ms: float
    elapsed_ms: float
    collective_algorithm: NotRequired[str | None]
    local_ready_ms: NotRequired[float | None]
    rendezvous_wait_ms: NotRequired[float]
    precedence_ms: NotRequired[float]


class _CompactStep(TypedDict):
    start_ms: float
    device_end_ms: float | None
    end_ms: float | None


class _NativeBridge(TypedDict):
    status: str
    reason: str
    source_basis: str
    known_vs_expected: str
    physical_tp_scope: str
    native_operators: int
    native_launch_groups: int
    native_kernel_calls: int
    launch_modes: list[str]
    protocol_operators: int
    directed_edges: int
    directed_frames: int
    transport_tx_bytes: float
    transport_rx_bytes: float
    transport_frames: int
    transport_edges: int
    total_edges: int
    payload_edges: int
    count_edges: int
    operators: list[_NativeGroupSummary]


class _CompactProfile(TypedDict):
    duration_ms: float
    operator_events: int
    by_family: dict[str, _FamilyStats]
    by_operator: dict[str, _OperatorStats]
    by_rank: dict[int, _RankStats]
    by_layer: dict[int, _OccurrenceStats]
    steps_by_replica: NotRequired[dict[int, _CompactStep]]
    native_bridge: NotRequired[_NativeBridge]


class _IsolatedTotals(TypedDict):
    occurrences: int
    total_ms: float


class _IsolatedOperatorStats(_IsolatedTotals):
    replica: int | None
    op_id: str
    family: str
    stage: int
    layer: int
    physical_id: str


class _IsolatedProfile(TypedDict):
    by_family: dict[str, _IsolatedTotals]
    by_operator: dict[str, _IsolatedOperatorStats]


class _StepWindow(TypedDict):
    commits: dict[str, float]
    deliveries: dict[str, float]


@dataclass(frozen=True, slots=True)
class _RequestWindow:
    commits: dict[str, float]
    deliveries: dict[str, float]

    def to_wire(self) -> _StepWindow:
        return {"commits": self.commits, "deliveries": self.deliveries}


class _ResourceRow(TypedDict):
    resource: str
    work: float
    unit: str
    capacity_per_ms: float
    capacity_bound_ms: float
    busy_ms: float


@dataclass(frozen=True, slots=True)
class _ResourceCost:
    resource: str
    work: float
    unit: str
    capacity_per_ms: float
    busy_ms: float

    @property
    def capacity_bound_ms(self) -> float:
        return self.work / self.capacity_per_ms

    def to_wire(self) -> _ResourceRow:
        return {
            "resource": self.resource, "work": self.work, "unit": self.unit,
            "capacity_per_ms": self.capacity_per_ms, "capacity_bound_ms": self.capacity_bound_ms,
            "busy_ms": self.busy_ms,
        }


_ReplicaLayerBounds: TypeAlias = dict[int, dict[Hashable, tuple[int, float, float]]]
_ReplicaBodyBounds: TypeAlias = dict[int, list[tuple[float, float]]]
_WireValue: TypeAlias = "JsonValue | None | tuple[_WireValue, ...] | Mapping[str, _WireValue] | Sequence[_WireValue]"
_WireRecord: TypeAlias = Mapping[str, _WireValue]


_ExecutionSummary: TypeAlias = "dict[str, _WireValue | Sequence[_NativeGroupSummary | _ReadinessObservation | _UnresolvedReadiness | _JointObservation]]"


class _GraphHead(TypedDict, total=False):
    schema: str
    model_coverage: JsonValue | Sequence[JsonValue]
    unmodeled_features: list[JsonValue]
    degraded_submodules: list[JsonValue]
    prediction_scope: str
    engine_backend: JsonValue | None
    accel_status: _AccelStatus
    boundary: str
    input_ready_ms: float
    complete_ms: float
    duration_ms: float
    replicas: list[int]
    replay_scope: str
    replay_scope_by_replica: dict[int, str]
    operator_occurrences: int
    denoising: _DenoisingCost


class _Bounds(TypedDict):
    precedence: _PrecedenceBound
    resource_capacity_ms: float
    combined_ms: float
    interpretation: str


class _GraphIsolated(TypedDict):
    boundary: str
    operator_sum_ms: float
    by_family: NotRequired[dict[str, _IsolatedTotals]]
    by_operator: NotRequired[dict[str, _IsolatedOperatorStats]]
    operators_omitted: NotRequired[bool]
    operators: NotRequired[list[_OperatorCostRow]]
    collective_cohorts: NotRequired[list[_CohortCostSummary]]
    sum_interpretation: NotRequired[str]


class _GraphResult(_GraphHead, total=False):
    resources: list[_ResourceRow]
    execution: _ExecutionSummary
    parameters: Mapping[str, _MetadataValue]
    result_mode: str
    profile: _CompactProfile
    event_profile: dict[str, int]
    timeline_omitted: bool
    events_omitted: bool
    timeline: list[_TimelineRow]
    events: list[_TaskTraceRecord]
    evicted_service_spans: dict[str, tuple[tuple[float, float], ...]]
    exposed_breakdown_ms: dict[str, float] | None
    exposed_breakdown_pct: dict[str, float] | None
    exposed_breakdown_basis: _WireRecord
    isolated: _GraphIsolated
    bounds: _Bounds
    allocation_trace: tuple[_AllocationTraceRecord, ...]
    fast_span_only: bool
    layer_bounds: dict[Hashable, tuple[int, float, float]]
    replica_layer_bounds: _ReplicaLayerBounds
    non_body_bounds: list[tuple[float, float]]
    replica_non_body_bounds: _ReplicaBodyBounds
    replica_complete_ms: dict[int, float]
    _dedup_recorded_replicas: list[int]
    _replica_step_windows: dict[int, _StepWindow]
    tracked_op_elapsed_ms: dict[str, float]
    replica_tracked_op_elapsed_ms: dict[tuple[int, str], float]
    l2_residency_fingerprints: tuple[str, str]
    cohort_layer_deltas: dict[Hashable, _LayerDelta]


@dataclass(frozen=True, slots=True)
class _CohortProbes:
    fingerprints: _CacheFingerprints
    layer_bounds: _ReplicaLayerBounds
    non_body_bounds: _ReplicaBodyBounds
    complete_ms: dict[int, float]
    tracked: dict[tuple[int, str], float]
    recorded: tuple[int, ...]
    windows: dict[int, _RequestWindow]
    deltas: _LayerDeltas

    def project(self, out: _GraphResult, *, fast: bool) -> None:
        primary = min(self.layer_bounds, default=0)
        if fast:
            out["layer_bounds"] = LookupResult.find(self.layer_bounds, primary).value_or({})
            out["non_body_bounds"] = LookupResult.find(self.non_body_bounds, primary).value_or([])
        out.update({
            "replica_layer_bounds": self.layer_bounds, "replica_non_body_bounds": self.non_body_bounds,
            "replica_complete_ms": self.complete_ms, "_dedup_recorded_replicas": list(self.recorded),
        })
        if self.windows:
            out["_replica_step_windows"] = {r: item.to_wire() for r, item in self.windows.items()}
        if self.tracked:
            out["tracked_op_elapsed_ms"] = {
                oid: elapsed for (replica, oid), elapsed in self.tracked.items() if replica == primary
            }
            out["replica_tracked_op_elapsed_ms"] = self.tracked
        if self.deltas:
            out["cohort_layer_deltas"] = {key: sample.to_wire() for key, sample in self.deltas.items()}


@dataclass(frozen=True, slots=True)
class _GraphEvaluation:
    """Retain live counters for cohort arithmetic and project only on return."""

    header: _GraphResult
    input_ready_ms: float
    complete_ms: float
    duration_ms: float
    replicas: tuple[int, ...]
    scopes: dict[int, str]
    operator_occurrences: int
    execution: _ReplayExecution
    resources: tuple[_ResourceCost, ...]
    timeline: tuple[_TimelineEvent, ...]
    exposure: Slot[_GraphExposedBreakdown]
    probes: Slot[_CohortProbes]
    mode: Literal["fast", "compact", "timeline"]

    @property
    def exposed_available(self) -> bool:
        return self.exposure.present and self.exposure.value.available

    def to_wire(self, *, include_probes: bool = True) -> _GraphResult:
        result = self.header.copy()
        result.update({
            "input_ready_ms": self.input_ready_ms, "complete_ms": self.complete_ms,
            "duration_ms": self.duration_ms, "replicas": list(self.replicas),
            "replay_scope_by_replica": self.scopes, "operator_occurrences": self.operator_occurrences,
            "resources": [row.to_wire() for row in self.resources],
            "execution": self.execution.to_wire(self.header["execution"]),
        })
        if self.mode == "timeline":
            result["timeline"] = [row.to_wire() for row in self.timeline]
        if self.exposure.present:
            exposure = self.exposure.value
            result["exposed_breakdown_ms"] = exposure.milliseconds.value if exposure.available else None
            result["exposed_breakdown_pct"] = exposure.percentages.value if exposure.available else None
            result["exposed_breakdown_basis"] = exposure.basis()
        if self.probes.present:
            result["l2_residency_fingerprints"] = self.probes.value.fingerprints
            if include_probes:
                self.probes.value.project(result, fast=self.mode == "fast")
        return result


def _record_native_bridge(
    case: Case, records: Sequence[_GraphRecord], native_groups: list[_NativeGroupSummary], profile: _CompactProfile,
) -> None:
    native_records = [
        r for r in records
        if (_op_family(r.op) in {"mc2_transport", "mc2_protocol"}
            or r.op.execution.transport.value_or(TransportExecutionDeclaration()).mc2_phase.present)
    ]
    if not native_records:
        return
    launched_ids = {group["op_id"] for group in native_groups}
    launched = [r for r in native_records if r.op.op_id in launched_ids]
    protocol = [r for r in native_records if r.op.op_id not in launched_ids]
    all_bases = [str(b) for g in native_groups for b in g["payload_basis"].values()]
    bases = sorted(set(all_bases))
    source_basis = next(
        (b for b in bases if "source_force_eplb" in b),
        next((b for b in bases if b != "actual_zero"), bases[0] if bases else "unknown"),
    )
    if source_basis == "unknown":
        for rec in native_records:
            tr = rec.op.execution.transport
            if tr.present and tr.value.mc2_phase.present:
                source_basis = tr.value.mc2_phase.value.payload_basis.text_or("unknown")
                if source_basis != "unknown":
                    break
    exact = bool(native_groups) and all(b.startswith("source_force_eplb") or b == "actual_zero" for b in all_bases)
    expectation = any(b != "actual_zero" and not b.startswith("source_force_eplb") for b in all_bases)
    directed = sum(int(g["directed_edges"]) for g in native_groups)
    profile["native_bridge"] = {
        "status": "actual" if launched else "partial",
        "reason": "" if launched else "ordinary_frontend_native_group_not_materialized",
        "source_basis": source_basis,
        "known_vs_expected": (
            "not_materialized" if not launched else "declared_destination_expectation" if expectation
            else "exact_directed_source_frames" if exact and directed else "exact_zero_source_frames" if exact else "unknown"
        ),
        "physical_tp_scope": "resolved" if int(case.runtime.parallel.tp) == 1 else "unresolved_tp_rank_mapping",
        "native_operators": len(launched), "native_launch_groups": len(native_groups),
        "native_kernel_calls": len(native_groups), "protocol_operators": len(protocol),
        "launch_modes": sorted({str(mode) for g in native_groups if (mode := g["launch_mode"])}),
        "directed_edges": directed,
        "directed_frames": sum(int(g["directed_frames"]) for g in native_groups),
        "transport_tx_bytes": sum(float(g["transport_tx_bytes"]) for g in native_groups),
        "transport_rx_bytes": sum(float(g["transport_rx_bytes"]) for g in native_groups),
        "transport_frames": sum(int(g["transport_frames"]) for g in native_groups),
        "transport_edges": sum(int(g["transport_edges"]) for g in native_groups),
        "total_edges": sum(int(g["total_edges"]) for g in native_groups),
        "payload_edges": sum(int(g["payload_edges"]) for g in native_groups),
        "count_edges": sum(int(g["count_edges"]) for g in native_groups),
        "operators": native_groups,
    }


def _critical_exposed_replica(graphs: _LogicalGraphs, records: Sequence[_GraphRecord], steps: _ReplicaSteps | None) -> int:
    """Select the latest-completing observed replica (lowest ID on ties)."""
    observed_end: dict[int, float] = {}
    non_barrier: set[int] = set()
    for record in records:
        rep = int(record.replica)
        end_ms = record.complete_ms
        prev = observed_end.get(rep)
        if prev is None or end_ms > prev:
            observed_end[rep] = end_ms
        if _op_family(record.op) != "barrier":
            non_barrier.add(rep)
    candidates = non_barrier or set(observed_end)
    if not candidates:
        return min(graphs)

    def _rank_key(rep: int) -> tuple[float, int]:
        step = steps.get(rep) if steps else None
        end_ms = _event_ms(step.completion.time) if step is not None else observed_end[rep]
        return (end_ms, -rep)

    return max(candidates, key=_rank_key)


def _cohort_cost_receipt(
    *, operators: list[_OperatorCostRow], **summary: Unpack[_CohortCostSummary],
) -> _CohortCostSummary:
    """Omit operator rows from the public cohort summary without copying the payload twice."""
    return summary


def _wire_value(value: _InputValue) -> _WireValue:
    """Project scheduled steps and task traces at the disaggregated report boundary."""
    return None if value is None else project_json(value)


def _assemble_graph_result(
    case: Case, graphs: _LogicalGraphs, records: list[_GraphRecord], steps: _ReplicaSteps,
    execution: DeclaredGraphReplay, engine: Engine, rows: tuple[_TimelineEvent, ...], profile: _CompactProfile | None,
    resources: tuple[_ResourceCost, ...], result: _GraphResult, *, scopes: dict[int, str],
    probes: Slot[_CohortProbes], occurrences: int, isolated: bool, end: float,
    costs: list[_IsolatedRow], isolated_sum: float, isolated_profile: _IsolatedProfile | None,
    cohort_cache: _CohortCosts, external_times: Mapping[str, float], input_ready_ms: float,
    duration: float, audit_allocations: bool,
) -> _GraphEvaluation:
    native_groups = execution.native_group_summary()
    execution_summary, result["execution"] = _graph_execution_summary(execution, native_groups)
    result["parameters"] = execution.cost.summary()
    if profile is not None:
        profile["steps_by_replica"] = {
            r: {"start_ms": s.start_ms, "device_end_ms": s.device_complete.time, "end_ms": s.completion.time}
            for r, s in steps.items()
        }
        _record_native_bridge(case, records, native_groups, profile)
        result.update({"result_mode": "compact", "profile": profile, "event_profile": bounded_event_profile(engine), "timeline_omitted": True, "events_omitted": True})
    else:
        result["events"] = list(engine.trace)
        if evicted_spans := engine._evicted_service_spans:
            result["evicted_service_spans"] = {k: tuple(sp) for k, sp in evicted_spans.items()}
    exposed = (
        _exposed_breakdown(records, duration, input_ready_ms, _critical_exposed_replica(graphs, records, steps),
                           stage_rates_by_key=_stage_role_rates(execution), cube_ms_by_occurrence=execution._priced_cube_service_ms)
        if graphs else unavailable_breakdown("exposed_operator_intervals_missing", boundary="device_step")
    )
    if isolated:
        path = _precedence_bound(records, external_times, input_ready_ms)
        cap_bound = max((row.capacity_bound_ms for row in resources), default=0)
        isolated_result: _GraphIsolated = {"boundary": "sum_of_isolated_device_programs", "operator_sum_ms": isolated_sum}
        if isolated_profile is not None:
            isolated_result.update({"by_family": isolated_profile["by_family"], "by_operator": isolated_profile["by_operator"], "operators_omitted": True})
        else:
            isolated_result["operators"] = [row.receipt for row in costs]
        if cohort_cache:
            isolated_result.update({
                "collective_cohorts": [_cohort_cost_receipt(**r) for r in cohort_cache.values()],
                "sum_interpretation": "sum_of_replica_representative_completion_spans",
            })
        result["isolated"] = isolated_result
        result["bounds"] = {
            "precedence": path, "resource_capacity_ms": cap_bound, "combined_ms": max(path["duration_ms"], cap_bound),
            "interpretation": "lower_bounds_for_this_declared_graph_not_optimization_savings",
        }
    if audit_allocations:
        result["allocation_trace"] = tuple(engine.allocation_trace)
    return _GraphEvaluation(
        result, input_ready_ms, end, duration, tuple(graphs), scopes, occurrences, execution_summary,
        resources, rows, Slot.of(exposed), probes, "compact" if profile is not None else "timeline",
    )


def _cohort_probes(
    execution: DeclaredGraphReplay, graphs: _LogicalGraphs, steps: _ReplicaSteps, fingerprints: _CacheFingerprints,
    layer_events: _LayerEvents, non_body: _NonBodyEvents, tracked: _TrackedEvents,
    deltas: _LayerDeltas,
) -> _CohortProbes:
    dedup_meta = execution._dedup_cohorts
    dedup_peers = {int(peer) for entry in dedup_meta for peer in entry["peers"]}
    recorded = tuple(r for r in graphs if r not in dedup_peers)
    windows: dict[int, _RequestWindow] = {}
    for rep_i, step in steps.items():
        commits = {
            str(req): _event_ms(ev.time)
            for req, ev in (step.declared_commits or {}).items()
            if ev.time is not None
        }
        deliveries = {
            str(req): _event_ms(ev.time)
            for req, ev in (step.client_deliveries or {}).items()
            if ev.time is not None
        }
        if commits or deliveries:
            windows[rep_i] = _RequestWindow(commits, deliveries)
    bounds = {
        rep: {
            key: (events[0][0], min(_event_ms(r.time) for _, r, _ in events),
                  max(_event_ms(c.time) for _, _, c in events))
            for key, events in layers.items() if events
        }
        for rep, layers in layer_events.items()
    }
    non_body_bounds = {
        rep: [(_event_ms(r.time), _event_ms(c.time)) for r, c in events] for rep, events in non_body.items()
    }
    return _CohortProbes(
        fingerprints, bounds, non_body_bounds,
        {rep: _event_ms(step.completion.time) for rep, step in steps.items()},
        {key: _event_ms(c.time) - _event_ms(r.time) for key, (r, c) in tracked.items()},
        recorded, windows, deltas,
    )


def _expose_layer_deltas(
    graphs: _LogicalGraphs, records: Sequence[_GraphRecord], steps: _ReplicaSteps,
    execution: DeclaredGraphReplay, body_id_map: Mapping[str, Hashable], cohort_layer_deltas: _LayerDeltas,
) -> _LayerDeltas:
    if not cohort_layer_deltas:
        return {}
    measured = cohort_layer_deltas.copy()
    exposed_rep = _critical_exposed_replica(graphs, records, steps)
    stage_rates = _stage_role_rates(execution)
    for rep_key, delta_info in cohort_layer_deltas.items():
        rep_recs = [
            rec for rec in records
            if rec.replica == exposed_rep
            and body_id_map.get(rec.op.op_id) == rep_key
        ]
        if rep_recs:
            r_lo = min(rec.ready_ms for rec in rep_recs)
            r_hi = max(rec.complete_ms for rec in rep_recs)
            eb = _exposed_breakdown(rep_recs, max(0.0, r_hi - r_lo), r_lo, exposed_rep, stage_rates_by_key=stage_rates)
            measured[rep_key] = replace(delta_info, exposure=Slot.of(eb))
    return measured


def _graph_resources(engine: Engine) -> tuple[_ResourceCost, ...]:
    def bound(row: _ResourceCost) -> float:
        return row.capacity_bound_ms

    resources = (
        _ResourceCost(name, amount, engine.resources[name].unit, engine.resources[name].rate, engine.busy_ms[name])
        for name, amount in engine.serviced.items() if amount and "stream_quota@" not in name
    )
    return tuple(sorted(resources, key=bound, reverse=True))


@runtime_checkable
class _ExpandablePrograms(Protocol):
    def expand(self, ops: tuple[LogicalOpNode, ...], /) -> tuple[LogicalOpNode, ...]: ...


def _is_graph_programs(book: _RecipePrograms | None) -> TypeGuard[ExecutionProgramSelection]:
    return isinstance(book, _ExpandablePrograms)


def _target_declaration(ops: _GraphInput) -> Mapping[int, tuple[LogicalOpNode, ...]]:
    if isinstance(ops, Sequence):
        return {0: tuple(ops)}
    return ops if _is_tuple_graph_mapping(ops) else {r: tuple(items) for r, items in ops.items()}


def _is_tuple_graph_mapping(
    ops: Mapping[int, Sequence[LogicalOpNode]],
) -> TypeGuard[Mapping[int, tuple[LogicalOpNode, ...]]]:
    return all(isinstance(items, tuple) for items in ops.values())


def graph_costs(
    case: Case | Mapping[str, JsonValue],
    ops: Sequence[LogicalOpNode] | Mapping[int, Sequence[LogicalOpNode]], *,
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
    primitives: PrimitiveStore | None = None, external_inputs: Mapping[str, float] | None = None,
    input_ready_ms: float = 0, include_submission: bool = False, replay_scope: str | None = None,
    isolated: bool = True, trace_limit: int = 0, compact: bool = False,
    audit_allocations: bool = False, evaluation: EvaluationContext | None = None, fast_span_only: bool = False,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
    request_views: Sequence[RequestView] | Mapping[int, Sequence[RequestView]] | None = None,
    padded_tokens: int = 0, sequence_layout: str = "", timeline_replicas: Iterable[int] | None = None,
    layer_span_body_ids: Mapping[str, Hashable] | None = None, fast_track_op_ids: Iterable[str] = (),
    cohort_probe_order: Sequence[tuple[Hashable, Hashable | None]] = (),
    cohort_probe_sinks: Mapping[Hashable, frozenset[str]] | None = None, expanded: bool = False,
) -> _GraphResult:
    """Run a declared DAG or replica->DAG mapping without a request scheduler."""
    return _evaluate_graph(
        case, ops, recipes=recipes, primitives=primitives, external_inputs=external_inputs,
        input_ready_ms=input_ready_ms, include_submission=include_submission, replay_scope=replay_scope,
        isolated=isolated, trace_limit=trace_limit, compact=compact, audit_allocations=audit_allocations,
        evaluation=evaluation, fast_span_only=fast_span_only, stream_plans=stream_plans,
        request_views=request_views, padded_tokens=padded_tokens, sequence_layout=sequence_layout,
        timeline_replicas=timeline_replicas, layer_span_body_ids=layer_span_body_ids,
        fast_track_op_ids=fast_track_op_ids, cohort_probe_order=cohort_probe_order,
        cohort_probe_sinks=cohort_probe_sinks, expanded=expanded,
    ).to_wire()


def _evaluate_graph(
    case: Case | Mapping[str, JsonValue],
    ops: Sequence[LogicalOpNode] | Mapping[int, Sequence[LogicalOpNode]], *,
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
    primitives: PrimitiveStore | None = None, external_inputs: Mapping[str, float] | None = None,
    input_ready_ms: float = 0, include_submission: bool = False, replay_scope: str | None = None,
    isolated: bool = True, trace_limit: int = 0, compact: bool = False,
    audit_allocations: bool = False, evaluation: EvaluationContext | None = None, fast_span_only: bool = False,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
    request_views: Sequence[RequestView] | Mapping[int, Sequence[RequestView]] | None = None,
    padded_tokens: int = 0, sequence_layout: str = "", timeline_replicas: Iterable[int] | None = None,
    layer_span_body_ids: Mapping[str, Hashable] | None = None, fast_track_op_ids: Iterable[str] = (),
    cohort_probe_order: Sequence[tuple[Hashable, Hashable | None]] = (),
    cohort_probe_sinks: Mapping[Hashable, frozenset[str]] | None = None, expanded: bool = False,
) -> _GraphEvaluation:
    """Evaluate a declared graph, preserving typed measurements for layer expansion."""
    from .evaluation import context_for
    from .structure_types import DenoiserCostSummary, consume_target_declaration

    declared = _target_declaration(ops)
    case = consume_target_declaration(parse_case(case), ops)
    if isinstance(ops, _GraphMetadata):
        if request_views is None:
            request_views = ops.request_views
        padded_tokens, sequence_layout = padded_tokens or ops.padded_tokens, sequence_layout or ops.sequence_layout
    if input_ready_ms < 0 or not math.isfinite(input_ready_ms):
        raise ValueError("graph_input_ready_time_must_be_finite_and_nonnegative")
    external = {} if external_inputs is None else dict(external_inputs)
    if any(value < 0 or not math.isfinite(value) for value in external.values()):
        raise ValueError("graph_external_input_time_must_be_finite_and_nonnegative")
    ctx = context_for(case, evaluation, recipes, primitives)
    book = recipes if recipes is not None else ctx.bindings.recipes
    if not _is_graph_programs(book):
        raise AttributeError(f"'{type(book).__name__}' object has no attribute 'expand'")
    participant_cache: _ParticipantCache = {}
    graphs, scopes, replay_scope, groups = _prepare_graphs(
        case, declared, book, replay_scope, external, expanded=expanded,
        topology=ctx.bindings.topology, participant_cache=participant_cache,
    )
    external_times = {_name(r, k): max(v, input_ready_ms) for r in graphs for k, v in external.items()}
    keep_replicas = frozenset(int(r) for r in timeline_replicas) if timeline_replicas is not None else None
    body_id_map = layer_span_body_ids
    fast_observer, layer_events_by_rep, non_body_by_rep, tracked_by_rep = (
        _make_fast_layer_observer(body_id_map, track_op_ids=fast_track_op_ids) if body_id_map is not None else (None, None, None, None)
    )
    cohort_layer_deltas: _LayerDeltas = {}
    execution, engine, records, steps, stream_plans, skipped_occurrences, replica_observer, fingerprints = _run_graph(
        case, sum(map(len, declared.values())), graphs, scopes, groups, ctx, book, external, input_ready_ms,
        include_submission=include_submission, trace_limit=trace_limit, fast_span_only=fast_span_only,
        stream_plans=stream_plans, request_views=request_views, padded_tokens=padded_tokens, sequence_layout=sequence_layout,
        participant_cache=participant_cache, timeline_replicas=keep_replicas, isolated=isolated, fast_observer=fast_observer,
        cohort_probe_order=cohort_probe_order, cohort_probe_sinks=cohort_probe_sinks, body_id_map=body_id_map,
        layer_events_by_replica=layer_events_by_rep, non_body_by_replica=non_body_by_rep,
        tracked_by_replica=tracked_by_rep, cohort_layer_deltas_out=cohort_layer_deltas,
    )
    try:
        end = max((_event_ms(step.completion.time) for step in steps.values()), default=input_ready_ms)
        duration = end - input_ready_ms
        joins: _Joins = {}
        if not fast_span_only:
            joins = _bind_collective_readiness(case, records, execution, replica_observer)
        probes: Slot[_CohortProbes] = EMPTY_SLOT
        if body_id_map is not None:
            if layer_events_by_rep is None or non_body_by_rep is None or tracked_by_rep is None:
                raise ModelingError("layer_probe_observer_missing")
            if not fast_span_only:
                cohort_layer_deltas = _expose_layer_deltas(
                    graphs, records, steps, execution, body_id_map, cohort_layer_deltas,
                )
            probes = Slot.of(_cohort_probes(
                execution, graphs, steps, fingerprints, layer_events_by_rep, non_body_by_rep, tracked_by_rep,
                cohort_layer_deltas,
            ))
        accel_view = accel_status(engine.accel_status())
        coverage = model_coverage(case.model)
        head: _GraphResult = {
            "schema": "mindie-sim.graph/1",
            "model_coverage": coverage["model_coverage"], "unmodeled_features": coverage["unmodeled_features"],
            "degraded_submodules": coverage["degraded_submodules"], "prediction_scope": coverage["prediction_scope"],
            "engine_backend": accel_view["accel_backend"], "accel_status": accel_view,
            "boundary": "submitted_device_graph" if include_submission else "device_graph", "replay_scope": replay_scope,
        }
        if fast_span_only:
            head["fast_span_only"] = True
            counters, head["execution"] = _graph_execution_summary(execution, execution.native_group_summary())
            return _GraphEvaluation(
                head, input_ready_ms, end, duration, tuple(graphs), scopes, 0,
                counters, (), (), EMPTY_SLOT, probes, "fast",
            )
        costs, durations, warm_durations, isolated_sum, cohort_cache = (
            _price_isolated_graph(case, graphs, records, joins, scopes, book, primitives, ctx, stream_plans)
            if isolated else ([], {}, {}, 0.0, {})
        )
        if isolated:
            _annotate_isolated_precedence(records, durations, warm_durations, stream_plans)
        row_records = (
            [r for r in records if r.replica in keep_replicas]
            if (keep_replicas is not None and not compact) else records
        )
        rows = () if compact else tuple(map(_TimelineEvent.capture, row_records))
        profile = _compact_profile(row_records, duration) if compact else None
        isolated_profile = _isolated_operator_profile(costs) if (compact and isolated) else None
        if isolated_profile is not None:
            costs = []
        if isinstance(ops, DenoiserCostSummary):
            head["denoising"] = ops.cost_summary(case, declared, duration)
        occurrences = sum(_op_family(record.op) != "barrier" for record in records) + skipped_occurrences
        return _assemble_graph_result(
            case, graphs, records, steps, execution, engine, rows, profile, _graph_resources(engine), head,
            scopes=scopes, probes=probes, occurrences=occurrences, end=end, isolated=isolated,
            costs=costs, isolated_sum=isolated_sum, isolated_profile=isolated_profile,
            cohort_cache=cohort_cache, external_times=external_times, input_ready_ms=input_ready_ms,
            duration=duration, audit_allocations=audit_allocations,
        )
    finally:
        engine.close()
