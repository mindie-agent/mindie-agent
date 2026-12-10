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
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import Field, dataclass, fields, is_dataclass, replace
from graphlib import CycleError, TopologicalSorter
from inspect import isclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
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
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import StarsSpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import plain_json_value, project_json
from mindie_agent.sim.schema.operators import (
    IterationWork,
    OpSpec,
)
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.workload import IterationPlan, RecoverSsmBoundary, RequestView

from .execution.cohort import CollectiveParticipant, DedupCohort
from .execution.cohort_traffic import bind_cohort_traffic, collective_participant_replicas
from .execution.dispatch import (
    _GroupOptions as _GroupOptions,
)
from .execution.dispatch import (
    _MemoryBindingInput as _MemoryBindingInput,
)
from .execution.dispatch import (
    _MemoryBindingRows as _MemoryBindingRows,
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
    _collective_native_basis,
    _CollectivePlanBinding,
    mark_no_rev_collective,
)
from .implementation_selection import op_capture_segment
from .mechanism import PlannedRecipe
from .native_binding import NativeCallBinding, project_native_call
from .network.resource_attribution import realized_clock_dag
from .network.step_metrics import StepSummary
from .runtime.engine import Allocation, Engine, Event, Resource
from .runtime.engine_types import TaskSubmissionFields
from .runtime.exposed_clocks import (
    CLOCK_GAP_ABS_FLOOR_MS,
    CLOCK_GAP_LIMIT_FRACTION,
    ExposedClocks,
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
    EAGER_MOE_DISPATCH_RECIPES,
    EagerSplitBarrier,
    SplitBarrierSpec,
)
from .structure import parse_case

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from mindie_agent.sim.ir.bindings import DispatchEnvelopeSpec
    from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec

    from .capacity import Memory
    from .capacity.contracts import MemoryPolicy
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
    from .execution.operator_replay import _CohortCostReport
    from .execution.streams import _LedgerBoundCost, _MetadataValue
    from .frontend.diffusion_builders import _DenoisingCost
    from .frontend.ports import DirectedTransportProjection
    from .mechanism import Geometry, OperatorPlan
    from .native_binding import _NativeValue
    from .network.cost import CostLedger, CostModel
    from .offload import StateAccess
    from .program.binding import Recipe, RecipeContext
    from .program.primitives import PrimitiveStore
    from .runtime.engine_types import _MemoryBindings
    from .runtime.exposed_observer import ExposedObserver
    from .runtime.state import _AllocationTraceRecord, _TaskTraceRecord


_StageKey: TypeAlias = tuple[int, int]
_GraphInput: TypeAlias = Sequence[OpSpec] | Mapping[int, Sequence[OpSpec]]
_Graphs: TypeAlias = dict[int, tuple[OpSpec, ...]]
_ReplicaGroups: TypeAlias = dict[int, tuple[int, ...]]
_ParticipantCache: TypeAlias = dict[tuple[int, int, OpShardingContract], tuple[int, ...]]
_OperatorObserver: TypeAlias = Callable[[OpSpec, int, str, Event, Event], None]
_LayerEvents: TypeAlias = dict[int, dict[Hashable, list[tuple[int, Event, Event]]]]
_NonBodyEvents: TypeAlias = dict[int, list[tuple[Event, Event]]]
_TrackedEvents: TypeAlias = dict[tuple[int, str], tuple[Event, Event]]
_ProbeOrder: TypeAlias = Sequence[tuple[Hashable, Hashable | None]]
_LayerOp: TypeAlias = tuple[int, str, OpSpec, str]
_StarsState: TypeAlias = tuple[str, int, float, int, tuple[float, ...], bool]
_ServiceField: TypeAlias = Literal["declared_service", "serviced", "remaining_buffers", "service_before_input"]


class _MatrixWrapperProjection(TypedDict, total=False):
    native_kind: str
    source_role: str
    source_basis: str


class _AccelStatus(TypedDict):
    accel_backend: JsonValue | None
    native_steps: int
    python_steps: int
    fallback_reason: JsonValue | None
    mode: JsonValue | None
    enabled: bool


class _ServiceTotals(TypedDict):
    duration_ms: float
    declared_service: dict[str, float]
    serviced: dict[str, float]
    remaining_buffers: dict[str, float]
    service_before_input: dict[str, float]
    live_tasks: int


class _IsolatedOperator(TypedDict):
    op_id: str
    family: str
    stage: int
    layer: int
    stream: NotRequired[str]


class _IsolatedRow(_ServiceTotals):
    operator: _IsolatedOperator
    physical_id: str
    occurrences: int
    total_ms: float
    warm_duration_ms: NotRequired[float]
    cohort_id: NotRequired[str]
    replica: NotRequired[int]


class _KernelTotals(_ServiceTotals):
    operator: _WireRecord
    kernels: list[_IsolatedRow]


class _WorkMismatch(TypedDict):
    declared: float
    executed: float


class _OperatorChecks(TypedDict):
    finite_completion: bool
    buffers_released: bool
    input_dependency_obeyed: bool
    work_mismatches: dict[str, _WorkMismatch]


class _KernelCheck(_OperatorChecks):
    operator_id: str


class _Verification(TypedDict):
    status: str
    scope: str
    finite_completion: bool
    buffers_released: bool
    input_dependency_obeyed: bool
    kernel_checks: list[_KernelCheck]
    work_mismatches: dict[str, _WorkMismatch] | dict[str, dict[str, _WorkMismatch]]
    result: _IsolatedRow | _KernelTotals


class _StageRates(TypedDict):
    hbm: float
    vector: float
    link: float
    compute_peaks: dict[str, float]


_StageRatesByKey: TypeAlias = dict[_StageKey, _StageRates]


class _GraphRecord(TypedDict):
    id: str
    op: OpSpec
    replica: int
    program: str
    predecessors: tuple[str, ...]
    ready: Event
    complete: Event
    collective_algorithm: str | None
    collective_ready_ms: NotRequired[float]
    native_local_ready: NotRequired[bool]
    joint_collective: NotRequired[bool]
    joint_isolated_ms: NotRequired[float]
    cohort_id: NotRequired[str]
    isolated_ms: NotRequired[float]
    precedence_ms: NotRequired[float]
    _peer_only: NotRequired[bool]


_GraphInterval: TypeAlias = tuple[float, float, _GraphRecord]


class _GraphExposedBreakdown(TypedDict):
    exposed_breakdown_ms: dict[str, float] | None
    exposed_breakdown_pct: dict[str, float] | None
    exposed_breakdown_basis: _WireRecord


class _PrecedenceBound(TypedDict):
    duration_ms: float
    operators: list[str]
    basis: str


class _EngineSnapshot(TypedDict):
    l2_fp: str
    stars_timing_active: bool
    stars_state: tuple[_StarsState, ...]
    serviced: dict[str, float]
    busy_ms: dict[str, float]
    completed_tasks: int
    work: dict[str, float]
    recipes: dict[str, int]


class _ReplicaSnapshot(TypedDict):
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


_LayerDeltas: TypeAlias = dict[Hashable, _LayerDelta]


@dataclass(slots=True)
class _ProbeContext:
    execution: DeclaredGraphReplay | None = None
    engine: Engine | None = None
    active: bool = False


def _event_ms(time: float | None) -> float:
    if time is None:
        raise TypeError("graph_event_unresolved")
    return time


def _declared_group_axis(op: OpSpec) -> str:
    axis = op.sharding.group_axis
    return axis.value.value if axis.present else ""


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
    proposal = NO_PROPOSALS
    advanced = NO_PROPOSALS
    next_proposal: int | None = 0 if remaining_output_tokens == 1 else None
    if scope == "model" and phase == "decode" and tokens > DECODE_BASE_ROWS:
        from mindie_agent.sim.prediction.network.peaks import _resolve_speculative_tokens

        requests = case.workload.requests
        spec = requests[index % len(requests)] if requests else None
        configured, policy_mean = _resolve_speculative_tokens(
            case, output_budget=None, tokens_per_seq=None,
            emitted_tokens_per_seq=None, request_id=spec.request_id if spec else request_id,
        )
        if tokens <= configured:
            proposal = tokens - DECODE_BASE_ROWS
            mean = min(float(tokens), max(1.0, policy_mean)) if policy_mean is not None else None
            remaining = remaining_output_tokens
            if remaining is None and spec is not None and spec.request_id != "__structure_probe__":
                generated = max(1, context - spec.prompt_tokens + 1)
                remaining = max(tokens, spec.output_tokens - generated)
            if remaining is not None:
                _, mean = _resolve_speculative_tokens(
                    case, output_budget=remaining, tokens_per_seq=tokens,
                    emitted_tokens_per_seq=None, request_id=spec.request_id if spec else request_id,
                )
                next_proposal = remaining
            if mean is not None:
                advanced = (math.floor((index + DECODE_BASE_ROWS) * mean)
                            - math.floor(index * mean))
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
        request_id, tokens - proposal, context,
        (scope == "model") if samples is None else bool(samples), phase,
        draft_proposal_tokens=proposal,
        draft_advanced_tokens=advanced_option,
        draft_accepted_tokens=accepted,
        next_draft_proposal_tokens=Slot.of(declared_proposal) if declared_proposal is not None else EMPTY_SLOT,
        **view_options)


_RebindValue: TypeAlias = (
    "str | int | float | bool | None | DataclassInstance | Hashable | "
    "tuple[_RebindValue, ...] | list[_RebindValue] | dict[_RebindValue, _RebindValue]"
)
_RebindFieldNames: TypeAlias = dict[Hashable, tuple[str, ...]]
_ReplicaKey = TypeVar("_ReplicaKey", bound=Hashable)


def _rebind_dataclass(value: _RebindValue) -> TypeGuard[DataclassInstance]:
    return is_dataclass(value) and not isclass(value)


def _rebind_field_names(value: DataclassInstance, cache: _RebindFieldNames) -> tuple[str, ...]:
    kind = type(value)
    names = cache.get(kind)
    if names is None:
        declared_fields: tuple[Field[_RebindValue], ...] = fields(value)
        names = tuple(field.name for field in declared_fields if field.init)
        cache[kind] = names
    return names


def _rebind_field_values(value: DataclassInstance, cache: _RebindFieldNames) -> Iterable[tuple[str, _RebindValue]]:
    # The default Python 3.11 state exposes original references for both
    # dict-backed and slotted records, without recursively copying field values.
    state = object.__getstate__(value)
    values: dict[str, _RebindValue]
    if isinstance(state, tuple) and len(state) == 2:
        stored: dict[str, _RebindValue] | None = state[0]
        slots: dict[str, _RebindValue] = state[1]
        values = {**stored, **slots} if stored is not None else slots
    elif isinstance(state, dict):
        values = state
    else:
        values = {}
    for name in _rebind_field_names(value, cache):
        yield name, values[name]


_REBIND_ATOMIC_TYPES = (int, float, bool, type(None))


def _longest_common_prefix(keys: Sequence[str]) -> str:
    prefix = keys[0]
    for key in keys[1:]:
        while prefix and not key.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _scan_prefix_presence(root: _RebindValue, prefix: str, dc_fields: _RebindFieldNames) -> dict[int, bool]:
    """Memoize which subtrees contain ``prefix`` so untouched branches skip traversal."""
    has_pfx: dict[int, bool] = {}

    def scan(item: _RebindValue) -> bool:
        t = type(item)
        if t in _REBIND_ATOMIC_TYPES:
            return False
        if type(item) is str:
            return prefix in item
        oid = id(item)
        cached = has_pfx.get(oid)
        if cached is not None:
            return cached
        found = False
        if type(item) is tuple or type(item) is list:
            for part in item:
                pt = type(part)
                if type(part) is str:
                    if prefix in part:
                        found = True
                elif pt not in _REBIND_ATOMIC_TYPES and scan(part):
                    found = True
        elif type(item) is dict:
            for k, v in item.items():
                kt, vt = type(k), type(v)
                if (type(k) is str and prefix in k) or (type(v) is str and prefix in v):
                    found = True
                if kt not in _REBIND_ATOMIC_TYPES and kt is not str and scan(k):
                    found = True
                if vt not in _REBIND_ATOMIC_TYPES and vt is not str and scan(v):
                    found = True
        elif _rebind_dataclass(item):
            for _, val in _rebind_field_values(item, dc_fields):
                vt = type(val)
                if type(val) is str:
                    if prefix in val:
                        found = True
                elif vt not in _REBIND_ATOMIC_TYPES and scan(val):
                    found = True
        elif isinstance(item, str):
            found = prefix in item
        elif isinstance(item, (tuple, list)):
            for part in item:
                if scan(part):
                    found = True
        elif isinstance(item, dict):
            for k, v in item.items():
                if scan(k) or scan(v):
                    found = True
        has_pfx[oid] = found
        return found

    scan(root)
    return has_pfx


def _rebind_with_binding(
    value: _RebindValue,
    binding: Mapping[str, str],
    prefix: str,
    pattern: re.Pattern[str],
    dc_fields: _RebindFieldNames,
    has_pfx: Mapping[int, bool] | None = None,
) -> _RebindValue:
    memo: dict[int, _RebindValue] = {}

    def _sub(match: re.Match[str]) -> str:
        return binding[match.group()]

    def visit(item: _RebindValue) -> _RebindValue:
        t = type(item)
        if t in _REBIND_ATOMIC_TYPES:
            return item
        if type(item) is str:
            if prefix and prefix not in item:
                return item
            return pattern.sub(_sub, item)
        oid = id(item)
        if has_pfx is not None and not has_pfx.get(oid, True):
            return item
        if oid in memo:
            return memo[oid]
        out = transform(item)
        memo[oid] = out
        return out

    def transform(item: _RebindValue) -> _RebindValue:
        if isinstance(item, str):
            if prefix and prefix not in item:
                return item
            return pattern.sub(_sub, item)
        if type(item) is tuple:
            changed = False
            out_list = []
            for part in item:
                pt = type(part)
                if pt in _REBIND_ATOMIC_TYPES:
                    after = part
                elif type(part) is str:
                    after = pattern.sub(_sub, part) if (not prefix or prefix in part) else part
                elif has_pfx is not None and not has_pfx.get(id(part), True):
                    after = part
                else:
                    after = visit(part)
                if after is not part:
                    changed = True
                out_list.append(after)
            return tuple(out_list) if changed else item
        if type(item) is list:
            return [visit(part) for part in item]
        if type(item) is dict:
            changed = False
            out_dict = {}
            for k, v in item.items():
                nk = visit(k)
                nv = visit(v)
                if nk is not k or nv is not v:
                    changed = True
                out_dict[nk] = nv
            return out_dict if changed else item
        if _rebind_dataclass(item):
            updates: dict[str, _RebindValue] = {}
            for name, before in _rebind_field_values(item, dc_fields):
                bt = type(before)
                if bt in _REBIND_ATOMIC_TYPES:
                    continue
                if type(before) is str:
                    if prefix and prefix not in before:
                        continue
                    after = pattern.sub(_sub, before)
                elif has_pfx is not None and not has_pfx.get(id(before), True):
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
        if isinstance(item, list):
            return [visit(part) for part in item]
        if isinstance(item, dict):
            return {visit(key): visit(part) for key, part in item.items()}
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
    value: tuple[OpSpec, ...], source_views: Iterable[RequestView],
    target_views_by_key: Mapping[_ReplicaKey, Iterable[RequestView]],
) -> dict[_ReplicaKey, tuple[OpSpec, ...]]:
    """Rebind one canonical replica graph to many target replicas sharing one prefix scan."""
    source_ids = tuple(v.request_id for v in source_views)
    if not source_ids or not target_views_by_key:
        return {k: value for k in target_views_by_key}
    rebinder = AnalysisRequestRebinder(value, source_ids)
    out = {}
    for replica_key, target_views in target_views_by_key.items():
        rebound = rebinder.bind(target_views)
        if not _is_operator_graph(rebound):
            raise ModelingError("rebound_graph_requires_operator_occurrences")
        out[replica_key] = rebound
    return out


def _is_operator_graph(value: _RebindValue) -> TypeGuard[tuple[OpSpec, ...]]:
    return isinstance(value, tuple) and all(isinstance(member, OpSpec) for member in value)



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
    """Stable compact subset of ``Engine.accel_status()`` for graph output."""
    return {
        "accel_backend": view.get("accel_backend"),
        "native_steps": _json_int(view.get("native_steps") or 0),
        "python_steps": _json_int(view.get("python_steps") or 0),
        "fallback_reason": view.get("fallback_reason"),
        "mode": view.get("mode"),
        "enabled": bool(view.get("enabled")),
    }




_InputValue = TypeVar("_InputValue")


def _is_isolated_rows(rows: _InputValue) -> TypeGuard[list[_IsolatedRow]]:
    if not isinstance(rows, list):
        return False
    records: list[_WireValue] = rows
    return all(isinstance(row, dict) and isinstance(row.get("operator"), dict)
               and isinstance(row.get("duration_ms"), (int, float)) for row in records)


def _isolated_rows(report: Mapping[str, _InputValue]) -> list[_IsolatedRow]:
    rows = report["operators"]
    if not _is_isolated_rows(rows):
        raise TypeError("graph_isolated_operator_rows_invalid")
    return rows


def _plain_operator(row: JsonObject) -> _WireRecord:
    return {key: plain_json_value(value) for key, value in row.items()}


def _check_row(row: _IsolatedRow, rel_tol: float) -> _OperatorChecks:
    declared, serviced = row["declared_service"], row["serviced"]
    mismatches: dict[str, _WorkMismatch] = {
        name: {"declared": declared.get(name, 0), "executed": serviced.get(name, 0)}
        for name in declared.keys() | serviced.keys()
        if not math.isclose(declared.get(name, 0), serviced.get(name, 0),
                            rel_tol=rel_tol, abs_tol=1e-12)
    }
    finite = math.isfinite(row["duration_ms"]) and row["duration_ms"] >= 0
    released = not any(row["remaining_buffers"].values()) and row["live_tasks"] == 0
    ready_obeyed = not any(row["service_before_input"].values())
    return {"finite_completion": finite, "buffers_released": released,
            "input_dependency_obeyed": ready_obeyed, "work_mismatches": mismatches}


def verify_operator(
    case: Case, op: OpSpec, build: Callable[[OpSpec, Geometry], OperatorPlan], *,
    kernels: Callable[[OpSpec], tuple[OpSpec, ...]] | None = None,
    rel_tol: float = 1e-9, input_ready_ms: float = 0,
) -> _Verification:
    """Check the actual public isolated-cost path, not a second recipe executor."""
    from .evaluation import select_callback_programs
    from .execution.operator_replay import operator_costs

    recipes = select_callback_programs({op.recipe: PlannedRecipe(build, kernels)})
    report = operator_costs(case, (op,), recipes=recipes, input_ready_ms=input_ready_ms)
    rows = _isolated_rows(report)
    checks = [_check_row(item, rel_tol) for item in rows]
    row: _IsolatedRow | _KernelTotals
    mismatches: dict[str, _WorkMismatch] | dict[str, dict[str, _WorkMismatch]]
    if kernels is None:
        row = rows[0]
        mismatches = checks[0]["work_mismatches"]
    else:
        def total(field: _ServiceField) -> dict[str, float]:
            keys = {key for item in rows for key in item[field]}
            return {key: sum(item[field].get(key, 0) * item["occurrences"] for item in rows)
                    for key in keys}
        row = {
            "operator": _plain_operator(op.to_dict()), "kernels": rows,
            "duration_ms": sum(item["total_ms"] for item in rows),
            "declared_service": total("declared_service"), "serviced": total("serviced"),
            "remaining_buffers": total("remaining_buffers"),
            "service_before_input": total("service_before_input"),
            "live_tasks": sum(item["live_tasks"] for item in rows),
        }
        # Opposite errors in two kernels must not cancel in the display total.
        mismatches = {item["operator"]["op_id"]: check["work_mismatches"]
                      for item, check in zip(rows, checks, strict=True) if check["work_mismatches"]}
    finite = all(check["finite_completion"] for check in checks)
    released = all(check["buffers_released"] for check in checks)
    ready_obeyed = all(check["input_dependency_obeyed"] for check in checks)
    return {"status": "passed" if finite and released and ready_obeyed and not mismatches else "failed",
            "scope": "resource_contract_only", "finite_completion": finite,
            "buffers_released": released,
            "input_dependency_obeyed": ready_obeyed,
            "kernel_checks": [{"operator_id": item["operator"]["op_id"], **check}
                              for item, check in zip(rows, checks, strict=True)],
            "work_mismatches": mismatches, "result": row}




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


def _cube_service_seconds(op: OpSpec, flops: float, peaks: Mapping[str, float]) -> float | None:
    dtype = str(op.dtype or "").strip().lower()
    phases = (
        tuple((entry.dtype.value, entry.flops) for entry in op.matrix_flops_typed)
        if op.matrix_flops_typed else op.matrix_flops
    )
    total_sec = 0.0
    accounted_flops = 0.0
    for fmt, amount in phases:
        if amount <= 0.0:
            continue
        name = str(fmt).strip().lower()
        rate = float(peaks.get(_DTYPE_PEAK_ALIASES.get(name, name), 0.0))
        if rate <= 0.0 or not math.isfinite(rate):
            return None
        total_sec += amount / rate
        accounted_flops += amount
    residual = max(0.0, flops - accounted_flops)
    if residual > 0.0:
        rate = float(peaks.get(_DTYPE_PEAK_ALIASES.get(dtype, dtype), 0.0))
        if rate <= 0.0 or not math.isfinite(rate):
            return None
        total_sec += residual / rate
    return total_sec


def _role_time(role: tuple[str, float]) -> float:
    return role[1]


def _dominant_role(op: OpSpec, *, stage_rates: _StageRates | None = None,
                   priced_cube_ms: float | None = None) -> str | None:
    """Dominant physical service role of one executed occurrence by roofline argmax."""
    link = float(op.link_bytes or 0)
    flops = float(op.flops or 0)
    vec = float(op.vector_ops or 0)
    hbm = float(op.hbm_bytes or 0)
    if hbm <= 0.0:
        hbm = sum(float(amount or 0) for amount in (op.mte2_bytes, op.mte3_bytes))
        mte1 = op.execution.memory.mte1_bytes
        fixpipe = op.quant.fixpipe_bytes
        hbm += mte1.value_or(0.0)
        hbm += fixpipe.value_or(0.0)
    if stage_rates:
        peaks = stage_rates.get("compute_peaks") or {}
        cube_time = (_cube_service_seconds(op, flops, peaks)
                     if priced_cube_ms is None else priced_cube_ms / 1000.0)
        if cube_time is None:
            return None
        vec_rate = float(stage_rates.get("vector") or 0.0)
        hbm_rate = float(stage_rates.get("hbm") or 0.0)
        link_rate = float(stage_rates.get("link") or 0.0)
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
    if flops > 0 or bool(op.matrix_flops_typed or op.matrix_flops):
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
        compute_peaks: Mapping[str, float] = profile.compute_peaks
        hbm_rate = float(rates.get("hbm", (0.0,))[0]) * 1000.0
        vec_rate = float(rates.get("vector", (0.0,))[0]) * 1000.0
        peaks = {str(k).lower(): float(v) for k, v in dict(compute_peaks).items()}
        out[(int(replica), int(stage))] = {
            "hbm": hbm_rate, "vector": vec_rate,
            "link": link_rate, "compute_peaks": peaks,
        }
    return out


def unavailable_breakdown(reason: str, *, boundary: str) -> _GraphExposedBreakdown:
    report = unavailable_clock_breakdown(reason, boundary=boundary)
    basis = report["exposed_breakdown_basis"]
    if not isinstance(basis, dict):
        raise TypeError("graph_exposed_breakdown_basis_invalid")
    return {
        "exposed_breakdown_ms": None,
        "exposed_breakdown_pct": None,
        "exposed_breakdown_basis": _plain_operator(basis),
    }


def _exposed_breakdown(
    records: Sequence[_GraphRecord], duration_ms: float, input_ready_ms: float, replica: int,
    service_clocks_by_id: Mapping[str, ExposedClocks] | None = None,
    stage_rates_by_key: _StageRatesByKey | None = None,
    cube_ms_by_occurrence: Mapping[tuple[int, str], float] | None = None,
) -> _GraphExposedBreakdown:
    """Reduce executed occurrence service clocks onto the device-step boundary.

    Intervals are the actual ``[ready, complete]`` spans of one replica's
    executed operators.  Each occurrence contributes its executed service
    interval to its declared dominant physical stage; no byte/FLOP proportion
    is fabricated and no clock is rescaled to the graph span.  The clocks are
    propagated through the realized causal DAG (data, stream, state and
    collective-rendezvous predecessors).  A missing periodic cross-stage wait
    or an unreconciled boundary makes the report explicitly unavailable.
    """
    intervals = []
    for record in records:
        if record["replica"] != replica:
            continue
        ready = record.get("collective_ready_ms", record["ready"].time)
        start = max(0.0, _event_ms(ready) - float(input_ready_ms))
        end = max(start, _event_ms(record["complete"].time) - float(input_ready_ms))
        intervals.append((start, end, record))
    if not any(record["op"].family != "barrier" for _start, _end, record in intervals):
        return unavailable_breakdown(
            "exposed_operator_intervals_missing", boundary="device_step")
    first_start = min(start for start, _end, _record in intervals)
    span_end = max(end for _start, end, _record in intervals)
    tolerance = RECONCILE_FRACTION * max(RECONCILE_MIN_MS, float(duration_ms))
    if abs(span_end - float(duration_ms)) > tolerance:
        return unavailable_breakdown(
            "unreconciled_execution_boundary", boundary="device_step")

    def service_role(op: OpSpec) -> str | None:
        if op.family == "barrier":
            return ROLE_CONTROL
        stage_rates = (
            (stage_rates_by_key or {}).get((int(replica), int(op.stage or 0)))
            if stage_rates_by_key else None
        )
        cube_ms = (cube_ms_by_occurrence or {}).get((replica, op.op_id))
        return _dominant_role(op, stage_rates=stage_rates, priced_cube_ms=cube_ms)

    def record_id(record: _GraphRecord, ordinal: int) -> str:
        return str(record.get("id") or f"record{ordinal}")

    identifiers = [record_id(record, ordinal)
                   for ordinal, (_start, _end, record) in enumerate(intervals)]
    if len(set(identifiers)) != len(identifiers):
        return unavailable_breakdown(
            "exposed_occurrence_identity_duplicate", boundary="device_step")
    has_dependency_identity = all(
        "predecessors" in record for _start, _end, record in intervals)
    dependencies = (
        {identifiers[ordinal]: tuple(record["predecessors"])
         for ordinal, (_start, _end, record) in enumerate(intervals)}
        if has_dependency_identity else _serial_dependencies(intervals, identifiers))
    local, waits = {}, {ROLE_COMMUNICATION: 0.0, ROLE_CONTROL: 0.0}
    for (_start, _end, record), node, (wait, elapsed) in zip(
            intervals, identifiers, _causal_wait_ms(intervals, identifiers, dependencies), strict=True):
        role = service_role(record["op"])
        supplied = (service_clocks_by_id or {}).get(node)
        if role is None:
            return unavailable_breakdown(
                f"cube_service_rate_unresolved:{record['op'].op_id}", boundary="device_step")
        service = (supplied if isinstance(supplied, ExposedClocks)
                   else _ROLE_CLOCKS[role](elapsed))
        # Causal wait between the latest in-DAG predecessor and this occurrence's
        # readiness is real exposed time: peer skew for a collective, dispatch /
        # launch / stream gating otherwise.  It is attributed, never stuffed.
        wait_role = ROLE_COMMUNICATION if role == ROLE_COMMUNICATION else ROLE_CONTROL
        waits[wait_role] += wait
        local[node] = advance_clocks((_ROLE_CLOCKS[wait_role](wait),), service)
    _clocks, terminal = realized_clock_dag(
        local, dependencies, allow_external_predecessors=True)
    expected = float(duration_ms)
    if terminal.all_ms <= 0.0 and expected > 0.0:
        return unavailable_breakdown(
            "service_clocks_missing", boundary="device_step")
    gap_limit = max(expected * CLOCK_GAP_LIMIT_FRACTION,
                    CLOCK_GAP_ABS_FLOOR_MS)
    if abs(expected - terminal.all_ms) > gap_limit:
        return unavailable_breakdown(
            "unreconciled_service_clock_boundary", boundary="device_step")
    result = finish_breakdown(
        terminal, duration_ms=expected, boundary="device_step",
        control_ms=waits[ROLE_CONTROL])
    basis = result["exposed_breakdown_basis"]
    basis["replica"] = int(replica)
    basis["operator_intervals"] = sum(
        record["op"].family != "barrier" for _start, _end, record in intervals)
    basis["host_launch_ms"] = float(first_start)
    basis["causal_wait_ms"] = {
        "communication_rendezvous": float(waits[ROLE_COMMUNICATION]),
        "control_dispatch": float(waits[ROLE_CONTROL]),
    }
    basis["method"] = "four_clock_service_attribution_v3"
    basis["service_basis"] = (
        "executed_interval_assigned_to_declared_dominant_physical_class_"
        "plus_attributed_causal_wait")
    basis["declared_edges"] = bool(has_dependency_identity)
    basis["realized_edges"] = sum(
        len(predecessors) for predecessors in dependencies.values())
    return {**result}


_ROLE_CLOCKS = MappingProxyType({
    ROLE_COMMUNICATION: communication_clocks, ROLE_CUBE: cube_clocks,
    ROLE_VECTOR: vector_clocks, ROLE_MEMORY: memory_clocks,
    ROLE_CONTROL: control_clocks,
})


def _interval_order(pair: tuple[_GraphInterval, str]) -> tuple[float, float]:
    return pair[0][0], pair[0][1]


def _serial_dependencies(
    intervals: Sequence[_GraphInterval], identifiers: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """No declared edges: keep observed intervals serial in execution order."""
    ordered = [identifier for _interval, identifier in sorted(
        zip(intervals, identifiers, strict=True), key=_interval_order)]
    return {node: (() if index == 0 else (ordered[index - 1],))
            for index, node in enumerate(ordered)}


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
        floor = max((complete[pred] for pred in dependencies.get(node, ()) if pred in complete),
                    default=0.0)
        split.append((max(0.0, start - floor), max(0.0, end - max(start, floor))))
    return split


def _name(replica: int, identifier: str) -> str:
    return f"r{replica}:{identifier}"


def _validate_graph(ops: Iterable[OpSpec], external: Iterable[str]) -> None:
    available = set(external)
    for op in ops:
        if op.op_id in available:
            raise ValueError(f"graph_duplicate_node_or_input:{op.op_id}")
        missing = set(op.deps) - available
        if missing:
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
    indexed = {row["id"]: row for row in rows}
    readiness = {row["id"]: row.get("collective_ready_ms", row["ready"].time) for row in rows}
    dependencies = {
        key: tuple(dep for dep in row["predecessors"]
                   if dep not in indexed or _event_ms(indexed[dep]["complete"].time) <= _event_ms(readiness[key]))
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
        realized_ms = _event_ms(row["complete"].time) - _event_ms(readiness[key])
        admissible_ms = min(row.get("precedence_ms", row["isolated_ms"]), realized_ms)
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


def _prepare_graphs(
    case: Case, ops: _GraphInput, book: ExecutionProgramSelection, replay_scope: str | None,
    external: Mapping[str, float], *, topology: Topology | None,
    participant_cache: _ParticipantCache, expanded: bool = False,
) -> tuple[_Graphs, dict[int, str], str, Sequence[tuple[int, ...]], _ReplicaGroups]:
    from .execution.operator_replay import _replay_scope

    graphs = {r: tuple(items) if expanded else tuple(book.expand(tuple(items))) for r, items in
              (ops.items() if isinstance(ops, Mapping) else ((0, ops),))}
    bound_graphs: _Graphs = bind_cohort_traffic(case, graphs)
    graphs = bound_graphs
    from .sharding.local_tp import local_projection_policy, lower_local_projection_tp_cohort
    policy: PerLinearShardingPolicy | None = local_projection_policy(case.runtime)
    if len(graphs) > 1 or policy is not None:
        lowered_graphs: _Graphs = lower_local_projection_tp_cohort(
            graphs, model=case.model, runtime=case.runtime, machine=case.machine, policy=policy)
        graphs = lowered_graphs
    scopes: dict[int, str] = {}
    for r, items in graphs.items():
        scope: str = _replay_scope(items, replay_scope)
        scopes[r] = scope
    if any(value not in {"none", "full", "piecewise"} for value in scopes.values()):
        raise ValueError("graph_replay_scope_invalid")
    replay_scope = next(iter(set(scopes.values()))) if len(set(scopes.values())) == 1 else "mixed"
    if any(r not in range(case.runtime.parallel.dp) for r in graphs):
        raise ValueError("graph_replica_outside_declared_placement")
    # Effective lowered operators: no timing may price an unmodeled core.
    from .network.unmodeled_gate import assert_timing_supported
    for items in graphs.values():
        assert_timing_supported(case, items, entry="graph_costs")
    for items in graphs.values():
        _validate_graph(items, external)
    groups: Sequence[tuple[int, ...]] = cohorts(case.runtime.parallel, case.machine)
    cross_dp_links: set[tuple[int, ...]] = set()
    for r, items in graphs.items():
        for op in items:
            axis = _declared_group_axis(op)
            if not axis:
                continue
            if topology is None:
                from .collectives.topology import Topology

                topology = Topology(case.machine, case.runtime.parallel)
            participants = collective_participant_replicas(
                topology, op, r, cache=participant_cache)
            if len(participants) <= 1:
                continue
            if set(participants) - graphs.keys():
                if axis == "ep":
                    raise ValueError("graph_expert_collective_requires_complete_cohort")
                if axis == "local_tp":
                    raise ValueError("graph_local_tp_collective_requires_complete_cohort")
                if axis in {"cp", "dcp_dp", "dcp_a2a"}:
                    raise ValueError("graph_cp_collective_requires_complete_cohort")
                raise ValueError("graph_collective_requires_complete_cohort")
            cross_dp_links.add(participants)
    if cross_dp_links:
        groups = _merge_replica_groups(groups, sorted(cross_dp_links))
    group_for = {r: group for group in groups for r in group}
    return graphs, scopes, replay_scope, groups, group_for


def _make_fast_layer_observer(
    body_key_by_op: Mapping[str, Hashable],
    track_op_ids: Iterable[str] = (),
) -> tuple[
    _OperatorObserver, _LayerEvents, _NonBodyEvents, _TrackedEvents,
]:
    events_by_replica: _LayerEvents = {}
    non_body_by_replica: _NonBodyEvents = {}
    tracked = frozenset(track_op_ids) if track_op_ids else frozenset()
    tracked_by_replica: _TrackedEvents = {}

    def _observe(op: OpSpec, replica: int, _program: str, ready: Event, complete: Event) -> None:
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
    seen: set[int] = set()
    entries: list[_StarsState] = []
    timing_active = False
    allocated = engine.allocated or {}
    busy_ms = engine.busy_ms or {}
    for stage_entries in queues_map.values():
        for _die_rank, queue in stage_entries:
            qid = id(queue)
            if qid in seen:
                continue
            seen.add(qid)
            spec = queue.spec
            q_timed = (
                float(spec.issue_interval_us) > 0.0
                or float(spec.first_issue_us) > 0.0
                or str(spec.release_policy) != "descriptor_ready"
            )
            if q_timed:
                timing_active = True
            credits_used = round(float(allocated.get(queue.credit_pool, 0.0)), 6)
            lane_busy = tuple(
                round(float(busy_ms.get(lane, 0.0)), 9)
                for lane in queue.lane_names
            )
            active_recs = len(queue._active_records or ())
            first_charged = len(queue._replay_first_charged or ())
            entries.append((
                str(queue.scope_key), active_recs, credits_used,
                first_charged, lane_busy, q_timed,
            ))
    entries.sort(key=_stars_scope)
    return timing_active, tuple(entries)


def _capture_engine_snapshot(engine: Engine, execution: DeclaredGraphReplay | None = None) -> _EngineSnapshot:
    stars_timing_active, stars_state = _stars_boundary_state(engine, execution)
    return {
        "l2_fp": _l2_residency_digest(engine),
        "stars_timing_active": stars_timing_active,
        "stars_state": stars_state,
        "serviced": dict(engine.serviced),
        "busy_ms": dict(engine.busy_ms),
        "completed_tasks": int(engine.completed_count or 0),
        "work": dict(execution.work or {}) if execution is not None else {},
        "recipes": dict(execution.recipes_used or {}) if execution is not None else {},
    }


def _layer_op_accounting_delta(
    execution: DeclaredGraphReplay,
    layer_ops: Sequence[_LayerOp],
    dedup_mult: Mapping[int, int],
) -> tuple[dict[str, float], dict[str, int]]:
    """Compute exact per-layer work and recipe totals from executed operators."""
    op_acct = execution._op_accounting or {}
    prep_ops = execution.prepared_ops or {}
    work_acc = {"flops": 0.0, "vector_ops": 0.0, "hbm_bytes": 0.0, "link_bytes": 0.0}
    recipes_acc: dict[str, int] = {}
    for rep_i, op_id, orig_op, prog_name in layer_ops:
        mult = int(dedup_mult.get(rep_i, 1))
        acct = op_acct.get((rep_i, op_id))
        if acct is not None:
            rec_name, fl, vo, hb, lb = acct
        else:
            p_op = prep_ops.get((rep_i, op_id), orig_op)
            rec_name = str(p_op.recipe or prog_name)
            fl = float(p_op.flops)
            vo = float(p_op.vector_ops)
            hb = float(p_op.hbm_bytes)
            lb = float(p_op.link_bytes)
        recipes_acc[rec_name] = recipes_acc.get(rec_name, 0) + mult
        work_acc["flops"] += fl * mult
        work_acc["vector_ops"] += vo * mult
        work_acc["hbm_bytes"] += hb * mult
        work_acc["link_bytes"] += lb * mult
    return (
        {k: v for k, v in work_acc.items() if v},
        {k: v for k, v in recipes_acc.items() if v},
    )


def _finalize_cohort_layer_deltas(
    execution: DeclaredGraphReplay,
    engine: Engine,
    cohort_probe_order: _ProbeOrder,
    replica_snaps: Mapping[tuple[int, Hashable], _ReplicaSnapshot],
    global_snaps: Mapping[Hashable, _EngineSnapshot],
    initial_snap: _EngineSnapshot | None,
    observed_reps: Sequence[int],
    *,
    fast_span_only: bool,
    layer_ops_seen: Mapping[Hashable, Sequence[_LayerOp]] | None = None,
) -> _LayerDeltas:
    """Build per-representative-layer L2/STARS invariance and work deltas from boundary probes."""
    if not cohort_probe_order:
        return {}
    dedup_meta = execution._dedup_cohorts or ()
    dedup_mult = {
        int(entry["canonical"]): 1 + len(entry["peers"])
        for entry in dedup_meta
    }
    has_eager_acct = bool(execution._op_accounting)
    deltas: _LayerDeltas = {}
    eps = 1e-9
    for rep_key, prev_key in cohort_probe_order:
        if prev_key is None:
            continue
        rep_present = [r for r in observed_reps if (r, rep_key) in replica_snaps and (r, prev_key) in replica_snaps]
        if not rep_present:
            continue
        prev_times = [float(replica_snaps[(r, prev_key)]["now"]) for r in rep_present]
        rep_times = [float(replica_snaps[(r, rep_key)]["now"]) for r in rep_present]
        aligned = (
            len(rep_present) <= 1
            or (
                (max(prev_times) - min(prev_times)) <= eps
                and (max(rep_times) - min(rep_times)) <= eps
            )
        )
        after_g = global_snaps.get(rep_key)
        before_g = global_snaps.get(prev_key)
        if aligned and after_g is not None and before_g is not None:
            fp_before = str(before_g["l2_fp"])
            fp_after = str(after_g["l2_fp"])
            l2_steady = bool(fp_before) and fp_before == fp_after
            stars_steady = (
                not bool(before_g.get("stars_timing_active"))
                and not bool(after_g.get("stars_timing_active"))
                and before_g.get("stars_state") == after_g.get("stars_state")
            )
        else:
            per_rep_ok = all(
                bool(replica_snaps[(r, prev_key)]["die_l2_fp"])
                and replica_snaps[(r, prev_key)]["die_l2_fp"] == replica_snaps[(r, rep_key)]["die_l2_fp"]
                for r in rep_present
            )
            fp_before = "|".join(str(replica_snaps[(r, prev_key)]["die_l2_fp"]) for r in rep_present)
            fp_after = "|".join(str(replica_snaps[(r, rep_key)]["die_l2_fp"]) for r in rep_present)
            l2_steady = bool(per_rep_ok)
            stars_timing_active, _ = _stars_boundary_state(engine, execution)
            stars_steady = not stars_timing_active
        serviced_delta: dict[str, float] = {}
        busy_delta: dict[str, float] = {}
        work_delta: dict[str, float] = {}
        recipes_delta: dict[str, int] = {}
        completed_delta = 0
        if aligned and after_g is not None and before_g is not None:
            serviced_delta = {
                k: float(after_g["serviced"][k]) - float(before_g["serviced"].get(k, 0.0))
                for k in after_g["serviced"]
                if float(after_g["serviced"][k]) != float(before_g["serviced"].get(k, 0.0))
            }
            busy_delta = {
                k: float(after_g["busy_ms"][k]) - float(before_g["busy_ms"].get(k, 0.0))
                for k in after_g["busy_ms"]
                if float(after_g["busy_ms"][k]) != float(before_g["busy_ms"].get(k, 0.0))
            }
            work_delta = {
                k: float(after_g["work"][k]) - float(before_g["work"].get(k, 0.0))
                for k in after_g["work"]
                if float(after_g["work"][k]) != float(before_g["work"].get(k, 0.0))
            }
            recipes_delta = {
                k: int(after_g["recipes"][k]) - int(before_g["recipes"].get(k, 0))
                for k in after_g["recipes"]
                if int(after_g["recipes"][k]) != int(before_g["recipes"].get(k, 0))
            }
            layer_ops = (layer_ops_seen or {}).get(rep_key, ())
            if layer_ops and (has_eager_acct or (not work_delta and not recipes_delta)):
                op_work_d, op_rec_d = _layer_op_accounting_delta(
                    execution, layer_ops, dedup_mult,
                )
                if op_work_d or not work_delta:
                    work_delta = op_work_d
                if op_rec_d or not recipes_delta:
                    recipes_delta = op_rec_d
            completed_delta = int(after_g["completed_tasks"]) - int(before_g["completed_tasks"])
            if not fast_span_only and dedup_meta:
                from .runtime.dp_cohort_dedup import _mirror_replica_resources
                pp = max(1, int(execution.case.runtime.parallel.pp))
                proxy = copy(engine)
                proxy.serviced = {k: float(serviced_delta.get(k, 0.0)) for k in engine.serviced}
                proxy.busy_ms = {k: float(busy_delta.get(k, 0.0)) for k in engine.busy_ms}
                for entry in dedup_meta:
                    _mirror_replica_resources(
                        proxy, execution.topology, entry["canonical"], entry["peers"], pp,
                        mirror_links=entry["mirror_links"],
                    )
                serviced_delta = {k: v for k, v in proxy.serviced.items() if v}
                busy_delta = {k: v for k, v in proxy.busy_ms.items() if v}
        else:
            layer_ops = (layer_ops_seen or {}).get(rep_key, ())
            if layer_ops:
                work_delta, recipes_delta = _layer_op_accounting_delta(
                    execution, layer_ops, dedup_mult,
                )
        deltas[rep_key] = {
            "prev_key": prev_key,
            "fp_before": fp_before,
            "fp_after": fp_after,
            "l2_steady": l2_steady,
            "stars_steady": stars_steady,
            "aligned": aligned,
            "active_rep_count": len(rep_present),
            "serviced": serviced_delta,
            "busy_ms": busy_delta,
            "work": work_delta,
            "recipes": recipes_delta,
            "completed_tasks": completed_delta,
        }
    return deltas


def _build_cohort_probe_observer(
    base_observer: _OperatorObserver | None,
    body_id_map: Mapping[str, Hashable],
    cohort_probe_order: _ProbeOrder,
    cohort_probe_sinks: Mapping[Hashable, frozenset[str]] | None = None,
) -> tuple[
    _OperatorObserver, _ProbeContext, _ReplicaSnapshots, _GlobalSnapshots, dict[Hashable, list[_LayerOp]],
]:
    """Wrap ``on_operator`` to snapshot L2, STARS & work counters at exact layer exit boundaries."""
    probe_keys = {k for pair in cohort_probe_order for k in pair if k is not None}
    ctx_ref = _ProbeContext()
    pending_rep: dict[tuple[int, Hashable], int] = {}
    pending_global: dict[Hashable, int] = {}
    replica_die_ids: dict[int, set[int]] = {}
    replica_snaps: _ReplicaSnapshots = {}
    global_snaps: _GlobalSnapshots = {}
    layer_ops_seen: dict[Hashable, list[_LayerOp]] = {}

    def _on_op(op: OpSpec, replica: int, program: str, ready: Event, complete: Event) -> None:
        if base_observer is not None:
            base_observer(op, replica, program, ready, complete)
        lk = body_id_map.get(op.op_id)
        if lk is None or lk not in probe_keys:
            return
        rep_i = int(replica)
        layer_ops_seen.setdefault(lk, []).append((rep_i, str(op.op_id), op, str(program)))
        execution, engine = ctx_ref.execution, ctx_ref.engine
        if engine is None:
            return
        die_set = replica_die_ids.setdefault(rep_i, set())
        if execution is not None:
            die_set.update(int(d) for d in execution.topology.ranks(rep_i, int(op.stage)))
        sink_ids = cohort_probe_sinks.get(lk) if cohort_probe_sinks is not None else None
        if sink_ids is not None and op.op_id not in sink_ids:
            return
        rk = (rep_i, lk)
        pending_rep[rk] = pending_rep.get(rk, 0) + 1
        pending_global[lk] = pending_global.get(lk, 0) + 1

        def _on_done(_ev: Event, _rep_i: int = rep_i, _lk: Hashable = lk, _rk: tuple[int, Hashable] = rk) -> None:
            pending_rep[_rk] -= 1
            if pending_rep[_rk] == 0 and ctx_ref.active:
                replica_snaps[_rk] = {
                    "now": float(engine.now),
                    "die_l2_fp": _replica_l2_digest(engine, tuple(replica_die_ids.get(_rep_i, ()))),
                }
            pending_global[_lk] -= 1
            if pending_global[_lk] == 0 and ctx_ref.active:
                global_snaps[_lk] = _capture_engine_snapshot(engine, execution)

        engine.on_complete(complete, _on_done, native_hook=True)

    return _on_op, ctx_ref, replica_snaps, global_snaps, layer_ops_seen


def _finalize_run_graph_artifacts(
    execution: DeclaredGraphReplay, engine: Engine, records: list[_GraphRecord], graphs: _Graphs,
    *, fast_span_only: bool, timeline_replicas: frozenset[int] | None,
    layer_events_by_replica: _LayerEvents | None, non_body_by_replica: _NonBodyEvents | None,
    tracked_by_replica: _TrackedEvents | None, cohort_probe_order: _ProbeOrder,
    replica_snaps: _ReplicaSnapshots, global_snaps: _GlobalSnapshots, initial_snap: _EngineSnapshot | None,
    cohort_layer_deltas_out: _LayerDeltas | None,
    layer_ops_seen: Mapping[Hashable, Sequence[_LayerOp]] | None = None,
) -> int:
    skipped_occurrences = 0
    dedup_cohorts = execution._dedup_cohorts
    if not fast_span_only and dedup_cohorts:
        from .runtime.dp_cohort_dedup import _mirror_replica_resources

        by_replica: dict[int, list[_GraphRecord]] = {}
        for record in records:
            by_replica.setdefault(record["replica"], []).append(record)
        pp = max(1, int(execution.case.runtime.parallel.pp))
        for entry in dedup_cohorts:
            canonical = entry["canonical"]
            peers = entry["peers"]
            _mirror_replica_resources(
                engine, execution.topology, canonical, peers, pp, mirror_links=entry["mirror_links"],
            )
            base_records = by_replica.get(canonical)
            if not base_records:
                continue
            base_non_barrier = sum(record["op"].family != "barrier" for record in base_records)
            prefix = f"r{canonical}:"
            for peer in peers:
                if timeline_replicas is not None and peer not in timeline_replicas:
                    skipped_occurrences += base_non_barrier
                    continue
                peer_ops = {op.op_id: op for op in graphs.get(peer, ())}
                for record in base_records:
                    op = peer_ops.get(record["op"].op_id, record["op"])
                    records.append({
                        **record, "id": _name(peer, op.op_id), "op": op, "replica": peer,
                        "predecessors": tuple(
                            _name(peer, pred[len(prefix):]) if pred.startswith(prefix) else pred
                            for pred in record["predecessors"]
                        ),
                    })
    if dedup_cohorts and layer_events_by_replica is not None:
        for entry in dedup_cohorts:
            r0 = int(entry["canonical"])
            r0_layers = layer_events_by_replica.get(r0)
            r0_nb = non_body_by_replica.get(r0) if non_body_by_replica is not None else None
            r0_tracked = (
                {oid: pair for (rep_k, oid), pair in tracked_by_replica.items() if rep_k == r0}
                if tracked_by_replica else {}
            )
            for peer in entry["peers"]:
                peer_i = int(peer)
                if r0_layers is not None and peer_i not in layer_events_by_replica:
                    layer_events_by_replica[peer_i] = r0_layers
                if non_body_by_replica is not None and r0_nb is not None and peer_i not in non_body_by_replica:
                    non_body_by_replica[peer_i] = r0_nb
                if tracked_by_replica is not None and r0_tracked:
                    for oid, pair in r0_tracked.items():
                        tracked_by_replica.setdefault((peer_i, oid), pair)
    if cohort_probe_order and cohort_layer_deltas_out is not None:
        obs_reps = sorted({r for r, _ in replica_snaps})
        cohort_layer_deltas_out.update(_finalize_cohort_layer_deltas(
            execution, engine, cohort_probe_order, replica_snaps, global_snaps,
            initial_snap, obs_reps, fast_span_only=fast_span_only,
            layer_ops_seen=layer_ops_seen,
        ))
    return skipped_occurrences


# Producer-owned metadata that T08/Memory needs but SERVICE does not accept.
_MEMORY_FIELDS = (
    "unit", "row_stride", "row_span", "byte_span", "span_format", "line_bytes",
    "line_segments", "byte_segments", "ranges_complete", "coverage_bytes",
    "purpose", "action", "port", "owner", "persistent", "temporary",
    "representation", "tier", "rows", "request_slot", "physical_key",
    "generation", "host_bytes", "source_ready", "grant_ready",
    "decision_event", "last_use_event",
)
_CACHE_STORAGE_PREFIXES = ("kv:", "kv/", "gqa_kv", "draft_kv", "mla_kv", "paged_latent_kv", "index_pool_tail")


_StageEvents: TypeAlias = dict[_StageKey, list[Event]]
_Span: TypeAlias = tuple[tuple[int, ...], ...]
_RequestViews: TypeAlias = Sequence[RequestView] | Mapping[int, Sequence[RequestView]]
_StreamPlans: TypeAlias = Mapping[int, StreamPlan] | Sequence[StreamPlan]
_ReplicaSteps: TypeAlias = dict[int, ScheduledIteration]
_ReplicaWorks: TypeAlias = Mapping[int, IterationWork]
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
_JoinKey: TypeAlias = tuple[tuple[int, ...], str]
_Joins: TypeAlias = dict[_JoinKey, list[_GraphRecord]]
_DurationKey: TypeAlias = tuple[int, int, str, str]
_Durations: TypeAlias = dict[_DurationKey, float]
_CohortSignature: TypeAlias = tuple[tuple[int, int, str], ...]
_CohortCosts: TypeAlias = "dict[_CohortSignature, _CohortCostReport]"


_FrozenStateValue: TypeAlias = "JsonNull | bool | int | float | str | Event | None | tuple[_FrozenStateValue, ...]"


@dataclass(frozen=True, slots=True)
class _MemoryField:
    name: str
    value: _FrozenStateValue


@dataclass(frozen=True, slots=True)
class _BoundStateAccess:
    """One physical access and the producer's associated allocation binding."""

    access: StateAccess
    memory: tuple[_MemoryField, ...] = ()


def _freeze_state_binding(value: _StateBindingValue) -> _FrozenStateValue:
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _freeze_state_binding(item))
                            for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_state_binding(item) for item in value)
    return value


def _first_valid(requests: Sequence[str], padding: set[str]) -> str:
    for request in requests:
        if str(request) not in padding:
            return str(request)
    return str(requests[0]) if requests else "*"


def _span_sequence(raw: _StateBindingValue) -> tuple[tuple[int | float | str, ...], ...]:
    """Read both the single-span shorthand and the nested span declaration."""
    if not isinstance(raw, (tuple, list)):
        raise ValueError("state_access_span_range_invalid")
    rows = (raw,) if raw and isinstance(raw[0], int) and not isinstance(raw[0], bool) else raw
    spans: list[tuple[int | float | str, ...]] = []
    for row in rows:
        if not isinstance(row, (tuple, list)):
            raise ValueError("state_access_span_range_invalid")
        parts: list[int | float | str] = []
        for part in row:
            if not isinstance(part, (int, float, str)):
                raise ValueError("state_access_span_range_invalid")
            parts.append(part)
        spans.append(tuple(parts))
    return tuple(spans)


def _bytes_and_span(
    record: Mapping[str, _StateBindingValue], op: OpSpec, direction: str,
) -> tuple[float, _Span, str, _Span, str, str | None]:
    value = record.get("bytes")
    if value is None:
        value = record.get("write_bytes" if direction == "write" else "read_bytes")
    if value is None:
        row_bytes = record.get("row_bytes")
        rows = record.get("rows")
        if row_bytes is not None and rows is not None:
            value = _state_number(row_bytes, "row_bytes") * _state_integer(rows, "rows")
    if value is None:
        recurrent = op.execution.recurrent
        value = recurrent.state_write_bytes.value_or(0.0) if direction == "write" else sum(
            access.bytes for access in op.execution.memory.memory_accesses if access.direction in {"read", "readwrite"}
        )
    byte_count = _state_number(value, "bytes") if value else 0.0
    from mindie_agent.sim.prediction.offload.accesses import _canonical_span_format, _normalize_span
    span_format = str(record.get("span_format") or "half_open")
    byte_fmt = str(record.get("byte_span_format") or span_format)
    raw_byte_span = record.get("byte_span")
    norm_byte_span: _Span = ()
    canonical_byte_fmt = "half_open"
    if raw_byte_span:
        norm_byte_span = _normalize_span(_span_sequence(raw_byte_span), span_format=byte_fmt)
        canonical_byte_fmt = _canonical_span_format(norm_byte_span, byte_fmt)
    raw_unit = record.get("unit") or record.get("span_unit")
    declared_unit = None if raw_unit is None else str(raw_unit)
    span = record.get("span")
    if span:
        normalized = _normalize_span(_span_sequence(span), span_format=span_format)
        canonical_fmt = _canonical_span_format(normalized, span_format)
        return (
            byte_count, normalized, canonical_fmt,
            norm_byte_span, canonical_byte_fmt, declared_unit,
        )
    row_span = record.get("row_span")
    if row_span:
        normalized = _normalize_span(_span_sequence(row_span), span_format=span_format)
        canonical_fmt = _canonical_span_format(normalized, span_format)
        return (
            byte_count, normalized, canonical_fmt,
            norm_byte_span, canonical_byte_fmt, declared_unit or "rows",
        )
    if norm_byte_span:
        return (
            byte_count, norm_byte_span, canonical_byte_fmt,
            norm_byte_span, canonical_byte_fmt, declared_unit or "bytes",
        )
    return byte_count, (), "half_open", (), "half_open", declared_unit


def _state_number(value: _StateBindingValue, name: str) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError(f"state_access_number_invalid:{name}")


def _state_integer(value: _StateBindingValue, name: str) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"state_access_index_invalid:{name}")


def _normalise_one(record: _StateAccessRow, op: OpSpec, work: IterationWork) -> _BoundStateAccess:
    from mindie_agent.sim.prediction.offload import StateAccess

    data: dict[str, _StateBindingValue]
    if isinstance(record, StateAccess):
        data = {**record.to_dict()}
    elif isinstance(record, Mapping):
        data = dict(record)
    else:
        raise ModelingError("state_access_mapping_or_StateAccess_required")
    padding = {view.request_id for view in work.plan.requests if view.padding}
    valid = tuple(view.request_id for view in work.plan.requests if not view.padding)
    raw_requests = op.requests or data.get("requests")
    requests: tuple[str, ...]
    if isinstance(raw_requests, str):
        requests = (raw_requests,)
    elif isinstance(raw_requests, (tuple, list)):
        requests = tuple(str(item) for item in raw_requests)
    else:
        requests = ()
    request = data.get("request")
    if request in (None, "", "*"):
        if len(valid) == 1:
            request = valid[0]
        elif len(requests) == 1:
            request = str(requests[0])
        else:
            request = _first_valid(requests, padding) if requests else "*"
    direction = str(data.get("direction") or "read")
    if direction not in {"read", "write", "alias"}:
        raise ValueError(f"state_access_direction_invalid:{direction}")
    cache_kind = op.execution.attention.cache_kind.text_or("")
    storage = str(data.get("storage") or op.execution.recurrent.state_layout.text_or(
        "kv" if cache_kind else "state"))
    position = data.get("position")
    if not position:
        low_storage = storage.strip().lower()
        if (low_storage == "kv"
                or any(low_storage.startswith(prefix) for prefix in _CACHE_STORAGE_PREFIXES)
                or cache_kind):
            position = "cache"
        else:
            position = "local"
    output = str(data.get("output") or cache_kind or "")
    producer = str(data.get("producer") or op.op_id)
    (bytes_value, span, canonical_fmt,
     norm_byte_span, canonical_byte_fmt, inferred_unit) = _bytes_and_span(data, op, direction)
    version = data.get("state_version")
    rank = data.get("rank")
    scope = str(data.get("scope") or "target")
    temporary = bool(data.get("temporary", False))
    raw_persistent = data.get("persistent")
    persistent = (not temporary) if raw_persistent is None else bool(raw_persistent)
    access = StateAccess(
        occurrence=str(data.get("occurrence") or op.op_id),
        producer=producer,
        request=str(request),
        stage=op.stage,
        layer=op.layer,
        direction=direction,
        position=str(position),
        output=output,
        storage=storage,
        state_version=None if version is None else _state_integer(version, "state_version"),
        span=span,
        span_format=canonical_fmt,
        byte_span=norm_byte_span,
        byte_span_format=canonical_byte_fmt,
        span_unit=str(inferred_unit or ""),
        persistent=persistent,
        temporary=temporary,
        rank=None if rank is None else _state_integer(rank, "rank"),
        scope=scope,
        bytes=bytes_value,
        source=str(data.get("source") or ""),
        reader=str(data.get("reader") or ""),
        grant=str(data.get("grant") or ""),
        decision=str(data.get("decision") or ""),
        last_use=str(data.get("last_use") or ""),
    )
    memory = {key: _freeze_state_binding(data[key]) for key in _MEMORY_FIELDS
              if key in data and data[key] is not None}
    if inferred_unit is not None and "unit" not in memory:
        memory["unit"] = str(inferred_unit)
    return _BoundStateAccess(access, tuple(_MemoryField(key, value) for key, value in sorted(memory.items())))


def bind_op_accesses(
    work: IterationWork, op: OpSpec, *, state_accesses: _StateAccessRows | None = None,
) -> tuple[_BoundStateAccess, ...]:
    """Bind explicit access rows, producer declarations, or derived accesses."""
    if isinstance(state_accesses, Mapping):
        grouped: Mapping[str, Iterable[_StateAccessRow] | None] = state_accesses
        if op.op_id in grouped:
            rows = grouped[op.op_id]
            return tuple(_normalise_one(row, op, work) for row in rows) if rows is not None else ()
    elif state_accesses is not None:
        return tuple(_normalise_one(row, op, work) for row in state_accesses)
    from .offload.accesses import _declared_memory_accesses

    if op.execution.memory.memory_accesses:
        return tuple(_BoundStateAccess(access) for access in _declared_memory_accesses(work, op))
    from .offload import _accesses_from_ops

    return tuple(_normalise_one(row, op, work) for row in _accesses_from_ops(work, (op,)))


def _copy_memory_fields(value: _StateBindingValue) -> dict[str, _StateBindingValue]:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("graph_memory_binding_fields_invalid")


def memory_bindings_for(op: OpSpec, bindings: _MemoryBindingInput | None) -> _MemoryBindingRows | None:
    """Resolve this occurrence's per-allocation Memory bindings.

    Accepted producer shapes are a flat ``allocation -> binding`` mapping, an
    ``op_id -> {allocation: binding}`` mapping, or a sequence of binding rows
    carrying ``occurrence``/``op_id`` and ``allocation``/``name``.
    """
    if bindings is not None:
        if isinstance(bindings, Mapping):
            occurrence_bindings = bindings.get(op.op_id)
            if isinstance(occurrence_bindings, Mapping):
                return {str(name): _copy_memory_fields(value) for name, value in occurrence_bindings.items()}
            if bindings and all(isinstance(value, Mapping) for value in bindings.values()):
                return {str(name): _copy_memory_fields(value) for name, value in bindings.items()}
        else:
            result = {}
            for row in tuple(bindings):
                if not isinstance(row, Mapping):
                    continue
                owner = str(row.get("occurrence") or row.get("op_id") or "")
                if owner and owner != op.op_id:
                    continue
                name = row.get("allocation", row.get("name"))
                if name:
                    result[str(name)] = {
                        str(key): value for key, value in row.items()
                        if key not in {"occurrence", "op_id", "allocation", "name"}}
            if result:
                return result
    return None


def event_for(value: _StateBindingValue, ids: Mapping[str, Event]) -> Event | None:
    """Resolve an actual control edge, never by guessing an Event name."""
    if isinstance(value, Event):
        return value
    if isinstance(value, str) and value in ids:
        return ids[value]
    return None


def mandatory_edges(access: StateAccess, ids: Mapping[str, Event],
                    memory: Mapping[str, _StateBindingValue],
                    ) -> tuple[Event, ...]:
    """Source-ready + destination-grant + decision edges for one access.

    Actual Event/string bindings from the producer are used first. A missing
    binding contributes no fabricated edge; the corresponding producer
    completion is used only when the producer is an actual submitted
    occurrence. All returned edges are a union, never a single global barrier.
    """
    edges = []
    for key in ("source_ready", "grant_ready", "decision_event"):
        value = memory.get(key)
        edge = event_for(value, ids)
        if edge is not None:
            edges.append(edge)
    if access.source:
        source = event_for(access.source, ids)
        if source is not None:
            edges.append(source)
    if access.grant:
        grant = event_for(access.grant, ids)
        if grant is not None:
            edges.append(grant)
    if access.decision:
        decision = event_for(access.decision, ids)
        if decision is not None:
            edges.append(decision)
    if not access.source and not memory.get("source_ready"):
        producer = event_for(access.producer, ids)
        if producer is not None:
            edges.append(producer)
    return tuple({edge: None for edge in edges})


_TRANSPORT_OBLIGATION_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul",
    "mc2_transport", "mc2_protocol",
})


def _stars_controller_id(spec: StarsSpec, replica: int, stage: int, die: Device) -> str:
    scope = spec.queue_scope or "die"
    if scope == "die":
        return f"die{int(die.rank)}"
    if scope == "package":
        return f"n{die.node}:pkg{die.package}"
    if scope == "node":
        return f"n{die.node}"
    if scope == "replica":
        return f"r{int(replica)}"
    return f"r{int(replica)}:s{int(stage)}"


def build_stars_queues(
    stage_profiles: Mapping[_StageKey, StageProfile], namespace: str, *, include_submission: bool = False,
) -> dict[tuple[int, int], tuple[tuple[int, StarsDescriptorQueue], ...]]:
    """Build per-die STARS queues for every active ``StarsSpec``.

    Instantiates active queues across every participating die even when
    ``issue_interval_us == 0`` (e.g. finite ``queue_depth`` or calibrated
    evidence), sharing controllers strictly across dies in the same
    ``queue_scope``.
    """
    by_controller: dict[str, StarsDescriptorQueue] = {}
    stage_queues: dict[tuple[int, int], tuple[tuple[int, StarsDescriptorQueue], ...]] = {}
    for key, profile in stage_profiles.items():
        datapath: DatapathCapabilitySpec | None = profile.datapath
        if datapath is None:
            continue
        stars = datapath.stars_spec
        if not stars.present:
            continue
        spec = stars.value
        if _stars_is_noop_placeholder(spec):
            envelope: DispatchEnvelopeSpec | None = profile.dispatch_envelope
            if not include_submission or envelope is None:
                continue
            spec = _calibrated_stars_spec(spec, envelope)
        replica, stage = key
        entries: list[tuple[int, StarsDescriptorQueue]] = []
        dies: tuple[Device, ...] = profile.dies
        for die in dies:
            die_rank = int(die.rank)
            ctrl = _stars_controller_id(spec, replica, stage, die)
            queue = by_controller.get(ctrl)
            if queue is None:
                queue = StarsDescriptorQueue(
                    spec, die_id=die_rank, namespace=namespace, controller_id=ctrl,
                )
                by_controller[ctrl] = queue
            entries.append((die_rank, queue))
        stage_queues[key] = tuple(entries)
    return stage_queues


def build_stars_summary(execution: DeclaredGraphReplay) -> JsonObject:
    """Assemble per-stage and per-die STARS descriptor summaries."""
    out: JsonObject = {}
    for (replica, stage), entries in sorted(execution.stars_queues.items()):
        dies_out: JsonObject = {
            f"d{die_rank}": {**q.summary()}
            for die_rank, q in entries if q.descriptor_count > 0
        }
        if dies_out:
            seen_q: dict[int, dict[str, int | str]] = {}
            for _die_rank, q in entries:
                if q.descriptor_count > 0 and id(q) not in seen_q:
                    seen_q[id(q)] = q.summary()
            primary = next(iter(seen_q.values()))
            out[f"r{replica}:s{stage}"] = {
                **primary,
                "descriptor_count": sum(int(s["descriptor_count"]) for s in seen_q.values()),
                "total_descriptor_ns": sum(int(s["descriptor_union_ns"]) for s in seen_q.values()),
                "die_count": len(dies_out),
                "dies": dies_out,
            }
    return out


def _has_mixed_none_capture(work: IterationWork, physical_ops: Sequence[OpSpec]) -> bool:
    """Return True when a ``scope == "none"`` step carries captured region ops."""
    if work.recipe != "declared_graph":
        return any(item.capture_replay.graph_captured.value_or(False) for item in physical_ops)
    return any(
        item.capture_replay.graph_replay_scope.text_or("") == "none"
        and item.capture_replay.graph_captured.value_or(False)
        for item in physical_ops
    )


def _collective_comm_groups(execution: DeclaredGraphReplay, op: OpSpec, replica: int) -> tuple[tuple[int, ...], ...]:
    """Resolve an op's actual communicator rank group(s) on ``replica``."""
    from .frontend.ports import resolve_transport_rank_groups

    return resolve_transport_rank_groups(execution.topology, op, replica)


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
        if call.get("call_id") != call_id:
            raise ModelingError(f"collective_readiness_call_id_mismatch:{call_id}:{rank}")
        operation = call.get("operation") or {}
        if not isinstance(operation, Mapping):
            raise ModelingError(f"collective_readiness_operation_invalid:{rank}")
        name = communicator or operation.get("communicator") or operation.get("group_name")
        if name is not None and not isinstance(name, str):
            raise ModelingError(f"collective_readiness_communicator_invalid:{rank}")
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


def observe_collective_readiness(execution: DeclaredGraphReplay, op: OpSpec, replica: int, ready: Event) -> None:
    """Record pipeline readiness observations for a local collective op."""
    from .collectives.readiness import bind_pipeline_ready

    transport = op.execution.transport.value_or(TransportExecutionDeclaration())
    collective = transport.collective.value_or(CollectiveExecutionDeclaration())
    report = execution.readiness_report
    if not isinstance(report, dict):
        raise TypeError("graph_collective_readiness_report_invalid")
    try:
        call_id = collective.collective_call_id.value_or("")
        connection_id = collective.collective_connection_id.value if collective.collective_connection_id.present else None
        ordinal = collective.collective_call_ordinal.value if collective.collective_call_ordinal.present else None
        communicator = collective.collective_communicator.value.value if collective.collective_communicator.present else None
        targets = _select_readiness_groups(
            report, _collective_comm_groups(execution, op, replica),
            call_id=call_id, connection_id=connection_id,
            ordinal=ordinal, communicator=communicator,
        )
    except ModelingError as exc:
        execution.readiness_unresolved.append({
            "op_id": op.op_id, "replica": replica, "stage": op.stage, "reason": str(exc),
        })
    else:
        for grp, expected_group_size, grp_comm in targets:
            ready_by_rank = {rank: ready for rank in grp}
            expected_collective, expected_bytes, expected_dtype = _collective_native_basis(op, expected_group_size)
            try:
                if expected_dtype is not None and not isinstance(expected_dtype, str):
                    raise ModelingError("collective_readiness_dtype_invalid")
                readiness_context = bind_pipeline_ready(
                    report, ready_by_rank,
                    expected_collective=expected_collective,
                    expected_bytes=(int(expected_bytes)
                                    if expected_bytes is not None
                                    and expected_bytes.denominator == 1 else None),
                    expected_dtype=expected_dtype,
                    expected_group_size=expected_group_size,
                    connection_id=connection_id,
                    ordinal=ordinal,
                    call_id=call_id,
                    communicator=grp_comm)
            except ModelingError as exc:
                execution.readiness_unresolved.append({
                    "op_id": op.op_id, "replica": replica, "stage": op.stage, "reason": str(exc),
                })
            else:
                execution.readiness_observations.append({
                    "op_id": op.op_id, "replica": replica,
                    "ready_by_rank": tuple(sorted(ready_by_rank)),
                    "context": readiness_context,
                })


class _LayerOffload(Protocol):
    def __call__(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, stage: int, layer: int,
        work: IterationWork, input_ready: Event, consumer_deps: tuple[Event, ...],
        layer_entries: Mapping[int, Event], /, *, prev_kv_done: Event | None,
        state_accesses: tuple[StateAccess, ...], source_ready: Event | None,
    ) -> tuple[Event, ...]: ...


class _DraftWriteback(Protocol):
    def __call__(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, stage: int,
        work: IterationWork, producer_done: Event, /, *, state_accesses: tuple[StateAccess, ...],
    ) -> tuple[Event, ...]: ...


class _IterationOffload(Protocol):
    def __call__(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, work: IterationWork,
        input_ready: Event, physical_ops: tuple[OpSpec, ...], ids: Mapping[str, Event], /, *,
        scheduled_layers: set[tuple[int, int]], state_accesses: tuple[StateAccess, ...],
        scheduled_accesses: None,
    ) -> tuple[Event, ...]: ...


def schedule_op_offload_reads(
    execution: DeclaredGraphReplay, op: OpSpec, work: IterationWork, replica: int,
    prefix: str, name: str, input_ready: Event, deps: list[Event], ids: Mapping[str, Event],
    layer_entries: Mapping[int, Event], expert_layer_events: dict[_StageKey, Event | None],
    last_expert_done: Mapping[int, Event], kv_layer_events: _StageEvents,
    last_kv_done: Mapping[int, Event], state_accesses: _StateAccessRows | None,
    all_bound_accesses: list[_BoundStateAccess],
) -> tuple[_BoundStateAccess, ...]:
    """Bind expert and KV read offloads before an operator starts."""
    policy = execution.offload_policy
    if policy is not None and policy.expert_ddr_ratio > 0.0:
        from .offload import is_routed_expert_entry_op, schedule_expert_layer_offload
        if is_routed_expert_entry_op(op):
            exp_key = (op.stage, op.layer)
            if exp_key not in expert_layer_events:
                expert_ready: Event | None = schedule_expert_layer_offload(
                    execution, prefix, replica, op.stage, op.layer, work.valid_tokens,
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
                for edge in mandatory_edges(bound.access, ids, {field.name: field.value for field in bound.memory})
            })
            mandatory = (execution.engine.boundary(
                f"{name}:access_ready:{reader}", after=edges)
                if edges else None)
            copy_events = layer_offload(
                execution, prefix, replica, op.stage, op.layer, work,
                input_ready, tuple(deps), layer_entries,
                prev_kv_done=last_kv_done.get(op.stage),
                state_accesses=accesses, source_ready=mandatory)
            if copy_events:
                deps.extend(copy_events)
                kv_layer_events.setdefault((op.stage, op.layer), []).extend(copy_events)
    return bound_accesses


def schedule_op_offload_writes(
    execution: DeclaredGraphReplay, op: OpSpec, work: IterationWork, replica: int,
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
        if is_routed_expert_entry_op(op) or op.recipe in {"grouped_down", "balanced_grouped_down"}:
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
                execution, prefix, replica, op.stage, op.layer, work, complete,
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
    execution: DeclaredGraphReplay, work: IterationWork, replica: int, prefix: str,
    input_ready: Event, physical_ops: Sequence[OpSpec], ids: Mapping[str, Event],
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
    execution: DeclaredGraphReplay, work: IterationWork, replica: int, release_ms: float, *,
    prefix: str, scope: str, input_ready: Event, physical_ops: Sequence[OpSpec],
    ids: Mapping[str, Event], declared_commits: Mapping[str, Event],
    host_submits: Sequence[tuple[int, int, Event]], kv_layer_events: _StageEvents,
    forward_starts: Sequence[Event], dispatch_intervals: list[DispatchInterval],
    kv_writeback_events: Sequence[Event], emitted_tokens: Mapping[str, int] | None,
) -> ScheduledIteration:
    """Emit device completion, offload release, serving output, and step summary."""
    engine = execution.engine
    owner = f"replica:{replica}"
    offload_tails = (
        tuple(ev for evs in kv_layer_events.values() for ev in evs)
        + tuple(kv_writeback_events))
    device_complete = engine.submit(
        prefix + ":device_complete", owner=owner,
        after=(tuple(ids[op.op_id] for op in physical_ops)
               + offload_tails) or (input_ready,))
    from .offload import release_offload_access
    def release(_event: Event) -> None:
        release_offload_access(execution, work)

    offload_release = engine.submit(
        prefix + ":offload_release",
        after=(device_complete, *offload_tails),
        owner=owner, native_hook=True,
        on_complete=release)
    completion = engine.submit(
        prefix + ":complete", after=(device_complete,),
        latency=execution.submission.completion_ms if execution.include_submission else 0,
        owner=owner)
    dispatch_intervals.append(DispatchInterval("host", completion))
    fallback_commits = {
        view.request_id: completion for view in work.plan.requests
        if view.request_id not in declared_commits}
    commits = {**fallback_commits, **declared_commits}
    emitted: Mapping[str, int] = emitted_tokens if emitted_tokens is not None else {
        view.request_id: int(view.draft_advanced_tokens or 1)
        for view in work.plan.requests if view.samples}
    serving_io = execution.serving_io
    recorder = (serving_io if isinstance(serving_io, ServingIO) and serving_io.enabled
                and emitted and "d2h" in execution.case.runtime.serving_io else None)
    recording = recorder.record_events if recorder is not None else False
    if recorder is not None:
        recorder.record_events = True
    try:
        host_results, clients, host_complete = serving_io.output(
            execution, prefix, replica, work, commits, completion, emitted)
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
        completion = engine.submit(
            prefix + ":step_ready", after=(completion, host_complete),
            owner=owner)
    step = ScheduledIteration(
        replica, work.plan.iteration, completion, release_ms,
        work.mode, work.valid_tokens, work.padded_tokens,
        work.graph_bucket, scope, len(physical_ops), commits,
        device_complete, host_results, clients,
        work.implementation_selections,
        tuple({entry: None for entry in host_submits}),
        dict(declared_commits), dict(fallback_commits),
        Slot.of(offload_release), tuple(forward_starts), tuple(dispatch_intervals))
    def record_step(_event: Event) -> None:
        execution.step_summary.record(step)

    engine.submit(prefix + ":step_metrics", after=(completion,),
                  on_complete=record_step,
                  native_hook=True)
    return step


def _stage_submission_entry(execution: DeclaredGraphReplay, stage_key: tuple[int, int]) -> JsonObject:
    replica, stage = stage_key
    envelope: DispatchEnvelopeSpec | None = execution.stage_profiles[stage_key].dispatch_envelope
    eff_launch = execution._stage_launch_ms(stage_key, captured=False)
    if execution.submission.kernel_launch_ms.present:
        kernel_param = f"{execution.submission_source}.kernel_launch_ms"
    elif envelope is not None and envelope.host_submit_ms:
        kernel_param = "primitive_table.P15_rts_stars.host_submit_ns"
    else:
        kernel_param = "machine.device.launch_us"
    replay_param = (
        f"{execution.submission_source}.graph_replay_ms"
        if execution.submission.graph_replay_ms.present
        else "primitive_table.P15_rts_stars.npugraph_issue_ns"
        if envelope is not None and envelope.npugraph_issue_ms
        else "kernel_launch_parameter"
    )
    return {
        "replica": replica,
        "stage": stage,
        "kernel_launch_ms": eff_launch,
        "graph_replay_ms": execution._stage_launch_ms(stage_key, captured=True),
        "kernel_parameter": kernel_param,
        "replay_parameter": replay_param,
    }


def build_submission_summary(execution: DeclaredGraphReplay, *, isolated: bool = False) -> JsonObject:
    """Assemble the host submission summary block."""
    return {
        "included": execution.include_submission,
        **execution.submission_counts,
        "host_service_ms": sum(
            execution.engine.serviced.get(names["host"], 0)
            for names in execution.stage_names.values()),
        "stages": [] if isolated else [
            _stage_submission_entry(execution, stage_key)
            for stage_key in execution.stage_dies
        ],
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


def _submit_eager_counts_allgather(
    execution: DeclaredGraphReplay, op: OpSpec, replica: int, stage_dies: Sequence[Device], *,
    num_experts: int, dtype_bytes: int, name: str, deps: Sequence[Event],
    ids: Mapping[str, Event], owner: str,
) -> tuple[Event, dict[int, Event], str]:
    """Validate every counts AllGather group before emitting any split tasks."""
    from .collectives.protocol import lower_collective, submit_lowered_collective

    topology, engine = execution.topology, execution.engine
    stage_ranks = tuple(int(die.rank) for die in stage_dies)
    layer_prefix, _, _ = str(op.op_id).rpartition(".")
    histogram = ids.get(f"{layer_prefix}.moe_histogram_gather")
    pending: list[_PendingCountsAllGather] = []
    if histogram is None:
        groups = topology.groups("ep", replica, op.stage, sharding=op.sharding)
        for group in groups:
            local_ranks = tuple(rank for rank in stage_ranks if rank in group)
            if not local_ranks or len(group) <= 1:
                continue
            occ_key = (replica, group, op.op_id, op.stage)
            occ = execution._eager_split_counts_occ.get(occ_key, 0)
            shared_key = (group, op.op_id, op.stage, occ)
            entry = execution._eager_split_counts_ag.get(shared_key)
            lowered = None
            if entry is None:
                try:
                    lowered = lower_collective(
                        "allgather", group, topology, float(num_experts * dtype_bytes),
                        communicator_id=f"{name}:counts_ag:g{group[0]}",
                    )
                except ModelingError as exc:
                    raise ModelingError(f"eager_split_counts_group_failed:{op.op_id}:{group}:{exc}") from exc
                demands = {resource: transfer.wire_bytes for phase in lowered.phases
                           for transfer in phase.transfers for resource in transfer.resources}
                bind_route: Callable[[OpSpec, Mapping[str, float]], dict[str, float]] = execution._bind_route_resources
                bind_route(op, demands)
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
            cross_replica = len(local_ranks) != len(group)
            collectives: dict[str, list[CollectiveParticipant]] | None = execution._collectives
            needs_peer_ready = cross_replica and collectives is not None and not dedup_replicas
            futures: dict[int, Event] | None = (
                {rank: engine.future(f"{name}:eager_split:counts_ag_ready:d{rank}") for rank in group}
                if needs_peer_ready else None
            )
            group_inputs = futures if futures is not None else {rank: hist_entry for rank in group}
            done_map: Mapping[int, Event] = submit_lowered_collective(
                engine, f"{name}:eager_split:counts_ag:g{group[0]}", lowered,
                group_inputs, owner=owner,
            )
            execution._eager_split_counts_ag[shared_key] = (futures, done_map)
            if futures is not None:
                _bind_eager_ag_ready(engine, hist_entry, futures, local_ranks)
            target_ranks = group if dedup_replicas else local_ranks
            ag_by_rank.update((rank, done_map[rank]) for rank in target_ranks)
        else:
            futures, done_map = entry
            if futures is not None:
                _bind_eager_ag_ready(engine, hist_entry, futures, local_ranks)
                ag_by_rank.update((rank, done_map[rank]) for rank in local_ranks)
            else:
                for rank in local_ranks:
                    ag_by_rank[rank] = engine.submit(
                        f"{name}:eager_split:counts_ag_join:d{rank}",
                        after=(hist_entry, done_map[rank]), owner=owner,
                    )
    return barrier_entry, ag_by_rank, "lowered_collective"


def schedule_eager_moe_split_barrier(
    execution: DeclaredGraphReplay, op: OpSpec, replica: int, scope: str,
    name: str, deps: list[Event], ids: Mapping[str, Event], dispatch_intervals: list[DispatchInterval],
) -> Event | None:
    """Wire ``EagerSplitBarrier`` into host+device Prefill Eager MoE dispatch."""
    if (not execution.include_submission
            or scope != "none"
            or op.recipe not in EAGER_MOE_DISPATCH_RECIPES
            or op.phase.strip().lower() != "prefill"):
        return None
    transport = op.execution.transport.value_or(TransportExecutionDeclaration())
    collective = transport.collective.value_or(CollectiveExecutionDeclaration())
    ep_size = op.sharding.ep.value_or(execution.case.runtime.parallel.ep or 1)
    if ep_size <= 1:
        return None
    machine = execution.case.machine
    if not machine.host_solo_bw_gbps("d2h").present:
        return None
    stage_dies = execution.stage_dies.get((replica, op.stage), ())
    if not stage_dies:
        return None
    model = execution.case.model
    declared_experts = op.execution.moe.num_experts.value_or(0)
    num_experts = declared_experts or (model.num_experts if model else 0) or ep_size
    num_local_experts = max(1, num_experts // ep_size)
    dtype_bytes = collective.split_dtype_bytes.value_or(DEFAULT_SPLIT_DTYPE_BYTES)
    spec = SplitBarrierSpec(
        ep_size=ep_size,
        num_local_experts=num_local_experts,
        split_dtype_bytes=dtype_bytes,
        pinned=collective.split_pinned.value_or(True),
        non_blocking=collective.split_non_blocking.value_or(True),
    )
    engine = execution.engine
    owner = f"replica:{replica}"
    barrier_entry, ag_by_rank, ag_mode = _submit_eager_counts_allgather(
        execution, op, replica, stage_dies,
        num_experts=num_experts, dtype_bytes=dtype_bytes,
        name=name, deps=deps, ids=ids, owner=owner,
    )
    indep_events = (
        tuple(ev for op_id, ev in ids.items() if op_id not in op.deps)
        if spec.requires_explicit_device_sync
        else ()
    )
    dedup_reps = execution._symmetric_dedup_replicas
    target_replicas = dedup_reps if (dedup_reps and replica in dedup_reps) else (replica,)
    for rep_i in target_replicas:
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
                engine,
                machine,
                die,
                spec,
                barrier_entry,
                name=f"{rep_name}:eager_split:d{die_rank}",
                namespace=execution.namespace,
                allgather_event=Slot.of(ag_event) if ag_event is not None else EMPTY_SLOT,
                independent_device_events=indep_events if rep_i == replica else (),
                owner=rep_owner,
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
        total_in = sum(r.input_splits_bytes for r in results)
        total_out = sum(r.output_splits_bytes for r in results)
        execution.eager_split_barriers.append({
            "op_id": op.op_id,
            "replica": rep_i,
            "stage": op.stage,
            "ep_size": ep_size,
            "num_local_experts": num_local_experts,
            "participating_ranks": [int(d.rank) for d in rep_dies],
            "input_splits_bytes": results[0].input_splits_bytes,
            "output_splits_bytes": results[0].output_splits_bytes,
            "total_input_splits_bytes": total_in,
            "total_output_splits_bytes": total_out,
            "total_d2h_bytes": total_in + total_out,
            "counts_allgather_mode": ag_mode,
            "explicit_device_sync": any(r.explicit_device_sync.present for r in results),
            "d2h_resources": all_d2h_resources,
        })
    return barrier_entry


def _native_group_count(execution: DeclaredGraphReplay) -> int:
    return len(execution.native_group_launches)


def _graph_execution_summary(execution: DeclaredGraphReplay) -> _ExecutionSummary:
    """Project graph accounting and the Engine receipt."""
    native_groups: list[_NativeGroupSummary] = execution.native_group_summary()
    eng_summary: _ExecutionSummary = {**execution.engine.summary()}
    engine_serviced = execution.engine.serviced
    engine_busy = execution.engine.busy_ms
    serviced: dict[str, float] = {
        k: v for k, v in engine_serviced.items()
        if (not execution.stream_quota_by_res or "stream_quota@" not in k)
        and not ("host_rc:" in k and v == 0)
        and not ("stars:" in k and v == 0)
    }
    busy_ms: dict[str, float] = {
        k: v for k, v in engine_busy.items()
        if (not execution.stream_quota_by_res or "stream_quota@" not in k)
        and not ("host_rc:" in k and v == 0)
        and not ("stars:" in k and v == 0)
    }
    if (len(serviced) != len(engine_serviced)
            or len(busy_ms) != len(engine_busy)):
        eng_summary = {
            **eng_summary,
            "serviced": serviced,
            "resource_busy_ms": busy_ms,
        }
    stars = execution.stars_summary()
    raw_transport_obs = execution._transport_obligations
    published_transport_obs: JsonObject = {}
    if raw_transport_obs:
        from .collectives.band_plan import (
            EVALUATED_TRANSPORT_RECEIPT_SCHEMA,
            publish_evaluated_transport_receipt,
        )
        for (rep, oid), rec in sorted(raw_transport_obs.items()):
            existing_receipt = rec.get("receipt") if isinstance(rec, Mapping) else None
            if (
                isinstance(existing_receipt, Mapping)
                and existing_receipt.get("schema") == EVALUATED_TRANSPORT_RECEIPT_SCHEMA
            ):
                published_transport_obs[f"r{rep}:{oid}"] = project_json(existing_receipt)
            else:
                published_transport_obs[f"r{rep}:{oid}"] = project_json(
                    publish_evaluated_transport_receipt(rec, op_id=str(oid), replica=int(rep)),
                )
    serving_io: _WireRecord = execution.serving_io.summary()
    step_summary: _WireRecord = execution.step_summary.to_dict()
    stats = execution.joint_collective_stats
    joint_native = execution.cost.joint_native
    return {
        **eng_summary, "work": dict(execution.work),
        **({"work_basis": "logical_and_analytical_reference; executed_service_is_in_serviced"}
           if joint_native else {}),
        "recipes": dict(execution.recipes_used),
        "submission": execution.submission_summary(),
        **({"stars": stars} if stars else {}),
        **({"eager_split_barriers": list(execution.eager_split_barriers)}
           if execution.eager_split_barriers else {}),
        "serving_io": serving_io,
        "step_summary": step_summary,
        "rank_model": "representative_local_shard_per_stage",
        **({"native_group_count": _native_group_count(execution),
            "native_groups": native_groups} if native_groups else {}),
        **({"collective_readiness_observations": list(execution.readiness_observations),
            "collective_readiness_unresolved": list(execution.readiness_unresolved)}
           if (execution.readiness_observations or execution.readiness_unresolved) else {}),
        **({"joint_collective_observations": list(
                execution._joint_collective_trace.values()),
            "joint_collective_stats": {
                "observations": stats["observations"], "retained": stats["retained"],
                "max_ready_spread_ms": stats["max_ready_spread_ms"],
                "max_rendezvous_delay_ms": stats["max_rendezvous_delay_ms"],
                "critical_rank": stats["critical_rank"],
            }}
           if (execution._joint_collective_trace is not None
               and stats is not None and stats["observations"]) else {}),
        **({"transport_obligations": published_transport_obs}
           if published_transport_obs else {}),
    }


@runtime_checkable
class _CollectiveRecipe(Protocol):
    @property
    def algorithm(self) -> str: ...


def _graph_submission_order(
    ops: tuple[OpSpec, ...], external_inputs: Mapping[str, Event],
) -> tuple[OpSpec, ...]:
    """Order explicit dependencies while preserving each stage stream's sequence."""
    by_id = {op.op_id: op for op in ops}
    if len(by_id) != len(ops):
        raise ModelingError("execution_duplicate_operator_id")
    seen = set(external_inputs)
    for op in ops:
        if not seen.issuperset(op.deps):
            break
        seen.add(op.op_id)
    else:
        return ops

    dependencies: dict[str, tuple[str, ...]] = {}
    streams: dict[tuple[int, str], str] = {}
    for op in ops:
        missing = set(op.deps).difference(by_id, external_inputs)
        if missing:
            raise ModelingError(f"execution_dependency_missing:{op.op_id}:{sorted(missing)}")
        stream = op.stage, op.stream or "main"
        previous = streams.get(stream)
        edges = tuple(dep for dep in op.deps if dep in by_id)
        dependencies[op.op_id] = edges if previous is None else (*edges, previous)
        streams[stream] = op.op_id
    try:
        return tuple(by_id[name] for name in TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ModelingError("execution_dependency_cycle") from exc


def _engine_memory_bindings(rows: _MemoryBindingRows | None) -> _MemoryBindings:
    if rows is None:
        return {}
    if _valid_engine_memory_bindings(rows):
        return rows
    raise TypeError("graph_memory_bindings_invalid")


def _valid_engine_memory_bindings(rows: _MemoryBindingRows) -> TypeGuard[_MemoryBindings]:
    return all(isinstance(value, (int, float, str, tuple, list, dict, Event))
               or value is JsonNull.NULL for row in rows.values() for value in row.values())


def _context_op(context: RecipeContext) -> OpSpec:
    op = context.op
    if not isinstance(op, OpSpec):
        raise TypeError("graph_recipe_context_op_invalid")
    return op


class _ServingIO(Protocol):
    enabled: bool
    client_delivery_ms: float | None
    client_tails: dict[str, Event]

    def resources(self) -> Sequence[Resource]: ...

    def input(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, schedule: Event, work: IterationWork,
    ) -> tuple[Event, Event]: ...

    def output(
        self, execution: DeclaredGraphReplay, prefix: str, replica: int, work: IterationWork,
        commits: Mapping[str, Event], body_complete: Event, emitted: Mapping[str, int],
    ) -> tuple[dict[str, Event], dict[str, Event], Event]: ...

    def summary(self) -> _WireRecord: ...


class _StepSummary(Protocol):
    def record(self, step: ScheduledIteration) -> None: ...

    def to_dict(self) -> _WireRecord: ...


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
        on_operator: _OperatorObserver | None = None, include_serving_io: bool = False,
        client_tails: dict[str, Event] | None = None, memory_policy: MemoryPolicy | None = None,
        memory: Memory | None = None,
    ) -> None:
        from .graph import normalise
        from .offload import offload_resources, resolve_case_offload_policy

        if engine is None and memory is not None and isinstance(memory.runtime_state, Engine):
            engine = memory.runtime_state
        super().__init__(
            case, cost, bindings=bindings, recipes=recipes, ledger=ledger,
            evaluation=evaluation, namespace=namespace, engine=engine,
            trace_limit=trace_limit, stream_plans=stream_plans,
            accel_eager_attach=accel_eager_attach,
        )
        self.submission = submission or submission_policy_for(case.runtime.submission)
        self.submission_source = "api.submission" if submission is not None else "runtime.submission"
        self.include_submission = include_submission
        self.on_operator = on_operator
        io_declaration: JsonObject = case.runtime.serving_io if include_serving_io else {}
        make_serving_io: Callable[[JsonObject, str, int, dict[str, Event] | None], _ServingIO] = ServingIO
        self.serving_io = make_serving_io(
            io_declaration,
            namespace, case.runtime.parallel.dp, client_tails,
        )
        self.offload_policy = resolve_case_offload_policy(case, memory_policy)
        self._offload_memory = None
        self.memory: Memory | None = None
        if memory is not None and self.bind_memory(memory) is None:
            raise ModelingError("execution_memory_ledger_conflict")
        io_resources: Sequence[Resource] = self.serving_io.resources()
        offload: Sequence[Resource] = offload_resources(
            self.offload_policy, namespace, case.runtime.parallel.dp, case.runtime.parallel.pp)
        self.engine.extend((
            *io_resources, *offload,
            *(Resource(f"{namespace}scheduler@r{replica}", 1, "ms", "fifo")
              for replica in sorted({rep for rep, _ in self.stage_profiles})),
        ))
        self.engine.ensure_state_ledger()
        self.prepared: dict[int, Event] = {}
        self.schedules: dict[int, Event] = {}
        self.step_summary: _StepSummary = StepSummary()
        self.streams: dict[tuple[int, int, str], Event] = {}
        self.hosts: dict[_StageKey, Event] = {}
        self.submission_counts = {"eager_invocations": 0, "graph_replays": 0}
        self._eager_split_counts_ag: dict[_CountsAllGatherKey, _CountsAllGatherResult] = {}
        self._eager_split_counts_occ: dict[_CountsAllGatherOccurrence, int] = {}
        self._dedup_cohorts: list[DedupCohort] = []
        self.prepared_ops: dict[tuple[int, str], OpSpec] = {}
        self._op_accounting: dict[tuple[int, str], tuple[str, float, float, float, float]] = {}
        self._transport_obligations: dict[tuple[int, str], DirectedTransportProjection] = {}
        self._collective_participant_cache: _ParticipantCache = {}
        self._preexpanded_graph_work = False
        self._t15_submit_index = 0
        self.work = dict.fromkeys(("flops", "vector_ops", "hbm_bytes", "link_bytes"), 0.0)
        self.recipes_used: dict[str, int] = {}
        entries = case.runtime.metadata
        readiness = declared_field(entries, "collective_readiness")
        report = readiness.value_or(JsonNull.NULL)
        self.readiness_report: JsonObject | None = None
        if isinstance(report, dict):
            self.readiness_report = report
        elif report is not JsonNull.NULL:
            raise TypeError("graph_collective_readiness_report_invalid")
        self.readiness_observations: list[_ReadinessObservation] = []
        self.readiness_unresolved: list[_UnresolvedReadiness] = []
        self._joint_collective_limit = max(0, int(trace_limit))
        self._joint_collective_trace = {} if self._joint_collective_limit else None
        self.joint_collective_stats = (
            {"observations": 0, "retained": 0, "max_ready_spread_ms": 0.0,
             "max_rendezvous_delay_ms": 0.0, "critical_rank": None}
            if self._joint_collective_trace is not None else None
        )
        self._joint_collective_ordinals = {}
        profile = declared_field(entries, "collective_participant_profile")
        self.participant_profile = normalise(profile.value if profile.present else None)
        self._active_layout = ""
        self._priced_cube_service_ms: dict[tuple[int, str], float] | None = None
        self._symmetric_dedup_replicas: tuple[int, ...] = ()
        self.stars_queues = build_stars_queues(
            self.stage_profiles, namespace, include_submission=include_submission,
        )
        queues = {queue: None for entries in self.stars_queues.values() for _, queue in entries}
        for queue in queues:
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
        memory_bindings: _MemoryBindingRows | None = None,
    ) -> Event:
        """Lower at admission time so live allocation and residency bindings apply."""
        engine = self.engine
        entry = local_ready if local_ready is not None else ready
        completion = engine.future(name + ":program_complete")

        def admit(_event: Event) -> None:
            transport, key, compact, _ = self._program_inputs(
                context, recipe, engine, replica, _context_op(context), owner,
            )
            with engine.memory_scope(
                Slot.of(memory_ledger) if memory_ledger is not None else EMPTY_SLOT,
                replica=0 if replica is None else replica,
                stage=_context_op(context).stage,
                pools=("hbm",) if memory_pools is None else memory_pools,
                bindings=_engine_memory_bindings(memory_bindings),
            ):
                (program, mappings, services), _ = self._lower_operator_program(
                    context, recipe, engine, replica, name, key, compact,
                )
                record_mapping: Callable[[JsonObject], None] | None = context.record_mapping
                record_service = context.record_service
                if record_mapping is not None:
                    for record in mappings:
                        record_mapping(record)
                if record_service is not None:
                    for curve, basis, capacity_limited in services:
                        record_service(curve, basis, capacity_limited=capacity_limited)
                self._record_single_native(context, program, replica, name, transport=transport)
                resource_names = self._native_resource_names(context, program)
                finished = self._start_engine_program(
                    program, engine, name, entry, owner,
                    local_ready=local_ready, peer_ready=peer_ready, rank_index=rank_index,
                    launch=launch, source_send=source_send, send_placeholders=send_placeholders,
                    resource_names=resource_names, transport=transport,
                )
            def resolve_completion(_finished: Event) -> None:
                engine.resolve(completion)

            engine.on_complete(finished, resolve_completion, native_hook=True)

        engine.submit(name + ":begin", after=(entry,), owner=owner,
                      on_complete=admit, native_hook=True)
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

    def add_group(self, works: _ReplicaWorks, release_ms: float, **options: Unpack[_GroupOptions]) -> _ReplicaSteps:
        try:
            return super().add_group(works, release_ms, **options)
        finally:
            clear_cohort_bindings(self)

    def _add_symmetric_group(
        self, works: _ReplicaWorks, release_ms: float, *, external_inputs: _ReplicaInputs | None = None,
        requires_peer_collectives: bool = False,
    ) -> _ReplicaSteps:
        self._symmetric_dedup_replicas = tuple(sorted(int(r) for r in works))
        try:
            steps: _ReplicaSteps = super()._add_symmetric_group(
                works, release_ms, external_inputs=external_inputs,
                requires_peer_collectives=requires_peer_collectives,
            )
            return steps
        finally:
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
        engine = self.engine
        prefix = f"{self.namespace}r{replica}:{view.phase}:{plan.iteration}"
        start_ms = engine.now
        span_ns = origin.summary.step_span_ns
        sealed = origin.summary.obs_wall
        if sealed.present and sealed.value.wall_ns != span_ns:
            sealed = EMPTY_SLOT
        forward_ns = sealed.value.forward_ns if sealed.present else span_ns
        dies = [die for (owner, _), stage_dies in self.stage_dies.items()
                if owner == replica for die in stage_dies]
        if not dies or len({die.rank for die in dies}) != len(dies):
            raise ModelingError(f"pd_isolated_physical_dies_invalid:{replica}")
        ports: dict[str, Resource] = {}
        for die in dies:
            key = f"{self.namespace}die{die.rank}:device_commit"
            ports[key] = Resource(key, 1.0, "ms", "fifo")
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
        new_ports = tuple(port for key, port in ports.items() if key not in engine.resources)
        if new_ports:
            engine.extend(new_ports)
        scheduler_ms = self.submission.scheduler_ms if self.include_submission else 0.0
        completion_ms = self.submission.completion_ms if self.include_submission else 0.0
        scheduled = (engine.submit(prefix + ":schedule", latency=scheduler_ms, after=after),) if scheduler_ms else after
        before_ns = sealed.value.a_ns - sealed.value.s_ns if sealed.present else 0
        after_ns = sealed.value.w_ns - sealed.value.b_ns if sealed.present else 0
        forward_ready = (
            (engine.submit(prefix + ":origin_entry", after=scheduled, latency=before_ns / NS_PER_MS),)
            if before_ns else scheduled
        )
        forward = engine.submit(
            prefix + (":forward" if after_ns else ":device_commit"), after=forward_ready, work=work, coupled=True,
            metadata=TaskSubmissionFields({"boundary": f"isolated_{view.phase}_origin", "origin_sha256": origin.receipt_sha256}),
        )
        device_complete = (
            engine.submit(prefix + ":device_commit", after=(forward,), latency=after_ns / NS_PER_MS)
            if after_ns else forward
        )
        completion = (
            engine.submit(prefix + ":complete", after=(device_complete,), latency=completion_ms)
            if completion_ms else device_complete
        )
        commits = {view.request_id: device_complete}
        step = ScheduledIteration(
            replica, plan.iteration, completion, start_ms, view.phase, plan.valid_tokens,
            max(view.q_len, view.padded_q_len),
            EMPTY_SLOT, "none", len(origin.kernels), commits, device_complete, {}, {},
            declared_commits=commits,
            dispatch_intervals=(
                *(DispatchInterval("host", event) for event in scheduled if scheduler_ms),
                *((DispatchInterval("host", completion),) if completion_ms else ()),
            ),
            priced_forward=Slot.of((sealed.value, forward)) if sealed.present else EMPTY_SLOT,
        )
        def record_step(_event: Event) -> None:
            self.step_summary.record(step)

        engine.submit(prefix + ":step_metrics", after=(completion,),
                      on_complete=record_step, native_hook=True)
        return step

    def add(self, work: IterationWork, replica: int, release_ms: float, *,
            external_inputs: Mapping[str, Event] | None = None, emitted_tokens: Mapping[str, int] | None = None,
            memory_bindings: _MemoryBindingInput | None = None, state_accesses: _StateAccessRows | None = None) -> ScheduledIteration:
        """[Cohesive-Pipeline] Admit a declared iteration to the shared clock."""
        work = self._prepare_iteration_work(work, replica)
        engine = self.engine
        prefix = f"{self.namespace}r{replica}:i{work.plan.iteration}"
        ids: dict[str, Event] = dict(external_inputs or {})
        declared_commits: dict[str, Event] = {}
        host_submits: list[tuple[int, int, Event]] = []
        forward_starts: list[Event] = []
        dispatch_intervals: list[DispatchInterval] = []
        physical_ops = (work.ops if self._preexpanded_graph_work and work.recipe == "declared_graph"
                        else self.recipes.expand(work.ops))
        physical_ops = _graph_submission_order(physical_ops, ids)
        scope = work.replay_scope or ("full" if work.graph_bucket.present else "none")
        if self.include_submission and self.case.runtime.async_scheduling and replica in self.prepared:
            prepared_schedule = self.prepared.pop(replica)
            if (prepared_schedule.done and prepared_schedule.time is not None
                    and float(prepared_schedule.time) >= float(release_ms)):
                schedule = prepared_schedule
            else:
                schedule = engine.submit(
                    prefix + ":schedule_release",
                    after=(prepared_schedule,),
                    release=release_ms,
                    owner=f"replica:{replica}",
                )
        else:
            scheduler_ms = self.submission.scheduler_ms if self.include_submission else 0
            schedule = engine.submit(prefix + ":schedule", {f"{self.namespace}scheduler@r{replica}": scheduler_ms},
                                     release=release_ms, owner=f"replica:{replica}")
            dispatch_intervals.append(DispatchInterval("host", schedule))
        self.schedules[replica] = schedule
        prepared, input_ready = self.serving_io.input(self, prefix, replica, schedule, work)
        if prepared is not schedule:
            dispatch_intervals.append(DispatchInterval("host", prepared))
        from .program.kernel_groups import KernelGroups, declaration
        graph_launch: dict[tuple[int, CaptureSegmentKey | None], Event] = {}
        previous_submission: dict[int, bool] = {}
        mutable_layers: dict[tuple[int, CaptureSegmentKey | None], set[int]] = {}
        if self.include_submission:
            for op in physical_ops:
                capture = op.capture_replay
                if (capture.requires_mutable_task_update.value_or(False)
                        and capture.graph_captured.value_or(scope == "full")):
                    key = op.stage, op_capture_segment(op)
                    mutable_layers.setdefault(key, set()).add(op.layer)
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

        for op in physical_ops:
            original = op
            prepare: Callable[[OpSpec, int], tuple[OpSpec, Recipe]] = self.prepare
            op, recipe = prepare(op, replica)
            stage_key = replica, op.stage
            name = prefix + ":" + op.op_id
            names = self.stage_names[stage_key]
            deps = [input_ready, *(ids[key] for key in op.deps)]
            bound_accesses = schedule_op_offload_reads(
                self, op, work, replica, prefix, name, input_ready, deps, ids,
                layer_entries, expert_layer_events, last_expert_done,
                kv_layer_events, last_kv_done, state_accesses, all_bound_accesses)
            entry_deps: tuple[Event, ...] = kernel_groups.entry_dependencies(op, ids)
            deps.extend(entry_deps)
            stream_key = replica, op.stage, op.stream or "main"
            stream_tail: Event | None = kernel_groups.stream_tail(op, stream_key)
            if stream_tail is not None:
                deps.append(stream_tail)
            context = self._context(op, replica, scope, recipe=recipe)
            buffers: tuple[str, ...] = kernel_groups.buffer_scope(op)
            context = replace(context, group_buffers=buffers)
            owner = f"replica:{replica}"
            graph_captured = op.capture_replay.graph_captured
            segment = op_capture_segment(op)
            if scope == "full":
                captured = graph_captured.value_or(True)
                capture_key = (op.stage, segment)
            elif scope == "piecewise" or (
                scope == "none" and allow_mixed_none and graph_captured.present
            ):
                captured = graph_captured.value_or(False)
                capture_key = (op.stage, segment)
            else:
                captured = False
                capture_key = (op.stage, None)
            kernel_group = declaration(op)
            submit = (kernel_group.entry if kernel_group is not None else
                      bool(context.work or (isinstance(recipe, _CollectiveRecipe) and recipe.algorithm)))
            host_launch = None
            if submit and self.include_submission:
                replay_sync = captured and scope == "full" and requires_pre_replay_sync(
                    self.case.runtime, "aclgraph_full", draft=op.capture_replay.producer_scope == "draft",
                )
                host_launch = self._submit_eager_host_launch(
                    engine, stage_key, name, names, owner, prepared, deps,
                    captured, capture_key, graph_launch, host_submits, previous_submission,
                    len(mutable_layers.get(capture_key, ())), dispatch_intervals,
                    synchronizes_host=op.capture_replay.synchronizes_host or replay_sync)
                deps.append(host_launch)

            stars_issued = self._issue_eager_descriptors(
                engine, op, stage_key, owner, submit, captured, capture_key,
                host_launch, prepared, deps, step_replay_ids)
            dispatch_intervals.extend(
                DispatchInterval("stars", record.issue_done_event.value)
                for _, record, _ in stars_issued
            )

            barrier_entry = schedule_eager_moe_split_barrier(
                self, op, replica, scope, name, deps, ids, dispatch_intervals
            )
            ready = engine.submit(name + ":ready", after=tuple(deps) or (schedule,), owner=owner)
            cross_dp = len(collective_participant_replicas(
                self.topology, op, replica, cache=self._collective_participant_cache,
            )) > 1
            collectives: dict[str, list[CollectiveParticipant]] | None = self._collectives
            if (self.readiness_report
                    and op.family in {"collective", "allgather", "reduce_scatter",
                                      "allreduce", "transport"}
                    and op.link_bytes > 0
                    and _declared_group_axis(op) not in {"ep", "local_tp"}
                    and not (collectives is not None and cross_dp)):
                observe_collective_readiness(self, op, replica, ready)
            if op.layer >= 0 and op.layer not in layer_entries:
                layer_entries[op.layer] = ready
            phase_ready: Event = kernel_groups.phase_ready(op, ready, name)
            ready = phase_ready
            if submit:
                forward_starts.append(barrier_entry if barrier_entry is not None else ready)
            recipe_name = op.recipe or type(recipe).__name__
            self.recipes_used[recipe_name] = self.recipes_used.get(recipe_name, 0) + 1
            self._op_accounting[(int(replica), str(op.op_id))] = (
                recipe_name,
                float(op.flops),
                float(op.vector_ops),
                float(op.hbm_bytes),
                float(op.link_bytes),
            )
            self._record_transport_obligation(op, replica, context)
            if cross_dp and isinstance(recipe, _CollectiveRecipe) and recipe.algorithm and collectives is None:
                raise ModelingError("joint_collective_requires_complete_cohort")
            if collectives is not None and cross_dp:
                complete = engine.future(name + ":collective")
                grp_ranks = op.sharding.group_ranks
                coll_key = (
                    f"{op.op_id}@{','.join(map(str, grp_ranks))}"
                    if grp_ranks and _declared_group_axis(op) == "local_tp"
                    else op.op_id)
                collectives.setdefault(coll_key, []).append(CollectiveParticipant(
                    replica, ready, context, recipe, name, complete))
            else:
                physical_hbm = self.stage_pools.get(stage_key, {}).get("hbm", "hbm")
                complete = self._start_program(
                    context, recipe, name, ready, owner=owner, replica=replica,
                    memory_ledger=self.memory, memory_pools=(physical_hbm,),
                    memory_bindings=memory_bindings_for(op, memory_bindings))
            group_complete: Event = kernel_groups.finish(op, context, recipe, complete, stream_key)
            complete = group_complete
            if stars_issued:
                group = kernel_groups.group(op)
                physical_done = group.completion if group is not None else complete
                if physical_done is None:
                    raise ModelingError(f"graph_kernel_group_completion_missing:{op.op_id}")
                for s_queue, s_rec, s_alloc in stars_issued:
                    s_queue.bind_kernel_execution(
                        engine, s_rec, s_alloc,
                        kernel_start=ready, kernel_done=physical_done, owner=owner)
            ids[op.op_id] = complete
            schedule_op_offload_writes(
                self, op, work, replica, prefix, complete, bound_accesses,
                last_expert_done, last_kv_done, kv_writeback_events,
                owned_offload, last_draft_done, pending_draft)
            if self.on_operator is not None:
                op_start = barrier_entry if barrier_entry is not None else ready
                joint_service: Mapping[str, _WireValue] | None = context.joint_native_service
                self.on_operator(original, replica, "JointNativeService" if joint_service
                                 is not None else type(recipe).__name__, op_start, complete)
            if op.family == "token_commit":
                declared_commits.update((request, complete) for request in op.requests)
            self.work["flops"] += op.flops
            self.work["vector_ops"] += op.vector_ops
            self.work["hbm_bytes"] += op.hbm_bytes
            self.work["link_bytes"] += op.link_bytes

        schedule_step_offload_tails(
            self, work, replica, prefix, input_ready, physical_ops, ids,
            pending_draft, last_draft_done, all_bound_accesses, kv_layer_events,
            kv_writeback_layers, kv_writeback_events, owned_offload)
        return finalize_step(
            self, work, replica, release_ms, prefix=prefix, scope=scope,
            input_ready=input_ready, physical_ops=physical_ops, ids=ids,
            declared_commits=declared_commits, host_submits=host_submits,
            forward_starts=forward_starts, dispatch_intervals=dispatch_intervals,
            kv_layer_events=kv_layer_events,
            kv_writeback_events=kv_writeback_events,
            emitted_tokens=emitted_tokens)

    def _prepare_iteration_work(self, work: IterationWork, replica: int) -> IterationWork:
        no_reverse_ops_table = _NO_REV_OPS_CACHE.table()
        collectives: Mapping[str, Sequence[CollectiveParticipant]] | None = self._collectives
        no_reverse_ops: Mapping[int, tuple[OpSpec, ...]] = no_reverse_ops_table
        if collectives is None and no_reverse_ops.get(id(work.ops)) is not work.ops:
            has_rev = any(
                op.sharding.reverse_of_collective.present
                or op.sharding.reverse_of_collective_parts
                for op in work.ops
            )
            if has_rev:
                graphs: _Graphs = bind_cohort_traffic(self.case, {replica: work.ops})
                work = replace(work, ops=graphs[replica])
            else:
                mark_no_rev_collective(work.ops)
        work = self._lower_local_tp_work(work, replica)
        if work.recipe != "source" and work.plan.requests:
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
        self, engine: Engine, op: OpSpec, stage_key: _StageKey, owner: str, submit: bool,
        captured: bool, capture_key: _CaptureKey, host_launch: Event | None, prepared: Event,
        deps: list[Event], step_replay_ids: dict[_DescriptorReplayKey, int],
    ) -> list[tuple[StarsDescriptorQueue, StarsDescriptorRecord, Allocation]]:
        stage_stars = self.stars_queues.get(stage_key, ())
        stars_issued: list[tuple[StarsDescriptorQueue, StarsDescriptorRecord, Allocation]] = []
        if stage_stars and submit and not is_zero_kernel_view(op):
            replay_slot: _DescriptorReplayKey = (
                (stage_key, "graph", capture_key)
                if captured else (stage_key, "eager", op.op_id)
            )
            if replay_slot not in step_replay_ids:
                rep_id = self._stars_replay_seq.get(stage_key, 0)
                self._stars_replay_seq[stage_key] = rep_id + 1
                step_replay_ids[replay_slot] = rep_id
            self._stars_occ_seq += 1
            desc_ready = host_launch if host_launch is not None else prepared
            for die_rank, s_queue in stage_stars:
                stream = op.stream or "main"
                previous = self._stars_issue_frontiers.get(die_rank)
                die_ready = desc_ready
                if previous is not None and previous[0] != stream:
                    # A later stream cannot take the credit needed by an earlier
                    # descriptor in the same physical submission order.
                    die_ready = engine.submit(
                        f"{desc_ready.name}:stars_order:d{die_rank}:occ{self._stars_occ_seq}",
                        after=(desc_ready, previous[1]), owner=owner,
                    )
                s_rec, s_alloc = s_queue.issue_descriptor(
                    engine, replay=step_replay_ids[replay_slot],
                    stream=stream,
                    kernel_occurrence=self._stars_occ_seq,
                    descriptor_ready=die_ready, owner=owner, die=Slot.of(die_rank))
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

    def _record_transport_obligation(self, op: OpSpec, replica: int, context: RecipeContext) -> None:
        if op.family == "barrier" or not (
            op.link_bytes > 0.0 or op.family in _TRANSPORT_OBLIGATION_FAMILIES
        ):
            return
        from .collectives.band_plan import BandCollectivePlan
        from .frontend.ports import resolve_directed_transport_obligation

        binding = context.collective_plan
        plan = binding.plan if isinstance(binding, _CollectivePlanBinding) else None
        entry = resolve_directed_transport_obligation(
            op, topology=self.topology, replica=replica,
            bound_plan=plan if isinstance(plan, BandCollectivePlan) else None,
        )
        if entry is not None:
            self._transport_obligations[(replica, op.op_id)] = entry

    def transport_obligations(self) -> dict[tuple[int, str], DirectedTransportProjection]:
        """Return per-occurrence directed pair/port/die/switch transport obligations."""
        return dict(self._transport_obligations)

    def submission_summary(self, *, isolated: bool = False) -> JsonObject:
        return build_submission_summary(self, isolated=isolated)

    def stars_summary(self) -> JsonObject:
        """Return STARS descriptor/uncovered summaries per stage and die."""
        return build_stars_summary(self)

    def summary(self) -> _ExecutionSummary:
        return _graph_execution_summary(self)


def _submit_graph_steps(
    execution: DeclaredGraphReplay, works: _ReplicaWorks, groups: Sequence[tuple[int, ...]],
    input_ready_ms: float, inputs: _ReplicaInputs,
) -> _ReplicaSteps:
    steps: _ReplicaSteps = {}
    if len(works) > 1 and len(groups) > 1:
        from .runtime.dp_cohort_dedup import is_symmetric_dp_cohort
        if is_symmetric_dp_cohort(execution, works, external_inputs=inputs):
            steps.update(execution.add_group(works, input_ready_ms, external_inputs=inputs))
    if not steps:
        for group in groups:
            selected = {r: works[r] for r in group if r in works}
            if len(selected) > 1:
                steps.update(execution.add_group(selected, input_ready_ms, external_inputs=inputs))
            elif selected:
                r, work = next(iter(selected.items()))
                steps[r] = execution.add(work, r, input_ready_ms, external_inputs=inputs[r])
    return steps


def _run_graph(
    case: Case, ops: _GraphInput, graphs: _Graphs, scopes: Mapping[int, str],
    groups: Sequence[tuple[int, ...]], ctx: EvaluationContext, book: ExecutionProgramSelection,
    external: Mapping[str, float], input_ready_ms: float, *, include_submission: bool,
    trace_limit: int, fast_span_only: bool, stream_plans: _StreamPlans | None,
    request_views: _RequestViews | None, participant_cache: _ParticipantCache,
    padded_tokens: int, sequence_layout: str, timeline_replicas: frozenset[int] | None = None,
    compact: bool = False, isolated: bool = False, group_for: _ReplicaGroups | None = None,
    fast_observer: _OperatorObserver | None = None,
    l2_fingerprints: dict[str, str] | None = None,
    cohort_probe_order: _ProbeOrder = (),
    cohort_probe_sinks: Mapping[Hashable, frozenset[str]] | None = None,
    body_id_map: Mapping[str, Hashable] | None = None,
    layer_events_by_replica: _LayerEvents | None = None,
    non_body_by_replica: _NonBodyEvents | None = None,
    tracked_by_replica: _TrackedEvents | None = None,
    cohort_layer_deltas_out: _LayerDeltas | None = None,
) -> tuple[DeclaredGraphReplay, Engine, list[_GraphRecord], _ReplicaSteps,
           _StreamPlans | None, int, ExposedObserver]:
    from .runtime.exposed_observer import ExposedObserver

    records: list[_GraphRecord] = []
    streams: dict[tuple[int, int, str], str] = {}
    # Retain all executed replicas in internal records so asymmetric critical-path
    # attribution stays independent of display timeline_replicas; symmetric DP
    # cohorts still skip peer expansion for replicas outside the timeline filter.
    replica_observer = ExposedObserver()

    def observe(op: OpSpec, replica: int, program: str, ready: Event, complete: Event) -> None:
        key = _name(replica, op.op_id)
        stream = replica, op.stage, op.stream or "main"
        predecessors = [_name(replica, dep) for dep in op.deps]
        if stream in streams:
            predecessors.append(streams[stream])
        streams[stream] = key
        recipe = book.select(op)
        records.append({
            "id": key, "op": op, "replica": replica, "program": program,
            "predecessors": tuple({dep: None for dep in predecessors}),
            "ready": ready, "complete": complete,
            "collective_algorithm": recipe.algorithm if isinstance(recipe, _CollectiveRecipe) else None,
        })

    if stream_plans:
        from .streams import validate_stream_plan_ranks
        stream_plans = validate_stream_plan_ranks(
            stream_plans if isinstance(stream_plans, Mapping) else tuple(stream_plans), set(graphs))
    from .implementation_selection import graph_selections
    from .network.cost import CostLedger
    op_count = (sum(len(group) for group in ops.values())
                if isinstance(ops, Mapping) else len(ops))
    on_op: _OperatorObserver | None
    if fast_span_only:
        on_op = fast_observer
    elif fast_observer is not None:
        def on_op(op: OpSpec, replica: int, program: str, ready: Event, complete: Event) -> None:
            fast_observer(op, replica, program, ready, complete)
            observe(op, replica, program, ready, complete)
    else:
        on_op = observe
    probe_ctx_ref: _ProbeContext | None = None
    replica_snaps: _ReplicaSnapshots = {}
    global_snaps: _GlobalSnapshots = {}
    layer_ops_seen: dict[Hashable, list[_LayerOp]] = {}
    if cohort_probe_order and body_id_map is not None:
        on_op, probe_ctx_ref, replica_snaps, global_snaps, layer_ops_seen = _build_cohort_probe_observer(
            on_op, body_id_map, cohort_probe_order, cohort_probe_sinks=cohort_probe_sinks,
        )
    cost: CostModel = ctx.cost
    execution = DeclaredGraphReplay(case, cost, recipes=book, bindings=ctx.bindings,
                          ledger=CostLedger(), include_submission=include_submission,
                          on_operator=on_op, trace_limit=trace_limit, evaluation=ctx,
                          accel_eager_attach=op_count >= EAGER_GRAPH_MIN_OPS,
                          stream_plans=stream_plans)
    execution._compact_step = execution.engine._compact_step = True
    execution._collective_participant_cache = participant_cache
    execution._priced_cube_service_ms = {} if not fast_span_only else None
    execution._preexpanded_graph_work = True
    if len(graphs) > 1:
        execution.engine._limit_periodic_graph_snapshots = True
    views_source = request_views
    if isinstance(ops, _GraphMetadata):
        if views_source is None:
            views_source = ops.request_views
        padded_tokens = padded_tokens or ops.padded_tokens
        sequence_layout = sequence_layout or ops.sequence_layout
    eff_padded = int(padded_tokens or 0)
    execution._active_padded_tokens = eff_padded
    execution._active_layout = str(sequence_layout or "")
    engine = execution.engine
    if probe_ctx_ref is not None:
        probe_ctx_ref.execution, probe_ctx_ref.engine = execution, engine
    initial_snap = _capture_engine_snapshot(engine, execution) if cohort_probe_order else None
    if l2_fingerprints is not None:
        l2_fingerprints["before"] = _l2_residency_digest(engine)
    engine.now = input_ready_ms
    inputs: dict[int, dict[str, Event]] = {}
    works: dict[int, IterationWork] = {}
    for replica, items in graphs.items():
        dependencies = {dep for op in items for dep in op.deps} if external else ()
        inputs[replica] = {
            key: engine.submit(_name(replica, "input:" + key), release=max(value, input_ready_ms))
            for key, value in external.items() if key in dependencies
        }
        views = tuple(views_source.get(replica, ())) if isinstance(views_source, Mapping) else tuple(views_source or ())
        selections: tuple[JsonObject, ...] = tuple(
            {key: project_json(value) for key, value in selection.items()}
            for selection in graph_selections(items)
        )
        works[replica] = IterationWork(
            items, IterationPlan(views), case.runtime.parallel.pp,
            sum(v.logical_q_len for v in views), eff_padded or sum(v.q_len for v in views),
            Slot(), "graph", "declared_graph", replay_scope=scopes[replica],
            implementation_selections=selections,
        )
    steps = _submit_graph_steps(execution, works, groups, input_ready_ms, inputs)
    if probe_ctx_ref is not None:
        probe_ctx_ref.active = True
    unique_completions = tuple({step.completion: None for step in steps.values()})
    engine.advance(until=unique_completions, first=False)
    if l2_fingerprints is not None:
        l2_fingerprints["after"] = _l2_residency_digest(engine)
    skipped_occurrences = _finalize_run_graph_artifacts(
        execution, engine, records, graphs, fast_span_only=fast_span_only,
        timeline_replicas=(None if isolated else timeline_replicas),
        layer_events_by_replica=layer_events_by_replica,
        non_body_by_replica=non_body_by_replica,
        tracked_by_replica=tracked_by_replica,
        cohort_probe_order=cohort_probe_order, replica_snaps=replica_snaps,
        global_snaps=global_snaps, initial_snap=initial_snap,
        cohort_layer_deltas_out=cohort_layer_deltas_out,
        layer_ops_seen=layer_ops_seen,
    )
    return execution, engine, records, steps, stream_plans, skipped_occurrences, replica_observer


def _bind_collective_readiness(
    case: Case, records: Sequence[_GraphRecord], group_for: _ReplicaGroups,
    execution: DeclaredGraphReplay, replica_observer: ExposedObserver | None = None,
) -> _Joins:
    from .collectives.topology import Topology

    # Aggregate recipes retain their rendezvous. Causal transport plans retain
    # rank entry and round dependencies instead of one all-cohort ready gate.
    joins: _Joins = {}
    topology: Topology | None = execution.topology
    for record in records:
        op, r = record["op"], record["replica"]
        axis = _declared_group_axis(op)
        if not axis:
            continue
        if topology is None:
            topology = Topology(case.machine, case.runtime.parallel)
        participant_replicas = collective_participant_replicas(
            topology, op, r, cache=execution._collective_participant_cache)
        if len(participant_replicas) <= 1:
            continue
        grp = participant_replicas
        if axis == "local_tp":
            grp = op.sharding.group_ranks or grp
        joins.setdefault((grp, op.op_id), []).append(record)
    for join_key, participants in joins.items():
        if all(item["collective_algorithm"] for item in participants):
            for item in participants:
                item["joint_collective"] = True
            continue
        # A real native cohort owns its own launch-local readiness. Use the
        # actual launch record, not a family label: a plan that merely emits a
        # native-looking op is not evidence that peer work ran.
        if execution.native_group_launches.get(participants[0]["op"].op_id):
            for item in participants:
                item["native_local_ready"] = True
            continue
        dependencies = tuple({dep: None for item in participants for dep in item["predecessors"]})
        ready_ms = max(_event_ms(item["ready"].time) for item in participants)
        if replica_observer is not None:
            peer_ready = replica_observer.collective_peer_ready_ms(join_key)
            if peer_ready.present and peer_ready.value > ready_ms:
                ready_ms = peer_ready.value
        for item in participants:
            item["predecessors"] = dependencies
            item["collective_ready_ms"] = ready_ms

    return joins


def _price_isolated_graph(
    case: Case, graphs: _Graphs, joins: _Joins, scopes: Mapping[int, str],
    book: ExecutionProgramSelection, primitives: PrimitiveStore | None, ctx: EvaluationContext,
    stream_plans: _StreamPlans | None,
) -> tuple[list[_IsolatedRow], _Durations, _Durations, float, _CohortCosts]:
    from .execution.operator_replay import cohort_operator_costs, operator_costs, physical_id
    costs: list[_IsolatedRow] = []
    durations: _Durations = {}
    warm_durations: _Durations = {}
    cohort_cache: _CohortCosts = {}
    for participants in joins.values():
        if not participants[0].get("joint_collective"):
            continue
        signature = tuple((item["replica"], item["op"].stage, physical_id(item["op"]))
                          for item in participants)
        if signature not in cohort_cache:
            cohort_ops: dict[int, OpSpec] = {item["replica"]: item["op"] for item in participants}
            report = cohort_operator_costs(
                case, cohort_ops,
                recipes=book, primitives=primitives, replay_scope=scopes,
                evaluation=ctx, stream_plans=stream_plans)
            report["id"] = f"cohort{len(cohort_cache)}"
            report["occurrences"] = 0
            for row in _isolated_rows(report):
                row.update({"cohort_id": report["id"], "occurrences": 0, "total_ms": 0})
                costs.append(row)
            cohort_cache[signature] = report
        report = cohort_cache[signature]
        report["occurrences"] += 1
        for item, row in zip(participants, _isolated_rows(report), strict=True):
            row["occurrences"] += 1
            row["total_ms"] += row["duration_ms"]
            item["joint_isolated_ms"] = row["duration_ms"]
            item["cohort_id"] = report["id"]
    joint_nodes = {(item["replica"], item["op"].op_id)
                   for members in joins.values() for item in members
                   if item.get("joint_collective")}
    for r, items in graphs.items():
        local = tuple(op for op in items if (r, op.op_id) not in joint_nodes)
        local_report = operator_costs(case, local, recipes=book, primitives=primitives,
                                replay_scope=scopes[r], replica=r,
                                evaluation=ctx, stream_plans=stream_plans,
                                _compute_warm=True)
        for row in _isolated_rows(local_report):
            costs.append({"replica": r, **row})
            row_stream = (row["operator"].get("stream") or "main") if stream_plans else ""
            key = (r, row["operator"]["stage"], row["physical_id"], row_stream)
            cold_ms = float(row["duration_ms"])
            durations[key] = cold_ms
            warm_durations[key] = float(row.get("warm_duration_ms", cold_ms))
    isolated_sum = sum(row["total_ms"] for row in costs)
    return costs, durations, warm_durations, isolated_sum, cohort_cache


def _compulsory_cold_roots(records: Sequence[_GraphRecord]) -> frozenset[str]:
    """Return IDs of records guaranteed to start with cold die-local L2 cache."""
    by_stage: dict[tuple[int, int], list[_GraphRecord]] = {}
    for rec in records:
        if rec.get("_peer_only"):
            continue
        by_stage.setdefault((int(rec["replica"]), int(rec["op"].stage)), []).append(rec)
    cold_roots: set[str] = set()
    for group in by_stage.values():
        ids = {rec["id"] for rec in group}
        succ: dict[str, list[str]] = {rid: [] for rid in ids}
        roots: list[str] = []
        for rec in group:
            rid = rec["id"]
            preds = [p for p in rec["predecessors"] if p in ids]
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


def _accumulate_compact_record(
    profile: _CompactProfile, record: _GraphRecord, ready_ms: float, complete_ms: float, elapsed: float,
    native_payload: dict[str, _NativeValue] | None,
    isolated: bool, durations: Mapping[_DurationKey, float], warm_durations: Mapping[_DurationKey, float],
    cold_roots: frozenset[str], stream_plans: _StreamPlans | None, physical_id: Callable[[OpSpec], str],
) -> None:
    op, r = record["op"], record["replica"]
    profile["operator_events"] += 1
    family = profile["by_family"].setdefault(
        op.family, {"operator_events": 0, "elapsed_ms": 0.0, "replicas": {}})
    family["operator_events"] += 1
    family["elapsed_ms"] += elapsed
    rank_totals = profile["by_rank"].setdefault(
        r, {"operator_events": 0, "elapsed_ms": 0.0,
            "ready_ms": ready_ms, "complete_ms": complete_ms})
    rank_totals["operator_events"] += 1
    rank_totals["elapsed_ms"] += elapsed
    rank_totals["ready_ms"] = min(rank_totals["ready_ms"], ready_ms)
    rank_totals["complete_ms"] = max(rank_totals["complete_ms"], complete_ms)
    layer_totals = profile["by_layer"].setdefault(
        op.layer, {"operator_events": 0, "elapsed_ms": 0.0})
    layer_totals["operator_events"] += 1
    layer_totals["elapsed_ms"] += elapsed
    # One canonical operator entry, with each replica's actual declared
    # identity and source boundaries retained below it. No synthetic
    # histogram and no first-rank label leaking onto another rank.
    identity = f"s{op.stage}:{op.op_id}"
    stats = profile["by_operator"].get(identity)
    if stats is None:
        stats = {
            "op_id": op.op_id, "stage": op.stage,
            "operator_events": 0, "ready_ms": ready_ms,
            "complete_ms": complete_ms, "elapsed_ms": 0.0,
            "replicas": {},
        }
        profile["by_operator"][identity] = stats
    stats["operator_events"] += 1
    stats["ready_ms"] = min(stats["ready_ms"], ready_ms)
    stats["complete_ms"] = max(stats["complete_ms"], complete_ms)
    stats["elapsed_sum_ms"] = stats.get("elapsed_sum_ms", 0.0) + elapsed
    stats["elapsed_ms"] = max(stats.get("elapsed_ms", 0.0), elapsed)
    rank = stats["replicas"].get(r)
    if rank is None:
        rank = {
            "operator_events": 0, "ready_ms": ready_ms,
            "complete_ms": complete_ms, "elapsed_ms": 0.0,
            "family": op.family, "layer": op.layer,
            "stream": op.stream or "main",
            "phase": op.phase, "recipe": op.recipe,
            "program": record["program"],
            "source_boundary": op.source_boundary,
        }
        stats["replicas"][r] = rank
    if native_payload is not None:
        rank["native_call"] = native_payload
    rank["operator_events"] += 1
    rank["ready_ms"] = min(rank["ready_ms"], ready_ms)
    rank["complete_ms"] = max(rank["complete_ms"], complete_ms)
    rank["elapsed_ms"] += elapsed
    _project_operator_sources(rank, op)
    if record.get("joint_collective"):
        rank["collective_algorithm"] = record["collective_algorithm"]
    if record.get("native_local_ready"):
        rank["native_local_ready_ms"] = record["ready"].time
    if "collective_ready_ms" in record:
        wait = ready_ms - _event_ms(record["ready"].time)
        rank["local_ready_ms"] = record["ready"].time
        rank["rendezvous_wait_ms"] = max(rank.get("rendezvous_wait_ms", 0.0), wait)
        rank["rendezvous_events"] = rank.get("rendezvous_events", 0) + 1
    if isolated:
        if record.get("joint_collective"):
            iso = record["joint_isolated_ms"]
            record["isolated_ms"] = iso
            record["precedence_ms"] = 0
            rank.update({"cohort_id": record["cohort_id"],
                         "isolation_boundary": "complete_collective_cohort"})
        else:
            op_stream = (op.stream or "main") if stream_plans else ""
            duration_key = (r, op.stage, physical_id(op), op_stream)
            iso = 0 if op.family == "barrier" else durations[duration_key]
            record["isolated_ms"] = iso
            if op.family != "barrier" and record["id"] not in cold_roots:
                warm_ms = warm_durations.get(duration_key, iso)
                if warm_ms + 1e-12 < iso:
                    record["precedence_ms"] = warm_ms
        rank["isolated_ms"] = rank.get("isolated_ms", 0.0) + iso
        stats["isolated_ms"] = stats.get("isolated_ms", 0.0) + iso
        family["isolated_ms"] = family.get("isolated_ms", 0.0) + iso
    family_rank = family["replicas"].setdefault(
        r, {"operator_events": 0, "elapsed_ms": 0.0,
            "ready_ms": ready_ms, "complete_ms": complete_ms})
    family_rank["operator_events"] += 1
    family_rank["elapsed_ms"] += elapsed
    family_rank["ready_ms"] = min(family_rank["ready_ms"], ready_ms)
    family_rank["complete_ms"] = max(family_rank["complete_ms"], complete_ms)


def _annotate_isolated_precedence(
    records: Sequence[_GraphRecord], durations: Mapping[_DurationKey, float],
    warm_durations: Mapping[_DurationKey, float], stream_plans: _StreamPlans | None,
) -> frozenset[str]:
    """Populate isolated and warm-admissible precedence times on every DAG record."""
    from .execution.operator_replay import physical_id

    cold_roots = _compulsory_cold_roots(records)
    for record in records:
        op, r = record["op"], record["replica"]
        if record.get("joint_collective"):
            record["isolated_ms"] = record["joint_isolated_ms"]
            record["precedence_ms"] = 0
            continue
        op_stream = (op.stream or "main") if stream_plans else ""
        key = (r, op.stage, physical_id(op), op_stream)
        cold_ms = 0 if op.family == "barrier" else durations[key]
        record["isolated_ms"] = cold_ms
        if op.family != "barrier" and record["id"] not in cold_roots:
            warm_ms = warm_durations.get(key, cold_ms)
            if warm_ms + 1e-12 < cold_ms:
                record["precedence_ms"] = warm_ms
    return cold_roots


def _graph_operator_rows(
    records: Sequence[_GraphRecord], duration: float, compact: bool, isolated: bool,
    durations: Mapping[_DurationKey, float], warm_durations: Mapping[_DurationKey, float],
    stream_plans: _StreamPlans | None, *, cold_roots: frozenset[str] | None = None,
) -> tuple[list[_TimelineRow], _CompactProfile | None]:
    from .execution.operator_replay import physical_id
    if cold_roots is None:
        cold_roots = _compulsory_cold_roots(records) if isolated else frozenset()
    profile: _CompactProfile | None = None
    if compact:
        profile = {
            "duration_ms": duration, "operator_events": 0,
            "by_family": {}, "by_operator": {},
            "by_rank": {}, "by_layer": {},
        }
    rows: list[_TimelineRow] = []
    for record in records:
        op, r = record["op"], record["replica"]
        ready_ms = _event_ms(record.get("collective_ready_ms", record["ready"].time))
        complete_ms = _event_ms(record["complete"].time)
        elapsed = complete_ms - ready_ms
        # One normalized actual-invocation descriptor for the per-event row and
        # the compact per-rank projection. It is metadata, never priced work.
        native_call: NativeCallBinding | None = project_native_call(op)
        native_payload: dict[str, _NativeValue] | None = None
        if native_call is not None:
            native_payload = native_call.to_dict()
        if profile is not None:
            _accumulate_compact_record(
                profile, record, ready_ms, complete_ms, elapsed,
                native_payload,
                isolated, durations, warm_durations, cold_roots,
                stream_plans, physical_id)
            continue
        phys_id = physical_id(op)
        row: _TimelineRow = {
            "id": record["id"], "replica": r, "op_id": op.op_id, "family": op.family,
            "recipe": op.recipe, "program": record["program"], "stage": op.stage,
            "layer": op.layer, "stream": op.stream or "main", "phase": op.phase,
            "physical_id": phys_id,
            "source_boundary": op.source_boundary, "predecessors": list(record["predecessors"]),
            "ready_ms": ready_ms, "complete_ms": complete_ms,
            "elapsed_ms": elapsed,
        }
        _project_operator_sources(row, op, native_payload=native_payload)
        if record.get("joint_collective"):
            row["collective_algorithm"] = record["collective_algorithm"]
        if "collective_ready_ms" in record:
            row["local_ready_ms"] = record["ready"].time
            row["rendezvous_wait_ms"] = ready_ms - _event_ms(record["ready"].time)
        if isolated:
            if record.get("joint_collective"):
                row.update({
                    "isolated_ms": record["joint_isolated_ms"],
                    "precedence_ms": 0, "cohort_id": record["cohort_id"],
                    "isolation_boundary": "complete_collective_cohort",
                })
            else:
                op_stream = (op.stream or "main") if stream_plans else ""
                duration_key = (r, op.stage, phys_id, op_stream)
                cold_ms = 0 if op.family == "barrier" else durations[duration_key]
                row["isolated_ms"] = cold_ms
                if op.family != "barrier" and record["id"] not in cold_roots:
                    warm_ms = warm_durations.get(duration_key, cold_ms)
                    if warm_ms + 1e-12 < cold_ms:
                        row["precedence_ms"] = warm_ms
        rows.append(row)
    return rows, profile


def _isolated_operator_profile(costs: Sequence[_IsolatedRow], isolated_sum: float) -> _IsolatedProfile:
    isolated_profile: _IsolatedProfile = {
        "operator_sum_ms": isolated_sum,
        "by_family": {}, "by_operator": {},
    }
    for row in costs:
        operator = row["operator"]
        replica = row.get("replica")
        key = (f"r{replica}:{operator['op_id']}" if replica is not None
               else f"{row.get('cohort_id', 'cohort')}:{operator['op_id']}")
        item = isolated_profile["by_operator"].setdefault(key, {
            "replica": replica, "op_id": operator["op_id"],
            "family": operator["family"], "stage": operator["stage"],
            "layer": operator["layer"], "physical_id": row["physical_id"],
            "occurrences": 0, "total_ms": 0.0,
        })
        item["occurrences"] += row["occurrences"]
        item["total_ms"] += row["total_ms"]
        family = isolated_profile["by_family"].setdefault(
            operator["family"], {"occurrences": 0, "total_ms": 0.0})
        family["occurrences"] += row["occurrences"]
        family["total_ms"] += row["total_ms"]
    return isolated_profile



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


def _project_operator_sources(
    output: _OperatorSources, op: OpSpec,
    *, native_payload: dict[str, _NativeValue] | None = None,
) -> None:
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
    if native_payload is not None:
        output["native_call"] = native_payload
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
    operator_sum_ms: float
    by_family: dict[str, _IsolatedTotals]
    by_operator: dict[str, _IsolatedOperatorStats]


class _StepWindow(TypedDict):
    commits: dict[str, float]
    deliveries: dict[str, float]


class _ResourceRow(TypedDict):
    resource: str
    work: float
    unit: str
    capacity_per_ms: float
    capacity_bound_ms: float
    busy_ms: float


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
    operators: NotRequired[list[_IsolatedRow]]
    collective_cohorts: NotRequired[list[_WireRecord]]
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
    cohort_layer_deltas: _LayerDeltas


def _is_native_groups(value: _InputValue) -> TypeGuard[list[_NativeGroupSummary]]:
    return isinstance(value, list)


def _record_native_bridge(
    case: Case, records: Sequence[_GraphRecord], execution_summary: _ExecutionSummary,
    profile: _CompactProfile,
) -> None:
    native_records = [
        record for record in records
        if (record["op"].family in {"mc2_transport", "mc2_protocol"}
            or record["op"].execution.transport.value_or(TransportExecutionDeclaration()).mc2_phase.present)
    ]
    raw_groups = execution_summary.get("native_groups")
    native_groups: list[_NativeGroupSummary] = list(raw_groups) if _is_native_groups(raw_groups) else []
    if native_records:
        launched_ids = {group["op_id"] for group in native_groups}
        launched = [record for record in native_records
                    if record["op"].op_id in launched_ids]
        protocol = [record for record in native_records
                    if record["op"].op_id not in launched_ids]
        bases = sorted({
            str(basis) for group in native_groups
            for basis in (group.get("payload_basis") or {}).values()})
        source_basis = next(
            (basis for basis in bases if "source_force_eplb" in basis),
            next((basis for basis in bases if basis != "actual_zero"),
                 bases[0] if bases else "unknown"))
        for record in native_records:
            if source_basis != "unknown":
                break
            transport = record["op"].execution.transport
            if transport.present and transport.value.mc2_phase.present:
                source_basis = transport.value.mc2_phase.value.payload_basis.text_or("unknown")
        exact = bool(native_groups) and all(
            basis.startswith("source_force_eplb") or basis == "actual_zero"
            for group in native_groups
            for basis in (group.get("payload_basis") or {}).values())
        expectation = any(
            basis not in {"actual_zero"} and
            not basis.startswith("source_force_eplb")
            for group in native_groups
            for basis in (group.get("payload_basis") or {}).values())
        directed = sum(int(group.get("directed_edges", 0))
                       for group in native_groups)
        tp = int(case.runtime.parallel.tp)
        bridge_status = "actual" if launched else "partial"
        bridge_reason = ("" if launched else
                         "ordinary_frontend_native_group_not_materialized")
        profile["native_bridge"] = {
            "status": bridge_status,
            "reason": bridge_reason,
            "source_basis": source_basis,
            "known_vs_expected": (
                "not_materialized" if not launched else
                "declared_destination_expectation" if expectation else
                "exact_directed_source_frames" if exact and directed else
                "exact_zero_source_frames" if exact else "unknown"),
            "physical_tp_scope": ("resolved" if tp == 1 else
                                  "unresolved_tp_rank_mapping"),
            "native_operators": len(launched),
            "native_launch_groups": len(native_groups),
            "native_kernel_calls": len(native_groups),
            "launch_modes": sorted({
                str(group.get("launch_mode", ""))
                for group in native_groups if group.get("launch_mode")}),
            "protocol_operators": len(protocol),
            "directed_edges": directed,
            "directed_frames": sum(int(group.get("directed_frames", 0))
                                   for group in native_groups),
            "transport_tx_bytes": sum(float(group.get(
                "transport_tx_bytes", 0.0)) for group in native_groups),
            "transport_rx_bytes": sum(float(group.get(
                "transport_rx_bytes", 0.0)) for group in native_groups),
            "transport_frames": sum(int(group.get(
                "transport_frames", 0)) for group in native_groups),
            "transport_edges": sum(int(group.get(
                "transport_edges", 0)) for group in native_groups),
            "total_edges": sum(int(group.get(
                "total_edges", 0)) for group in native_groups),
            "payload_edges": sum(int(group.get(
                "payload_edges", 0)) for group in native_groups),
            "count_edges": sum(int(group.get(
                "count_edges", 0)) for group in native_groups),
            "operators": native_groups,
        }


def _critical_exposed_replica(graphs: _Graphs, records: Sequence[_GraphRecord], steps: _ReplicaSteps | None) -> int:
    """Select the latest-completing observed replica (lowest ID on ties)."""
    observed_end: dict[int, float] = {}
    non_barrier: set[int] = set()
    for record in records:
        if record.get("_peer_only"):
            continue
        rep = int(record["replica"])
        end_ms = _event_ms(record["complete"].time)
        prev = observed_end.get(rep)
        if prev is None or end_ms > prev:
            observed_end[rep] = end_ms
        if record["op"].family != "barrier":
            non_barrier.add(rep)
    candidates = non_barrier or set(observed_end)
    if not candidates:
        return min(graphs)

    def _rank_key(rep: int) -> tuple[float, int]:
        step = steps.get(rep) if steps else None
        end_ms = _event_ms(step.completion.time) if step is not None else observed_end[rep]
        return (end_ms, -rep)

    return max(candidates, key=_rank_key)


def _cohort_cost_receipt(report: _CohortCostReport) -> _WireRecord:
    published = {key: value for key, value in report.items() if key != "operators"}
    return {key: _wire_value(value) for key, value in published.items()}


def _is_wire_scalar(value: _InputValue) -> TypeGuard[JsonValue | None]:
    return value is None or value is JsonNull.NULL or isinstance(value, (str, int, float))


def _wire_value(value: _InputValue) -> _WireValue:
    if _is_wire_scalar(value):
        return value
    if isinstance(value, Mapping):
        values: Mapping[str, _WireValue] = value
        return values
    if isinstance(value, (tuple, list)):
        values_seq: Sequence[_WireValue] = value
        return values_seq
    raise TypeError("graph_wire_value_invalid")


def _assemble_graph_result(
    case: Case, graphs: _Graphs, records: list[_GraphRecord], steps: _ReplicaSteps,
    execution: DeclaredGraphReplay, engine: Engine, rows: list[_TimelineRow], profile: _CompactProfile | None,
    resources: list[_ResourceRow], head: _GraphResult, *, compact: bool, isolated: bool,
    costs: list[_IsolatedRow], isolated_sum: float, isolated_profile: _IsolatedProfile | None,
    cohort_cache: _CohortCosts, external_times: Mapping[str, float], input_ready_ms: float,
    duration: float, audit_allocations: bool,
) -> _GraphResult:
    execution_summary = execution.summary()
    parameter_summary = execution.cost.summary()
    result = head.copy()
    if compact and profile is not None:
        result["resources"] = resources
        result["execution"] = execution_summary
        result["parameters"] = parameter_summary
        profile["steps_by_replica"] = {
            replica: {
                "start_ms": step.start_ms,
                "device_end_ms": step.device_complete.time,
                "end_ms": step.completion.time,
            }
            for replica, step in steps.items()
        }
        _record_native_bridge(case, records, execution_summary, profile)
        result.update({
            "result_mode": "compact", "profile": profile,
            "event_profile": bounded_event_profile(engine),
            "timeline_omitted": True, "events_omitted": True,
        })
    else:
        result.update({
            "timeline": rows, "resources": resources,
            "execution": execution_summary, "parameters": parameter_summary,
            "events": list(engine.trace),
        })
        evicted_spans = engine._evicted_service_spans
        if evicted_spans:
            result["evicted_service_spans"] = {
                key: tuple(spans) for key, spans in evicted_spans.items()
            }
    if graphs:
        exposed_rep = _critical_exposed_replica(graphs, records, steps)
        exposed = _exposed_breakdown(
            records, duration, input_ready_ms, exposed_rep,
            stage_rates_by_key=_stage_role_rates(execution),
            cube_ms_by_occurrence=execution._priced_cube_service_ms)
    else:
        exposed = unavailable_breakdown("exposed_operator_intervals_missing", boundary="device_step")
    result["exposed_breakdown_ms"] = exposed["exposed_breakdown_ms"]
    result["exposed_breakdown_pct"] = exposed["exposed_breakdown_pct"]
    result["exposed_breakdown_basis"] = exposed["exposed_breakdown_basis"]
    if isolated:
        path = _precedence_bound(records, external_times, input_ready_ms)
        capacity_bound = max((row["capacity_bound_ms"] for row in resources), default=0)
        isolated_result: _GraphIsolated = {
            "boundary": "sum_of_isolated_device_programs",
            "operator_sum_ms": isolated_sum,
        }
        if compact and isolated_profile is not None:
            isolated_result["by_family"] = isolated_profile["by_family"]
            isolated_result["by_operator"] = isolated_profile["by_operator"]
            isolated_result["operators_omitted"] = True
        else:
            isolated_result["operators"] = costs
        if cohort_cache:
            isolated_result["collective_cohorts"] = [
                _cohort_cost_receipt(report) for report in cohort_cache.values()
            ]
            isolated_result["sum_interpretation"] = "sum_of_replica_representative_completion_spans"
        result["isolated"] = isolated_result
        result["bounds"] = {
            "precedence": path, "resource_capacity_ms": capacity_bound,
            "combined_ms": max(path["duration_ms"], capacity_bound),
            "interpretation": "lower_bounds_for_this_declared_graph_not_optimization_savings",
        }
    if audit_allocations:
        # Bounded real grant/release evidence for shared-pool admission.
        result["allocation_trace"] = tuple(engine.allocation_trace)
    return result


def _cohort_step_context(
    execution: DeclaredGraphReplay, graphs: _Graphs, steps: _ReplicaSteps | None,
) -> tuple[list[int], dict[int, _StepWindow]]:
    dedup_meta = execution._dedup_cohorts or ()
    dedup_peers = {int(peer) for entry in dedup_meta for peer in entry.get("peers", ())}
    recorded = [int(r) for r in graphs if int(r) not in dedup_peers]
    windows: dict[int, _StepWindow] = {}
    for rep_i, step in (steps or {}).items():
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
            windows[int(rep_i)] = {"commits": commits, "deliveries": deliveries}
    return recorded, windows


def _exec_backend(summary: _ExecutionSummary) -> JsonValue | None:
    value = summary.get("accel_backend")
    if isinstance(value, (str, int, float)) or value is JsonNull.NULL or value is None:
        return value
    raise TypeError("graph_engine_backend_invalid")


def _build_fast_span_result(
    case: Case, execution: DeclaredGraphReplay, engine: Engine, graphs: _Graphs, replay_scope: str, *,
    scopes: dict[int, str] | None = None, steps: _ReplicaSteps | None = None,
    include_submission: bool, input_ready_ms: float, end: float, duration: float,
    replica_bounds_map: _ReplicaLayerBounds | None, replica_non_body_map: _ReplicaBodyBounds | None,
    replica_complete_map: dict[int, float], tracked_by_rep: _TrackedEvents | None,
    l2_fingerprints: dict[str, str] | None, cohort_layer_deltas: _LayerDeltas,
) -> _GraphResult:
    summary = execution.summary()
    out_fast: _GraphResult = {
        "schema": "mindie-sim.graph/1", **model_coverage(case.model),
        "boundary": ("submitted_device_graph" if include_submission else "device_graph"),
        "input_ready_ms": input_ready_ms, "complete_ms": end,
        "duration_ms": duration, "replicas": list(graphs),
        "replay_scope": replay_scope,
        **({"replay_scope_by_replica": scopes} if scopes is not None else {}),
        "operator_occurrences": 0, "resources": [],
        "execution": summary,
        "engine_backend": _exec_backend(summary),
        "accel_status": accel_status(engine.accel_status()),
        "fast_span_only": True,
    }
    if replica_bounds_map is not None:
        r0 = min(replica_bounds_map, default=0)
        out_fast["layer_bounds"] = replica_bounds_map.get(r0, {})
        out_fast["replica_layer_bounds"] = replica_bounds_map
        out_fast["non_body_bounds"] = (replica_non_body_map or {}).get(r0, [])
        out_fast["replica_non_body_bounds"] = replica_non_body_map or {}
        out_fast["replica_complete_ms"] = replica_complete_map
        recorded, windows = _cohort_step_context(execution, graphs, steps)
        out_fast["_dedup_recorded_replicas"] = recorded
        if windows:
            out_fast["_replica_step_windows"] = windows
        if tracked_by_rep:
            out_fast["tracked_op_elapsed_ms"] = {
                oid: _event_ms(c.time) - _event_ms(r.time)
                for (rep_i, oid), (r, c) in tracked_by_rep.items()
                if rep_i == r0
            }
            out_fast["replica_tracked_op_elapsed_ms"] = {
                (rep_i, oid): _event_ms(c.time) - _event_ms(r.time)
                for (rep_i, oid), (r, c) in tracked_by_rep.items()
            }
    if l2_fingerprints is not None:
        out_fast["l2_residency_fingerprints"] = (
            l2_fingerprints.get("before", ""),
            l2_fingerprints.get("after", ""),
        )
    if cohort_layer_deltas:
        out_fast["cohort_layer_deltas"] = cohort_layer_deltas
    return out_fast


def _attach_cohort_graph_metadata(
    assembled: _GraphResult, graphs: _Graphs, records: Sequence[_GraphRecord],
    execution: DeclaredGraphReplay, body_id_map: Mapping[str, Hashable] | None,
    l2_fingerprints: dict[str, str] | None, replica_bounds_map: _ReplicaLayerBounds | None,
    replica_non_body_map: _ReplicaBodyBounds | None, replica_complete_map: dict[int, float],
    cohort_layer_deltas: _LayerDeltas, tracked_by_rep: _TrackedEvents | None = None,
    steps: _ReplicaSteps | None = None,
) -> _GraphResult:
    if l2_fingerprints is not None:
        assembled["l2_residency_fingerprints"] = (
            l2_fingerprints.get("before", ""),
            l2_fingerprints.get("after", ""),
        )
    if replica_bounds_map is not None:
        assembled["replica_layer_bounds"] = replica_bounds_map
        assembled["replica_non_body_bounds"] = replica_non_body_map or {}
        assembled["replica_complete_ms"] = replica_complete_map
        recorded, windows = _cohort_step_context(execution, graphs, steps)
        assembled["_dedup_recorded_replicas"] = recorded
        if windows:
            assembled["_replica_step_windows"] = windows
    if tracked_by_rep:
        r0 = min(replica_bounds_map, default=0) if replica_bounds_map else min(graphs, default=0)
        assembled["tracked_op_elapsed_ms"] = {
            oid: _event_ms(c.time) - _event_ms(r.time)
            for (rep_i, oid), (r, c) in tracked_by_rep.items()
            if rep_i == r0
        }
        assembled["replica_tracked_op_elapsed_ms"] = {
            (rep_i, oid): _event_ms(c.time) - _event_ms(r.time)
            for (rep_i, oid), (r, c) in tracked_by_rep.items()
        }
    if not cohort_layer_deltas:
        return assembled
    exposed_rep = _critical_exposed_replica(graphs, records, steps)
    stage_rates = _stage_role_rates(execution)
    for rep_key, delta_info in cohort_layer_deltas.items():
        rep_recs = [
            rec for rec in records
            if rec["replica"] == exposed_rep and not rec.get("_peer_only")
            and body_id_map is not None and body_id_map.get(rec["op"].op_id) == rep_key
        ]
        if rep_recs:
            r_lo = min(_event_ms(rec.get("collective_ready_ms", rec["ready"].time)) for rec in rep_recs)
            r_hi = max(_event_ms(rec["complete"].time) for rec in rep_recs)
            eb = _exposed_breakdown(
                rep_recs, max(0.0, r_hi - r_lo), r_lo, exposed_rep,
                stage_rates_by_key=stage_rates,
            )
            delta_info["exposed_breakdown_ms"] = dict(eb.get("exposed_breakdown_ms") or {})
            delta_info["exposed_breakdown_basis"] = dict(eb.get("exposed_breakdown_basis") or {})
            delta_info["exposed_available"] = bool((eb.get("exposed_breakdown_basis") or {}).get("available"))
    assembled["cohort_layer_deltas"] = cohort_layer_deltas
    return assembled


def _replica_graph_times(
    steps: _ReplicaSteps, layer_events_by_rep: _LayerEvents | None, non_body_by_rep: _NonBodyEvents | None,
) -> tuple[_ReplicaLayerBounds | None, _ReplicaBodyBounds | None, dict[int, float]]:
    replica_bounds_map = (
        {
            rep_i: {
                lyr: (evs[0][0], min(_event_ms(r.time) for _, r, _ in evs), max(_event_ms(c.time) for _, _, c in evs))
                for lyr, evs in rep_map.items() if evs
            }
            for rep_i, rep_map in layer_events_by_rep.items()
        }
        if layer_events_by_rep is not None else None
    )
    replica_non_body_map = (
        {rep_i: [(_event_ms(r.time), _event_ms(c.time)) for r, c in evs]
         for rep_i, evs in non_body_by_rep.items()}
        if non_body_by_rep is not None else None
    )
    replica_complete_map = {int(r): _event_ms(step.completion.time) for r, step in steps.items()}
    return replica_bounds_map, replica_non_body_map, replica_complete_map


def _graph_result_summary(
    case: Case, graphs: _Graphs, records: Sequence[_GraphRecord], engine: Engine,
    replay_scope: str, scopes: dict[int, str], skipped_occurrences: int, *,
    include_submission: bool, input_ready_ms: float, end: float, duration: float,
) -> tuple[list[_ResourceRow], _GraphResult]:
    resources: list[_ResourceRow] = [{
        "resource": name, "work": amount, "unit": engine.resources[name].unit,
        "capacity_per_ms": engine.resources[name].rate,
        "capacity_bound_ms": amount / engine.resources[name].rate,
        "busy_ms": engine.busy_ms[name],
    } for name, amount in engine.serviced.items() if amount and "stream_quota@" not in name]
    resources.sort(key=lambda row: row["capacity_bound_ms"], reverse=True)
    accel_view = engine.accel_status()
    coverage = model_coverage(case.model)
    head: _GraphResult = {
        "schema": "mindie-sim.graph/1",
        "model_coverage": coverage["model_coverage"],
        "unmodeled_features": coverage["unmodeled_features"],
        "degraded_submodules": coverage["degraded_submodules"],
        "prediction_scope": coverage["prediction_scope"],
        "engine_backend": accel_view.get("accel_backend"),
        "accel_status": accel_status(accel_view),
        "boundary": "submitted_device_graph" if include_submission else "device_graph",
        "input_ready_ms": input_ready_ms, "complete_ms": end, "duration_ms": duration,
        "replicas": list(graphs), "replay_scope": replay_scope, "replay_scope_by_replica": scopes,
        "operator_occurrences": sum(
            record["op"].family != "barrier" and not record.get("_peer_only") for record in records
        ) + skipped_occurrences,
    }
    return resources, head


@runtime_checkable
class _ExpandablePrograms(Protocol):
    def expand(self, ops: tuple[OpSpec, ...], /) -> tuple[OpSpec, ...]: ...


def _is_graph_programs(book: _RecipePrograms | None) -> TypeGuard[ExecutionProgramSelection]:
    return isinstance(book, _ExpandablePrograms)


def _target_declaration(ops: _GraphInput) -> tuple[OpSpec, ...] | Mapping[int, tuple[OpSpec, ...]]:
    if isinstance(ops, tuple):
        return ops
    if isinstance(ops, Mapping):
        return ops if _is_tuple_graph_mapping(ops) else {r: tuple(items) for r, items in ops.items()}
    return tuple(ops)


def _is_tuple_graph_mapping(ops: Mapping[int, Sequence[OpSpec]]) -> TypeGuard[Mapping[int, tuple[OpSpec, ...]]]:
    return all(isinstance(items, tuple) for items in ops.values())


def graph_costs(
    case: Case | Mapping[str, JsonValue], ops: Sequence[OpSpec] | Mapping[int, Sequence[OpSpec]], *,
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
    primitives: PrimitiveStore | None = None, external_inputs: Mapping[str, float] | None = None,
    input_ready_ms: float = 0, include_submission: bool = False, replay_scope: str | None = None,
    isolated: bool = True, trace_limit: int = 0, compact: bool = False,
    audit_allocations: bool = False, evaluation: EvaluationContext | None = None,
    fast_span_only: bool = False,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
    request_views: Sequence[RequestView] | Mapping[int, Sequence[RequestView]] | None = None,
    padded_tokens: int = 0, sequence_layout: str = "",
    timeline_replicas: Iterable[int] | None = None, layer_span_body_ids: Mapping[str, Hashable] | None = None,
    fast_track_op_ids: Iterable[str] = (), cohort_probe_order: Sequence[tuple[Hashable, Hashable | None]] = (),
    cohort_probe_sinks: Mapping[Hashable, frozenset[str]] | None = None, expanded: bool = False,
) -> _GraphResult:
    """Run a declared DAG or replica->DAG mapping without a request scheduler."""
    from .body_defaults import consume_target_declaration
    from .frontend.diffusion_builders import DenoiserCostSummary
    case = consume_target_declaration(parse_case(case), _target_declaration(ops))
    if input_ready_ms < 0 or not math.isfinite(input_ready_ms):
        raise ValueError("graph_input_ready_time_must_be_finite_and_nonnegative")
    external = {} if external_inputs is None else dict(external_inputs)
    if any(value < 0 or not math.isfinite(value) for value in external.values()):
        raise ValueError("graph_external_input_time_must_be_finite_and_nonnegative")
    from .evaluation import context_for
    ctx = context_for(case, evaluation, recipes, primitives)
    book = recipes or ctx.bindings.recipes
    if not _is_graph_programs(book):
        raise AttributeError(f"'{type(book).__name__}' object has no attribute 'expand'")
    participant_cache: _ParticipantCache = {}
    graphs, scopes, replay_scope, groups, group_for = _prepare_graphs(
        case, ops, book, replay_scope, external, expanded=expanded,
        topology=ctx.bindings.topology, participant_cache=participant_cache,
    )
    external_times = {_name(r, key): max(value, input_ready_ms)
                      for r in graphs for key, value in external.items()}
    keep_replicas = (
        frozenset(int(r) for r in timeline_replicas)
        if timeline_replicas is not None else None
    )
    body_id_map = (
        (layer_span_body_ids if isinstance(layer_span_body_ids, Mapping)
         else {oid: ("target", -1) for oid in layer_span_body_ids})
        if layer_span_body_ids is not None else None
    )
    fast_observer, layer_events_by_rep, non_body_by_rep, tracked_by_rep = (
        _make_fast_layer_observer(body_id_map, track_op_ids=fast_track_op_ids)
        if body_id_map is not None else (None, None, None, None)
    )
    l2_fingerprints: dict[str, str] | None = {} if layer_span_body_ids is not None else None
    cohort_layer_deltas: _LayerDeltas = {}
    execution, engine, records, steps, stream_plans, skipped_occurrences, replica_observer = _run_graph(
        case, ops, graphs, scopes, groups, ctx, book, external, input_ready_ms,
        include_submission=include_submission, trace_limit=trace_limit,
        fast_span_only=fast_span_only, stream_plans=stream_plans,
        request_views=request_views, padded_tokens=padded_tokens, sequence_layout=sequence_layout,
        participant_cache=participant_cache,
        timeline_replicas=keep_replicas, compact=compact, isolated=isolated,
        group_for=group_for, fast_observer=fast_observer,
        l2_fingerprints=l2_fingerprints,
        cohort_probe_order=cohort_probe_order,
        cohort_probe_sinks=cohort_probe_sinks,
        body_id_map=body_id_map,
        layer_events_by_replica=layer_events_by_rep,
        non_body_by_replica=non_body_by_rep,
        tracked_by_replica=tracked_by_rep,
        cohort_layer_deltas_out=cohort_layer_deltas)
    try:
        end = max((_event_ms(step.completion.time) for step in steps.values()), default=input_ready_ms)
        duration = end - input_ready_ms
        replica_bounds_map, replica_non_body_map, replica_complete_map = _replica_graph_times(
            steps, layer_events_by_rep, non_body_by_rep,
        )
        if fast_span_only:
            return _build_fast_span_result(
                case, execution, engine, graphs, replay_scope,
                scopes=scopes, steps=steps,
                include_submission=include_submission, input_ready_ms=input_ready_ms,
                end=end, duration=duration, replica_bounds_map=replica_bounds_map,
                replica_non_body_map=replica_non_body_map, replica_complete_map=replica_complete_map,
                tracked_by_rep=tracked_by_rep, l2_fingerprints=l2_fingerprints,
                cohort_layer_deltas=cohort_layer_deltas,
            )
        joins = _bind_collective_readiness(case, records, group_for, execution, replica_observer=replica_observer)
        costs: list[_IsolatedRow] = []
        durations: _Durations = {}
        warm_durations: _Durations = {}
        isolated_sum = 0.0
        cohort_cache: _CohortCosts = {}
        if isolated:
            costs, durations, warm_durations, isolated_sum, cohort_cache = _price_isolated_graph(
                case, graphs, joins, scopes, book, primitives, ctx, stream_plans)
        cold_roots = (
            _annotate_isolated_precedence(records, durations, warm_durations, stream_plans)
            if isolated else frozenset()
        )
        row_records = (
            [record for record in records if not record.get("_peer_only") and record["replica"] in keep_replicas]
            if (keep_replicas is not None and not compact) else records
        )
        rows, profile = _graph_operator_rows(
            row_records, duration, compact, isolated, durations, warm_durations, stream_plans,
            cold_roots=cold_roots,
        )
        isolated_profile = None
        if compact and isolated:
            isolated_profile = _isolated_operator_profile(costs, isolated_sum)
            costs = []
        resources, head = _graph_result_summary(
            case, graphs, records, engine, replay_scope, scopes, skipped_occurrences,
            include_submission=include_submission, input_ready_ms=input_ready_ms, end=end, duration=duration,
        )
        if isinstance(ops, DenoiserCostSummary):
            head["denoising"] = ops.cost_summary(case, graphs, duration)
        assembled = _assemble_graph_result(
            case, graphs, records, steps, execution, engine, rows, profile,
            resources, head, compact=compact, isolated=isolated, costs=costs,
            isolated_sum=isolated_sum, isolated_profile=isolated_profile,
            cohort_cache=cohort_cache, external_times=external_times,
            input_ready_ms=input_ready_ms, duration=duration, audit_allocations=audit_allocations,
        )
        return _attach_cohort_graph_metadata(
            assembled, graphs, records, execution, body_id_map,
            l2_fingerprints, replica_bounds_map, replica_non_body_map,
            replica_complete_map, cohort_layer_deltas,
            tracked_by_rep=tracked_by_rep, steps=steps,
        )
    finally:
        engine.close()
