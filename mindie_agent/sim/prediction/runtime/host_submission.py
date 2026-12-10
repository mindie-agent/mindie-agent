# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host submission policy, device STARS descriptor queue, and Eager D2H barrier.

[Role]
  Model host-side submission policies (``SubmissionPolicy``,
  ``ScheduledIteration``), device-boundary ``STARS`` FIFO descriptor issue
  queues (``StarsDescriptorQueue``, ``compute_uncovered_stars_ns``), and
  Prefill Eager ``TokenDispatcherWithAll2AllV`` ``D2H`` split-size barriers
  (``EagerSplitBarrier``, ``SplitBarrierSpec``) on the shared ``Engine``.

[Invariants]
  * Each real device kernel carries a unique descriptor identity
    ``(replay, die, stream, kernel_occurrence, descriptor_ordinal)``; shape
    views, graph aliases, and internal stages never consume STARS descriptors.
  * ``resolve_stars_launch_eligibility`` and ``StarsDescriptorQueue`` are the
    single canonical owners of ``P15_rts_stars`` first-issue and steady-state
    issue-interval launch eligibility, honoring ``first_issue_includes_min_kernel``
    and ``issue_interval_includes_min_kernel`` so kernel-inclusive probes never
    double-bill real modeled kernel work.
  * STARS lanes are genuine FIFO Engine resources gated by finite credit pools
    (``queue_depth``) even when ``issue_interval_us == 0``; ``descriptor_ready``
    permits descriptor prefetch while enforcing prior same-stream kernel
    execution order on device.
  * Completed STARS event handles are retired into merged integer-ns interval
    lists on completion so memory stays bounded ``O(queue_depth)`` over long runs.
  * Prefill Eager ``TokenDispatcherWithAll2AllV`` couples each D2H split copy
    to its physical die port + shared ``(node, root_complex_id, "d2h")`` root
    (plus a per-transfer pageable staging cap when ``pinned=False``), chains
    ``repeat_interleave`` after ``allgather_counts`` when ``num_local_experts > 1``,
    and inserts an explicit ``torch.npu.synchronize()`` fence when
    ``num_local_experts <= 1`` matching upstream ``token_dispatcher.py:647-682``.

[Timeouts & Locks]
  Bounded in-memory interval merges and Engine task submission; no I/O or locks.

[Side-Effect Policy]
  Submits tasks and pools only to the caller-supplied Engine.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, runtime_checkable

from mindie_agent.sim.ir.affine_legalize import is_dense_bits
from mindie_agent.sim.ir.bindings import DispatchEnvelopeSpec, PrimitiveTableBinding
from mindie_agent.sim.ir.domain_types import SubmissionScheduleSpec
from mindie_agent.sim.ir.origin_receipt import ObsWallTiming
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.device_input import StarsSpec
from mindie_agent.sim.schema.json_codec import FrozenJsonValue
from mindie_agent.sim.schema.json_wire import JsonTree, project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

from ..engine import Allocation, Engine, Event, Resource
from .split_barrier import host_transfer_demand

if TYPE_CHECKING:
    from mindie_agent.sim.schema.hardware import Device, Hardware

MS_PER_S = 1000.0
NS_PER_MS = 1_000_000.0
NS_PER_US = 1000.0
US_PER_MS = 1000.0
STARS_CREDITS_PER_DIE = 64
P15_PRIMITIVE_ID = "P15_rts_stars"
_P15_OWNER_ALL = "all"
ZERO_KERNEL_VIEW_FAMILIES = frozenset({
    "view", "reshape", "alias", "slice_view", "transpose_view",
    "permute_view", "no_op", "noop", "metadata_only",
})
_ZERO_WORK_FIELDS = (
    "flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes",
)
_ZERO_META_WORK_KEYS = ("mte1_bytes", "fixpipe_bytes")
_INT32_BYTES = 4
_FIA_QUERY_OFFSETS_EXTRA = 2


def _stars_is_noop_placeholder(spec: StarsSpec) -> bool:
    """True only for the uncalibrated default profile placeholder."""
    return (
        float(spec.issue_interval_us) == 0.0
        and float(spec.first_issue_us) == 0.0
        and str(spec.release_policy) == "descriptor_ready"
        and int(spec.queue_depth) >= STARS_CREDITS_PER_DIE
        and spec.evidence_id == "pending_raw_dispatch_trace"
    )


def _calibrated_stars_spec(spec: StarsSpec, envelope: DispatchEnvelopeSpec) -> StarsSpec:
    """Separate STARS descriptor cadence from the captured graph host enqueue."""
    interval = envelope.issue_interval_ms
    measured_interval = interval
    first = envelope.aiv_first_issue_ms or interval
    if envelope.issue_interval_includes_min_kernel:
        interval = (max(0.0, interval - envelope.min_kernel_floor_ms)
                    if envelope.min_kernel_floor_ms else min(interval, first))
    return replace(
        spec,
        queue_depth=envelope.stars_queue_depth,
        issue_interval_us=interval * US_PER_MS,
        first_issue_us=max(0.0, first - measured_interval) * US_PER_MS,
        evidence_id=envelope.provenance,
    )


@dataclass(frozen=True, slots=True)
class RunnerTransfers:
    """Host buffers used by the v2 decoder input preparation and consumer."""

    index_bytes: int
    query_offsets_bytes: int
    logits_offsets_bytes: int
    state_bytes: int

    @classmethod
    def for_decode(cls, runtime: Software, requests: tuple[RequestView, ...]) -> RunnerTransfers:
        active = sum(not view.padding for view in requests)
        speculative = any(view.draft_proposal_tokens for view in requests if not view.padding)
        # model_runner.py:_prepare_inputs_impl copies the entire allocated
        # query_start_loc array, while idx_mapping and cu_num_logits use live requests.
        proposal = legacy_proposal = skip_cpu_sync = False
        for name, value in runtime.metadata:
            if name == "draft_proposal_tokens":
                proposal = bool(value)
            elif name == "num_speculative_tokens":
                legacy_proposal = bool(value)
            elif name == "skip_spec_cpu_length_sync":
                skip_cpu_sync = bool(value)
        speculator = speculative or proposal or legacy_proposal
        return cls(
            active * _INT32_BYTES,
            (runtime.max_num_seqs + _FIA_QUERY_OFFSETS_EXTRA) * _INT32_BYTES,
            (active + 1) * _INT32_BYTES if speculative else 0,
            runtime.max_num_seqs * _INT32_BYTES
            if speculator and (runtime.parallel.pp > 1 or not skip_cpu_sync) else 0,
        )


def submit_runner_transfer(engine: Engine, machine: Hardware, die: Device, name: str, direction: Literal["h2d", "d2h"],
                           byte_count: int, after: tuple[Event, ...]) -> Event:
    """Transfer through the die's DMA channel and its shared root complex."""
    demand = host_transfer_demand(machine, die, direction, byte_count)
    return engine.submit(name, demand, after=after)


def submit_runner_state_snapshot(
    engine: Engine, machine: Hardware, die: Device, name: str, *,
    state_bytes: int, dma_startup_ms: float, after: Event,
) -> Event:
    """Record the runner event after the version's D2H copy completes."""
    if state_bytes <= 0 or dma_startup_ms < 0:
        raise ModelingError("runner_state_snapshot_transfer_invalid")
    published = engine.submit(f"{name}:publish", after=(after,), latency=dma_startup_ms)
    return submit_runner_transfer(engine, machine, die, name, "d2h", state_bytes, (published,))


def requires_pre_replay_sync(runtime: Software, mode: str, *, draft: bool) -> bool:
    """The legacy full-graph wrapper fences the current stream before replay."""
    if mode != "aclgraph_full":
        return False
    runner_v2 = True
    enpu = False
    spec_method = draft_mode = ""
    for name, value in runtime.metadata:
        if name == "model_runner_v2":
            runner_v2 = bool(value)
        elif name == "enable_enpu":
            enpu = bool(value)
        elif name == "spec_method":
            spec_method = value if isinstance(value, str) else ""
        elif name == "draft_mode":
            draft_mode = value if isinstance(value, str) else ""
    return not runner_v2 and not enpu and not (draft and (spec_method or draft_mode) in {"eagle", "eagle3"})


@dataclass(frozen=True, slots=True)
class SubmissionPolicy(SubmissionScheduleSpec):
    @classmethod
    def from_schedule(
        cls, spec: SubmissionScheduleSpec | tuple[tuple[str, JsonValue], ...],
    ) -> SubmissionPolicy:
        if isinstance(spec, tuple):
            return cls.from_options(dict(spec))
        return cls(spec.graph_replay_ms, spec.scheduler_ms, spec.completion_ms, spec.kernel_launch_ms,
                   spec.piecewise_sync_ms, spec.framework_dispatch_ms, spec.graph_replay_host_ms, spec.device_only)

    def launch_ms(
        self, dies: Iterable[Device], *, captured: bool = False,
        envelope: Slot[DispatchEnvelopeSpec] = EMPTY_SLOT, burst: bool = False,
    ) -> float:
        """Return the total host cost at the declared submission boundary."""
        return sum(self.host_launch_terms(
            captured=captured, envelope=envelope, burst=burst,
            device_default=max((d.launch_us for d in dies), default=0.0) / MS_PER_S,
        ))

    def host_launch_terms(
        self, *, captured: bool = False, envelope: Slot[DispatchEnvelopeSpec] = EMPTY_SLOT, burst: bool = False,
        device_default: float = 0.0, eager_default: Slot[float] = EMPTY_SLOT,
        replay_default: Slot[float] = EMPTY_SLOT, device_boundary: bool = False,
        framework_default: Slot[float] = EMPTY_SLOT, piecewise: bool = False,
    ) -> tuple[float, float]:
        """Resolve framework dispatch and host enqueue in milliseconds."""
        if self.kernel_launch_ms.present:
            eager = self.kernel_launch_ms.value
        elif envelope.present and envelope.value.host_submit_ms:
            dispatch = envelope.value
            eager = (dispatch.host_submit_burst_ms
                     if burst and not captured and dispatch.task_queue_level and dispatch.host_submit_burst_ms
                     else dispatch.host_submit_ms)
        else:
            eager = eager_default.value_or(device_default)
        if not captured:
            framework = self.framework_dispatch_ms
            if not framework.value_or(0.0) and framework_default.present:
                framework = framework_default
            if not framework.present and not (self.device_only or device_boundary):
                raise ModelingError("framework_dispatch_ms_or_device_only_boundary_required")
            return framework.value_or(0.0), eager
        if self.graph_replay_ms.present:
            replay = self.graph_replay_ms.value
        elif replay_default.present:
            replay = replay_default.value
        elif envelope.present and envelope.value.npugraph_issue_ms:
            replay = envelope.value.npugraph_issue_ms
        else:
            replay = eager
        # Piecewise capture enters the compiled callable and graph wrapper per segment.
        if piecewise and not self.graph_replay_host_ms:
            return self.framework_dispatch_ms.value_or(0.0) or framework_default.value_or(0.0), replay
        return self.graph_replay_host_ms, replay


def submission_policy_for(fields: Mapping[str, JsonTree]) -> SubmissionPolicy:
    return SubmissionPolicy.from_options(fields)


def framework_dispatch_proxy_ms(envelope: Slot[DispatchEnvelopeSpec]) -> float:
    """Resolve the available P15 host-path contrast as a frontend service proxy."""
    if not envelope.present or not envelope.value.host_submit_ms:
        return 0.0
    dispatch = envelope.value
    # P15 has no isolated Python timer. Use eager minus replay, or the
    # sustained-minus-single host contrast when replay is unsealed.
    if dispatch.npugraph_issue_ms:
        return max(0.0, dispatch.host_submit_ms - dispatch.npugraph_issue_ms)
    return max(0.0, dispatch.host_submit_burst_ms - dispatch.host_submit_ms)


def _wire_time(event: Event) -> float | JsonNull:
    moment = event.time
    return moment if moment is not None else JsonNull.NULL


class _HostSubmitTiming(TypedDict):
    replica: int
    stage: int
    start_ms: float | JsonNull
    start_ns: int | JsonNull


class _ScheduledIterationTiming(TypedDict):
    replica: int
    iteration: int
    start_ms: float
    end_ms: float
    duration_ms: float
    mode: str
    valid_tokens: int
    padded_tokens: int
    graph_bucket: int | JsonNull
    replay_scope: str
    operators: int
    device_end_ms: float | JsonNull
    host_result_ready_ms: float | JsonNull
    implementation_selections: list[dict[str, JsonValue]]
    host_submits: list[_HostSubmitTiming]
    declared_commit_ms: dict[str, float | JsonNull]
    fallback_commit_ms: dict[str, float | JsonNull]
    offload_release_ms: float | JsonNull
    obs_wall: JsonObject


def clock_ns(time_ms: float) -> int:
    """Round an absolute engine timestamp once, before subtracting endpoints."""
    return round(time_ms * NS_PER_MS)


def _complete_ns(event: Event) -> int:
    if event.time is None:
        raise ModelingError(f"obs_wall_event_unsettled:{event.name}")
    return clock_ns(event.time)


@dataclass(frozen=True, slots=True)
class DispatchInterval:
    kind: Literal["host", "stars", "sync", "d2h"]
    end: Event
    after: Slot[tuple[Event, ...]] = EMPTY_SLOT

    def bounds_ns(self, release_ns: int) -> tuple[int, int]:
        stop = _complete_ns(self.end)
        if self.after.present:
            return max(release_ns, max(map(_complete_ns, self.after.value), default=release_ns)), stop
        if self.end.started is None:
            raise ModelingError(f"obs_wall_event_not_started:{self.end.name}")
        return clock_ns(self.end.started), stop


def settle_obs_wall(
    start: int, forward_start: int, forward_end: int, end: int,
    intervals: Iterable[DispatchInterval] = (),
) -> ObsWallTiming:
    """Attribute only the wall outside forward, in host, STARS, sync, DMA order."""
    by_kind: dict[str, list[tuple[int, int]]] = {kind: [] for kind in ("host", "stars", "sync", "d2h")}
    by_signal: dict[Event, list[tuple[int, int]]] = {}
    for interval in intervals:
        lower, upper = interval.bounds_ns(start)
        if lower < upper:
            if interval.kind == "sync":
                by_signal.setdefault(interval.end, []).append((lower, upper))
            else:
                by_kind[interval.kind].append((lower, upper))
    by_kind["sync"].extend(span for spans in by_signal.values() for span in _merge_ns_intervals(spans))
    complement = ((start, forward_start), (forward_end, end))
    claimed: list[tuple[int, int]] = []
    exposed: list[int] = []
    service: list[int] = []
    for spans in by_kind.values():
        service.append(sum(upper - lower for lower, upper in spans))
        clipped = _merge_ns_intervals(
            (max(lower, left), min(upper, right))
            for lower, upper in spans for left, right in complement
        )
        exposed.append(_diff_ns_intervals(clipped, claimed))
        claimed = _merge_ns_intervals((*claimed, *clipped))
    host, stars, sync, d2h = exposed
    host_service, stars_service, sync_service, d2h_service = service
    return ObsWallTiming(
        start, forward_start, forward_end, end, host, stars, sync, d2h,
        (forward_start - start) + (end - forward_end) - sum(exposed),
        host_service, stars_service, sync_service, d2h_service,
    )


@dataclass
class ScheduledIteration:
    replica: int
    iteration: int
    completion: Event
    start_ms: float
    mode: str
    valid_tokens: int
    padded_tokens: int
    graph_bucket: Slot[int]
    replay_scope: str
    operators: int
    commits: Mapping[str, Event]
    device_complete: Event
    host_results: Mapping[str, Event]
    client_deliveries: Mapping[str, Event]
    implementation_selections: tuple[dict[str, JsonValue], ...] = ()
    host_submits: tuple[tuple[int, int, Event], ...] = ()
    declared_commits: Mapping[str, Event] = field(default_factory=dict)
    fallback_commits: Mapping[str, Event] = field(default_factory=dict)
    offload_release: Slot[Event] = EMPTY_SLOT
    forward_starts: tuple[Event, ...] = ()
    dispatch_intervals: tuple[DispatchInterval, ...] = ()
    priced_forward: Slot[tuple[ObsWallTiming, Event]] = EMPTY_SLOT

    @property
    def s_ns(self) -> int:
        return clock_ns(self.start_ms)

    @property
    def obs_wall(self) -> ObsWallTiming:
        end = _complete_ns(self.completion)
        if self.mode == "retire":
            return settle_obs_wall(self.s_ns, end, end, end, self.dispatch_intervals)
        if self.priced_forward.present:
            sealed, forward = self.priced_forward.value
            if forward.started is None:
                raise ModelingError(f"obs_wall_event_not_started:{forward.name}")
            settled = settle_obs_wall(
                self.s_ns, clock_ns(forward.started), _complete_ns(forward), end, self.dispatch_intervals,
            )
            return replace(
                settled,
                host_dispatch_work_exposed_ns=settled.host_dispatch_work_exposed_ns + sealed.host_dispatch_work_exposed_ns,
                stars_uncovered_issue_ns=sealed.stars_uncovered_issue_ns,
                stream_sync_edges_ns=sealed.stream_sync_edges_ns,
                d2h_barriers_ns=sealed.d2h_barriers_ns,
                uncovered_gap_ns=settled.uncovered_gap_ns - (sealed.wall_ns - sealed.forward_ns) + sealed.uncovered_gap_ns,
                host_dispatch_work_ns=settled.host_dispatch_work_ns + sealed.host_dispatch_work_ns,
                stars_issue_service_ns=sealed.stars_issue_service_ns,
                stream_sync_service_ns=sealed.stream_sync_service_ns,
                d2h_barrier_service_ns=sealed.d2h_barrier_service_ns,
            )
        start = self.device_complete.started
        forward_end = _complete_ns(self.device_complete)
        forward_start = min(map(_complete_ns, self.forward_starts), default=(
            clock_ns(start) if start is not None else forward_end
        ))
        return settle_obs_wall(self.s_ns, forward_start, forward_end, end, self.dispatch_intervals)

    def to_dict(self) -> _ScheduledIterationTiming:
        end_ms = self.completion.time
        if end_ms is None:
            raise ModelingError("scheduled_iteration_incomplete")
        return {
            "replica": self.replica, "iteration": self.iteration,
            "start_ms": self.start_ms, "end_ms": end_ms,
            "duration_ms": end_ms - self.start_ms,
            "mode": self.mode, "valid_tokens": self.valid_tokens,
            "padded_tokens": self.padded_tokens, "graph_bucket": self.graph_bucket.value if self.graph_bucket.present else JsonNull.NULL,
            "replay_scope": self.replay_scope, "operators": self.operators,
            "device_end_ms": _wire_time(self.device_complete),
            "host_result_ready_ms": max(
                (time for event in self.host_results.values() if (time := event.time) is not None), default=JsonNull.NULL,
            ),
            "implementation_selections": list(self.implementation_selections),
            "host_submits": [
                {"replica": replica, "stage": stage, "start_ms": _wire_time(event),
                 "start_ns": _complete_ns(event)}
                for replica, stage, event in self.host_submits],
            "declared_commit_ms": {
                request: _wire_time(event) for request, event in self.declared_commits.items()},
            "fallback_commit_ms": {
                request: _wire_time(event) for request, event in self.fallback_commits.items()},
            "offload_release_ms": (
                _wire_time(self.offload_release.value) if self.offload_release.present else JsonNull.NULL),
            "obs_wall": self.obs_wall.wire_fields(project_json),
        }


def is_zero_kernel_view(op: OpSpec) -> bool:
    """True for dense zero-kernel views, aliases, and internal non-kernel stages (INV-AFFINE-BIT-LEGALIZATION)."""
    family = op.family.strip().lower()
    strided = op.layout.strip().lower() == "strided"
    if strided or family in {"slice_view", "tensor_view"}:
        if op.ports.materialized.value_or(False):
            return False
        declared = op.ports.source_layout
        if not declared.present and op.ports.alias_of.present:
            declared = op.ports.output_layout
        if declared.present:
            source = declared.value
            shape = source.shape.value_or(op.local_shape)
            quant = op.quant
            src_dtype = quant.input_dtype.value.value if quant.input_dtype.present else quant.input_format.text_or(op.dtype)
            dst_dtype = quant.output_dtype.value.value if quant.output_dtype.present else quant.output_format.text_or(op.dtype)
            if src_dtype.casefold() != dst_dtype.casefold():
                return False
            elem_bits = int(8 * dtype_bytes(dst_dtype))
            # Source strides and offsets are declared in elements. Packed
            # sub-byte consumers still need a byte-addressable starting point.
            if source.strides or not shape:
                return (source.offset * elem_bits % max(8, elem_bits) == 0
                        and is_dense_bits(shape, tuple(stride * elem_bits for stride in source.strides), elem_bits))
            return not strided and source.offset * elem_bits % max(8, elem_bits) == 0
        if strided:
            return False
    if family in ZERO_KERNEL_VIEW_FAMILIES or op.ports.alias_of.present:
        return True
    lowering = op.execution.lowering
    if lowering.launch_count.value_or(-1) == 0:
        return True
    if family != "tensor_view" or op.ports.materialized.value_or(False):
        return False
    if lowering.resource_work.present:
        work = lowering.resource_work.value
        if (any((work.aiv_ops, work.mte1_bytes, work.mte2_aic_bytes, work.mte2_aiv_bytes,
                 work.mte3_bytes, work.fixpipe_bytes, work.hbm_read_bytes, work.hbm_write_bytes,
                 work.l2_bytes, work.hccl_bytes, work.aicpu_ms))
                or any(amount for _, amount in (*work.aic_flops, *work.aiv_ops_by_dtype))
                or any(term.amount for term in work.extended)
                or any(term.byte_count for term in work.fabric_work)):
            return False
    return not any((op.execution.memory.mte1_bytes.value_or(0.0),
                    op.quant.fixpipe_bytes.value_or(0.0), op.flops, op.hbm_bytes,
                    op.mte2_bytes, op.mte3_bytes, op.vector_ops, op.link_bytes))

def _merge_ns_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    cleaned = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _to_ns_intervals(intervals_ms: Iterable[tuple[float, float]]) -> list[tuple[int, int]]:
    raw = []
    for start_ms, end_ms in intervals_ms:
        s_ns = int(round(float(start_ms) * NS_PER_MS))
        e_ns = int(round(float(end_ms) * NS_PER_MS))
        if e_ns > s_ns:
            raw.append((s_ns, e_ns))
    return _merge_ns_intervals(raw)


def interval_union_ns(intervals_ms: Iterable[tuple[float, float]]) -> int:
    """Total wall-clock nanoseconds covered by the union of intervals."""
    return sum(end - start for start, end in _to_ns_intervals(intervals_ms))


def _diff_ns_intervals(
    desc: list[tuple[int, int]], comp: list[tuple[int, int]]
) -> int:
    if not desc:
        return 0
    if not comp:
        return sum(end - start for start, end in desc)
    uncovered = 0
    c_idx = 0
    c_len = len(comp)
    for d_start, d_end in desc:
        cursor = d_start
        while c_idx < c_len and comp[c_idx][1] <= cursor:
            c_idx += 1
        scan = c_idx
        while scan < c_len and comp[scan][0] < d_end:
            c_start, c_end = comp[scan]
            if c_start > cursor:
                uncovered += c_start - cursor
            if c_end > cursor:
                cursor = c_end
            if cursor >= d_end:
                break
            scan += 1
        if cursor < d_end:
            uncovered += d_end - cursor
    return uncovered


def compute_uncovered_stars_ns(
    descriptor_intervals_ms: Iterable[tuple[float, float]],
    compute_intervals_ms: Iterable[tuple[float, float]],
) -> int:
    """Measure ``D \\ C`` in integer ns across all ``N >= 1`` streams."""
    return _diff_ns_intervals(
        _to_ns_intervals(descriptor_intervals_ms),
        _to_ns_intervals(compute_intervals_ms),
    )


@dataclass(frozen=True, slots=True)
class StarsDescriptorId:
    """Unique physical descriptor key inside one device replay."""

    replay: int
    die: int
    stream: str
    kernel_occurrence: int
    descriptor_ordinal: int


@dataclass
class StarsDescriptorRecord:
    """Event handles (cleared on retirement) and frozen timing for one descriptor."""

    descriptor_id: StarsDescriptorId
    lane_index: int
    issue_duration_ms: float
    issue_start_event: Slot[Event]
    issue_done_event: Slot[Event]
    kernel_start_event: Slot[Event] = EMPTY_SLOT
    kernel_done_event: Slot[Event] = EMPTY_SLOT
    retired_issue_interval_ms: Slot[tuple[float, float]] = EMPTY_SLOT
    retired_compute_interval_ms: Slot[tuple[float, float]] = EMPTY_SLOT

    @property
    def issue_interval_ms(self) -> Slot[tuple[float, float]]:
        if self.retired_issue_interval_ms.present:
            return self.retired_issue_interval_ms
        end_ms = _event_time(self.issue_done_event)
        if not end_ms.present:
            return EMPTY_SLOT
        start_ms = max(0.0, end_ms.value - self.issue_duration_ms)
        issue_started = _event_time(self.issue_start_event)
        return Slot.of((max(start_ms, issue_started.value_or(start_ms)), end_ms.value))

    @property
    def compute_interval_ms(self) -> Slot[tuple[float, float]]:
        if self.retired_compute_interval_ms.present:
            return self.retired_compute_interval_ms
        end_ms = _event_time(self.kernel_done_event)
        if not end_ms.present:
            return EMPTY_SLOT
        start_ms = _event_time(self.kernel_start_event)
        if not start_ms.present:
            start_ms = _event_time(self.issue_done_event)
        return Slot.of((start_ms.value_or(0.0), end_ms.value))

    def retire(self) -> tuple[Slot[tuple[float, float]], Slot[tuple[float, float]]]:
        """Snapshot numeric intervals and release all live Engine Event handles."""
        issue_iv = self.issue_interval_ms
        comp_iv = self.compute_interval_ms
        self.retired_issue_interval_ms = issue_iv
        self.retired_compute_interval_ms = comp_iv
        self.issue_start_event = EMPTY_SLOT
        self.issue_done_event = EMPTY_SLOT
        self.kernel_start_event = EMPTY_SLOT
        self.kernel_done_event = EMPTY_SLOT
        return issue_iv, comp_iv


def _event_time(event: Slot[Event]) -> Slot[float]:
    time_ms = event.value.time if event.present else None
    return EMPTY_SLOT if time_ms is None else Slot.of(time_ms)


@dataclass(frozen=True, slots=True)
class StarsLaunchEligibility:
    """Resolved P15 STARS launch eligibility honoring ``includes_min_kernel`` flags."""

    issue_interval_eligible: bool
    first_issue_eligible: bool
    issue_interval_ns: float
    first_issue_total_ns: float
    first_issue_extra_ns: float
    owner_kind: str
    submission_mode: str = "eager"
    issue_interval_includes_min_kernel: bool = False
    first_issue_includes_min_kernel: bool = False

    @property
    def issue_interval_us(self) -> float:
        return self.issue_interval_ns / NS_PER_US

    @property
    def first_issue_us(self) -> float:
        return self.first_issue_extra_ns / NS_PER_US

    @property
    def issue_interval_ms(self) -> float:
        return self.issue_interval_ns / NS_PER_MS

    @property
    def first_issue_total_ms(self) -> float:
        return self.first_issue_total_ns / NS_PER_MS


class _P15Metric(Protocol):
    @property
    def p50(self) -> Slot[float]: ...


class _P15Cell(Protocol):
    @property
    def parameters(self) -> Mapping[str, FrozenJsonValue]: ...
    @property
    def metrics(self) -> Mapping[str, _P15Metric]: ...


@runtime_checkable
class _PrimitiveCellLookup(Protocol):
    def cell(self, primitive_id: str, /) -> _P15Cell: ...


class _RecipeContextView(Protocol):
    @property
    def primitive_table(self) -> _PrimitiveCellLookup | PrimitiveTableBinding | None: ...


def _extract_p15_cell(table_or_ctx: Slot[_PrimitiveCellLookup | _RecipeContextView]) -> Slot[_P15Cell]:
    if not table_or_ctx.present:
        return EMPTY_SLOT
    source = table_or_ctx.value
    table = source if isinstance(source, _PrimitiveCellLookup) else source.primitive_table
    if not isinstance(table, _PrimitiveCellLookup):
        return EMPTY_SLOT
    return Slot.of(table.cell(P15_PRIMITIVE_ID))


def _p15_parameters(cell: Slot[_P15Cell]) -> Mapping[str, FrozenJsonValue]:
    if not cell.present:
        return {}
    parameters: Mapping[str, FrozenJsonValue] = cell.value.parameters
    return parameters


class _MetricReader(Protocol):
    def __call__(self, metric: str, default: float = ..., /) -> float: ...


def _read_p15_metric_ns(
    cell: _P15Cell, metric: str, default_ns: float, metric_reader: Slot[_MetricReader],
) -> Slot[float]:
    if metric_reader.present:
        return Slot.of(float(metric_reader.value(metric, default_ns)))
    band = cell.metrics.get(metric)
    if band is None or not band.p50.present:
        return EMPTY_SLOT
    val = band.p50.value
    return Slot.of(val) if val > 0.0 else EMPTY_SLOT


def resolve_stars_launch_eligibility(
    table_or_ctx: Slot[_PrimitiveCellLookup | _RecipeContextView],
    *,
    owner_kind: str = "aiv",
    submission_mode: str = "eager",
    has_kernel_work: bool = True,
    declared_spec: Slot[StarsSpec] = EMPTY_SLOT,
    metric_reader: Slot[_MetricReader] = EMPTY_SLOT,
) -> StarsLaunchEligibility:
    """Single canonical resolver for P15 STARS first-issue and interval eligibility."""
    norm_owner = str(owner_kind or "aic").strip().lower()
    norm_mode = str(submission_mode or "eager").strip().lower()
    declared_interval_ns = (
        float(declared_spec.value.issue_interval_us) * NS_PER_US if declared_spec.present else 0.0
    )
    declared_first_ns = (
        float(declared_spec.value.first_issue_us) * NS_PER_US if declared_spec.present else 0.0
    )
    cell_result = _extract_p15_cell(table_or_ctx)
    if not cell_result.present:
        total_ns = declared_interval_ns + declared_first_ns if declared_first_ns > 0.0 else 0.0
        return StarsLaunchEligibility(
            issue_interval_eligible=declared_interval_ns > 0.0,
            first_issue_eligible=declared_first_ns > 0.0,
            issue_interval_ns=declared_interval_ns,
            first_issue_total_ns=total_ns,
            first_issue_extra_ns=declared_first_ns,
            owner_kind=norm_owner,
            submission_mode=norm_mode,
        )
    cell = cell_result.value
    params: Mapping[str, FrozenJsonValue] = cell.parameters
    interval_inc = bool(params.get("issue_interval_includes_min_kernel", False))
    first_inc = bool(params.get("first_issue_includes_min_kernel", False))
    measured_owner = str(params.get("issue_interval_owner") or _P15_OWNER_ALL).strip().lower()
    interval_metric = "npugraph_issue_ns" if norm_mode == "aclgraph" else "issue_interval_ns"
    interval_band = cell.metrics.get(interval_metric)
    interval_measured = interval_band is not None and interval_band.p50.present
    interval_allowed = (
        not (has_kernel_work and interval_inc)
        and (
            measured_owner in {_P15_OWNER_ALL, norm_owner}
            or (not has_kernel_work and not interval_measured)
        )
    )
    if interval_allowed:
        read_interval = _read_p15_metric_ns(cell, interval_metric, declared_interval_ns, metric_reader)
        interval_ns = read_interval.value_or(declared_interval_ns)
    else:
        interval_ns = declared_interval_ns

    first_metric = f"{norm_owner}_first_issue_ns"
    first_allowed = not (has_kernel_work and first_inc)
    first_total_ns = 0.0
    if first_allowed and first_metric in cell.metrics:
        if metric_reader.present:
            first_total_ns = float(metric_reader.value(first_metric))
            first_extra_ns = max(0.0, first_total_ns - interval_ns)
        else:
            measured_first = _read_p15_metric_ns(cell, first_metric, 0.0, EMPTY_SLOT)
            if measured_first.present:
                first_total_ns = measured_first.value
                first_extra_ns = max(0.0, first_total_ns - interval_ns)
            else:
                first_extra_ns = declared_first_ns
                first_total_ns = (
                    declared_interval_ns + declared_first_ns if declared_first_ns > 0.0 else 0.0
                )
    else:
        first_extra_ns = declared_first_ns
        first_total_ns = (
            declared_interval_ns + declared_first_ns if declared_first_ns > 0.0 else 0.0
        )

    return StarsLaunchEligibility(
        issue_interval_eligible=interval_allowed and interval_ns > 0.0,
        first_issue_eligible=first_allowed and first_total_ns > 0.0,
        issue_interval_ns=interval_ns,
        first_issue_total_ns=first_total_ns,
        first_issue_extra_ns=first_extra_ns,
        owner_kind=norm_owner,
        submission_mode=norm_mode,
        issue_interval_includes_min_kernel=interval_inc,
        first_issue_includes_min_kernel=first_inc,
    )



def net_stars_pacing(
    envelope: Slot[DispatchEnvelopeSpec], table: Slot[_PrimitiveCellLookup], *,
    owner_kind: str, minimum_already_billed: bool = True,
) -> tuple[float, float]:
    """Return issue interval and idle startup after removing the billed kernel floor."""
    if not envelope.present:
        return 0.0, 0.0
    dispatch = envelope.value
    cell = _extract_p15_cell(table)
    params = _p15_parameters(cell)
    minimum = dispatch.min_kernel_floor_ms if minimum_already_billed else 0.0
    interval = dispatch.issue_interval_ms
    if params.get("issue_interval_includes_min_kernel", dispatch.issue_interval_includes_min_kernel):
        interval = max(0.0, interval - minimum)
    if params.get("issue_interval_owner", _P15_OWNER_ALL) not in (_P15_OWNER_ALL, owner_kind):
        interval = 0.0
    first = dispatch.aic_first_issue_ms if owner_kind == "aic" else dispatch.aiv_first_issue_ms
    if params.get("first_issue_includes_min_kernel", False):
        first = max(0.0, first - minimum)
    return interval, first


def p15_first_issue_ms(
    table_or_ctx: _PrimitiveCellLookup | _RecipeContextView, *, owner_kind: str = "aiv", has_kernel_work: bool = True,
) -> float:
    """Return dispatch-only P15 first-issue latency in ms (0.0 when kernel-inclusive or absent)."""
    return resolve_stars_launch_eligibility(
        Slot.of(table_or_ctx), owner_kind=owner_kind, has_kernel_work=has_kernel_work,
    ).first_issue_total_ms


def p15_issue_interval_ms(
    table_or_ctx: _PrimitiveCellLookup | _RecipeContextView,
    *,
    owner_kind: str = "aiv",
    submission_mode: str = "eager",
    has_kernel_work: bool = True,
) -> float:
    """Return dispatch-only P15 issue-interval latency in ms (0.0 when kernel-inclusive or absent)."""
    return resolve_stars_launch_eligibility(
        Slot.of(table_or_ctx),
        owner_kind=owner_kind,
        submission_mode=submission_mode,
        has_kernel_work=has_kernel_work,
    ).issue_interval_ms


class StarsDescriptorQueue:
    """Device-boundary STARS FIFO descriptor issue queue on the shared Engine."""

    def __init__(
        self,
        spec: StarsSpec,
        *,
        die_id: int = 0,
        namespace: str = "",
        controller_id: str = "",
        first_issue_includes_min_kernel: bool = False,
        issue_interval_includes_min_kernel: bool = False,
        primitive_table: Slot[_PrimitiveCellLookup] = EMPTY_SLOT,
    ) -> None:
        self.spec = spec
        self.die_id = int(die_id)
        self.namespace = str(namespace)
        p15_cell = _extract_p15_cell(primitive_table)
        p15_params = _p15_parameters(p15_cell)
        self.first_issue_includes_min_kernel = bool(
            first_issue_includes_min_kernel
            or p15_params.get("first_issue_includes_min_kernel", False)
        )
        self.issue_interval_includes_min_kernel = bool(
            issue_interval_includes_min_kernel
            or p15_params.get("issue_interval_includes_min_kernel", False)
        )
        self.scope_key = (
            str(controller_id)
            if controller_id
            else (f"die{self.die_id}" if spec.queue_scope == "die" else str(spec.queue_scope))
        )
        self.lane_names = tuple(
            f"{self.namespace}stars:{self.scope_key}:lane{idx}"
            for idx in range(int(spec.lanes))
        )
        self.credit_pool = f"{self.namespace}stars:{self.scope_key}:credits"
        self._ready_lane_tails: list[Slot[Event]] = [EMPTY_SLOT for _ in self.lane_names]
        self._ready_ordinal = 0
        self._ordinal = 0
        self._descriptor_count = 0
        self._replay_first_charged: set[tuple[int, int]] = set()
        self._replay_active_counts: dict[tuple[int, int], int] = {}
        self._latest_replay_by_die: dict[int, int] = {}
        self._stream_last_kernel_done: dict[tuple[int, str], Event] = {}
        self._stream_last_issue_start: dict[tuple[int, str], Event] = {}
        self._active_records: dict[int, StarsDescriptorRecord] = {}
        self._retired_desc_ns: list[tuple[int, int]] = []
        self._retired_comp_ns: list[tuple[int, int]] = []
        self._folded_desc_ns: int = 0
        self._folded_comp_ns: int = 0
        self._folded_uncovered_ns: int = 0

    @classmethod
    def for_physical_die(cls, die: int) -> StarsDescriptorQueue:
        queue = cls(StarsSpec("die", STARS_CREDITS_PER_DIE, 1, 0.0, 0.0,
                              "stream_predecessor_done", P15_PRIMITIVE_ID), die_id=die)
        queue.lane_names = (f"die:{die}:stars_sq",)
        queue.credit_pool = f"die:{die}:stars_credits"
        return queue

    def submit_ready(
        self, engine: Engine, name: str, ready: Event, completed: Event, *,
        interval_ms: float, first_ms: float,
    ) -> tuple[Event, Event]:
        """Issue in readiness order, holding one credit until device completion."""
        credit = Allocation(f"{name}:credit", self.credit_pool, 1.0)
        issued = engine.future(f"{name}:issued")

        def arbitrate(admitted: Event) -> None:
            index = self._ready_ordinal % len(self.lane_names)
            self._ready_ordinal += 1
            lane = self.lane_names[index]
            previous = self._ready_lane_tails[index]
            last_time = _event_time(previous)
            admitted_at = admitted.time
            assert admitted_at is not None
            idle = not previous.present or (last_time.present and last_time.value < admitted_at)
            label = "first_issue" if idle and first_ms else "descriptor_issue"
            service = max(first_ms, interval_ms) if idle else interval_ms
            dependencies = (admitted, *previous.entries)

            def publish(event: Event) -> None:
                issued.started = event.started
                engine.resolve(issued)

            self._ready_lane_tails[index] = Slot.of(engine.submit(
                f"{name}:{label}", {lane: service}, after=dependencies, caps={lane: 1.0},
                on_complete=publish, native_hook=True,
            ))

        admitted = engine.submit(f"{name}:credit_acquire", after=(ready,), acquire=(credit,),
                                 on_complete=arbitrate, native_hook=True)
        engine.submit(f"{name}:credit_release", after=(completed,), free=(credit,))
        return admitted, issued

    @property
    def active(self) -> bool:
        return True

    @property
    def descriptor_count(self) -> int:
        return self._descriptor_count

    @property
    def records(self) -> list[StarsDescriptorRecord]:
        """Currently active (unretired) in-flight descriptor records."""
        return list(self._active_records.values())

    def ensure_engine_resources(self, engine: Engine) -> None:
        """Register FIFO STARS lane resources and credit pool on ``engine``."""
        new_resources = [
            Resource(name, float(self.spec.queue_depth), "ms", "fifo", self.spec.queue_depth)
            if name.endswith(":stars_sq") else Resource(name, 1.0, "ms", "fifo")
            for name in self.lane_names
            if name not in engine.resources
        ]
        new_pools = (
            {self.credit_pool: float(self.spec.queue_depth)}
            if self.credit_pool not in engine.pools
            else {}
        )
        if new_resources or new_pools:
            engine.extend(new_resources, pools=new_pools)

    def issue_interval_eligible(self, *, has_kernel_work: bool = False) -> bool:
        """True iff steady-state STARS issue interval may be billed on this descriptor."""
        if has_kernel_work and self.issue_interval_includes_min_kernel:
            return False
        return float(self.spec.issue_interval_us) > 0.0

    def first_issue_eligible(
        self,
        replay_key: tuple[int, int],
        *,
        has_kernel_work: bool = False,
    ) -> bool:
        """True iff ``replay_key`` is eligible for STARS first-issue launch overhead."""
        if replay_key in self._replay_first_charged:
            return False
        if has_kernel_work and self.first_issue_includes_min_kernel:
            return False
        return float(self.spec.first_issue_us) > 0.0

    def issue_descriptor(
        self,
        engine: Engine,
        *,
        replay: int,
        stream: str,
        kernel_occurrence: int,
        descriptor_ready: Event,
        owner: str = "",
        die: Slot[int] = EMPTY_SLOT,
        has_kernel_work: bool = False,
    ) -> tuple[StarsDescriptorRecord, Allocation]:
        """Submit one STARS descriptor issue task obeying lane FIFO + credit depth."""
        self.ensure_engine_resources(engine)
        die_num = die.value_or(self.die_id)
        ordinal = self._ordinal
        self._ordinal += 1
        self._descriptor_count += 1
        desc_id = StarsDescriptorId(
            replay=int(replay),
            die=die_num,
            stream=str(stream or "main"),
            kernel_occurrence=int(kernel_occurrence),
            descriptor_ordinal=ordinal,
        )
        lane_index = ordinal % len(self.lane_names)
        lane_name = self.lane_names[lane_index]
        duration_ms = (
            float(self.spec.issue_interval_us) / MS_PER_S
            if self.issue_interval_eligible(has_kernel_work=has_kernel_work)
            else 0.0
        )
        replay_int = int(replay)
        replay_key = (replay_int, die_num)
        prev_latest = self._latest_replay_by_die.get(die_num, -1)
        if replay_int > prev_latest:
            self._latest_replay_by_die[die_num] = replay_int
            for old_key in [
                k for k in self._replay_first_charged
                if k[1] == die_num and k[0] < replay_int
                and k not in self._replay_active_counts
            ]:
                self._replay_first_charged.discard(old_key)
        # Evict retired replay keys for this die when a new replay begins (O(active) state)
        if replay_key not in self._replay_first_charged:
            stale = [
                k for k in self._replay_first_charged
                if k[1] == die_num and self._replay_active_counts.get(k, 0) <= 0
            ]
            for k in stale:
                self._replay_first_charged.discard(k)
        if self.first_issue_eligible(replay_key, has_kernel_work=has_kernel_work):
            duration_ms += float(self.spec.first_issue_us) / MS_PER_S
            self._replay_first_charged.add(replay_key)
        self._replay_active_counts[replay_key] = (
            self._replay_active_counts.get(replay_key, 0) + 1
        )

        stream_key = (die_num, desc_id.stream)
        after_events = [descriptor_ready]
        prev_issue_start = self._stream_last_issue_start.get(stream_key)
        if prev_issue_start is not None:
            after_events.append(prev_issue_start)
        if self.spec.release_policy == "stream_predecessor_done":
            prev_done = self._stream_last_kernel_done.get(stream_key)
            if prev_done is not None:
                after_events.append(prev_done)

        prefix = (
            f"{self.namespace}stars:{self.scope_key}:r{replay}:d{die_num}:"
            f"{desc_id.stream}:occ{kernel_occurrence}:ord{ordinal}"
        )
        credit_alloc = Allocation(
            f"{prefix}:credit", self.credit_pool, 1.0, (0,)
        )
        issue_done = engine.submit(
            f"{prefix}:issue",
            {lane_name: duration_ms},
            after=tuple(after_events),
            acquire=(credit_alloc,),
            owner=owner,
        )
        issue_start = engine.start_boundary(issue_done, f"{prefix}:issue_start")
        self._stream_last_issue_start[stream_key] = issue_start
        record = StarsDescriptorRecord(
            descriptor_id=desc_id,
            lane_index=lane_index,
            issue_duration_ms=duration_ms,
            issue_start_event=Slot.of(issue_start),
            issue_done_event=Slot.of(issue_done),
        )
        self._active_records[ordinal] = record
        return record, credit_alloc

    def _fold_retired_up_to(self, horizon: Slot[int]) -> None:
        """Fold retired intervals ending <= ``horizon_ns`` into O(1) counters."""
        if not self._retired_desc_ns and not self._retired_comp_ns:
            return
        if not horizon.present:
            self._folded_desc_ns += sum(e - s for s, e in self._retired_desc_ns)
            self._folded_comp_ns += sum(e - s for s, e in self._retired_comp_ns)
            self._folded_uncovered_ns += _diff_ns_intervals(
                self._retired_desc_ns, self._retired_comp_ns
            )
            self._retired_desc_ns = []
            self._retired_comp_ns = []
            return
        horizon_ns = horizon.value
        fold_desc: list[tuple[int, int]] = []
        keep_desc: list[tuple[int, int]] = []
        for s_ns, e_ns in self._retired_desc_ns:
            if e_ns <= horizon_ns:
                fold_desc.append((s_ns, e_ns))
            elif s_ns >= horizon_ns:
                keep_desc.append((s_ns, e_ns))
            else:
                fold_desc.append((s_ns, horizon_ns))
                keep_desc.append((horizon_ns, e_ns))
        fold_comp: list[tuple[int, int]] = []
        keep_comp: list[tuple[int, int]] = []
        for s_ns, e_ns in self._retired_comp_ns:
            if e_ns <= horizon_ns:
                fold_comp.append((s_ns, e_ns))
            elif s_ns >= horizon_ns:
                keep_comp.append((s_ns, e_ns))
            else:
                fold_comp.append((s_ns, horizon_ns))
                keep_comp.append((horizon_ns, e_ns))
        if not fold_desc and not fold_comp:
            return
        self._folded_desc_ns += sum(e - s for s, e in fold_desc)
        self._folded_comp_ns += sum(e - s for s, e in fold_comp)
        self._folded_uncovered_ns += _diff_ns_intervals(fold_desc, fold_comp)
        self._retired_desc_ns = keep_desc
        self._retired_comp_ns = keep_comp

    def _retire_record(self, ordinal: int) -> None:
        rec = self._active_records.pop(ordinal, None)
        if rec is None:
            return
        rkey = (rec.descriptor_id.replay, rec.descriptor_id.die)
        rem = self._replay_active_counts.get(rkey, 0) - 1
        if rem <= 0:
            self._replay_active_counts.pop(rkey, None)
            latest = self._latest_replay_by_die.get(rec.descriptor_id.die)
            if latest is not None and rec.descriptor_id.replay < latest:
                self._replay_first_charged.discard(rkey)
        else:
            self._replay_active_counts[rkey] = rem
        issue_iv, comp_iv = rec.retire()
        if issue_iv.present:
            s_ns = int(round(issue_iv.value[0] * NS_PER_MS))
            e_ns = int(round(issue_iv.value[1] * NS_PER_MS))
            if e_ns > s_ns:
                self._retired_desc_ns = _merge_ns_intervals(
                    (*self._retired_desc_ns, (s_ns, e_ns))
                )
        if comp_iv.present:
            s_ns = int(round(comp_iv.value[0] * NS_PER_MS))
            e_ns = int(round(comp_iv.value[1] * NS_PER_MS))
            if e_ns > s_ns:
                self._retired_comp_ns = _merge_ns_intervals(
                    (*self._retired_comp_ns, (s_ns, e_ns))
                )
        if not self._active_records:
            self._fold_retired_up_to(EMPTY_SLOT)
        else:
            starts: list[int] = []
            all_started = True
            for active in self._active_records.values():
                started = _event_time(active.issue_start_event)
                if not started.present:
                    all_started = False
                    break
                starts.append(int(round(started.value * NS_PER_MS)))
            if all_started and starts:
                self._fold_retired_up_to(Slot.of(min(starts)))

    def bind_kernel_execution(
        self,
        engine: Engine,
        record: StarsDescriptorRecord,
        credit_alloc: Allocation,
        *,
        kernel_start: Event,
        kernel_done: Event,
        owner: str = "",
    ) -> Event:
        """Bind physical kernel completion to credit release & handle retirement."""
        record.kernel_start_event = Slot.of(kernel_start)
        record.kernel_done_event = Slot.of(kernel_done)
        desc_id = record.descriptor_id
        self._stream_last_kernel_done[(desc_id.die, desc_id.stream)] = kernel_done
        ordinal = desc_id.descriptor_ordinal
        release_prefix = (
            f"{self.namespace}stars:{self.scope_key}:r{desc_id.replay}:"
            f"d{desc_id.die}:ord{ordinal}"
        )
        def retire_descriptor(_event: Event) -> None:
            self._retire_record(ordinal)

        return engine.submit(
            f"{release_prefix}:credit_free",
            after=(kernel_done,),
            free=(credit_alloc,),
            owner=owner,
            on_complete=retire_descriptor,
            native_hook=True,
        )

    def submit_kernel(
        self,
        engine: Engine,
        *,
        replay: int,
        stream: str,
        kernel_occurrence: int,
        descriptor_ready: Event,
        work: Mapping[str, float],
        data_deps: Iterable[Event] = (),
        owner: str = "",
        die: Slot[int] = EMPTY_SLOT,
        op: Slot[OpSpec] = EMPTY_SLOT,
    ) -> tuple[Event, Slot[StarsDescriptorRecord]]:
        """Issue descriptor (skipping zero-kernel views) and enforce stream order."""
        if op.present and is_zero_kernel_view(op.value):
            deps = (descriptor_ready, *tuple(data_deps))
            view_done = engine.submit(
                f"{self.namespace}view:r{replay}:{stream}:occ{kernel_occurrence}",
                after=deps,
                owner=owner,
            )
            return view_done, EMPTY_SLOT
        die_num = die.value_or(self.die_id)
        stream_name = str(stream or "main")
        prev_stream_done = self._stream_last_kernel_done.get((die_num, stream_name))
        record, credit_alloc = self.issue_descriptor(
            engine,
            replay=replay,
            stream=stream_name,
            kernel_occurrence=kernel_occurrence,
            descriptor_ready=descriptor_ready,
            owner=owner,
            die=Slot.of(die_num),
            has_kernel_work=bool(work),
        )
        # Descriptor prefetch overlaps prior compute under descriptor_ready,
        # while device kernel execution strictly preserves FIFO stream order.
        kernel_deps = [record.issue_done_event.value]
        if prev_stream_done is not None:
            kernel_deps.append(prev_stream_done)
        kernel_deps.extend(data_deps)
        prefix = (
            f"{self.namespace}stars_kernel:{self.scope_key}:r{replay}:d{die_num}:"
            f"{stream_name}:occ{kernel_occurrence}:ord{record.descriptor_id.descriptor_ordinal}"
        )
        kernel_done = engine.submit(
            prefix,
            dict(work),
            after=tuple(kernel_deps),
            owner=owner,
            coupled=len(work) > 1,
        )
        kernel_start = engine.start_boundary(kernel_done, f"{prefix}:start")
        self.bind_kernel_execution(
            engine, record, credit_alloc,
            kernel_start=kernel_start, kernel_done=kernel_done, owner=owner,
        )
        return kernel_done, Slot.of(record)

    def summary(self) -> dict[str, int | str]:
        """Compute exact integer-ns descriptor, compute union, and uncovered time."""
        active_desc = _to_ns_intervals(
            iv for rec in self._active_records.values() for iv in rec.issue_interval_ms.entries
        )
        active_comp = _to_ns_intervals(
            iv for rec in self._active_records.values() for iv in rec.compute_interval_ms.entries
        )
        desc_ns = _merge_ns_intervals((*self._retired_desc_ns, *active_desc))
        comp_ns = _merge_ns_intervals((*self._retired_comp_ns, *active_comp))
        return {
            "scope": self.scope_key,
            "lanes": int(self.spec.lanes),
            "queue_depth": int(self.spec.queue_depth),
            "release_policy": self.spec.release_policy,
            "descriptor_count": self._descriptor_count,
            "active_records": len(self._active_records),
            "descriptor_union_ns": self._folded_desc_ns + sum(e - s for s, e in desc_ns),
            "compute_union_ns": self._folded_comp_ns + sum(e - s for s, e in comp_ns),
            "uncovered_stars_ns": self._folded_uncovered_ns + _diff_ns_intervals(desc_ns, comp_ns),
        }
