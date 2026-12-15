# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stack capture buckets, piecewise splits, STARS submit, and stream overlap contracts.

[Role] Define immutable L0 execution-policy contracts for graph capture, STARS
  submission, multi-stream overlap, and post-accept speculative commit.
[Invariants] Pure frozen dataclasses with strict validation; no vendor imports.
[Timeouts & Locks] Pure in-memory validation; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot

from .common import ModelingError
from .json_wire import WireEncoder
from .operators import OWNER_KINDS, OwnerKind
from .stack_admission import (
    CAPTURE_FALLBACKS,
    CAPTURE_MODE_TO_RUNTIME,
    CAPTURE_MODES,
    CAPTURE_UNITS,
    CaptureFallback,
    CaptureMode,
    CaptureUnit,
)
from .stack_admission import (
    FULL_CAPTURE_PHASES as _FULL_CAPTURE_PHASES,
)
from .stack_admission import (
    int_tuple as _int_tuple,
)
from .stack_admission import (
    nonneg_float as _nonneg_float,
)
from .stack_admission import (
    nonneg_int as _nonneg_int,
)
from .stack_admission import (
    pos_int as _pos_int,
)
from .stack_admission import (
    req_str as _req_str,
)


class RuntimeCaptureProjection(TypedDict):
    graph_capture_mode: str
    graph_capture_keys: tuple[int, ...]
    piecewise_capture_keys: tuple[int, ...]
    graph_buckets: tuple[int, ...]
    captured_execution_mode: str
    compilation_config: Slot[JsonObject]


@dataclass(frozen=True, slots=True)
class _CaptureBucketRuleFields:
    mode: CaptureMode
    units: CaptureUnit = "tokens"
    full_keys: tuple[int, ...] = ()
    piecewise_keys: tuple[int, ...] = ()
    verify_stride: int = 1
    max_slots: Slot[int] = EMPTY_SLOT
    allow_mixed: bool = False
    allow_ragged: bool = False
    fallback_mode: CaptureFallback = "eager"
    enforce_eager_scopes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class CaptureBucketRule(_CaptureBucketRuleFields):
    """Non-lossy graph-capture eligibility, bucket sizing, and fallback rule."""

    def __init__(
        self,
        mode: CaptureMode,
        units: CaptureUnit = "tokens",
        full_keys: tuple[int, ...] = (),
        piecewise_keys: tuple[int, ...] = (),
        verify_stride: int = 1,
        max_slots: Slot[int] = EMPTY_SLOT,
        allow_mixed: bool = False,
        allow_ragged: bool = False,
        fallback_mode: CaptureFallback = "eager",
        enforce_eager_scopes: tuple[str, ...] = (),
    ) -> None:
        if mode not in CAPTURE_MODES:
            raise ModelingError(f"capture_bucket_mode_invalid:{mode!r}")
        if units not in CAPTURE_UNITS:
            raise ModelingError(f"capture_bucket_units_invalid:{units!r}")
        if fallback_mode not in CAPTURE_FALLBACKS:
            raise ModelingError(f"capture_bucket_fallback_invalid:{fallback_mode!r}")
        full_keys = tuple(sorted(set(_int_tuple(full_keys, "capture_full_keys_invalid", minimum=1))))
        piecewise_keys = tuple(sorted(set(_int_tuple(piecewise_keys, "capture_piecewise_keys_invalid", minimum=1))))
        verify_stride = _pos_int(verify_stride, "capture_verify_stride_invalid")
        if max_slots.present:
            max_slots = Slot.of(_pos_int(max_slots.value, "capture_max_slots_invalid"))
        enforce_eager_scopes = tuple(str(s).strip() for s in enforce_eager_scopes if str(s).strip())
        _CaptureBucketRuleFields.__init__(
            self,
            mode=mode, units=units, full_keys=full_keys, piecewise_keys=piecewise_keys,
            verify_stride=verify_stride, max_slots=max_slots, allow_mixed=allow_mixed,
            allow_ragged=allow_ragged, fallback_mode=fallback_mode,
            enforce_eager_scopes=enforce_eager_scopes,
        )

    def select_bucket(
        self,
        *,
        phase: str,
        active_tokens: int,
        is_ragged: bool = False,
        is_mixed: bool = False,
        scope: str = "target",
    ) -> tuple[Slot[int], Literal["full", "piecewise", "none"]]:
        """Resolve exact capture bucket and scope without collapsing FULL_AND_PIECEWISE."""
        if self.mode == "none" or scope in self.enforce_eager_scopes:
            return EMPTY_SLOT, "none"
        tokens = _pos_int(active_tokens, "capture_active_tokens_invalid")
        if self.max_slots.present and tokens > self.max_slots.value:
            return self._resolve_miss(tokens, is_mixed=is_mixed)
        full_eligible = self.mode == "full" or (
            self.mode in _FULL_CAPTURE_PHASES and phase in _FULL_CAPTURE_PHASES[self.mode]
        )
        if (is_ragged and not self.allow_ragged) or (is_mixed and not self.allow_mixed):
            full_eligible = False
        if full_eligible:
            bucket = next(
                (k for k in self.full_keys if k >= tokens and k % self.verify_stride == 0),
                None,
            )
            if bucket is not None:
                return Slot.of(bucket), "full"
        if self.mode in {"piecewise", "full_and_piecewise"} and (not is_mixed or self.allow_mixed):
            pw = next((k for k in self.piecewise_keys if k >= tokens), None)
            if pw is not None:
                return Slot.of(pw), "piecewise"
        return self._resolve_miss(tokens, is_mixed=is_mixed)

    def _resolve_miss(
        self, tokens: int, *, is_mixed: bool
    ) -> tuple[Slot[int], Literal["full", "piecewise", "none"]]:
        if self.fallback_mode == "piecewise" and (not is_mixed or self.allow_mixed):
            pw = next((k for k in self.piecewise_keys if k >= tokens), None)
            if pw is not None:
                return Slot.of(pw), "piecewise"
        if self.fallback_mode == "reject":
            raise ModelingError(f"capture_bucket_unavailable:mode={self.mode}:tokens={tokens}")
        return EMPTY_SLOT, "none"

    def project_runtime_capture(
        self,
        *,
        existing_compilation_config: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
        ensure_compilation_config: bool = False,
    ) -> RuntimeCaptureProjection:
        """Project this rule unconditionally onto canonical runtime capture fields.

        Both raw compose synchronization and typed ``PredictionSpine`` preparation
        consume this single projection so ``graph_capture_keys``,
        ``piecewise_capture_keys``, the legacy ``graph_buckets`` alias,
        ``captured_execution_mode``, and ``compilation_config`` remain mutually
        consistent and removed buckets can never be resurrected by parsing or
        ``GraphPolicy.select``.
        """
        graph_capture_mode, captured_execution_mode = CAPTURE_MODE_TO_RUNTIME[self.mode]
        full_keys = (
            self.full_keys
            if self.mode == "full" or self.mode in _FULL_CAPTURE_PHASES
            else ()
        )
        piecewise_keys = (
            self.piecewise_keys
            if (
                self.mode in {"piecewise", "full_and_piecewise"}
                or (self.mode != "none" and self.fallback_mode == "piecewise")
            )
            else ()
        )
        normalized_comp: Slot[JsonObject] = EMPTY_SLOT
        if existing_compilation_config.present or (
            ensure_compilation_config and self.mode != "none"
        ):
            comp = (
                dict(existing_compilation_config.value)
                if existing_compilation_config.present
                else {}
            )
            comp.pop("cudagraph_capture_sizes", None)
            if self.mode == "none":
                comp.pop("cudagraph_mode", None)
            else:
                comp["cudagraph_mode"] = captured_execution_mode
            if comp:
                normalized_comp = Slot.of(comp)
        return {
            "graph_capture_mode": graph_capture_mode,
            "graph_capture_keys": full_keys,
            "piecewise_capture_keys": piecewise_keys,
            "graph_buckets": (),
            "captured_execution_mode": captured_execution_mode,
            "compilation_config": normalized_comp,
        }

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "mode": encode(self.mode),
            "units": encode(self.units),
            "full_keys": encode(self.full_keys),
            "piecewise_keys": encode(self.piecewise_keys),
            "verify_stride": encode(self.verify_stride),
            "max_slots": encode(self.max_slots),
            "allow_mixed": encode(self.allow_mixed),
            "allow_ragged": encode(self.allow_ragged),
            "fallback_mode": encode(self.fallback_mode),
            "enforce_eager_scopes": encode(self.enforce_eager_scopes),
        }


@dataclass(frozen=True, slots=True)
class _PiecewiseSplitPointFields:
    call_or_occurrence_id: str
    scope: str = "target"
    stage: int = 0
    segment_index: int = 0
    reason: str = ""
    selected_key: Slot[int] = EMPTY_SLOT
    physical_rows: int = 0
    active_mask_count: int = 0
    host_launch_id: str = ""
    eager_island: bool = True


@dataclass(frozen=True, slots=True, init=False)
class PiecewiseSplitPoint(_PiecewiseSplitPointFields):
    """Stable occurrence-bound split point dividing captured segments and eager islands."""

    def __init__(
        self,
        call_or_occurrence_id: str,
        scope: str = "target",
        stage: int = 0,
        segment_index: int = 0,
        reason: str = "",
        selected_key: Slot[int] = EMPTY_SLOT,
        physical_rows: int = 0,
        active_mask_count: int = 0,
        host_launch_id: str = "",
        eager_island: bool = True,
    ) -> None:
        call_or_occurrence_id = _req_str(call_or_occurrence_id, "piecewise_split_id_required")
        stage = _nonneg_int(stage, "piecewise_split_stage_invalid")
        segment_index = _nonneg_int(segment_index, "piecewise_split_segment_invalid")
        physical_rows = _nonneg_int(physical_rows, "piecewise_split_rows_invalid")
        active_mask_count = _nonneg_int(active_mask_count, "piecewise_split_mask_invalid")
        if selected_key.present:
            selected_key = Slot.of(_pos_int(selected_key.value, "piecewise_split_key_invalid"))
        _PiecewiseSplitPointFields.__init__(
            self,
            call_or_occurrence_id=call_or_occurrence_id, scope=scope, stage=stage,
            segment_index=segment_index, reason=reason, selected_key=selected_key,
            physical_rows=physical_rows, active_mask_count=active_mask_count,
            host_launch_id=host_launch_id, eager_island=eager_island,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "call_or_occurrence_id": encode(self.call_or_occurrence_id),
            "scope": encode(self.scope),
            "stage": encode(self.stage),
            "segment_index": encode(self.segment_index),
            "reason": encode(self.reason),
            "selected_key": encode(self.selected_key),
            "physical_rows": encode(self.physical_rows),
            "active_mask_count": encode(self.active_mask_count),
            "host_launch_id": encode(self.host_launch_id),
            "eager_island": encode(self.eager_island),
        }


@dataclass(frozen=True, slots=True)
class _StarsSubmitPolicyFields:
    controller_scope: Literal["die", "chip", "node"] = "die"
    die_id: int = 0
    stream_id: str = "main"
    owner_kind: OwnerKind = "aic"
    fifo_lanes: int = 1
    queue_depth: int = 1
    issue_cadence_ns: float = 0.0
    first_issue_cost_ns: float = 0.0
    predecessor_policy: Literal["stream_fifo", "explicit_deps", "barrier"] = "stream_fifo"
    credit_release_on: Literal["kernel_complete", "stage_complete", "replay_complete"] = "kernel_complete"
    replay_mode: Literal["eager", "captured_segment", "full_graph"] = "eager"


@dataclass(frozen=True, slots=True, init=False)
class StarsSubmitPolicy(_StarsSubmitPolicyFields):
    """Per-occurrence STARS descriptor queue and host/replay submission contract."""

    def __init__(
        self,
        controller_scope: Literal["die", "chip", "node"] = "die",
        die_id: int = 0,
        stream_id: str = "main",
        owner_kind: OwnerKind = "aic",
        fifo_lanes: int = 1,
        queue_depth: int = 1,
        issue_cadence_ns: float = 0.0,
        first_issue_cost_ns: float = 0.0,
        predecessor_policy: Literal["stream_fifo", "explicit_deps", "barrier"] = "stream_fifo",
        credit_release_on: Literal["kernel_complete", "stage_complete", "replay_complete"] = "kernel_complete",
        replay_mode: Literal["eager", "captured_segment", "full_graph"] = "eager",
    ) -> None:
        if controller_scope not in {"die", "chip", "node"}:
            raise ModelingError(f"stars_submit_controller_scope_invalid:{controller_scope!r}")
        if owner_kind not in OWNER_KINDS:
            raise ModelingError(f"stars_submit_owner_kind_invalid:{owner_kind!r}")
        if predecessor_policy not in {"stream_fifo", "explicit_deps", "barrier"}:
            raise ModelingError(f"stars_submit_predecessor_policy_invalid:{predecessor_policy!r}")
        if credit_release_on not in {"kernel_complete", "stage_complete", "replay_complete"}:
            raise ModelingError(f"stars_submit_credit_release_invalid:{credit_release_on!r}")
        if replay_mode not in {"eager", "captured_segment", "full_graph"}:
            raise ModelingError(f"stars_submit_replay_mode_invalid:{replay_mode!r}")
        die_id = _nonneg_int(die_id, "stars_submit_die_id_invalid")
        stream_id = _req_str(stream_id, "stars_submit_stream_id_required")
        fifo_lanes = _pos_int(fifo_lanes, "stars_submit_fifo_lanes_invalid")
        queue_depth = _pos_int(queue_depth, "stars_submit_queue_depth_invalid")
        issue_cadence_ns = _nonneg_float(issue_cadence_ns, "stars_submit_cadence_invalid")
        first_issue_cost_ns = _nonneg_float(first_issue_cost_ns, "stars_submit_first_issue_invalid")
        _StarsSubmitPolicyFields.__init__(
            self,
            controller_scope=controller_scope, die_id=die_id, stream_id=stream_id, owner_kind=owner_kind,
            fifo_lanes=fifo_lanes, queue_depth=queue_depth, issue_cadence_ns=issue_cadence_ns,
            first_issue_cost_ns=first_issue_cost_ns, predecessor_policy=predecessor_policy,
            credit_release_on=credit_release_on, replay_mode=replay_mode,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "controller_scope": encode(self.controller_scope),
            "die_id": encode(self.die_id),
            "stream_id": encode(self.stream_id),
            "owner_kind": encode(self.owner_kind),
            "fifo_lanes": encode(self.fifo_lanes),
            "queue_depth": encode(self.queue_depth),
            "issue_cadence_ns": encode(self.issue_cadence_ns),
            "first_issue_cost_ns": encode(self.first_issue_cost_ns),
            "predecessor_policy": encode(self.predecessor_policy),
            "credit_release_on": encode(self.credit_release_on),
            "replay_mode": encode(self.replay_mode),
        }


@dataclass(frozen=True, slots=True)
class _StreamLaneBudgetFields:
    stream_id: str
    die_id: int = 0
    aic_budget: Slot[int] = EMPTY_SLOT
    aiv_budget: Slot[int] = EMPTY_SLOT
    isolation: Literal["disjoint", "shared_cap"] = "disjoint"
    priority: int = 0


@dataclass(frozen=True, slots=True, init=False)
class StreamLaneBudget(_StreamLaneBudgetFields):
    """Per-die stream lane core budget and isolation mode."""

    def __init__(
        self,
        stream_id: str,
        die_id: int = 0,
        aic_budget: Slot[int] = EMPTY_SLOT,
        aiv_budget: Slot[int] = EMPTY_SLOT,
        isolation: Literal["disjoint", "shared_cap"] = "disjoint",
        priority: int = 0,
    ) -> None:
        stream_id = _req_str(stream_id, "stream_lane_id_required")
        die_id = _nonneg_int(die_id, "stream_lane_die_invalid")
        if aic_budget.present:
            aic_budget = Slot.of(_nonneg_int(aic_budget.value, "stream_lane_aic_invalid"))
        if aiv_budget.present:
            aiv_budget = Slot.of(_nonneg_int(aiv_budget.value, "stream_lane_aiv_invalid"))
        if isolation not in {"disjoint", "shared_cap"}:
            raise ModelingError(f"stream_lane_isolation_invalid:{isolation!r}")
        priority = _nonneg_int(priority, "stream_lane_priority_invalid")
        _StreamLaneBudgetFields.__init__(
            self,
            stream_id=stream_id, die_id=die_id, aic_budget=aic_budget, aiv_budget=aiv_budget,
            isolation=isolation, priority=priority,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stream_id": encode(self.stream_id),
            "die_id": encode(self.die_id),
            "aic_budget": encode(self.aic_budget),
            "aiv_budget": encode(self.aiv_budget),
            "isolation": encode(self.isolation),
            "priority": encode(self.priority),
        }


@dataclass(frozen=True, slots=True)
class _StreamSyncEdgeFields:
    event_id: str
    record_stream: str
    record_after: str
    wait_stream: str
    wait_before: tuple[str, ...]


@dataclass(frozen=True, slots=True, init=False)
class StreamSyncEdge(_StreamSyncEdgeFields):
    """Cross-stream event record/wait synchronization edge."""

    def __init__(
        self,
        event_id: str,
        record_stream: str,
        record_after: str,
        wait_stream: str,
        wait_before: tuple[str, ...],
    ) -> None:
        event_id = _req_str(event_id, "stream_sync_event_id_required")
        record_stream = _req_str(record_stream, "stream_sync_record_stream_required")
        record_after = _req_str(record_after, "stream_sync_record_after_required")
        wait_stream = _req_str(wait_stream, "stream_sync_wait_stream_required")
        waits = tuple(_req_str(w, "stream_sync_wait_before_invalid") for w in wait_before)
        if not waits:
            raise ModelingError(f"stream_sync_wait_before_required:{event_id}")
        wait_before = waits
        _StreamSyncEdgeFields.__init__(
            self,
            event_id=event_id, record_stream=record_stream, record_after=record_after,
            wait_stream=wait_stream, wait_before=wait_before,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "event_id": encode(self.event_id),
            "record_stream": encode(self.record_stream),
            "record_after": encode(self.record_after),
            "wait_stream": encode(self.wait_stream),
            "wait_before": encode(self.wait_before),
        }


@dataclass(frozen=True, slots=True)
class _StreamOverlapPolicyFields:
    lanes: tuple[StreamLaneBudget, ...] = ()
    sync_edges: tuple[StreamSyncEdge, ...] = ()
    joins: tuple[tuple[str, tuple[str, ...]], ...] = ()
    service_terminal: str = ""
    enabled_overlaps: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class StreamOverlapPolicy(_StreamOverlapPolicyFields):
    """Per-die stream lanes, sync edges, joins, and service terminal."""

    def __init__(
        self,
        lanes: tuple[StreamLaneBudget, ...] = (),
        sync_edges: tuple[StreamSyncEdge, ...] = (),
        joins: tuple[tuple[str, tuple[str, ...]], ...] = (),
        service_terminal: str = "",
        enabled_overlaps: tuple[str, ...] = (),
    ) -> None:
        lanes = tuple(lanes)
        if not all(isinstance(lane, StreamLaneBudget) for lane in lanes):
            raise ModelingError("stream_overlap_lanes_invalid")
        edges = tuple(sync_edges)
        if not all(isinstance(edge, StreamSyncEdge) for edge in edges):
            raise ModelingError("stream_overlap_edges_invalid")
        sync_edges = edges
        joins = tuple((str(name), tuple(str(dep) for dep in deps)) for name, deps in joins)
        enabled_overlaps = tuple(str(x) for x in enabled_overlaps)
        _StreamOverlapPolicyFields.__init__(
            self,
            lanes=lanes, sync_edges=sync_edges, joins=joins, service_terminal=service_terminal,
            enabled_overlaps=enabled_overlaps,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "lanes": encode(self.lanes),
            "sync_edges": encode(self.sync_edges),
            "joins": encode(self.joins),
            "service_terminal": encode(self.service_terminal),
            "enabled_overlaps": encode(self.enabled_overlaps),
        }


@dataclass(frozen=True, slots=True)
class _PostAcceptCommitSpecFields:
    recurrent_abi_key: str
    request_id: str
    slot_id: int
    accepted_prefix: int
    base_version: int
    published_version: int
    verify_record_ready_event: str
    acceptance_ready_event: str
    base_version_ready_event: str
    publish_event: str
    dependent_consumer_events: tuple[str, ...] = ()
    crosses_checkpoint_boundary: bool = False
    owner_count: int = 1
    batched_kernel_launches: int = 1


@dataclass(frozen=True, slots=True, init=False)
class PostAcceptCommitSpec(_PostAcceptCommitSpecFields):
    """RecoverSSM / recurrent post-accept state commit causal contract."""

    def __init__(
        self,
        recurrent_abi_key: str,
        request_id: str,
        slot_id: int,
        accepted_prefix: int,
        base_version: int,
        published_version: int,
        verify_record_ready_event: str,
        acceptance_ready_event: str,
        base_version_ready_event: str,
        publish_event: str,
        dependent_consumer_events: tuple[str, ...] = (),
        crosses_checkpoint_boundary: bool = False,
        owner_count: int = 1,
        batched_kernel_launches: int = 1,
    ) -> None:
        recurrent_abi_key = _req_str(recurrent_abi_key, "post_accept_abi_key_required")
        request_id = _req_str(request_id, "post_accept_request_id_required")
        slot_id = _nonneg_int(slot_id, "post_accept_slot_invalid")
        accepted_prefix = _nonneg_int(accepted_prefix, "post_accept_prefix_invalid")
        base_ver = _nonneg_int(base_version, "post_accept_base_version_invalid")
        pub_ver = _nonneg_int(published_version, "post_accept_published_version_invalid")
        if pub_ver <= base_ver:
            raise ModelingError(
                f"post_accept_version_must_advance:base={base_ver}:published={pub_ver}"
            )
        base_version = base_ver
        published_version = pub_ver
        verify_record_ready_event = _req_str(verify_record_ready_event, "post_accept_verify_record_ready_event_required")
        acceptance_ready_event = _req_str(acceptance_ready_event, "post_accept_acceptance_ready_event_required")
        base_version_ready_event = _req_str(base_version_ready_event, "post_accept_base_version_ready_event_required")
        publish_event = _req_str(publish_event, "post_accept_publish_event_required")
        dependent_consumer_events = tuple(_req_str(ev, "post_accept_consumer_event_invalid") for ev in dependent_consumer_events)
        owner_count = _pos_int(owner_count, "post_accept_owner_count_invalid")
        batched_kernel_launches = _pos_int(batched_kernel_launches, "post_accept_batched_launches_invalid")
        _PostAcceptCommitSpecFields.__init__(
            self,
            recurrent_abi_key=recurrent_abi_key, request_id=request_id, slot_id=slot_id,
            accepted_prefix=accepted_prefix, base_version=base_version,
            published_version=published_version, verify_record_ready_event=verify_record_ready_event,
            acceptance_ready_event=acceptance_ready_event,
            base_version_ready_event=base_version_ready_event, publish_event=publish_event,
            dependent_consumer_events=dependent_consumer_events,
            crosses_checkpoint_boundary=crosses_checkpoint_boundary, owner_count=owner_count,
            batched_kernel_launches=batched_kernel_launches,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "recurrent_abi_key": self.recurrent_abi_key, "request_id": self.request_id,
            "slot_id": self.slot_id, "accepted_prefix": self.accepted_prefix,
            "base_version": self.base_version, "published_version": self.published_version,
            "verify_record_ready_event": self.verify_record_ready_event,
            "acceptance_ready_event": self.acceptance_ready_event,
            "base_version_ready_event": self.base_version_ready_event, "publish_event": self.publish_event,
            "dependent_consumer_events": encode(self.dependent_consumer_events),
            "crosses_checkpoint_boundary": self.crosses_checkpoint_boundary,
            "owner_count": self.owner_count, "batched_kernel_launches": self.batched_kernel_launches,
        }
