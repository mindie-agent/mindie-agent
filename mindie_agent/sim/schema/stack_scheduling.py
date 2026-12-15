# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stack PD KV transfer and live scheduling L0 contracts.

[Role] Define ``PdLayerTransferEdge``, ``PdKvTransferSpec``, ``SchedulingContract``,
  ``IterationSchedulerState``, ``WaitForEvent``, and ``SchedulerDone``.
[Invariants] Pure frozen dataclasses with deterministic hashing; no vendor imports.
[Timeouts & Locks] Pure in-memory validation; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot

from .common import ModelingError
from .json_wire import WireEncoder
from .stack_admission import (
    PD_TRANSFER_MODES,
    PD_TRANSPORT_KINDS,
    PREEMPTION_POLICIES,
    PdConnectorProtocol,
    PdReleasePolicy,
    PdTransferMode,
    PdTransportKind,
    PdTransportPath,
    PreemptionPolicy,
    StackPairs,
)
from .stack_admission import (
    freeze_pairs as _freeze_pairs,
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
from .stack_execution import (
    CaptureBucketRule,
    PiecewiseSplitPoint,
    PostAcceptCommitSpec,
    StarsSubmitPolicy,
    StreamOverlapPolicy,
)
from .workload import IterationPlan


@dataclass(frozen=True, slots=True)
class _PdLayerTransferEdgeFields:
    native_layer: int
    source_ready_event: str
    dest_ready_event: str
    source_abi_key: str
    dest_abi_key: str
    byte_range: tuple[int, int] = (0, 0)
    requires_repack: bool = False
    repack_recipe_id: str = ""


@dataclass(frozen=True, slots=True, init=False)
class PdLayerTransferEdge(_PdLayerTransferEdgeFields):
    """One per-layer source-ready -> destination-ready KV/state transfer edge."""

    def __init__(
        self,
        native_layer: int,
        source_ready_event: str,
        dest_ready_event: str,
        source_abi_key: str,
        dest_abi_key: str,
        byte_range: tuple[int, int] = (0, 0),
        requires_repack: bool = False,
        repack_recipe_id: str = "",
    ) -> None:
        native_layer = _nonneg_int(native_layer, "pd_edge_layer_invalid")
        source_ready_event = _req_str(source_ready_event, "pd_edge_source_event_required")
        dest_ready_event = _req_str(dest_ready_event, "pd_edge_dest_event_required")
        source_abi_key = _req_str(source_abi_key, "pd_edge_source_abi_required")
        dest_abi_key = _req_str(dest_abi_key, "pd_edge_dest_abi_required")
        br = _int_tuple(byte_range, "pd_edge_byte_range_invalid")
        if len(br) != 2 or br[1] < br[0]:
            raise ModelingError(f"pd_edge_byte_range_bounds_invalid:{br!r}")
        byte_range = (br[0], br[1])
        if requires_repack and not repack_recipe_id.strip():
            raise ModelingError(f"pd_edge_repack_recipe_required:layer={native_layer}")
        _PdLayerTransferEdgeFields.__init__(
            self,
            native_layer=native_layer, source_ready_event=source_ready_event,
            dest_ready_event=dest_ready_event, source_abi_key=source_abi_key, dest_abi_key=dest_abi_key,
            byte_range=byte_range, requires_repack=requires_repack, repack_recipe_id=repack_recipe_id,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "native_layer": encode(self.native_layer),
            "source_ready_event": encode(self.source_ready_event),
            "dest_ready_event": encode(self.dest_ready_event),
            "source_abi_key": encode(self.source_abi_key),
            "dest_abi_key": encode(self.dest_abi_key),
            "byte_range": encode(self.byte_range),
            "requires_repack": encode(self.requires_repack),
            "repack_recipe_id": encode(self.repack_recipe_id),
        }


@dataclass(frozen=True, slots=True)
class _PdKvTransferSpecFields:
    mode: PdTransferMode
    transport: PdTransportKind = "direct_d2d"
    source_pool_id: str = "prefill"
    dest_pool_id: str = "decode"
    layer_edges: tuple[PdLayerTransferEdge, ...] = ()
    route: str = ""
    receive_credits: int = 1
    conversion_required: bool = False
    conversion_recipe_id: str = ""
    last_reader_event: str = ""
    pooled_tier_policy: StackPairs = ()
    protocol: PdConnectorProtocol | None = None
    transport_path: PdTransportPath | None = None
    release_policy: PdReleasePolicy = "transfer_complete"


@dataclass(frozen=True, slots=True, init=False)
class PdKvTransferSpec(_PdKvTransferSpecFields):
    """Explicit disaggregated KV/state handoff schedule (blocking or layerwise overlap).

    The protocol versions correspond to MooncakeConnectorV1 and MooncakeConnectorV2.
    Stack adapters map their connector names to the canonical version at ingress.
    """

    def __init__(
        self,
        mode: PdTransferMode,
        transport: PdTransportKind = "direct_d2d",
        source_pool_id: str = "prefill",
        dest_pool_id: str = "decode",
        layer_edges: tuple[PdLayerTransferEdge, ...] = (),
        route: str = "",
        receive_credits: int = 1,
        conversion_required: bool = False,
        conversion_recipe_id: str = "",
        last_reader_event: str = "",
        pooled_tier_policy: StackPairs = (),
        *,
        protocol: PdConnectorProtocol | None = None,
        transport_path: PdTransportPath | None = None,
        release_policy: PdReleasePolicy | None = None,
    ) -> None:
        if mode not in PD_TRANSFER_MODES:
            raise ModelingError(f"pd_transfer_mode_invalid:{mode!r}")
        if transport not in PD_TRANSPORT_KINDS:
            raise ModelingError(f"pd_transfer_transport_invalid:{transport!r}")
        if protocol not in (None, "v1", "v2"):
            raise ModelingError(f"pd_transfer_protocol_invalid:{protocol!r}")
        if transport_path not in (None, "ubmem", "roce"):
            raise ModelingError(f"pd_transfer_transport_path_invalid:{transport_path!r}")
        if release_policy is None:
            release_policy = "ack" if protocol is not None else "transfer_complete"
        if (release_policy not in ("transfer_complete", "ack", "delayed_free")
                or (protocol is None) != (release_policy == "transfer_complete")
                or (release_policy == "delayed_free" and protocol != "v1")):
            raise ModelingError(f"pd_transfer_release_policy_invalid:{release_policy!r}")
        source_pool_id = _req_str(source_pool_id, "pd_transfer_source_pool_required")
        dest_pool_id = _req_str(dest_pool_id, "pd_transfer_dest_pool_required")
        edges = tuple(layer_edges)
        if not all(isinstance(edge, PdLayerTransferEdge) for edge in edges):
            raise ModelingError("pd_transfer_layer_edges_invalid")
        layer_edges = edges
        receive_credits = _pos_int(receive_credits, "pd_transfer_receive_credits_invalid")
        if conversion_required and not conversion_recipe_id.strip():
            raise ModelingError("pd_transfer_conversion_recipe_required")
        pooled_tier_policy = _freeze_pairs(pooled_tier_policy, "pd_transfer_pooled_policy_invalid")
        _PdKvTransferSpecFields.__init__(
            self,
            mode=mode, transport=transport, source_pool_id=source_pool_id, dest_pool_id=dest_pool_id,
            layer_edges=layer_edges, route=route, receive_credits=receive_credits,
            conversion_required=conversion_required, conversion_recipe_id=conversion_recipe_id,
            last_reader_event=last_reader_event, pooled_tier_policy=pooled_tier_policy,
            protocol=protocol, transport_path=transport_path, release_policy=release_policy,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "mode": encode(self.mode),
            "transport": encode(self.transport),
            "source_pool_id": encode(self.source_pool_id),
            "dest_pool_id": encode(self.dest_pool_id),
            "layer_edges": encode(self.layer_edges),
            "route": encode(self.route),
            "receive_credits": encode(self.receive_credits),
            "conversion_required": encode(self.conversion_required),
            "conversion_recipe_id": encode(self.conversion_recipe_id),
            "last_reader_event": encode(self.last_reader_event),
            "pooled_tier_policy": encode(self.pooled_tier_policy),
            **({"protocol": encode(self.protocol), "release_policy": encode(self.release_policy)}
               if self.protocol is not None else {}),
            **({"transport_path": encode(self.transport_path)} if self.transport_path is not None else {}),
        }


@dataclass(frozen=True, slots=True)
class _SchedulingContractFields:
    capture_bucket_rule: Slot[CaptureBucketRule] = EMPTY_SLOT
    piecewise_split_points: tuple[PiecewiseSplitPoint, ...] = ()
    stars_submit_policy: tuple[StarsSubmitPolicy, ...] = ()
    stream_overlap_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT
    post_accept_commits: tuple[PostAcceptCommitSpec, ...] = ()
    pd_kv_transfer: Slot[PdKvTransferSpec] = EMPTY_SLOT
    chunked_prefill_enabled: bool = True
    preemption_policy: PreemptionPolicy = "recompute"
    async_scheduling: bool = False
    speculative_proposal_count: int = 0
    draft_invocation_count: int = 0


@dataclass(frozen=True, slots=True, init=False)
class SchedulingContract(_SchedulingContractFields):
    """Bundled capture, split-point, STARS, stream, RecoverSSM, and PD transfer policy."""

    def __init__(
        self,
        capture_bucket_rule: Slot[CaptureBucketRule] = EMPTY_SLOT,
        piecewise_split_points: tuple[PiecewiseSplitPoint, ...] = (),
        stars_submit_policy: tuple[StarsSubmitPolicy, ...] = (),
        stream_overlap_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT,
        post_accept_commits: tuple[PostAcceptCommitSpec, ...] = (),
        pd_kv_transfer: Slot[PdKvTransferSpec] = EMPTY_SLOT,
        chunked_prefill_enabled: bool = True,
        preemption_policy: PreemptionPolicy = "recompute",
        async_scheduling: bool = False,
        speculative_proposal_count: int = 0,
        draft_invocation_count: int = 0,
    ) -> None:
        if capture_bucket_rule.present and not isinstance(capture_bucket_rule.value, CaptureBucketRule):
            raise ModelingError("scheduling_contract_capture_rule_invalid")
        splits = tuple(piecewise_split_points)
        if not all(isinstance(sp, PiecewiseSplitPoint) for sp in splits):
            raise ModelingError("scheduling_contract_split_points_invalid")
        stars = tuple(stars_submit_policy)
        if not all(isinstance(st, StarsSubmitPolicy) for st in stars):
            raise ModelingError("scheduling_contract_stars_policy_invalid")
        if stream_overlap_policy.present and not isinstance(
            stream_overlap_policy.value, StreamOverlapPolicy
        ):
            raise ModelingError("scheduling_contract_stream_policy_invalid")
        commits = tuple(post_accept_commits)
        if not all(isinstance(cm, PostAcceptCommitSpec) for cm in commits):
            raise ModelingError("scheduling_contract_post_accept_commits_invalid")
        if pd_kv_transfer.present and not isinstance(pd_kv_transfer.value, PdKvTransferSpec):
            raise ModelingError("scheduling_contract_pd_transfer_invalid")
        if preemption_policy not in PREEMPTION_POLICIES:
            raise ModelingError(f"scheduling_contract_preemption_invalid:{preemption_policy!r}")
        piecewise_split_points = splits
        stars_submit_policy = stars
        post_accept_commits = commits
        speculative_proposal_count = _nonneg_int(speculative_proposal_count, "scheduling_contract_proposal_count_invalid")
        draft_invocation_count = _nonneg_int(draft_invocation_count, "scheduling_contract_draft_invocations_invalid")
        _SchedulingContractFields.__init__(
            self,
            capture_bucket_rule=capture_bucket_rule, piecewise_split_points=piecewise_split_points,
            stars_submit_policy=stars_submit_policy, stream_overlap_policy=stream_overlap_policy,
            post_accept_commits=post_accept_commits, pd_kv_transfer=pd_kv_transfer,
            chunked_prefill_enabled=chunked_prefill_enabled, preemption_policy=preemption_policy,
            async_scheduling=async_scheduling, speculative_proposal_count=speculative_proposal_count,
            draft_invocation_count=draft_invocation_count,
        )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "capture_bucket_rule": encode(self.capture_bucket_rule),
            "piecewise_split_points": encode(self.piecewise_split_points),
            "stars_submit_policy": encode(self.stars_submit_policy),
            "stream_overlap_policy": encode(self.stream_overlap_policy),
            "post_accept_commits": encode(self.post_accept_commits),
            "pd_kv_transfer": encode(self.pd_kv_transfer),
            "chunked_prefill_enabled": encode(self.chunked_prefill_enabled),
            "preemption_policy": encode(self.preemption_policy),
            "async_scheduling": encode(self.async_scheduling),
            "speculative_proposal_count": encode(self.speculative_proposal_count),
            "draft_invocation_count": encode(self.draft_invocation_count),
        }


@dataclass(frozen=True, slots=True)
class _IterationSchedulerStateFields:
    now_ms: float
    ready_request_ids: tuple[str, ...] = ()
    request_priorities: tuple[tuple[str, int], ...] = ()
    request_progress: tuple[tuple[str, int, int], ...] = ()
    in_flight_completions: tuple[tuple[str, float], ...] = ()
    grant_epochs: tuple[tuple[str, int], ...] = ()
    prefix_hits: tuple[tuple[str, int], ...] = ()
    pool_ready_bytes: int = 0
    max_num_seqs: int = 1
    max_num_batched_tokens: int = 1
    max_num_input_tokens: Slot[int] = EMPTY_SLOT
    chunked_prefill: bool = True
    preemption_policy: PreemptionPolicy = "recompute"
    async_scheduling: bool = False


@dataclass(frozen=True, slots=True, init=False)
class IterationSchedulerState(_IterationSchedulerStateFields):
    """Live scheduler and memory snapshot consumed by one-step ``plan_iteration``."""

    def __init__(
        self,
        now_ms: float,
        ready_request_ids: tuple[str, ...] = (),
        request_priorities: tuple[tuple[str, int], ...] = (),
        request_progress: tuple[tuple[str, int, int], ...] = (),
        in_flight_completions: tuple[tuple[str, float], ...] = (),
        grant_epochs: tuple[tuple[str, int], ...] = (),
        prefix_hits: tuple[tuple[str, int], ...] = (),
        pool_ready_bytes: int = 0,
        max_num_seqs: int = 1,
        max_num_batched_tokens: int = 1,
        max_num_input_tokens: Slot[int] = EMPTY_SLOT,
        chunked_prefill: bool = True,
        preemption_policy: PreemptionPolicy = "recompute",
        async_scheduling: bool = False,
    ) -> None:
        now_ms = _nonneg_float(now_ms, "scheduler_state_now_invalid")
        pool_ready_bytes = _nonneg_int(pool_ready_bytes, "scheduler_state_pool_invalid")
        max_num_seqs = _pos_int(max_num_seqs, "scheduler_state_max_seqs_invalid")
        max_num_batched_tokens = _pos_int(max_num_batched_tokens, "scheduler_state_max_tokens_invalid")
        if max_num_input_tokens.present:
            max_num_input_tokens = Slot.of(_pos_int(max_num_input_tokens.value, "scheduler_state_max_input_invalid"))
        if preemption_policy not in PREEMPTION_POLICIES:
            raise ModelingError(f"scheduler_state_preemption_invalid:{preemption_policy!r}")
        _IterationSchedulerStateFields.__init__(
            self,
            now_ms=now_ms, ready_request_ids=ready_request_ids, request_priorities=request_priorities,
            request_progress=request_progress, in_flight_completions=in_flight_completions,
            grant_epochs=grant_epochs, prefix_hits=prefix_hits, pool_ready_bytes=pool_ready_bytes,
            max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens,
            max_num_input_tokens=max_num_input_tokens, chunked_prefill=chunked_prefill,
            preemption_policy=preemption_policy, async_scheduling=async_scheduling,
        )


@dataclass(frozen=True, slots=True)
class _WaitForEventFields:
    reason: Literal["arrival", "completion", "grant_release", "pd_transfer", "pool_restore"]
    until_ms: Slot[float] = EMPTY_SLOT
    event_id: str = ""


@dataclass(frozen=True, slots=True, init=False)
class WaitForEvent(_WaitForEventFields):
    """Live scheduler response indicating no step can launch until an event or arrival."""

    def __init__(
        self,
        reason: Literal["arrival", "completion", "grant_release", "pd_transfer", "pool_restore"],
        until_ms: Slot[float] = EMPTY_SLOT,
        event_id: str = "",
    ) -> None:
        if reason not in {"arrival", "completion", "grant_release", "pd_transfer", "pool_restore"}:
            raise ModelingError(f"wait_for_event_reason_invalid:{reason!r}")
        if until_ms.present:
            until_ms = Slot.of(_nonneg_float(until_ms.value, "wait_for_event_until_invalid"))
        _WaitForEventFields.__init__(
            self,
            reason=reason, until_ms=until_ms, event_id=event_id,
        )


@dataclass(frozen=True, slots=True)
class _SchedulerDoneFields:
    completed_requests: int = 0
    reason: str = "all_requests_completed"


@dataclass(frozen=True, slots=True, init=False)
class SchedulerDone(_SchedulerDoneFields):
    """Live scheduler terminal response once every eligible request has completed."""

    def __init__(
        self,
        completed_requests: int = 0,
        reason: str = "all_requests_completed",
    ) -> None:
        completed_requests = _nonneg_int(completed_requests, "scheduler_done_count_invalid")
        _SchedulerDoneFields.__init__(
            self,
            completed_requests=completed_requests, reason=reason,
        )


IterationDecision: TypeAlias = IterationPlan | WaitForEvent | SchedulerDone
