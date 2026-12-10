# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""KV and recurrent-state offload transfer scheduling.

[Role] Schedule layer and iteration reads and producer-gated writebacks.
[Invariants] Draft and target accesses retain their declared scopes.
[Timeouts & Locks] Bounded by active accesses. No I/O, waits or locks.
[Side-Effect Policy] Submits transfers and records events on the caller's execution.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import TypeAlias

from mindie_agent.sim.ir.bindings import HBM, HOST_DRAM, SSD_NVME, StoragePoolId
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import IterationWork, OpSpec

from .accesses import (
    AccessRows,
    StateAccess,
    _as_accesses,
    _tier_bytes,
    _unique_accesses,
    is_persistent_offload_access,
)
from .events import (
    EventBindings,
    PreemptOffloadKey,
    _access_registry,
    _accesses_for_work,
    _event_for_access,
    _event_table,
    _EventTable,
    _has_event_bindings,
    _merge_event_tables,
    _PreemptTransfer,
    _register_access_events,
    _registered_events,
    _validate_preempt_offload_key,
    _work_event_table,
)
from .policy import _OffloadExecution, _submit_tier_transfer

_WriteGroups: TypeAlias = dict[tuple[Event, int], list[StateAccess]]


def _schedule_memcache_import(
    execution: _OffloadExecution, name: str, replica: int, stage: int, rank: int | None, *,
    external_hit: int, local_computed: int, imported_tokens: int, skip_recompute_tokens: int,
    row_bytes: int, lookup_ready: Event, destination_ready: Event,
) -> Event:
    """Publish the imported suffix before the caller skips its recompute."""
    counts = (external_hit, local_computed, imported_tokens, skip_recompute_tokens)
    if any(type(value) is not int or value < 0 for value in counts) or type(row_bytes) is not int or row_bytes <= 0:
        raise ModelingError("memcache_import_invalid_counts")
    missing = max(0, external_hit - local_computed)
    if imported_tokens != missing or skip_recompute_tokens != missing:
        raise ModelingError(f"memcache_import_and_skip_require_missing_suffix:{missing}")
    after = lookup_ready, destination_ready
    if missing == 0:
        return execution.engine.submit(f"{name}:local_prefix_ready", after=after)
    return _submit_tier_transfer(
        execution, f"{name}:external_import", replica, stage, rank, missing * row_bytes, HOST_DRAM, "h2d", after,
    )


class _PreemptOffload:
    """Schedule paired D2H saves and H2D restores for one replica and stage."""

    def __init__(self, execution: _OffloadExecution, replica: int, stage: int) -> None:
        self._execution = execution
        self._replica = replica
        self._stage = stage
        self._copies: dict[PreemptOffloadKey, _PreemptTransfer] = {}

    def save(
        self, key: PreemptOffloadKey, blocks_by_rank: Mapping[int, Sequence[int]], source_ready: Event,
    ) -> Event:
        _validate_preempt_offload_key(key)
        stage_dies = self._execution.stage_dies.get((self._replica, self._stage))
        if stage_dies is None or source_ready.runtime_uid != self._execution.engine.uid:
            raise ModelingError("preempt_offload_invalid_source")
        available = {die.rank for die in stage_dies}
        if (not blocks_by_rank or any(type(rank) is not int or rank not in available or not sizes
                                      or any(type(size) is not int or size <= 0 for size in sizes)
                                      for rank, sizes in blocks_by_rank.items())):
            raise ModelingError("preempt_offload_invalid_block_batch")
        blocks = tuple(sorted((rank, tuple(sizes)) for rank, sizes in blocks_by_rank.items()))
        saved = self._copies.get(key)
        if saved is not None:
            if saved.blocks_by_rank != blocks or saved.source_ready is not source_ready:
                raise ModelingError("preempt_offload_conflicting_save")
            return saved.saved
        event = self._submit_swap(key, blocks, "d2h", (source_ready,))
        self._copies[key] = _PreemptTransfer(blocks, source_ready, event)
        return event

    def restore(self, key: PreemptOffloadKey, destination_ready: Event) -> Event:
        _validate_preempt_offload_key(key)
        if destination_ready.runtime_uid != self._execution.engine.uid:
            raise ModelingError("preempt_offload_invalid_destination")
        saved = self._copies.get(key)
        if saved is None:
            raise ModelingError("preempt_offload_missing_paired_save")
        if saved.restored is not None:
            if saved.destination_ready is not destination_ready:
                raise ModelingError("preempt_offload_conflicting_restore")
            return saved.restored
        restored = self._submit_swap(key, saved.blocks_by_rank, "h2d", (saved.saved, destination_ready))
        saved.destination_ready = destination_ready
        saved.restored = restored
        return restored

    def _submit_swap(
        self, key: PreemptOffloadKey, blocks: tuple[tuple[int, tuple[int, ...]], ...],
        direction: str, after: tuple[Event, ...],
    ) -> Event:
        preemption_id, generation, episode = key
        rank_scope = f"r{self._replica}:s{self._stage}"
        name = f"{rank_scope}:preempt:{preemption_id}:g{generation}:e{episode}:swap_blocks_batch:{direction}"
        copies = tuple(
            _submit_tier_transfer(
                self._execution, f"{name}:rank{rank}", self._replica, self._stage, rank,
                sum(sizes), HOST_DRAM, direction, after, version=generation, batch_blocks=sizes,
            )
            for rank, sizes in blocks
        )
        return self._execution.engine.submit(f"{name}:ready", after=copies)


def is_kv_or_state_entry_op(op: OpSpec) -> bool:
    if op.layer < 0:
        return False
    # A draft producer can share a numeric layer index with the target.  It
    # must not enter the target layer fetch/writeback path; T04 schedules its
    # aggregate writeback separately with schedule_draft_kv_writeback.
    if op.capture_replay.producer_scope == "draft":
        return False
    return op.family in {
        "attention", "attention_online", "mla", "mla_decode",
        "compressed_attention", "dsa", "indexer", "recurrent_scan",
        "recurrent_vector", "gdn_state", "gdn_recurrent", "kda",
        "kda_recurrent", "short_convolution", "cache_store",
    } or op.recipe in {"short_convolution", "causal_conv1d_update"}


def _submit_kv_tier_transfers(
    execution: _OffloadExecution, stem: str, replica: int, stage: int,
    accesses: Iterable[StateAccess], anchor: tuple[Event, ...], *,
    discount_hit: bool, direction: str,
) -> tuple[Event, ...]:
    policy = execution.offload_policy
    if policy is None:
        return ()
    by_rank: dict[tuple[StoragePoolId, int | None, int], int] = {}
    for access in _unique_accesses(accesses):
        for tier, amount in _tier_bytes(access, policy, discount_hit=discount_hit).items():
            if tier != HBM and amount:
                key = tier, access.rank, access.state_version or 0
                by_rank[key] = by_rank.get(key, 0) + amount
    events: list[Event] = []
    def tier_order(key: tuple[StoragePoolId, int | None, int]) -> tuple[str, bool, int, int]:
        tier, rank, version = key
        return tier.value, rank is not None, rank or 0, version

    for tier, rank, version in sorted(by_rank, key=tier_order):
        amount = by_rank[tier, rank, version]
        suffix = "ssd" if tier == SSD_NVME else "ddr"
        name = f"{stem}_{suffix}" if rank is None else f"{stem}_{suffix}:d{rank}"
        if version:
            name = f"{name}:v{version}"
        events.append(_submit_tier_transfer(
            execution, name, replica, stage, rank, amount, tier, direction, anchor, version=version,
        ))
    return tuple(events)


_STATE_WRITER_FAMILIES = frozenset({
    "cache_store", "state_scatter", "state", "kv_store", "gdn_state",
    "gdn_recurrent", "recurrent_vector", "recurrent_scan",
    "short_convolution",
})


def _writer_occurrences(physical_ops: Sequence[OpSpec]) -> set[str]:
    """Ops whose own completion can be the actual state/output writer."""
    writers: set[str] = set()
    for op in physical_ops:
        execution = op.execution
        if (op.family in _STATE_WRITER_FAMILIES
                or execution.attention.cache_kind.present
                or execution.recurrent.state_write_bytes.value_or(0.0) > 0
                or any(access.direction != "read" for access in execution.memory.memory_accesses)):
            writers.add(op.op_id)
    return writers


def _writeback_groups(
    accesses: Sequence[StateAccess], producer_done: Event | None, table: _EventTable | None, *,
    explicit: bool, error: str, batch_outer: bool = False,
) -> _WriteGroups:
    """Group pending writes by their actual producer.output Event.

    A single outer completion is reused only for an explicitly selected
    single-producer write set, or when the selected occurrence itself is the
    declared producer.  Multiple producers without per-access bindings stay
    unresolved; they are not sent on one early Event.
    """
    producers = {access.producer for access in accesses}
    groups: _WriteGroups = {}
    if batch_outer and explicit and producer_done is not None and not _has_event_bindings(table):
        # The documented draft aggregate writeback is one batch-level write
        # after the last draft op; its producer handle is the batch completion,
        # not one component label.  Per-output bindings still take precedence.
        for access in accesses:
            groups.setdefault((producer_done, access.stage), []).append(access)
        return groups
    allow_outer = (
        producer_done is not None and len(producers) == 1
        and (explicit or all(access.occurrence == access.producer
                             for access in accesses))
    )
    unresolved: list[StateAccess] = []
    for access in accesses:
        event = _event_for_access(access, table)
        if event is None and allow_outer:
            event = producer_done
        if event is None:
            unresolved.append(access)
            continue
        groups.setdefault((event, access.stage), []).append(access)
    if (unresolved and len(producers) > 1
            and not _has_event_bindings(table)):
        raise ValueError(error)
    return groups


def _submit_writeback_groups(
    execution: _OffloadExecution, stem: str, replica: int, work: IterationWork, groups: _WriteGroups,
    *, include_stage: bool = False,
) -> tuple[Event, ...]:
    """Submit one tier copy set per actual producer Event and register it."""
    events: list[Event] = []
    def producer_order(key: tuple[Event, int]) -> tuple[int, str, int]:
        event, stage = key
        return stage, event.runtime_uid, event.sequence

    ordered = ((key, groups[key]) for key in sorted(groups, key=producer_order))
    for index, ((event, stage), group) in enumerate(ordered):
        base = f"{stem}:s{stage}:kv_writeback" if include_stage else stem
        name = f"{base}:{index}" if len(groups) > 1 else base
        submitted = _submit_kv_tier_transfers(
            execution, name, replica, stage, group, (event,), discount_hit=False, direction="d2h",
        )
        _register_access_events(execution, work, group, submitted)
        events.extend(submitted)
    return tuple(events)


def schedule_kv_layer_offload(
    execution: _OffloadExecution, prefix: str, replica: int, stage: int, layer: int,
    work: IterationWork, input_ready: Event, consumer_deps: tuple[Event, ...],
    layer_entries: Mapping[int, Event], *, prev_kv_done: Event | None = None,
    state_accesses: AccessRows | None = None, source_ready: Event | None = None,
    grant_ready: Event | None = None, decision: Event | None = None,
) -> tuple[Event, ...]:
    """Submit per-layer KV cache DDR/SSD fetches before the layer's attention consumer."""
    policy = execution.offload_policy
    if (policy is None or (policy.kvc_ddr_ratio + policy.kvc_ssd_ratio) <= 0.0
            or not work.plan.requests):
        return ()
    accesses = _unique_accesses(_as_accesses(state_accesses) if state_accesses is not None
                                else _accesses_for_work(execution, work))
    selected = [access for access in accesses
                if access.direction == "read" and access.stage == stage
                and is_persistent_offload_access(access)
                and (state_accesses is not None or access.scope == "target")
                and (access.layer == layer or access.layer < 0)]
    registry = _access_registry(execution, work)
    existing = _registered_events(execution, work, selected)
    pending = [access for access in selected if access.key not in registry]
    if not pending:
        return existing
    mandatory = tuple(item for item in (source_ready, grant_ready, decision)
                      if item is not None)
    if policy.kvc_prefetch_version == "v1":
        anchor = (input_ready,) if mandatory else (tuple(consumer_deps) or (input_ready,))
    elif policy.kvc_prefetch_version == "v2":
        anchor = (layer_entries.get(layer, input_ready),)
    elif policy.kvc_prefetch_version == "v3":
        anchor = (layer_entries.get(layer - 1, input_ready),)
    else:
        anchor = (input_ready,)
    anchor = tuple(dict.fromkeys((*anchor, *mandatory), False))
    if prev_kv_done is not None:
        anchor = tuple(dict.fromkeys((*anchor, prev_kv_done), False))
    events = _submit_kv_tier_transfers(
        execution, f"{prefix}:s{stage}.l{layer}:kv_offload", replica, stage,
        pending, anchor, discount_hit=True, direction="h2d")
    _register_access_events(execution, work, pending, events)
    return tuple(dict.fromkeys((*existing, *events), False))


def schedule_kv_layer_writeback(
    execution: _OffloadExecution, prefix: str, replica: int, stage: int, layer: int,
    work: IterationWork, producer_done: Event | None, *, state_accesses: AccessRows | None = None,
    access_events: EventBindings | None = None,
) -> tuple[Event, ...]:
    """Submit per-layer KV/state writebacks to DDR/SSD after their writers.

    Each pending physical write uses the same batch's actual
    producer.output->Event binding.  A single outer completion is reused only
    for one explicitly selected producer.  A write whose real output Event is
    not available is left unissued and unregistered for a later supplement.
    """
    policy = execution.offload_policy
    if (policy is None or (policy.kvc_ddr_ratio + policy.kvc_ssd_ratio) <= 0.0
            or not work.plan.requests):
        return ()
    accesses = _unique_accesses(_as_accesses(state_accesses) if state_accesses is not None
                                else _accesses_for_work(execution, work))
    selected = [access for access in accesses
                if access.direction == "write" and access.stage == stage
                and is_persistent_offload_access(access)
                and access.scope == "target"
                and (access.layer == layer or access.layer < 0)]
    registry = _access_registry(execution, work)
    existing = _registered_events(execution, work, selected)
    pending = [access for access in selected if access.key not in registry]
    if not pending:
        return existing
    table = _merge_event_tables(
        _work_event_table(execution, work), _event_table(access_events))
    groups = _writeback_groups(
        pending, producer_done, table,
        explicit=state_accesses is not None,
        error="state_writeback_requires_one_producer_event_per_call")
    events = _submit_writeback_groups(
        execution, f"{prefix}:s{stage}.l{layer}:kv_writeback", replica,
        work, groups)
    return tuple(dict.fromkeys((*existing, *events), False))


def schedule_draft_kv_writeback(
    execution: _OffloadExecution, prefix: str, replica: int, stage: int,
    work: IterationWork, producer_done: Event | None, *, state_accesses: AccessRows | None = None,
    access_events: EventBindings | None = None,
) -> tuple[Event, ...]:
    """Write actual draft-materialized rows after the draft producer completes.

    This is a separate producer identity from the target layer with the same
    numeric index.  T04 should call it once per executed batch after the last
    draft op completes, not once per target layer.  ``proposal=0`` and a
    disabled prefill preparation produce no record and no event.
    """
    policy = execution.offload_policy
    if (policy is None or (policy.kvc_ddr_ratio + policy.kvc_ssd_ratio) <= 0.0
            or not work.plan.requests):
        return ()
    accesses = _unique_accesses(_as_accesses(state_accesses) if state_accesses is not None
                                else _accesses_for_work(execution, work))
    selected = [access for access in accesses
                if access.direction == "write" and access.stage == stage
                and is_persistent_offload_access(access)
                and access.scope == "draft"]
    registry = _access_registry(execution, work)
    existing = _registered_events(execution, work, selected)
    pending = [access for access in selected if access.key not in registry]
    if not pending:
        return existing
    table = _merge_event_tables(
        _work_event_table(execution, work), _event_table(access_events))
    groups = _writeback_groups(
        pending, producer_done, table,
        explicit=state_accesses is not None,
        error="draft_writeback_requires_one_producer_event_per_call",
        batch_outer=True)
    events = _submit_writeback_groups(
        execution, f"{prefix}:s{stage}:draft_kv_writeback", replica,
        work, groups)
    return tuple(dict.fromkeys((*existing, *events), False))



def schedule_kv_iteration_offload(
    execution: _OffloadExecution, prefix: str, replica: int, work: IterationWork, input_ready: Event,
    physical_ops: Sequence[OpSpec], ids: Mapping[str, Event],
    scheduled_layers: set[tuple[int, int]] | None = None, *,
    state_accesses: AccessRows | None = None, scheduled_accesses: Iterable[Hashable] | None = None,
    access_events: EventBindings | None = None,
) -> tuple[Event, ...]:
    """Submit fallback writebacks for real, still-unissued physical writes.

    The fallback uses the same per-work issued registry and the same actual
    access->producer.output Event bindings as the layer/draft paths.  It never
    substitutes an unrelated outer occurrence ID or matches Event.name.
    """
    policy = execution.offload_policy
    if (policy is None or (policy.kvc_ddr_ratio + policy.kvc_ssd_ratio) <= 0.0
            or not work.plan.requests):
        return ()
    registry = _access_registry(execution, work)
    if state_accesses is not None:
        accesses = _unique_accesses(_as_accesses(state_accesses))
    else:
        base = _accesses_for_work(execution, work)
        allowed = {op.op_id for op in physical_ops}
        accesses = tuple(access for access in base
                         if access.occurrence in allowed)
    table = _merge_event_tables(
        _work_event_table(execution, work), _event_table(access_events))
    submitted = {op.op_id for op in physical_ops}
    writers = _writer_occurrences(physical_ops)
    done = set(scheduled_accesses or ()) | set(registry)
    pending = [access for access in accesses
               if access.key not in done and access.direction == "write"
               and is_persistent_offload_access(access)]
    pp = max(1, int(execution.case.runtime.parallel.pp))
    groups: _WriteGroups = {}
    for access in pending:
        event = _event_for_access(access, table)
        if event is None and access.producer in ids:
            event = ids.get(access.producer)
        # Only the declared state writer can stand for an output without its own submission.
        if (event is None and access.producer not in submitted
                and (access.occurrence == access.producer or access.occurrence in writers)):
            event = ids.get(access.occurrence)
        if event is None:
            # Real unissued write without its own producer.output completion:
            # preserve it for the supplement, do not emit or register it.
            continue
        stage = min(max(0, access.stage), pp - 1)
        groups.setdefault((event, stage), []).append(access)

    return _submit_writeback_groups(execution, prefix, replica, work, groups, include_stage=True)
