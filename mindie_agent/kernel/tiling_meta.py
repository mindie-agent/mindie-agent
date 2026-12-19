# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Device-side tiling overhead accounting, per-lane OR status reduction,
paired sparse snapshots (FIRST/REUSE), Split-KV merge, and shadow batch commits.

[Role]
  Enforce the Slice 06 control-plane invariants for ACLGraph-safe dynamic tiling:
  * Account ALL metadata production, zeroing, reduction, and reorder overhead in
    ``BlockKernelDispatch``, ``RegionSpec.launch_budget``, and full layer timing.
  * Reduce per-lane exclusive status slots by bitwise OR with same-allocation and
    same-generation verification outside ACLGraph replay.
  * Validate paired sparse gather descriptors, ``FIRST / REUSE`` snapshot keys
    with in-place overwrite invalidation, and amortized cost gating
    ``T_first + r * T_reuse < (r + 1) * T_direct``.
  * Reduce normalized ``(O_i, LSE_i)`` Split-KV partials matching
    ``schedules::PartialOLseAccumulator``.
  * Enforce all-or-nothing shadow write-set commits for stateful batch updates.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Literal

from mindie_agent.contracts.kernel import (
    PAGED_ATTN_DYNAMIC_INPUT_HEADER_LAYOUT,
    PAGED_ATTN_DYNAMIC_ROW_INPUT_LAYOUT,
    PAGED_ATTN_SPLIT_SLOT_LAYOUT,
    PER_LANE_STATUS_SLOT_LAYOUT,
    TILING_ABI_V2_LAYOUTS,
    TILING_ABI_V2_VERSION,
    BlockKernelDispatch,
    DispatchRole,
    GateCode,
    KernelCutSpec,
    MatchStatus,
    RegionSpec,
    StepBinding,
    SublayerKind,
)
from mindie_agent.contracts.reconciliation import ObservedKernelRecord
from mindie_agent.contracts.tiling_meta import (
    LayerOverheadBudgetReport,
    OverheadDispatchAccounting,
    PairedGatherEntryContract,
    PairedGatherValidation,
    PerLaneStatusReport,
    PerLaneStatusSlotRecord,
    SparseReuseDecision,
    SparseSnapshotKeyContract,
    StatefulShadowCommitReport,
)
from mindie_agent.kernel.evaluate import evaluate_sublayer_dispatch

NEG_INF_SENTINEL: float = -3.402823466e38

STATUS_FLAG_BITS: tuple[tuple[int, str], ...] = (
    (1 << 0, "ERR_INVALID_ARGS"),
    (1 << 1, "ERR_PAGE_TOO_LARGE"),
    (1 << 2, "ERR_INVALID_PAGE_ID"),
    (1 << 3, "ERR_SCALE_OUT_OF_BOUNDS"),
    (1 << 4, "ERR_ACTIVE_ROWS_OVERFLOW"),
    (1 << 5, "ERR_SPLIT_OVERFLOW"),
    (1 << 6, "ERR_EPOCH_MISMATCH"),
    (1 << 7, "ERR_LANE_CAPACITY_TOO_SMALL"),
    (1 << 8, "ERR_SHADOW_BATCH_ABORTED"),
)


def decode_tiling_status_flags(
    err_mask: int,
    *,
    flag_table: Sequence[tuple[int, str]] = STATUS_FLAG_BITS,
) -> tuple[str, ...]:
    """Decode a bitwise-OR error mask into deterministic human-readable flag names."""
    code = int(err_mask)
    if code == 0:
        return ()
    names = [name for bit, name in flag_table if code & bit]
    known = 0
    for bit, _ in flag_table:
        known |= bit
    unknown = code & ~known
    if unknown:
        names.append(f"ERR_UNKNOWN(0x{unknown:x})")
    return tuple(names)


def reduce_lane_status_or(
    lanes: Sequence[PerLaneStatusSlotRecord],
    *,
    expected_epoch: int,
    expected_ptr: int,
    actual_ptr: int,
    expected_addr_gen: int,
    actual_addr_gen: int,
    flag_table: Sequence[tuple[int, str]] = STATUS_FLAG_BITS,
) -> PerLaneStatusReport:
    """OR-reduce per-lane exclusive status slots outside ACLGraph replay with generation checks."""
    if expected_ptr <= 0 or actual_ptr <= 0:
        return PerLaneStatusReport(
            expected_epoch=expected_epoch,
            allocation_ptr=actual_ptr,
            allocation_gen=actual_addr_gen,
            lanes_checked=0,
            or_err_mask=1 << 0,
            decoded_flags=("ERR_INVALID_ARGS",),
            first_error_lane=None,
            epoch_mismatch_lanes=(),
            passed=False,
            reason="status_out_gm pointer must be non-null",
        )
    if actual_ptr != expected_ptr or actual_addr_gen != expected_addr_gen:
        return PerLaneStatusReport(
            expected_epoch=expected_epoch,
            allocation_ptr=actual_ptr,
            allocation_gen=actual_addr_gen,
            lanes_checked=0,
            or_err_mask=1 << 6,
            decoded_flags=("ERR_EPOCH_MISMATCH",),
            first_error_lane=None,
            epoch_mismatch_lanes=(),
            passed=False,
            reason=(
                f"status allocation mismatch: expected (ptr={expected_ptr}, gen={expected_addr_gen}), "
                f"observed (ptr={actual_ptr}, gen={actual_addr_gen})"
            ),
        )
    if not lanes:
        return PerLaneStatusReport(
            expected_epoch=expected_epoch,
            allocation_ptr=actual_ptr,
            allocation_gen=actual_addr_gen,
            lanes_checked=0,
            or_err_mask=1 << 7,
            decoded_flags=("ERR_LANE_CAPACITY_TOO_SMALL",),
            first_error_lane=None,
            epoch_mismatch_lanes=(),
            passed=False,
            reason="zero per-lane status records provided",
        )

    or_mask = 0
    first_err_lane: int | None = None
    mismatch_lanes: list[int] = []
    for expected_idx, slot in enumerate(lanes):
        if not slot.valid_flag or slot.completed_epoch != expected_epoch or slot.lane_id != expected_idx:
            mismatch_lanes.append(expected_idx)
            or_mask |= 1 << 6  # ERR_EPOCH_MISMATCH
            if first_err_lane is None:
                first_err_lane = expected_idx
        if slot.err_mask != 0:
            or_mask |= slot.err_mask
            if first_err_lane is None:
                first_err_lane = expected_idx

    decoded = decode_tiling_status_flags(or_mask, flag_table=flag_table)
    passed = or_mask == 0 and not mismatch_lanes
    reason = (
        "all lanes completed cleanly for expected epoch"
        if passed
        else (
            f"device status failure: mask=0x{or_mask:x} ({', '.join(decoded)}), "
            f"first_error_lane={first_err_lane}, epoch_mismatch_lanes={mismatch_lanes}"
        )
    )
    return PerLaneStatusReport(
        expected_epoch=expected_epoch,
        allocation_ptr=actual_ptr,
        allocation_gen=actual_addr_gen,
        lanes_checked=len(lanes),
        or_err_mask=or_mask,
        decoded_flags=decoded,
        first_error_lane=first_err_lane,
        epoch_mismatch_lanes=tuple(mismatch_lanes),
        passed=passed,
        reason=reason,
    )


def account_layer_tiling_overhead(
    region_spec: RegionSpec,
    sublayer_kind: SublayerKind,
    dispatches: Sequence[BlockKernelDispatch],
    observed_kernels: Sequence[ObservedKernelRecord],
    overhead_items: Sequence[OverheadDispatchAccounting],
    *,
    core_us: float,
    total_layer_us: float,
    cuts: Sequence[KernelCutSpec] = (),
) -> LayerOverheadBudgetReport:
    """Account ALL metadata/zeroing/reduction/reorder overhead in dispatch, launch_budget, and timing."""
    from mindie_agent.kernel.api import count_launches

    launch_res = count_launches(region_spec, observed_kernels)
    sublayer_gate = evaluate_sublayer_dispatch(sublayer_kind, dispatches, cuts)

    dispatch_by_name = {d.name: d for d in dispatches}
    failures: list[str] = []

    if launch_res.status is not MatchStatus.MATCHED:
        failures.append(
            f"physical launch count check failed: status={launch_res.status.value}, "
            f"observed={launch_res.launches}, budget={region_spec.launch_budget}"
        )
    if sublayer_gate.code is not GateCode.PASS:
        failures.append(f"sublayer dispatch gate failed ({sublayer_gate.code.value}): {sublayer_gate.reason}")

    overhead_us = 0.0
    extra_overhead_launches = 0
    for item in overhead_items:
        overhead_us += item.measured_us
        if item.physical_launches > 0:
            extra_overhead_launches += item.physical_launches
            if item.dispatch_name not in dispatch_by_name:
                failures.append(
                    f"unaccounted overhead launch {item.dispatch_name!r} ({item.kind}) "
                    "missing from BlockKernelDispatch list"
                )
            elif dispatch_by_name[item.dispatch_name].role is DispatchRole.GLUE:
                failures.append(
                    f"standalone glue overhead launch {item.dispatch_name!r} ({item.kind}) is forbidden"
                )
        else:
            if item.fused_into_kernel not in dispatch_by_name:
                failures.append(
                    f"fused overhead {item.kind!r} references unknown host dispatch {item.fused_into_kernel!r}"
                )

    observed_launches = launch_res.launches or 0
    if extra_overhead_launches > observed_launches:
        failures.append(
            f"declared overhead physical launches ({extra_overhead_launches}) exceed "
            f"total observed physical launches ({observed_launches}); missing trace rows"
        )
    if total_layer_us + 1e-9 < core_us + overhead_us:
        failures.append(
            f"full layer timing ({total_layer_us:.3f} us) excludes overhead "
            f"(core={core_us:.3f} us + overhead={overhead_us:.3f} us = {core_us + overhead_us:.3f} us)"
        )

    return LayerOverheadBudgetReport(
        region_id=region_spec.expected.region_id,
        launch_budget=region_spec.launch_budget,
        observed_physical_launches=observed_launches,
        launch_status=launch_res.status,
        core_us=core_us,
        overhead_us=overhead_us,
        total_layer_us=total_layer_us,
        overhead_items=tuple(overhead_items),
        sublayer_gate=sublayer_gate,
        passed=not failures,
        failure_reasons=tuple(failures),
    )


def validate_paired_gather_entries(
    entries: Sequence[PairedGatherEntryContract],
    *,
    kv_page_stride_bytes: int,
    page_payload_bytes: int,
    kv_alloc_bytes: int,
) -> PairedGatherValidation:
    """Validate dual valid bits, monotonic logical order, 64-bit bounds, and deduplicated physical bytes."""
    from mindie_agent.kernel.api import byte_range

    errors: list[str] = []
    valid_count = 0
    phys_bytes = 0
    order_ok = True
    prev_order = -1
    for idx, entry in enumerate(entries):
        if idx > 0 and entry.logical_order <= prev_order:
            order_ok = False
            errors.append(
                f"entry[{idx}] violated monotonic logical_order ({entry.logical_order} <= {prev_order})"
            )
        prev_order = entry.logical_order
        side0_ok = False
        side1_ok = False
        if entry.valid_0:
            if entry.phys_page_0 < 0:
                errors.append(f"entry[{idx}] valid_0=True with negative phys_page_0={entry.phys_page_0}")
            else:
                try:
                    byte_range(entry.phys_page_0, kv_page_stride_bytes, page_payload_bytes, kv_alloc_bytes)
                except ValueError as exc:
                    errors.append(f"entry[{idx}] phys_page_0={entry.phys_page_0} out of bounds: {exc}")
                else:
                    side0_ok = True
                    valid_count += 1
        if entry.valid_1:
            if entry.phys_page_1 < 0:
                errors.append(f"entry[{idx}] valid_1=True with negative phys_page_1={entry.phys_page_1}")
            else:
                try:
                    byte_range(entry.phys_page_1, kv_page_stride_bytes, page_payload_bytes, kv_alloc_bytes)
                except ValueError as exc:
                    errors.append(f"entry[{idx}] phys_page_1={entry.phys_page_1} out of bounds: {exc}")
                else:
                    side1_ok = True
                    valid_count += 1
        # Deduplicate physical bytes when both valid sides point to identical physical page,
        # while preserving distinct mathematical entries (`valid_count`).
        if side0_ok and side1_ok and entry.phys_page_0 == entry.phys_page_1:
            phys_bytes += page_payload_bytes
        else:
            if side0_ok:
                phys_bytes += page_payload_bytes
            if side1_ok:
                phys_bytes += page_payload_bytes

    return PairedGatherValidation(
        ok=order_ok and not errors,
        valid_entry_count=valid_count,
        physical_bytes_loaded=phys_bytes,
        logical_math_entries=valid_count,
        logical_order_preserved=order_ok,
        invalid_page_errors=tuple(errors),
    )


def evaluate_sparse_snapshot_reuse(
    *,
    t_first_us: float,
    t_reuse_us: float,
    t_direct_us: float,
    reuse_count: int,
) -> SparseReuseDecision:
    """Enable FIRST / REUSE ONLY when T_first + r * T_reuse < (r + 1) * T_direct and T_reuse < T_direct."""
    if type(reuse_count) is not int or reuse_count < 0:
        raise ValueError(f"reuse_count must be non-negative int, got {reuse_count!r}")
    for name, val in (("t_first_us", t_first_us), ("t_reuse_us", t_reuse_us), ("t_direct_us", t_direct_us)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be positive finite float, got {val!r}")
    total_calls = reuse_count + 1
    amortized_snap = t_first_us + reuse_count * t_reuse_us
    direct_total = total_calls * t_direct_us
    net_saved = direct_total - amortized_snap
    if reuse_count == 0:
        return SparseReuseDecision(
            enabled=False,
            t_first_us=t_first_us,
            t_reuse_us=t_reuse_us,
            t_direct_us=t_direct_us,
            reuse_count=reuse_count,
            amortized_snapshot_us=amortized_snap,
            direct_total_us=direct_total,
            net_saved_us=net_saved,
            reason="reuse_count == 0 (single use cannot amortize snapshot build)",
        )
    if t_reuse_us >= t_direct_us:
        return SparseReuseDecision(
            enabled=False,
            t_first_us=t_first_us,
            t_reuse_us=t_reuse_us,
            t_direct_us=t_direct_us,
            reuse_count=reuse_count,
            amortized_snapshot_us=amortized_snap,
            direct_total_us=direct_total,
            net_saved_us=net_saved,
            reason=f"T_reuse ({t_reuse_us:.3f} us) >= T_direct ({t_direct_us:.3f} us); cannot amortize at any r",
        )
    if amortized_snap < direct_total:
        return SparseReuseDecision(
            enabled=True,
            t_first_us=t_first_us,
            t_reuse_us=t_reuse_us,
            t_direct_us=t_direct_us,
            reuse_count=reuse_count,
            amortized_snapshot_us=amortized_snap,
            direct_total_us=direct_total,
            net_saved_us=net_saved,
            reason=(
                f"enabled: T_first + {reuse_count}*T_reuse = {amortized_snap:.3f} us "
                f"< {total_calls}*T_direct = {direct_total:.3f} us"
            ),
        )
    return SparseReuseDecision(
        enabled=False,
        t_first_us=t_first_us,
        t_reuse_us=t_reuse_us,
        t_direct_us=t_direct_us,
        reuse_count=reuse_count,
        amortized_snapshot_us=amortized_snap,
        direct_total_us=direct_total,
        net_saved_us=net_saved,
        reason=(
            f"disabled: T_first + {reuse_count}*T_reuse = {amortized_snap:.3f} us "
            f">= {total_calls}*T_direct = {direct_total:.3f} us"
        ),
    )


class SparseSnapshotRegistry:
    """In-memory FIRST/REUSE snapshot cache enforcing content/scale generation invalidation."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, int, int], tuple[SparseSnapshotKeyContract, object]] = {}

    def publish(self, key: SparseSnapshotKeyContract, payload: object, *, visible: bool = True) -> str:
        """Publish a snapshot ONLY after payload and scales are written and visible."""
        if not visible:
            raise ValueError("refusing to publish sparse snapshot before payload/scale visibility is confirmed")
        slot_bucket = (key.request_or_prefix_id, key.device_id, key.slot_id)
        self._entries[slot_bucket] = (key, payload)
        return key.digest

    def lookup(self, key: SparseSnapshotKeyContract) -> tuple[bool, object | None, str]:
        """Look up a snapshot; in-place overwrite (changed content_gen or scale_gen) invalidates immediately."""
        slot_bucket = (key.request_or_prefix_id, key.device_id, key.slot_id)
        found = self._entries.get(slot_bucket)
        if found is None:
            return False, None, "miss_empty"
        stored_key, payload = found
        if stored_key.digest == key.digest:
            return True, payload, "hit"
        if (
            stored_key.page_table_digest == key.page_table_digest
            and (
                stored_key.kv_content_generation != key.kv_content_generation
                or stored_key.scale_generation != key.scale_generation
            )
        ):
            # In-place overwrite at identical physical page addresses MUST invalidate stale snapshot!
            del self._entries[slot_bucket]
            return False, None, "invalidated_inplace_overwrite"
        return False, None, "miss_key_mismatch"


def reduce_split_kv_partials(
    partials: Sequence[tuple[Sequence[float], float]],
    *,
    head_dim: int,
) -> tuple[list[float], float]:
    """Reduce normalized ``(O_i, LSE_i)`` Split-KV partials matching ``PartialOLseAccumulator``."""
    if type(head_dim) is not int or head_dim <= 0:
        raise ValueError(f"head_dim must be positive int, got {head_dim!r}")
    non_empty: list[tuple[list[float], float]] = []
    for idx, (vec, lse) in enumerate(partials):
        if len(vec) != head_dim:
            raise ValueError(f"partial[{idx}] length {len(vec)} != head_dim {head_dim}")
        lse_f = float(lse)
        if math.isnan(lse_f):
            raise ValueError(f"partial[{idx}] has NaN LSE")
        if lse_f <= NEG_INF_SENTINEL:
            continue
        vals = [float(v) for v in vec]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"partial[{idx}] contains non-finite output value")
        non_empty.append((vals, lse_f))
    if not non_empty:
        return [0.0] * head_dim, NEG_INF_SENTINEL
    m = max(lse for _, lse in non_empty)
    weights = [math.exp(lse - m) for _, lse in non_empty]
    denom = sum(weights)
    if denom <= 0.0 or not math.isfinite(denom):
        return [0.0] * head_dim, NEG_INF_SENTINEL
    merged = [0.0] * head_dim
    for (vals, _lse), w in zip(non_empty, weights, strict=True):
        alpha = w / denom
        for d in range(head_dim):
            merged[d] += alpha * vals[d]
    return merged, m + math.log(denom)


def execute_stateful_shadow_commit(
    region_spec: RegionSpec,
    step_binding: StepBinding,
    *,
    live_state_pool: MutableMapping[int, list[float]],
    shadow_updates: Mapping[int, list[float]],
    batch_slot_ids: Sequence[int],
    lane_status: PerLaneStatusReport,
) -> StatefulShadowCommitReport:
    """Apply shadow write-set to live_state_pool ONLY if batch slots, boundaries, and status are 100% clean."""
    # Validate StepBinding commit points match RegionSpec.effects before touching state.
    region_effect_ports = {e.port for e in region_spec.effects}
    step_commit_ports = {s.pool for s in step_binding.state if s.commit_at is not None}
    if step_commit_ports != region_effect_ports:
        return StatefulShadowCommitReport(
            region_id=region_spec.expected.region_id,
            batch_size=len(batch_slot_ids),
            or_err_mask=lane_status.or_err_mask | (1 << 8),
            all_slots_valid=False,
            committed=False,
            committed_slots=(),
            aborted_reason=(
                f"StepBinding commit ports {sorted(step_commit_ports)} != "
                f"RegionSpec effects {sorted(region_effect_ports)}"
            ),
        )

    # Check uniqueness & validity of all positive slots in batch.
    seen: set[int] = set()
    for req_idx, sid in enumerate(batch_slot_ids):
        if sid < 0:
            continue
        if sid in seen:
            return StatefulShadowCommitReport(
                region_id=region_spec.expected.region_id,
                batch_size=len(batch_slot_ids),
                or_err_mask=lane_status.or_err_mask | (1 << 2) | (1 << 8),
                all_slots_valid=False,
                committed=False,
                committed_slots=(),
                aborted_reason=f"duplicate slot_id {sid} at request {req_idx}; zero slots committed",
            )
        seen.add(sid)
        if sid not in live_state_pool:
            return StatefulShadowCommitReport(
                region_id=region_spec.expected.region_id,
                batch_size=len(batch_slot_ids),
                or_err_mask=lane_status.or_err_mask | (1 << 3) | (1 << 8),
                all_slots_valid=False,
                committed=False,
                committed_slots=(),
                aborted_reason=f"out-of-bounds slot_id {sid} at request {req_idx}; zero slots committed",
            )

    if not lane_status.passed or lane_status.or_err_mask != 0:
        return StatefulShadowCommitReport(
            region_id=region_spec.expected.region_id,
            batch_size=len(batch_slot_ids),
            or_err_mask=lane_status.or_err_mask | (1 << 8),
            all_slots_valid=True,
            committed=False,
            committed_slots=(),
            aborted_reason=f"aborted shadow commit due to device lane status: {lane_status.reason}",
        )

    # Atomic commit of validated shadow updates.
    committed: list[int] = []
    for sid in sorted(seen):
        if sid in shadow_updates:
            live_state_pool[sid] = list(shadow_updates[sid])
            committed.append(sid)
    return StatefulShadowCommitReport(
        region_id=region_spec.expected.region_id,
        batch_size=len(batch_slot_ids),
        or_err_mask=0,
        all_slots_valid=True,
        committed=True,
        committed_slots=tuple(committed),
    )


def encode_paged_dynamic_header(
    *,
    epoch: int,
    active_rows: int,
    kv_content_gen: int,
    scale_content_gen: int,
    ready_event_seq: int,
    slot_id: int,
) -> bytes:
    """Pack ABI v2 PagedAttnDynamicInputHeader using the single contracts SSOT layout."""
    return PAGED_ATTN_DYNAMIC_INPUT_HEADER_LAYOUT.pack(
        {
            "epoch": epoch,
            "active_rows": active_rows,
            "kv_content_gen": kv_content_gen,
            "scale_content_gen": scale_content_gen,
            "ready_event_seq": ready_event_seq,
            "slot_id": slot_id,
        }
    )


def decode_paged_dynamic_header(raw: bytes | bytearray | memoryview) -> dict[str, int]:
    """Unpack ABI v2 PagedAttnDynamicInputHeader using the single contracts SSOT layout."""
    return PAGED_ATTN_DYNAMIC_INPUT_HEADER_LAYOUT.unpack(raw)


def encode_paged_row_input(
    *,
    q_len: int,
    kv_len: int,
    page_offset: int,
    causal_tail_len: int,
    requested_splits: int,
) -> bytes:
    """Pack ABI v2 PagedAttnDynamicRowInput using the single contracts SSOT layout."""
    return PAGED_ATTN_DYNAMIC_ROW_INPUT_LAYOUT.pack(
        {
            "q_len": q_len,
            "kv_len": kv_len,
            "page_offset": page_offset,
            "causal_tail_len": causal_tail_len,
            "requested_splits": requested_splits,
        }
    )


def decode_paged_row_input(raw: bytes | bytearray | memoryview) -> dict[str, int]:
    """Unpack ABI v2 PagedAttnDynamicRowInput using the single contracts SSOT layout."""
    return PAGED_ATTN_DYNAMIC_ROW_INPUT_LAYOUT.unpack(raw)


def encode_paged_split_slot(
    *,
    valid: int,
    row_idx: int,
    split_idx: int,
    split_count: int,
    page_begin: int,
    page_end: int,
    tok_begin: int,
    tok_end: int,
    published_epoch: int,
    kv_content_gen: int,
    scale_content_gen: int,
    ready_event_seq: int,
) -> bytes:
    """Pack ABI v2 64B PagedAttnSplitSlot using the single contracts SSOT layout."""
    return PAGED_ATTN_SPLIT_SLOT_LAYOUT.pack(
        {
            "valid": valid,
            "row_idx": row_idx,
            "split_idx": split_idx,
            "split_count": split_count,
            "page_begin": page_begin,
            "page_end": page_end,
            "tok_begin": tok_begin,
            "tok_end": tok_end,
            "published_epoch": published_epoch,
            "kv_content_gen": kv_content_gen,
            "scale_content_gen": scale_content_gen,
            "ready_event_seq": ready_event_seq,
        }
    )


def decode_paged_split_slot(raw: bytes | bytearray | memoryview) -> dict[str, int]:
    """Unpack ABI v2 64B PagedAttnSplitSlot using the single contracts SSOT layout."""
    return PAGED_ATTN_SPLIT_SLOT_LAYOUT.unpack(raw)


def decode_per_lane_status_slot(raw: bytes | bytearray | memoryview) -> PerLaneStatusSlotRecord:
    """Unpack one ABI v2 32B PerLaneStatusSlot into a frozen host record."""
    unpacked = PER_LANE_STATUS_SLOT_LAYOUT.unpack(raw)
    return PerLaneStatusSlotRecord(
        lane_id=unpacked["lane_id"],
        err_mask=unpacked["err_mask"],
        first_error_pos=unpacked["first_error_pos"],
        completed_epoch=unpacked["completed_epoch"],
        valid_flag=(unpacked["valid_flag"] == 1),
    )


def decode_per_lane_status_buffer(
    raw: bytes | bytearray | memoryview,
    *,
    active_lanes: int,
) -> tuple[PerLaneStatusSlotRecord, ...]:
    """Decode `active_lanes` contiguous 32B PerLaneStatusSlot records from raw device bytes."""
    if type(active_lanes) is not int or active_lanes <= 0:
        raise ValueError(f"active_lanes must be a positive int, got {active_lanes!r}")
    buf = memoryview(raw)
    stride = PER_LANE_STATUS_SLOT_LAYOUT.total_size
    needed = active_lanes * stride
    if len(buf) < needed:
        raise ValueError(
            f"status buffer too small for {active_lanes} lanes: got {len(buf)}B, need >= {needed}B"
        )
    return tuple(
        decode_per_lane_status_slot(buf[i * stride : (i + 1) * stride])
        for i in range(active_lanes)
    )


@dataclass(frozen=True, slots=True)
class ConsumerExecutionOutcome:
    """Execution receipt returned by `submit_consumer` binding status, ptr/gen, launches, and snapshot payload."""

    status_lanes: tuple[PerLaneStatusSlotRecord, ...]
    actual_status_ptr: int
    actual_addr_gen: int
    observed_kernels: tuple[ObservedKernelRecord, ...]
    produced_snapshot_payload: object = None
    core_us: float | None = None
    total_layer_us: float | None = None


@dataclass(frozen=True, slots=True)
class TilingV2DispatchResult:
    """Production dispatch receipt binding metadata readiness, snapshot reuse, status OR, and launch budget."""

    epoch: int
    ready_event_seq: int
    snapshot_mode: Literal["first", "reuse", "direct"]
    snapshot_lookup_reason: str
    reuse_decision: SparseReuseDecision | None
    header_bytes: bytes
    status_report: PerLaneStatusReport | None
    overhead_report: LayerOverheadBudgetReport | None
    passed: bool
    failure_reasons: tuple[str, ...] = ()
    consumed_snapshot_payload: object = None
    published_snapshot_payload: object = None
    observed_physical_launches: int = 0


def dispatch_tiling_v2_step(
    *,
    region_spec: RegionSpec,
    sublayer_kind: SublayerKind,
    dispatches: Sequence[BlockKernelDispatch],
    overhead_items: Sequence[OverheadDispatchAccounting],
    snapshot_key: SparseSnapshotKeyContract,
    registry: SparseSnapshotRegistry,
    epoch: int,
    active_rows: int,
    ready_event_seq: int,
    metadata_ready_confirmed: bool,
    expected_status_ptr: int,
    expected_addr_gen: int,
    wait_metadata_ready: Callable[[int], object],
    submit_consumer: Callable[
        [bytes, Literal["first", "reuse", "direct"], object | None],
        ConsumerExecutionOutcome,
    ],
    core_us: float | None = None,
    total_layer_us: float | None = None,
    reuse_timing: tuple[float, float, float, int] | None = None,
    cuts: Sequence[KernelCutSpec] = (),
) -> TilingV2DispatchResult:
    """Production ABI v2 dispatch binding mandatory readiness wait, consumer submission, REUSE payload, OR status, and launch_budget.

    Enforces (R41 / R2-27):
      1. `wait_metadata_ready` and `submit_consumer` are MANDATORY callables (fail closed on None).
      2. Metadata producer->consumer readiness (`metadata_ready_confirmed` & positive `ready_event_seq`).
      3. Amortized FIRST/REUSE cost gating (`evaluate_sparse_snapshot_reuse`) and same-address
         `kv_content_generation` / `scale_generation` invalidation via `SparseSnapshotRegistry`,
         passing the actual cached snapshot payload into `submit_consumer` on `reuse` hits.
      4. Single-SSOT 48B `PagedAttnDynamicInputHeader` encoding carrying all 6 fields.
      5. Deriving per-lane status, actual status ptr/addr_gen, and observed physical launches
         directly from the `ConsumerExecutionOutcome` returned by `submit_consumer`.
      6. Post-visibility snapshot publication ONLY on clean consumer status and budget compliance.
    """
    if wait_metadata_ready is None or not callable(wait_metadata_ready):
        raise ValueError("wait_metadata_ready is mandatory and must be callable")
    if submit_consumer is None or not callable(submit_consumer):
        raise ValueError("submit_consumer is mandatory and must be callable")

    failures: list[str] = []
    if type(epoch) is not int or epoch <= 0:
        failures.append(f"epoch must be positive int, got {epoch!r}")
    if type(active_rows) is not int or active_rows < 0:
        failures.append(f"active_rows must be non-negative int, got {active_rows!r}")
    if type(ready_event_seq) is not int or ready_event_seq <= 0:
        failures.append(f"ready_event_seq must be positive int, got {ready_event_seq!r}")
    if type(expected_status_ptr) is not int or expected_status_ptr <= 0:
        failures.append(f"expected_status_ptr must be positive int, got {expected_status_ptr!r}")
    if type(expected_addr_gen) is not int or expected_addr_gen <= 0:
        failures.append(f"expected_addr_gen must be positive int, got {expected_addr_gen!r}")
    if not metadata_ready_confirmed:
        failures.append("metadata producer ready event not confirmed before consumer submission")
    if snapshot_key.kv_content_generation <= 0:
        failures.append(
            f"snapshot_key.kv_content_generation must be positive, got {snapshot_key.kv_content_generation}"
        )

    reuse_decision: SparseReuseDecision | None = None
    if reuse_timing is not None:
        t_first, t_reuse, t_direct, r_count = reuse_timing
        reuse_decision = evaluate_sparse_snapshot_reuse(
            t_first_us=t_first,
            t_reuse_us=t_reuse,
            t_direct_us=t_direct,
            reuse_count=r_count,
        )

    cached_payload: object = None
    if reuse_decision is not None and not reuse_decision.enabled:
        snapshot_mode: Literal["first", "reuse", "direct"] = "direct"
        lookup_reason = reuse_decision.reason
    else:
        hit, cached_payload, lookup_reason = registry.lookup(snapshot_key)
        snapshot_mode = "reuse" if hit else "first"
        if snapshot_mode == "reuse" and cached_payload is None:
            failures.append("sparse snapshot REUSE hit has None cached payload; refusing unpopulated reuse")

    header_bytes = encode_paged_dynamic_header(
        epoch=max(0, epoch) if isinstance(epoch, int) else 0,
        active_rows=max(0, active_rows) if isinstance(active_rows, int) else 0,
        kv_content_gen=snapshot_key.kv_content_generation,
        scale_content_gen=snapshot_key.scale_generation,
        ready_event_seq=max(0, ready_event_seq) if isinstance(ready_event_seq, int) else 0,
        slot_id=snapshot_key.slot_id,
    )

    if failures:
        return TilingV2DispatchResult(
            epoch=epoch if isinstance(epoch, int) else 0,
            ready_event_seq=ready_event_seq if isinstance(ready_event_seq, int) else 0,
            snapshot_mode=snapshot_mode,
            snapshot_lookup_reason=lookup_reason,
            reuse_decision=reuse_decision,
            header_bytes=header_bytes,
            status_report=None,
            overhead_report=None,
            passed=False,
            failure_reasons=tuple(failures),
            consumed_snapshot_payload=None,
            published_snapshot_payload=None,
            observed_physical_launches=0,
        )

    wait_metadata_ready(ready_event_seq)
    consumed_payload = cached_payload if snapshot_mode == "reuse" else None
    outcome = submit_consumer(header_bytes, snapshot_mode, consumed_payload)
    if not isinstance(outcome, ConsumerExecutionOutcome):
        raise TypeError(
            f"submit_consumer must return ConsumerExecutionOutcome, got {type(outcome).__name__}"
        )

    status_report = reduce_lane_status_or(
        outcome.status_lanes,
        expected_epoch=epoch,
        expected_ptr=expected_status_ptr,
        actual_ptr=outcome.actual_status_ptr,
        expected_addr_gen=expected_addr_gen,
        actual_addr_gen=outcome.actual_addr_gen,
    )
    if not status_report.passed:
        failures.append(status_report.reason)

    eff_core_us = outcome.core_us if outcome.core_us is not None else core_us
    eff_total_layer_us = outcome.total_layer_us if outcome.total_layer_us is not None else total_layer_us
    if eff_core_us is None or eff_total_layer_us is None:
        failures.append(
            "consumer execution outcome missing core_us/total_layer_us timing for launch-budget accounting"
        )
        overhead_report: LayerOverheadBudgetReport | None = None
        observed_launches = len(outcome.observed_kernels)
    else:
        overhead_report = account_layer_tiling_overhead(
            region_spec,
            sublayer_kind,
            dispatches,
            outcome.observed_kernels,
            overhead_items,
            core_us=eff_core_us,
            total_layer_us=eff_total_layer_us,
            cuts=cuts,
        )
        observed_launches = overhead_report.observed_physical_launches
        if not overhead_report.passed:
            failures.extend(overhead_report.failure_reasons)

    published_payload: object = None
    if not failures and snapshot_mode == "first":
        if outcome.produced_snapshot_payload is None:
            failures.append(
                "FIRST consumer execution did not produce a snapshot payload; refusing unproduced publication"
            )
        else:
            registry.publish(snapshot_key, outcome.produced_snapshot_payload, visible=True)
            published_payload = outcome.produced_snapshot_payload

    return TilingV2DispatchResult(
        epoch=epoch,
        ready_event_seq=ready_event_seq,
        snapshot_mode=snapshot_mode,
        snapshot_lookup_reason=lookup_reason,
        reuse_decision=reuse_decision,
        header_bytes=header_bytes,
        status_report=status_report,
        overhead_report=overhead_report,
        passed=not failures,
        failure_reasons=tuple(failures),
        consumed_snapshot_payload=consumed_payload,
        published_snapshot_payload=published_payload,
        observed_physical_launches=observed_launches,
    )


__all__ = (
    "NEG_INF_SENTINEL",
    "STATUS_FLAG_BITS",
    "TILING_ABI_V2_LAYOUTS",
    "TILING_ABI_V2_VERSION",
    "ConsumerExecutionOutcome",
    "SparseSnapshotRegistry",
    "TilingV2DispatchResult",
    "account_layer_tiling_overhead",
    "decode_paged_dynamic_header",
    "decode_paged_row_input",
    "decode_paged_split_slot",
    "decode_per_lane_status_buffer",
    "decode_per_lane_status_slot",
    "decode_tiling_status_flags",
    "dispatch_tiling_v2_step",
    "encode_paged_dynamic_header",
    "encode_paged_row_input",
    "encode_paged_split_slot",
    "evaluate_sparse_snapshot_reuse",
    "execute_stateful_shadow_commit",
    "reduce_lane_status_or",
    "reduce_split_kv_partials",
    "validate_paired_gather_entries",
)
