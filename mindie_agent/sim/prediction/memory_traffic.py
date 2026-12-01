# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical attention and index-key traffic planning.

[Role] Separate logical tensor reads, unique HBM fills, L2/private refills and
  selected-row gathers for attention and indexer operators.
[Invariants] One physical KV row is charged once per unique cache line that must
  leave HBM. Private tile refills remain real but are L2 hits when resident.
  Unknown dynamic TopK selections remain per-query gathers; shared capacity
  alone never collapses them. Output and query payloads stay explicit.
[Timeouts & Locks] Bounded sequence/tile arithmetic; no I/O or locks.
[Side-Effect Policy] Pure immutable traffic plans and operator replacements.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from typing import Mapping

from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    DEFAULT_SECTOR_BYTES,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec


DEFAULT_QUERY_TILE = 128
SELECTOR_IDENTITY_FIELDS = 4


#: Declared attention traffic phases.  A speculative draft step reads and
#: writes the same cache geometry as the target phase it prepares, so it is the
#: same traffic contract under a distinct declared phase name.
ATTENTION_ACCESS_PHASES = frozenset({
    "prefill", "decode", "mixed", "verify",
    "draft", "draft_prefill",
})


@dataclass(frozen=True)
class AttentionAccessSpec:
    q_lengths: tuple[int, ...]
    context_lengths: tuple[int, ...]
    kv_heads: int = 1
    q_heads: int = 1
    key_dim: int = 1
    value_dim: int = 1
    key_bytes: float | None = None
    value_bytes: float | None = None
    row_bytes: float | None = None
    unique_rows: int = 0
    refill_rows: int = 0
    selected_rows: int = 0
    prefix_tokens: int = 0
    prefix_key: str = ""
    cache_identity: str = ""
    representation: str = "gqa"
    phase: str = "decode"
    topk: int = 0
    window: int = 0
    noncausal: bool = False
    selected_rows_known: bool = False
    unique_rows_known: bool = False
    refill_rows_known: bool = False
    selection_lists: tuple[tuple[int, ...], ...] = ()
    block_table: tuple[tuple[int, ...], ...] = ()
    block_size: int = 0
    alloc_id: str = ""
    tensor_version: int = 0
    rank: int = 0
    lifetime: str = ""
    selection_identities: tuple[tuple[str, int, int, str], ...] = ()
    sector_bytes: int = DEFAULT_SECTOR_BYTES
    min_union_rows: int = 0

    def __post_init__(self):
        if len(self.q_lengths) != len(self.context_lengths):
            raise ModelingError("attention_access_requires_matching_sequence_geometry")
        if any(value < 0 for value in (*self.q_lengths, *self.context_lengths)):
            raise ModelingError("attention_access_lengths_must_be_nonnegative")
        if (self.kv_heads < 1 or self.q_heads < 1 or self.key_dim < 1
                or self.value_dim < 1):
            raise ModelingError("attention_access_positive_geometry_required")
        if self.row_bytes is not None:
            if self.row_bytes <= 0.0:
                raise ModelingError("attention_access_positive_geometry_required")
        elif (self.key_bytes is None or self.value_bytes is None
              or self.key_bytes <= 0.0 or self.value_bytes <= 0.0
              or self.representation not in {"gqa", "absorbed_mla"}):
            raise ModelingError("attention_access_row_or_element_bytes_required")
        if self.phase not in ATTENTION_ACCESS_PHASES:
            raise ModelingError("attention_access_phase_invalid")
        if (type(self.tensor_version) is not int or self.tensor_version < 0
                or type(self.rank) is not int or self.rank < 0
                or type(self.sector_bytes) is not int or self.sector_bytes < 1
                or type(self.min_union_rows) is not int or self.min_union_rows < 0
                or type(self.block_size) is not int or self.block_size < 0
                or not isinstance(self.alloc_id, str)
                or not isinstance(self.lifetime, str)):
            raise ModelingError("attention_access_selector_identity_invalid")
        if self.selection_lists:
            lists = tuple(tuple(row) for row in self.selection_lists)
            if any(type(addr) is not int or addr < 0 for row in lists for addr in row):
                raise ModelingError("attention_access_selection_list_invalid")
            object.__setattr__(self, "selection_lists", lists)
        if self.block_table:
            table = tuple(tuple(row) for row in self.block_table)
            if (self.block_size < 1 or len(table) != len(self.q_lengths)
                    or any(type(blk) is not int or blk < 0 for row in table for blk in row)):
                raise ModelingError("attention_access_block_table_invalid")
            object.__setattr__(self, "block_table", table)
        if self.selection_identities:
            ids = tuple(tuple(item) for item in self.selection_identities)
            expected = (
                len(self.selection_lists)
                if self.selection_lists
                else (len(self.block_table) if self.block_table else len(self.q_lengths))
            )
            if (len(ids) != expected or any(
                len(item) != SELECTOR_IDENTITY_FIELDS
                or not isinstance(item[0], str)
                or type(item[1]) is not int or item[1] < 0
                or type(item[2]) is not int or item[2] < 0
                or not isinstance(item[3], str)
                for item in ids
            )):
                raise ModelingError("attention_access_selector_identity_invalid")
            object.__setattr__(self, "selection_identities", ids)


@dataclass(frozen=True)
class AttentionSchedule:
    query_tile: int = DEFAULT_QUERY_TILE
    key_tile: int = DEFAULT_QUERY_TILE
    resident: bool = True
    page_bytes: float = 0.0
    index_bytes: float = 0.0

    def __post_init__(self):
        if self.query_tile < 1 or self.key_tile < 1:
            raise ModelingError("attention_schedule_tile_must_be_positive")


@dataclass(frozen=True)
class IndexAccessSpec:
    query_rows: int = 0
    prefix_tokens: int = 0
    private_tokens: tuple[int, ...] = ()
    row_bytes: float = 0.0
    layer: int = 0
    component: str = "index_k"
    cache_identity: str = ""
    prefix_key: str = ""
    dynamic_selection: bool = False
    selected_rows: int = 0
    index_bytes: float = 0.0
    scale_bytes: float = 0.0

    def __post_init__(self):
        if self.query_rows < 0 or self.prefix_tokens < 0:
            raise ModelingError("index_access_tokens_must_be_nonnegative")
        if any(value < 0 for value in self.private_tokens):
            raise ModelingError("index_access_private_tokens_must_be_nonnegative")
        if self.row_bytes <= 0.0:
            raise ModelingError("index_access_row_bytes_must_be_positive")


@dataclass(frozen=True)
class IndexSchedule:
    query_tile: int = DEFAULT_QUERY_TILE
    batch_tile: bool = True
    shared_key_scan: bool = True


@dataclass(frozen=True)
class TrafficPlan:
    logical_read_bytes: float
    hbm_read_bytes: float
    hbm_write_bytes: float
    l2_hit_bytes: float
    private_refill_bytes: float
    index_bytes: float
    scale_bytes: float
    working_set_bytes: float
    residency_basis: str
    cert_hbm_read_bytes: float | None = None

    def __post_init__(self):
        if self.cert_hbm_read_bytes is None:
            object.__setattr__(self, "cert_hbm_read_bytes", float(self.hbm_read_bytes))
        values = (self.logical_read_bytes, self.hbm_read_bytes,
                  self.hbm_write_bytes, self.l2_hit_bytes,
                  self.private_refill_bytes, self.index_bytes,
                  self.scale_bytes, self.working_set_bytes,
                  self.cert_hbm_read_bytes)
        if any(not math.isfinite(value) or value < 0.0
               for value in values):
            raise ModelingError("traffic_plan_must_be_finite_and_nonnegative")

    def to_dict(self) -> dict:
        return {
            "logical_read_bytes": float(self.logical_read_bytes),
            "hbm_read_bytes": float(self.hbm_read_bytes),
            "hbm_write_bytes": float(self.hbm_write_bytes),
            "l2_hit_bytes": float(self.l2_hit_bytes),
            "private_refill_bytes": float(self.private_refill_bytes),
            "index_bytes": float(self.index_bytes),
            "scale_bytes": float(self.scale_bytes),
            "working_set_bytes": float(self.working_set_bytes),
            "residency_basis": self.residency_basis,
            "cert_hbm_read_bytes": float(self.cert_hbm_read_bytes),
        }


def _hierarchy(value) -> MemoryHierarchySpec:
    if not isinstance(value, MemoryHierarchySpec):
        raise ModelingError("traffic_planner_requires_memory_hierarchy")
    return value


def _default_row_bytes(access: AttentionAccessSpec) -> float:
    key_bytes = float(access.key_bytes or 0.0)
    value_bytes = float(access.value_bytes or 0.0)
    if access.representation == "absorbed_mla":
        return float(access.key_dim * key_bytes + access.value_dim * value_bytes)
    if access.representation == "gqa":
        return float(access.kv_heads * (access.key_dim * key_bytes
                                        + access.value_dim * value_bytes))
    return 0.0


def _causal_pairs(q_len: int, context: int, window: int, noncausal: bool,
                  topk: int) -> float:
    if q_len <= 0:
        return 0.0
    if noncausal:
        horizon = context + q_len
        if window > 0:
            # Upstream dsa_v41.py:1523,1684: trailing context window + whole current draft block.
            horizon = min(horizon, window + q_len)
        if topk > 0:
            horizon = min(horizon, topk)
        return float(q_len * horizon)
    cap: int | None = None
    if window > 0:
        cap = window
    if topk > 0:
        cap = topk if cap is None else min(cap, topk)
    if cap is None:
        return float(q_len * (2 * context + q_len + 1) // 2)
    ramp = min(q_len, max(0, cap - context))
    total = ramp * (2 * context + ramp + 1) // 2 + (q_len - ramp) * cap
    return float(total)


def _seq_max_visible_rows(q_len: int, context: int, window: int, noncausal: bool) -> int:
    """Maximum visible KV rows for any single query in one sequence."""
    if q_len <= 0:
        return 0
    horizon = context + q_len
    if window <= 0:
        return horizon
    return min(horizon, window + q_len) if noncausal else min(horizon, window)


def _query_tile_ranges(
    q_len: int, context: int, window: int, noncausal: bool, query_tile: int,
) -> tuple[tuple[int, int], ...]:
    """Return visible logical KV intervals ``[lo, hi)`` per query tile."""
    if q_len <= 0:
        return ()
    kv_len = context + q_len
    ranges: list[tuple[int, int]] = []
    for tile_start in range(0, q_len, query_tile):
        tile_end = min(q_len, tile_start + query_tile)
        if noncausal:
            lo = max(0, kv_len - (window + q_len)) if window > 0 else 0
            hi = kv_len
        else:
            hi = context + tile_end
            lo = max(0, context + tile_start + 1 - window) if window > 0 else 0
        ranges.append((lo, hi))
    return tuple(ranges)


def _map_block_table_range(
    lo: int, hi: int, blocks: tuple[int, ...], block_size: int, row_bytes_int: int,
) -> tuple[AddressRun, ...]:
    """Map logical KV interval ``[lo, hi)`` through ``blocks`` into physical runs."""
    if hi <= lo:
        return ()
    n_blocks_needed = math.ceil(hi / block_size)
    if len(blocks) < n_blocks_needed:
        raise ModelingError("attention_access_block_table_coverage_invalid")
    runs: list[AddressRun] = []
    pos = lo
    while pos < hi:
        blk_idx, blk_off = divmod(pos, block_size)
        take = min(hi - pos, block_size - blk_off)
        phys_blk = blocks[blk_idx]
        runs.append(AddressRun(
            (phys_blk * block_size + blk_off) * row_bytes_int,
            take, row_bytes_int, row_bytes_int,
        ))
        pos += take
    return tuple(runs)


def _min_rows_sector_bytes(rows: int, row_bytes_int: int, sector_bytes: int) -> int:
    """Minimum physical sector bytes spanned by ``rows`` distinct rows."""
    if rows <= 0 or row_bytes_int <= 0:
        return 0
    return math.ceil((rows * row_bytes_int) / sector_bytes) * sector_bytes


def _split_union_sector_bytes(
    entries: Sequence[tuple[tuple[str, int, int, str], AddressRunPlan]],
    *,
    sector_bytes: int = DEFAULT_SECTOR_BYTES,
) -> tuple[int, int]:
    """Return ``(proven_union_bytes, unproven_sum_bytes)`` by physical identity."""
    if sector_bytes < 1:
        raise ModelingError("attention_access_selector_identity_invalid")
    grouped: dict[tuple[str, int, int, str], list[AddressRun]] = {}
    unproven_total = 0
    for identity, plan in entries:
        alloc, ver, rank, lifetime = identity
        if not plan.runs:
            continue
        if not alloc:
            unproven_total += AddressRunPlan(plan.runs, sector_bytes=sector_bytes).sector_coverage().measure_bytes()
            continue
        grouped.setdefault((alloc, int(ver), int(rank), lifetime), []).extend(plan.runs)
    proven_total = sum(
        AddressRunPlan(tuple(runs), sector_bytes=sector_bytes).sector_coverage().measure_bytes()
        for runs in grouped.values()
        if runs
    )
    return proven_total, unproven_total


def union_selected_sector_bytes(
    entries: Sequence[tuple[tuple[str, int, int, str], AddressRunPlan]],
    *,
    sector_bytes: int = DEFAULT_SECTOR_BYTES,
) -> int:
    """Union physical sector bytes grouped by ``(alloc, ver, rank, lifetime)``.

    Entries with an empty ``alloc`` cannot prove backing identity and never
    alias across distinct entries.
    """
    proven_total, unproven_total = _split_union_sector_bytes(entries, sector_bytes=sector_bytes)
    return unproven_total + proven_total


def _selection_list_entries(
    access: AttentionAccessSpec, row_bytes_int: int,
) -> tuple[list[tuple[tuple[str, int, int, str], AddressRunPlan]], int, int, int]:
    """Build per-entry AddressRunPlans from explicit physical address lists."""
    default_id = (access.alloc_id, access.tensor_version, access.rank, access.lifetime)
    entries: list[tuple[tuple[str, int, int, str], AddressRunPlan]] = []
    total_rows = 0
    per_entry_sectors = 0
    max_unproven_cert = 0
    for idx, addrs in enumerate(access.selection_lists):
        ident = access.selection_identities[idx] if access.selection_identities else default_id
        runs: list[AddressRun] = []
        start = end = None
        for addr in addrs:
            if addr != end:
                if start is not None:
                    runs.append(AddressRun(start, (end - start) // row_bytes_int, row_bytes_int, row_bytes_int))
                start = addr
            end = addr + row_bytes_int
        if start is not None:
            runs.append(AddressRun(start, (end - start) // row_bytes_int, row_bytes_int, row_bytes_int))
        plan = AddressRunPlan(tuple(runs), sector_bytes=access.sector_bytes)
        entry_sec = plan.sector_coverage().measure_bytes() if runs else 0
        entries.append((ident, plan))
        total_rows += len(addrs)
        per_entry_sectors += entry_sec
        if not ident[0]:
            max_unproven_cert = max(max_unproven_cert, entry_sec)
    return entries, total_rows, per_entry_sectors, max_unproven_cert


def _block_table_visit_entries(
    access: AttentionAccessSpec, row_bytes_int: int, schedule: AttentionSchedule,
) -> tuple[list[tuple[tuple[str, int, int, str], AddressRunPlan]], int, int, int]:
    """Build per-query-tile AddressRunPlans after causal/window selection."""
    default_id = (access.alloc_id, access.tensor_version, access.rank, access.lifetime)
    entries: list[tuple[tuple[str, int, int, str], AddressRunPlan]] = []
    logical_rows = 0
    per_visit_sectors = 0
    max_unproven_cert = 0
    for idx, ((q, c), blocks) in enumerate(zip(zip(access.q_lengths, access.context_lengths), access.block_table)):
        ident = access.selection_identities[idx] if access.selection_identities else default_id
        tile_ranges = _query_tile_ranges(
            int(q), int(c), access.window, access.noncausal, schedule.query_tile,
        )
        if not tile_ranges:
            continue
        seq_runs: list[AddressRun] = []
        for lo, hi in tile_ranges:
            runs = _map_block_table_range(lo, hi, blocks, access.block_size, row_bytes_int)
            plan = AddressRunPlan(runs, sector_bytes=access.sector_bytes)
            visit_sec = plan.sector_coverage().measure_bytes() if runs else 0
            entries.append((ident, plan))
            logical_rows += hi - lo
            per_visit_sectors += visit_sec
            if runs and not ident[0]:
                seq_runs.extend(runs)
        if seq_runs and not ident[0]:
            seq_union = AddressRunPlan(tuple(seq_runs), sector_bytes=access.sector_bytes).sector_coverage().measure_bytes()
            max_unproven_cert = max(max_unproven_cert, seq_union)
    return entries, logical_rows, per_visit_sectors, max_unproven_cert


def _group_min_selected_sector_bytes(group: Sequence[tuple[object, int]]) -> int:
    """Provable minimum selected-sector union across sequences sharing one backing."""
    if not group:
        return 0
    if len(group) == 1:
        return group[0][1]
    n_items = len(group)
    prefix = [None] * n_items
    suffix = [None] * n_items
    cur = group[0][0]
    for i in range(1, n_items):
        prefix[i] = cur
        cur = cur.union(group[i][0])
    total_union = cur.measure_bytes()
    cur = group[-1][0]
    for i in range(n_items - 2, -1, -1):
        suffix[i] = cur
        cur = cur.union(group[i][0])
    forced_excl: list[int] = []
    for i, (cov, min_sec) in enumerate(group):
        if prefix[i] is None:
            other = suffix[i]
        elif suffix[i] is None:
            other = prefix[i]
        else:
            other = prefix[i].union(suffix[i])
        shared = cov.overlap_bytes(other)
        forced_excl.append(max(0, min_sec - shared))
    total_forced = sum(forced_excl)
    bound = max(
        (min_sec + (total_forced - forced_excl[i]) for i, (_, min_sec) in enumerate(group)),
        default=0,
    )
    return min(total_union, bound)


def _plan_block_table_unknown_topk(
    access: AttentionAccessSpec,
    schedule: AttentionSchedule,
    row_bytes: float,
    row_bytes_int: int,
) -> TrafficPlan:
    """Plan paged attention with unknown dynamic TopK (no explicit selection_lists)."""
    default_id = (access.alloc_id, access.tensor_version, access.rank, access.lifetime)
    cand_entries: list[tuple[tuple[str, int, int, str], AddressRunPlan]] = []
    grouped_candidates: dict[tuple[str, int, int, str], list[tuple[object, int]]] = {}
    max_unproven_cert = 0
    for idx, ((q, c), blocks) in enumerate(zip(zip(access.q_lengths, access.context_lengths), access.block_table)):
        ident = access.selection_identities[idx] if access.selection_identities else default_id
        q_i, c_i = int(q), int(c)
        tile_ranges = _query_tile_ranges(q_i, c_i, access.window, access.noncausal, schedule.query_tile)
        if not tile_ranges:
            continue
        seq_lo = min(lo for lo, _ in tile_ranges)
        seq_hi = max(hi for _, hi in tile_ranges)
        cand_runs = _map_block_table_range(seq_lo, seq_hi, blocks, access.block_size, row_bytes_int)
        cand_plan = AddressRunPlan(cand_runs, sector_bytes=access.sector_bytes)
        cand_cov = cand_plan.sector_coverage()
        cand_sec = cand_cov.measure_bytes() if cand_runs else 0
        cand_entries.append((ident, cand_plan))
        max_vis = _seq_max_visible_rows(q_i, c_i, access.window, access.noncausal)
        seq_min_rows = min(max_vis, access.topk)
        seq_min_sec = min(cand_sec, _min_rows_sector_bytes(seq_min_rows, row_bytes_int, access.sector_bytes))
        if ident[0]:
            key = (ident[0], int(ident[1]), int(ident[2]), ident[3])
            grouped_candidates.setdefault(key, []).append((cand_cov, seq_min_sec))
        else:
            max_unproven_cert = max(max_unproven_cert, seq_min_sec)
    pairs = math.fsum(
        _causal_pairs(int(q), int(c), access.window, access.noncausal, access.topk)
        for q, c in zip(access.q_lengths, access.context_lengths)
    )
    if access.selected_rows > 0:
        gather_rows = float(max(0, access.selected_rows))
    elif access.refill_rows_known or access.refill_rows > 0:
        gather_rows = float(max(0, access.refill_rows))
    else:
        gather_rows = pairs
    logical = gather_rows * row_bytes
    row_sector_bytes = max(row_bytes, float(_min_rows_sector_bytes(1, row_bytes_int, access.sector_bytes)))
    gather_sector_bytes = gather_rows * row_sector_bytes
    candidate_union_sec = union_selected_sector_bytes(cand_entries, sector_bytes=access.sector_bytes)
    proven_cert = sum(_group_min_selected_sector_bytes(group) for group in grouped_candidates.values())
    cert_sec = max(proven_cert, max_unproven_cert)
    if access.min_union_rows > 0:
        cert_sec = min(
            candidate_union_sec,
            _min_rows_sector_bytes(access.min_union_rows, row_bytes_int, access.sector_bytes),
        )
    gather_min_sec = _min_rows_sector_bytes(int(math.ceil(gather_rows)), row_bytes_int, access.sector_bytes)
    cert_hbm = min(float(cert_sec), float(gather_min_sec), gather_sector_bytes)
    working_set = min(float(candidate_union_sec), gather_sector_bytes)
    return TrafficPlan(
        logical_read_bytes=logical,
        hbm_read_bytes=gather_sector_bytes,
        hbm_write_bytes=0.0,
        l2_hit_bytes=0.0,
        private_refill_bytes=logical,
        index_bytes=float(schedule.index_bytes),
        scale_bytes=0.0,
        working_set_bytes=working_set,
        residency_basis="unknown_dynamic_topk_per_query_gather",
        cert_hbm_read_bytes=cert_hbm,
    )


def _unknown_sparse_min_union_rows(
    access: AttentionAccessSpec, unique_rows: int, logical_rows: float,
) -> int:
    """Minimum possible KV row union across unknown Top-K selections."""
    cap = min(max(0, unique_rows), max(0, int(math.ceil(logical_rows))))
    if cap <= 0:
        return 0
    if access.min_union_rows > 0:
        return min(cap, access.min_union_rows)
    default_id = (access.alloc_id, access.tensor_version, access.rank, access.lifetime)
    shared_prefix = max(0, int(access.prefix_tokens))
    proven_groups: dict[tuple[str, int, int, str], list[tuple[int, int]]] = {}
    max_unproven = 0
    for idx, (q, c) in enumerate(zip(access.q_lengths, access.context_lengths)):
        q_i, c_i = int(q), int(c)
        max_vis = _seq_max_visible_rows(q_i, c_i, access.window, access.noncausal)
        if max_vis <= 0:
            continue
        seq_min = min(max_vis, access.topk)
        ident = access.selection_identities[idx] if access.selection_identities else default_id
        if not ident[0]:
            max_unproven = max(max_unproven, seq_min)
            continue
        if shared_prefix > 0:
            kv_len = c_i + q_i
            if access.window > 0:
                vis_lo = (
                    max(0, kv_len - (access.window + q_i))
                    if access.noncausal
                    else max(0, kv_len - access.window)
                )
            else:
                vis_lo = 0
            prefix_vis = max(0, min(kv_len, shared_prefix) - vis_lo)
            forced_excl = max(0, seq_min - prefix_vis)
        else:
            forced_excl = seq_min
        key = (ident[0], int(ident[1]), int(ident[2]), ident[3])
        proven_groups.setdefault(key, []).append((seq_min, forced_excl))
    if not proven_groups:
        return min(cap, max_unproven)
    group_bounds = [
        (max(seq_min for seq_min, _ in grp), max(forced for _, forced in grp))
        for grp in proven_groups.values()
    ]
    total_forced = sum(forced for _, forced in group_bounds)
    proven_cert = max(
        (grp_max + (total_forced - forced) for grp_max, forced in group_bounds),
        default=0,
    )
    return min(cap, max(proven_cert, max_unproven))


def _plan_selector_traffic(
    access: AttentionAccessSpec,
    hierarchy: MemoryHierarchySpec,
    schedule: AttentionSchedule,
    row_bytes: float,
) -> TrafficPlan:
    """Plan attention KV traffic from real selection_lists or block_table."""
    row_bytes_int = max(1, int(round(row_bytes)))
    if not access.selection_lists and access.block_table and access.topk > 0:
        return _plan_block_table_unknown_topk(access, schedule, row_bytes, row_bytes_int)
    if access.selection_lists:
        entries, selector_rows, per_entry_sec, max_unproven_cert = _selection_list_entries(
            access, row_bytes_int,
        )
    else:
        entries, selector_rows, per_entry_sec, max_unproven_cert = _block_table_visit_entries(
            access, row_bytes_int, schedule,
        )
    proven_union_sec, unproven_total_sec = _split_union_sector_bytes(
        entries, sector_bytes=access.sector_bytes,
    )
    union_sec = proven_union_sec + unproven_total_sec
    logical = float(selector_rows) * row_bytes
    per_entry_bytes = float(per_entry_sec)
    working_set = float(union_sec)
    cert_union = float(max(proven_union_sec, max_unproven_cert))
    effective_l2 = hierarchy.effective_l2_bytes
    has_proven_alloc = proven_union_sec > 0
    if not has_proven_alloc and per_entry_sec > 0:
        hbm_kv = per_entry_bytes
        cert_hbm = float(max_unproven_cert)
        basis = "unproven_selector_backing_per_query_gather"
    elif not schedule.resident:
        hbm_kv = per_entry_bytes
        cert_hbm = cert_union
        basis = "nonresident_streaming_schedule"
    elif working_set <= effective_l2:
        hbm_kv = working_set
        cert_hbm = cert_union
        basis = "selector_sector_union_resident"
    else:
        retained = min(working_set, effective_l2)
        spill = max(0.0, 1.0 - retained / working_set) if working_set > 0.0 else 1.0
        hbm_kv = min(per_entry_bytes, working_set + max(0.0, per_entry_bytes - working_set) * spill)
        cert_hbm = cert_union
        basis = "selector_sector_union_spill"
    l2_hit = max(0.0, per_entry_bytes - hbm_kv)
    return TrafficPlan(
        logical_read_bytes=logical,
        hbm_read_bytes=hbm_kv,
        hbm_write_bytes=0.0,
        l2_hit_bytes=l2_hit,
        private_refill_bytes=logical,
        index_bytes=float(schedule.index_bytes),
        scale_bytes=0.0,
        working_set_bytes=working_set,
        residency_basis=basis,
        cert_hbm_read_bytes=cert_hbm,
    )


def plan_attention_traffic(access: AttentionAccessSpec,
                           hierarchy: MemoryHierarchySpec,
                           schedule: AttentionSchedule) -> TrafficPlan:
    """Plan unique KV HBM fills and private refills for one attention view."""
    hierarchy = _hierarchy(hierarchy)
    row_bytes = (
        float(access.row_bytes) if access.row_bytes is not None
        else _default_row_bytes(access)
    )
    if access.selection_lists or access.block_table:
        return _plan_selector_traffic(access, hierarchy, schedule, row_bytes)
    pairs = math.fsum(
        _causal_pairs(int(q), int(c), access.window, access.noncausal, access.topk)
        for q, c in zip(access.q_lengths, access.context_lengths))
    if access.unique_rows_known or access.unique_rows > 0:
        unique_rows = max(0, int(access.unique_rows))
    else:
        if access.window > 0:
            if access.noncausal:
                unique_rows = sum(
                    0 if int(q) <= 0 else min(int(c) + int(q), access.window + int(q))
                    for q, c in zip(access.q_lengths, access.context_lengths)
                )
            else:
                unique_rows = sum(
                    0 if int(q) <= 0 else min(int(c) + int(q), access.window + int(q) - 1)
                    for q, c in zip(access.q_lengths, access.context_lengths)
                )
        else:
            unique_rows = sum(
                0 if int(q) <= 0 else int(c) + int(q)
                for q, c in zip(access.q_lengths, access.context_lengths)
            )
    if access.selected_rows > 0:
        logical_rows = float(max(0, access.selected_rows))
    elif access.refill_rows_known or access.refill_rows > 0:
        logical_rows = float(max(0, access.refill_rows))
    else:
        logical_rows = pairs
    logical = logical_rows * row_bytes
    working_set = float(unique_rows) * row_bytes
    private_refill = logical
    effective_l2 = hierarchy.effective_l2_bytes
    # Scalar selected_rows_known=True without a real selector cannot prove
    # physical address, version, rank, lifetime, or residency.
    unknown_sparse = access.topk > 0
    if unknown_sparse:
        hbm_kv = logical
        cert_hbm = float(_unknown_sparse_min_union_rows(access, unique_rows, logical_rows)) * row_bytes
        basis = "unknown_dynamic_topk_per_query_gather"
    elif not schedule.resident:
        hbm_kv = logical
        cert_hbm = min(working_set, logical)
        basis = "nonresident_streaming_schedule"
    elif working_set <= effective_l2:
        hbm_kv = working_set
        cert_hbm = min(working_set, logical)
        basis = "dense_unique_working_set_resident"
    else:
        retained = min(working_set, effective_l2)
        spill = 1.0
        if working_set > 0.0:
            spill = max(0.0, 1.0 - retained / working_set)
        hbm_kv = min(logical, working_set + max(0.0, logical - working_set) * spill)
        cert_hbm = min(working_set, logical)
        basis = "capacity_spill_window"
    hbm_kv = min(hbm_kv, logical)
    l2_hit = max(0.0, private_refill - hbm_kv)
    return TrafficPlan(
        logical_read_bytes=logical,
        hbm_read_bytes=hbm_kv,
        hbm_write_bytes=0.0,
        l2_hit_bytes=l2_hit,
        private_refill_bytes=private_refill,
        index_bytes=float(schedule.index_bytes),
        scale_bytes=0.0,
        working_set_bytes=working_set,
        residency_basis=basis,
        cert_hbm_read_bytes=cert_hbm,
    )


def plan_index_key_traffic(access: IndexAccessSpec,
                           hierarchy: MemoryHierarchySpec,
                           schedule: IndexSchedule) -> TrafficPlan:
    """Plan shared dense prefix keys once and private per-query keys once."""
    hierarchy = _hierarchy(hierarchy)
    private = float(sum(max(0, int(value)) for value in access.private_tokens))
    queries = float(access.query_rows)
    prefix_active = float(access.prefix_tokens) if access.query_rows > 0 else 0.0
    logical_rows = float(access.prefix_tokens) * queries + private
    logical = logical_rows * access.row_bytes
    working_set = (prefix_active + private) * access.row_bytes
    if access.dynamic_selection:
        selected = float(access.selected_rows) if access.selected_rows > 0 else logical_rows
        hbm = selected * access.row_bytes
        if access.selected_rows > 0:
            working_set = min(working_set, hbm)
        basis = "unknown_dynamic_selection_per_query"
    elif schedule.batch_tile and schedule.shared_key_scan:
        hbm = working_set
        if working_set > hierarchy.effective_l2_bytes and working_set > 0.0:
            spill = max(0.0, 1.0 - hierarchy.effective_l2_bytes / working_set)
            hbm += max(0.0, logical - working_set) * spill
        basis = "shared_prefix_batch_tile_scan"
    else:
        hbm = logical
        basis = "per_query_index_scan"
    hbm = min(hbm, logical)
    return TrafficPlan(
        logical_read_bytes=logical,
        hbm_read_bytes=hbm,
        hbm_write_bytes=0.0,
        l2_hit_bytes=max(0.0, logical - hbm),
        private_refill_bytes=logical,
        index_bytes=float(access.index_bytes),
        scale_bytes=float(access.scale_bytes),
        working_set_bytes=working_set,
        residency_basis=basis,
    )


def require_machine_memory_hierarchy(
    machine, *, hierarchy: MemoryHierarchySpec | None = None,
) -> MemoryHierarchySpec:
    """Return explicit machine/caller memory hierarchy or fail closed."""
    if hierarchy is not None:
        if not isinstance(hierarchy, MemoryHierarchySpec) or hierarchy.l2_capacity_bytes < 0:
            raise ModelingError("machine_memory_hierarchy_missing")
        return hierarchy
    if machine is not None and getattr(machine, "dies", ()):
        die_hierarchy = getattr(
            machine.dies[0].physical_mechanisms, "memory_hierarchy", None
        )
        if isinstance(die_hierarchy, MemoryHierarchySpec) and die_hierarchy.l2_capacity_bytes >= 0:
            return die_hierarchy
    raise ModelingError("machine_memory_hierarchy_missing")
