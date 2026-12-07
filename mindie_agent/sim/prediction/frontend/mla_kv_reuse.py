# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reconcile latent KV traffic from request identities and residency."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, TypedDict

from mindie_agent.sim.ir.leaf_specs import PagedAttentionParams
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.memory_traffic import (
    union_selected_sector_bytes,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
)
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
    from mindie_agent.sim.prediction.runtime.memory_physics import PeriodicSectorRun


def _intersect_sorted_intervals(
    left: tuple[tuple[int, int], ...],
    right: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Intersect two canonical sorted disjoint ``[lo, hi)`` interval sequences."""
    if not left or not right:
        return ()
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(left) and j < len(right):
        lo = max(left[i][0], right[j][0])
        hi = min(left[i][1], right[j][1])
        if hi > lo:
            out.append((lo, hi))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return tuple(out)


def _clip_periodic_runs(
    req_intervals: tuple[tuple[int, int], ...],
    periodic_runs: tuple[PeriodicSectorRun, ...],
) -> tuple[tuple[int, int], ...]:
    """Clip compact periodic resident runs to requested ``[lo, hi)`` byte intervals."""
    clipped: list[tuple[int, int]] = []
    for run in periodic_runs:
        sec, stride = run.sector_bytes, run.stride_bytes
        if run.rows <= 0 or run.row_bytes <= 0 or stride <= 0:
            continue
        for lo, hi in req_intervals:
            hi_limit = ((hi + sec - 1) // sec) * sec - 1
            if hi_limit < run.base_byte:
                continue
            k_hi = min(run.rows - 1, (hi_limit - run.base_byte) // stride)
            lo_sec = (lo // sec) * sec
            num_lo = lo_sec - run.row_bytes + 1 - run.base_byte
            k_lo = 0 if num_lo <= 0 else (num_lo + stride - 1) // stride
            for step in range(k_lo, k_hi + 1):
                addr = run.base_byte + step * stride
                c_lo = max(lo, (addr // sec) * sec)
                c_hi = min(hi, ((addr + run.row_bytes + sec - 1) // sec) * sec)
                if c_hi > c_lo:
                    clipped.append((c_lo, c_hi))
    return tuple(clipped)


def _intersect_sector_coverage(
    req_cov: SectorCoverage,
    res_cov: SectorCoverage,
) -> SectorCoverage:
    """Return exact sector coverage of ``req_cov`` already resident in ``res_cov``."""
    if req_cov.empty or res_cov.empty:
        return SectorCoverage()
    if not req_cov.periodic and not res_cov.periodic:
        ivs = _intersect_sorted_intervals(req_cov.intervals, res_cov.intervals)
        return SectorCoverage(intervals=ivs) if ivs else SectorCoverage()
    overlap = req_cov.overlap_bytes(res_cov)
    if overlap <= 0:
        return SectorCoverage()
    if overlap >= req_cov.measure_bytes():
        return req_cov
    warm_ivs = _intersect_sorted_intervals(req_cov.intervals, res_cov.intervals)
    per_ivs = _clip_periodic_runs(req_cov.intervals, res_cov.periodic)
    combined = (*warm_ivs, *per_ivs)
    return SectorCoverage(intervals=combined) if combined else SectorCoverage()


def _subtract_sorted_intervals(
    left: tuple[tuple[int, int], ...],
    right: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Subtract canonical sorted disjoint ``right`` intervals from ``left``."""
    if not left or not right:
        return left
    out: list[tuple[int, int]] = []
    j = 0
    for lo, hi in left:
        cur = lo
        while j < len(right) and right[j][1] <= cur:
            j += 1
        k = j
        while k < len(right) and right[k][0] < hi:
            if right[k][0] > cur:
                out.append((cur, right[k][0]))
            cur = max(cur, right[k][1])
            if cur >= hi:
                break
            k += 1
        if cur < hi:
            out.append((cur, hi))
    return tuple(out)


def _kv_access_pattern(
    ident: tuple[str, int, int, str],
    plan: AddressRunPlan,
    logical_bytes: int,
) -> MemoryAccessPattern:
    """Construct the canonical KV read ``MemoryAccessPattern`` for one backing identity."""
    alloc, ver, rank, lifetime = ident
    return MemoryAccessPattern(
        tensor_id=alloc,
        version=ver,
        die=rank,
        owner=0,
        direction=_KV_ACCESS_DIRECTION,
        pipe=_KV_ACCESS_PIPE,
        logical_bytes=max(0, int(logical_bytes)),
        runs=plan,
        reuse_key=Slot.of(ReuseKey(rank, alloc, ver, lifetime or _DEFAULT_REUSE_STREAM)),
    )


def _admission_query(
    admission: AdmissionMemoryView | None,
    ident: tuple[str, int, int, str],
    plan: AddressRunPlan,
    req_cov: SectorCoverage,
    logical_bytes: int,
    aligned_bytes: int,
    *,
    has_shared_l2: bool,
) -> tuple[SectorCoverage, int, int]:
    """Return ``(eligible_warm_cov, preview_hit, preview_miss)`` under one canonical pattern."""
    alloc, _ver, rank, _lifetime = ident
    if (
        not alloc
        or admission is None
        or req_cov.empty
        or aligned_bytes <= 0
        or not admission.has_die(rank)
    ):
        return SectorCoverage(), 0, max(0, aligned_bytes)
    pattern = _kv_access_pattern(ident, plan, logical_bytes)
    res_cov = admission.resident_coverage_for(pattern, aligned=Slot.of(aligned_bytes))
    warm_cov = _intersect_sector_coverage(req_cov, res_cov)
    if not has_shared_l2:
        return warm_cov, 0, aligned_bytes
    hit, miss = admission.preview_access(pattern, aligned=Slot.of(aligned_bytes))
    return warm_cov, hit, miss


def _coverage_union_plan(
    cov: SectorCoverage,
    fallback_plans: Sequence[AddressRunPlan],
    sector_bytes: int,
) -> AddressRunPlan:
    """Build an ``AddressRunPlan`` spanning the exact sectors of ``cov``."""
    if not cov.periodic:
        runs = tuple(AddressRun(lo, 1, hi - lo, hi - lo) for lo, hi in cov.intervals)
        return AddressRunPlan(runs, sector_bytes=Slot.of(sector_bytes))
    return AddressRunPlan(
        tuple(run for plan in fallback_plans for run in plan.runs),
        sector_bytes=Slot.of(sector_bytes),
    )


def _group_first_miss_bytes(
    admission: AdmissionMemoryView | None,
    ident: tuple[str, int, int, str],
    exp_cold_idxs: list[int],
    adm_miss_idxs: list[int],
    req_covs: tuple[SectorCoverage, ...],
    plans: tuple[AddressRunPlan, ...],
    seq_cold_bytes: list[int],
    sector_bytes: int,
    *,
    has_shared_l2: bool,
) -> int:
    """First-touch realized HBM miss bytes for one backing group when shared L2 reuse is proven."""
    exp_cov = SectorCoverage()
    for i in exp_cold_idxs:
        exp_cov = exp_cov.union(req_covs[i])
    exp_bytes = exp_cov.measure_bytes() if not exp_cov.empty else 0
    if not adm_miss_idxs:
        return exp_bytes
    if not exp_cold_idxs and len(adm_miss_idxs) == 1:
        return seq_cold_bytes[adm_miss_idxs[0]]
    adm_cov = SectorCoverage()
    for i in adm_miss_idxs:
        adm_cov = adm_cov.union(req_covs[i])
    if exp_bytes > 0 and not adm_cov.periodic and not exp_cov.periodic:
        residual_ivs = _subtract_sorted_intervals(adm_cov.intervals, exp_cov.intervals)
        if not residual_ivs:
            return exp_bytes
        adm_cov = SectorCoverage(intervals=residual_ivs)
    adm_bytes = adm_cov.measure_bytes()
    if adm_bytes <= 0:
        return exp_bytes
    if admission is None or not has_shared_l2 or not admission.has_die(ident[2]):
        return exp_bytes + adm_bytes
    union_plan = _coverage_union_plan(
        adm_cov, tuple(plans[i] for i in adm_miss_idxs), sector_bytes,
    )
    pattern = _kv_access_pattern(ident, union_plan, adm_bytes)
    _, union_miss = admission.preview_access(pattern, aligned=Slot.of(adm_bytes))
    if exp_bytes > 0 and (adm_cov.periodic or exp_cov.periodic):
        return max(exp_bytes, union_miss)
    return exp_bytes + union_miss


def _selection_list_plan(addrs: tuple[int, ...], kv_row: int, sector_bytes: int) -> AddressRunPlan:
    runs: list[AddressRun] = []
    start = end = None
    for addr in addrs:
        if not (type(addr) is int and addr >= 0):
            raise ModelingError("generic_latent_selection_list_invalid")
        if addr != end:
            if start is not None and end is not None:
                runs.append(AddressRun(start, (end - start) // kv_row, kv_row, kv_row))
            start = addr
        end = addr + kv_row
    if start is not None and end is not None:
        runs.append(AddressRun(start, (end - start) // kv_row, kv_row, kv_row))
    return AddressRunPlan(tuple(runs), sector_bytes=Slot.of(sector_bytes))


def _block_table_plan(
    blocks: tuple[int, ...], keys: int, block_size: int, kv_row: int, sector_bytes: int,
) -> AddressRunPlan:
    if keys <= 0:
        return AddressRunPlan((), sector_bytes=Slot.of(sector_bytes))
    n_needed = math.ceil(keys / block_size)
    if len(blocks) < n_needed or any(type(blk) is not int or blk < 0 for blk in blocks):
        raise ModelingError("generic_latent_block_table_invalid")
    runs: list[AddressRun] = []
    pos = 0
    while pos < keys:
        blk_idx, blk_off = divmod(pos, block_size)
        take = min(keys - pos, block_size - blk_off)
        phys_blk = blocks[blk_idx]
        runs.append(AddressRun(
            (phys_blk * block_size + blk_off) * kv_row, take, kv_row, kv_row,
        ))
        pos += take
    return AddressRunPlan(tuple(runs), sector_bytes=Slot.of(sector_bytes))


def _build_sequence_plans(
    paged: PagedAttentionParams,
    sequences: tuple[tuple[int, int], ...],
    kv_row: int,
    sector_bytes: int,
) -> tuple[tuple[AddressRunPlan, ...], tuple[int, ...]]:
    count = len(sequences)
    lists = paged.selection_lists
    if lists:
        if len(lists) != count:
            raise ModelingError("generic_latent_selection_list_invalid")
        plans = []
        logical_rows = []
        for (q, keys), addrs in zip(sequences, lists, strict=True):
            if q <= 0 or (keys <= 0 and not addrs):
                plans.append(AddressRunPlan((), sector_bytes=Slot.of(sector_bytes)))
                logical_rows.append(0)
                continue
            plans.append(_selection_list_plan(addrs, kv_row, sector_bytes))
            logical_rows.append(len(addrs))
        return tuple(plans), tuple(logical_rows)
    table = paged.block_table
    if table:
        block_size = paged.page_size
        if len(table) != count or type(block_size) is not int or block_size < 1:
            raise ModelingError("generic_latent_block_table_invalid")
        plans = []
        logical_rows = []
        for (q, keys), blocks in zip(sequences, table, strict=True):
            if q <= 0 or keys <= 0:
                plans.append(AddressRunPlan((), sector_bytes=Slot.of(sector_bytes)))
                logical_rows.append(0)
                continue
            plans.append(_block_table_plan(blocks, keys, block_size, kv_row, sector_bytes))
            logical_rows.append(keys)
        return tuple(plans), tuple(logical_rows)
    plans = []
    logical_rows = []
    for q, keys in sequences:
        if q <= 0 or keys <= 0:
            plans.append(AddressRunPlan((), sector_bytes=Slot.of(sector_bytes)))
            logical_rows.append(0)
            continue
        plans.append(AddressRunPlan(
            (AddressRun(0, keys, kv_row, kv_row),),
            sector_bytes=Slot.of(sector_bytes),
        ))
        logical_rows.append(keys)
    return tuple(plans), tuple(logical_rows)


class _LatentKvReconciliation(TypedDict):
    kv_unique_bytes: int
    kv_logical_bytes: int
    kv_refill_bytes: int
    kv_hbm_read_bytes: float
    kv_l2_hit_bytes: float
    cert_kv_hbm_read_bytes: float
    residency_basis: str
    owner_reads: tuple[int, ...]
    owner_hbms: tuple[float, ...]
    head_owners_per_sequence: tuple[int, ...]
    identities: tuple[tuple[str, int, int, str], ...]
    residencies: tuple[str, ...]


def _reconcile_latent_kv(
    *,
    head_owners_per_seq: tuple[int, ...],
    identities: tuple[tuple[str, int, int, str], ...],
    explicit_residencies: tuple[str | None, ...],
    plans: tuple[AddressRunPlan, ...],
    logical_rows_per_seq: tuple[int, ...],
    kv_row: int,
    sector_bytes: int,
    effective_l2: int,
    has_shared_l2: bool,
    shared_l2_proven: bool,
    admission: AdmissionMemoryView | None = None,
) -> _LatentKvReconciliation:
    """[Cohesive-Pipeline] Reconcile unique KV backing, multi-owner refills, realized HBM, and cert lower bound."""
    count = len(plans)
    req_covs = tuple(
        plan.sector_coverage() if plan.runs else SectorCoverage()
        for plan in plans
    )
    seq_sec = tuple(
        cov.measure_bytes() if not cov.empty else 0
        for cov in req_covs
    )
    seq_entries = [
        (identities[i], plans[i]) for i in range(count) if seq_sec[i] > 0
    ]
    kv_unique_bytes = (
        union_selected_sector_bytes(seq_entries, sector_bytes=sector_bytes)
        if seq_entries else 0
    )
    kv_logical_bytes = sum(
        head_owners_per_seq[i] * logical_rows_per_seq[i] * kv_row
        for i in range(count) if seq_sec[i] > 0
    )
    kv_refill_bytes = sum(
        head_owners_per_seq[i] * seq_sec[i]
        for i in range(count) if seq_sec[i] > 0
    )
    owner_reads = tuple(seq_sec[i] for i in range(count))
    owner_hbms: list[float] = [0.0] * count
    if kv_refill_bytes == 0:
        empty_res = tuple(
            res if res is not None else _DEFAULT_KV_RESIDENCY
            for res in explicit_residencies
        )
        return {
            "kv_unique_bytes": 0,
            "kv_logical_bytes": 0,
            "kv_refill_bytes": 0,
            "kv_hbm_read_bytes": 0.0,
            "kv_l2_hit_bytes": 0.0,
            "cert_kv_hbm_read_bytes": 0.0,
            "residency_basis": "empty_kv_schedule",
            "owner_reads": owner_reads,
            "owner_hbms": tuple(owner_hbms),
            "head_owners_per_sequence": head_owners_per_seq,
            "identities": identities,
            "residencies": empty_res,
        }

    seq_onchip_covs: list[SectorCoverage] = [SectorCoverage()] * count
    seq_warm_covs: list[SectorCoverage] = [SectorCoverage()] * count
    seq_onchip_bytes: list[int] = [0] * count
    seq_warm_bytes: list[int] = [0] * count
    seq_cold_bytes: list[int] = [0] * count
    seq_explicit_warm: list[bool] = [False] * count
    seq_from_admission: list[bool] = [False] * count
    resolved_residencies: list[str] = [_DEFAULT_KV_RESIDENCY] * count

    proven_groups: dict[tuple[str, int, int, str], list[int]] = {}
    unproven_indices: list[int] = []
    for i in range(count):
        exp_res = explicit_residencies[i]
        if seq_sec[i] <= 0:
            resolved_residencies[i] = exp_res if exp_res is not None else _DEFAULT_KV_RESIDENCY
            continue
        if not identities[i][0]:
            unproven_indices.append(i)
            resolved_residencies[i] = exp_res if exp_res is not None else _DEFAULT_KV_RESIDENCY
            seq_cold_bytes[i] = seq_sec[i]
            continue
        proven_groups.setdefault(identities[i], []).append(i)
        if exp_res == _ONCHIP_RESIDENCY:
            seq_onchip_covs[i] = req_covs[i]
            seq_onchip_bytes[i] = seq_sec[i]
            resolved_residencies[i] = _ONCHIP_RESIDENCY
        elif exp_res == _L2_WARM_RESIDENCY:
            seq_warm_covs[i] = req_covs[i]
            seq_warm_bytes[i] = seq_sec[i]
            seq_explicit_warm[i] = True
            resolved_residencies[i] = _L2_WARM_RESIDENCY
        elif exp_res == _DEFAULT_KV_RESIDENCY:
            seq_cold_bytes[i] = seq_sec[i]
            resolved_residencies[i] = _DEFAULT_KV_RESIDENCY
        else:
            warm_cov, hit_b, miss_b = _admission_query(
                admission, identities[i], plans[i], req_covs[i],
                logical_rows_per_seq[i] * kv_row, seq_sec[i],
                has_shared_l2=has_shared_l2,
            )
            seq_warm_covs[i] = warm_cov
            seq_warm_bytes[i] = hit_b
            seq_cold_bytes[i] = miss_b
            seq_from_admission[i] = (
                admission is not None and admission.has_die(identities[i][2])
            )
            if hit_b == 0:
                resolved_residencies[i] = _DEFAULT_KV_RESIDENCY
            elif miss_b == 0:
                resolved_residencies[i] = _L2_WARM_RESIDENCY
            else:
                resolved_residencies[i] = _PARTIAL_L2_WARM_RESIDENCY

    proven_onchip_unique = 0
    proven_l2_warm_unique = 0
    proven_cold_unique = 0
    proven_l2_warm_refill = 0
    proven_cold_refill = 0
    proven_onchip_refill = 0
    explicit_warm_unique = 0
    explicit_warm_refill = 0
    group_cold_info: dict[tuple[str, int, int, str], tuple[list[int], int, int]] = {}
    explicit_warm_indices: list[int] = []

    for ident, idxs in proven_groups.items():
        all_cov = SectorCoverage()
        onchip_cov = SectorCoverage()
        warm_union_cov = SectorCoverage()
        explicit_warm_cov = SectorCoverage()
        miss_idxs: list[int] = []
        exp_cold_idxs: list[int] = []
        adm_miss_idxs: list[int] = []
        g_miss_refill = 0
        for i in idxs:
            all_cov = all_cov.union(req_covs[i])
            if not seq_onchip_covs[i].empty:
                onchip_cov = onchip_cov.union(seq_onchip_covs[i])
                warm_union_cov = warm_union_cov.union(seq_onchip_covs[i])
            if not seq_warm_covs[i].empty:
                warm_union_cov = warm_union_cov.union(seq_warm_covs[i])
            if seq_explicit_warm[i]:
                explicit_warm_cov = explicit_warm_cov.union(req_covs[i])
                explicit_warm_indices.append(i)
                explicit_warm_refill += head_owners_per_seq[i] * seq_warm_bytes[i]
            if seq_onchip_bytes[i] > 0:
                proven_onchip_refill += head_owners_per_seq[i] * seq_onchip_bytes[i]
            if seq_warm_bytes[i] > 0:
                proven_l2_warm_refill += head_owners_per_seq[i] * seq_warm_bytes[i]
            if seq_cold_bytes[i] > 0:
                miss_idxs.append(i)
                if seq_from_admission[i]:
                    adm_miss_idxs.append(i)
                else:
                    exp_cold_idxs.append(i)
                g_miss_refill += head_owners_per_seq[i] * seq_cold_bytes[i]
        g_all = all_cov.measure_bytes()
        g_onchip = onchip_cov.measure_bytes()
        g_warm_union = warm_union_cov.measure_bytes()
        g_l2_warm = max(0, g_warm_union - g_onchip)
        g_cold = max(0, g_all - g_warm_union)
        g_first_miss = _group_first_miss_bytes(
            admission, ident, exp_cold_idxs, adm_miss_idxs,
            req_covs, plans, seq_cold_bytes, sector_bytes,
            has_shared_l2=has_shared_l2,
        )
        proven_onchip_unique += g_onchip
        proven_l2_warm_unique += g_l2_warm
        proven_cold_unique += g_cold
        proven_cold_refill += g_miss_refill
        explicit_warm_unique += explicit_warm_cov.measure_bytes() if not explicit_warm_cov.empty else 0
        group_cold_info[ident] = (miss_idxs, g_first_miss, g_miss_refill)

    warm_l2_fit = min(proven_l2_warm_unique, effective_l2) if has_shared_l2 else 0
    warm_l2_overflow = max(0, proven_l2_warm_unique - warm_l2_fit)
    proven_min_hbm = float(proven_cold_unique + warm_l2_overflow)

    # Realized HBM for explicitly declared l2_warm portions (admission-backed reads use preview_access).
    explicit_warm_fit = min(explicit_warm_unique, effective_l2) if has_shared_l2 else 0
    explicit_warm_overflow = max(0, explicit_warm_unique - explicit_warm_fit)
    if explicit_warm_refill <= 0:
        warm_realized_hbm = 0.0
    elif not has_shared_l2:
        warm_realized_hbm = float(explicit_warm_refill)
    elif proven_l2_warm_unique <= effective_l2:
        warm_realized_hbm = 0.0
    else:
        warm_spill = max(0.0, 1.0 - effective_l2 / proven_l2_warm_unique)
        warm_realized_hbm = max(
            float(explicit_warm_overflow),
            min(float(explicit_warm_refill), float(explicit_warm_refill) * warm_spill),
        )
    for i in explicit_warm_indices:
        if warm_realized_hbm <= 0.0:
            warm_hbm_i = 0.0
        elif warm_realized_hbm >= explicit_warm_refill:
            warm_hbm_i = float(seq_warm_bytes[i])
        else:
            warm_hbm_i = float(seq_warm_bytes[i]) * (warm_realized_hbm / explicit_warm_refill)
        owner_hbms[i] += warm_hbm_i

    # Realized HBM for proven cold and admission-missed portions (per backing group).
    active_l2_ws = proven_l2_warm_unique + proven_cold_unique
    cold_realized_hbm = 0.0
    cold_spill = (
        max(0.0, 1.0 - min(active_l2_ws, effective_l2) / active_l2_ws)
        if (has_shared_l2 and active_l2_ws > 0) else 1.0
    )
    for miss_idxs, g_first_miss, g_miss_refill in group_cold_info.values():
        if not miss_idxs or g_miss_refill <= 0:
            continue
        if not shared_l2_proven or not has_shared_l2:
            g_hbm = float(g_miss_refill)
        elif active_l2_ws <= effective_l2:
            g_hbm = float(min(g_miss_refill, g_first_miss))
        else:
            g_hbm = min(
                float(g_miss_refill),
                float(g_first_miss) + max(0.0, float(g_miss_refill - g_first_miss)) * cold_spill,
            )
        cold_realized_hbm += g_hbm
        for i in miss_idxs:
            if g_hbm <= 0.0:
                cold_hbm_i = 0.0
            elif g_hbm >= g_miss_refill:
                cold_hbm_i = float(seq_cold_bytes[i])
            else:
                cold_hbm_i = float(seq_cold_bytes[i]) * (g_hbm / g_miss_refill)
            owner_hbms[i] += cold_hbm_i

    # Unproven backing entries: never claim L2 reuse or warm hits across owners/sequences.
    unproven_realized_hbm = 0.0
    max_unproven_cold_seq = 0
    for i in unproven_indices:
        owner_hbms[i] = float(seq_sec[i])
        unproven_realized_hbm += float(head_owners_per_seq[i] * seq_sec[i])
        if resolved_residencies[i] == _DEFAULT_KV_RESIDENCY:
            max_unproven_cold_seq = max(max_unproven_cold_seq, seq_sec[i])

    kv_hbm_read_bytes = warm_realized_hbm + cold_realized_hbm + unproven_realized_hbm
    cert_kv_hbm_read_bytes = min(
        max(proven_min_hbm, float(max_unproven_cold_seq)),
        kv_hbm_read_bytes,
        float(kv_unique_bytes),
    )
    kv_l2_hit_bytes = max(0.0, float(kv_refill_bytes - proven_onchip_refill) - kv_hbm_read_bytes)

    if not proven_groups:
        basis = "unproven_backing_per_owner_refill"
    elif unproven_indices or (
        (proven_l2_warm_refill > 0 or proven_onchip_refill > 0) and proven_cold_refill > 0
    ):
        basis = "mixed_backing_residency_reconciled"
    elif proven_cold_refill == 0 and proven_l2_warm_refill == 0:
        basis = "proven_onchip_resident"
    elif proven_cold_refill == 0:
        basis = (
            "proven_l2_warm_resident" if warm_realized_hbm == 0.0
            else "proven_l2_warm_capacity_spill"
        )
    elif not shared_l2_proven or not has_shared_l2:
        basis = (
            "cold_single_owner_backing" if proven_cold_refill == proven_cold_unique
            else "cold_unproven_l2_per_owner_refill"
        )
    elif active_l2_ws <= effective_l2:
        basis = "shared_l2_sector_union_resident"
    else:
        basis = "shared_l2_sector_union_spill"

    return {
        "kv_unique_bytes": kv_unique_bytes,
        "kv_logical_bytes": kv_logical_bytes,
        "kv_refill_bytes": kv_refill_bytes,
        "kv_hbm_read_bytes": kv_hbm_read_bytes,
        "kv_l2_hit_bytes": kv_l2_hit_bytes,
        "cert_kv_hbm_read_bytes": cert_kv_hbm_read_bytes,
        "residency_basis": basis,
        "owner_reads": owner_reads,
        "owner_hbms": tuple(owner_hbms),
        "head_owners_per_sequence": head_owners_per_seq,
        "identities": identities,
        "residencies": tuple(resolved_residencies),
    }


_DEFAULT_REUSE_STREAM = "main"


_DEFAULT_KV_RESIDENCY = "hbm_cold"


_L2_WARM_RESIDENCY = "l2_warm"


_PARTIAL_L2_WARM_RESIDENCY = "partial_l2_warm"


_ONCHIP_RESIDENCY = "onchip_resident"


_KV_ACCESS_DIRECTION: Final = "read"


_KV_ACCESS_PIPE: Final = "mte2_aic"


_VALID_KV_RESIDENCIES = frozenset({
    _DEFAULT_KV_RESIDENCY,
    _L2_WARM_RESIDENCY,
    _ONCHIP_RESIDENCY,
})
