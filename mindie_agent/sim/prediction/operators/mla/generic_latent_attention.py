# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite generic latent-attention programs and invocation batching.

[Role] Price dense latent decode through an online attention schedule,
  reconcile physical KV backing identity, multi-owner refills, shared L2
  residency, and lower-bound HBM certificates, and batch compatible latent
  attention requests into one invocation.
[Invariants] A private query owner retains Q and serially updates its online
  softmax state and FP32 accumulators over finite key tiles before final store.
  Physical KV backing sectors union strictly by ``(alloc, ver, rank, lifetime)``
  and never assume a single HBM fill across 2+ AIC head owners without proven
  shared L2 residency; certificate lower-bound KV HBM bytes satisfy
  ``0 <= cert_kv_hbm_read_bytes <= min(kv_unique_bytes, kv_hbm_read_bytes)``
  and ``kv_hbm_read_bytes <= kv_refill_bytes``.
  A batched invocation preserves each request's work, backing identity,
  residency, and dependencies.
[Timeouts & Locks] Finite scans of requests, owners and key tiles.
[Side-Effect Policy] Builds plans and rewrites caller-owned operators during
  batching. No I/O, locks or device work.
"""
from __future__ import annotations

from dataclasses import replace
import math as math
from typing import Mapping, Sequence

from mindie_agent.sim.catalog.attention_common import (
    _causal_pairs as _causal_pairs,
    _long_selected_pairs as _long_selected_pairs,
    active_dcp_degree as active_dcp_degree,
    min_positive as min_positive,
)
from mindie_agent.sim.catalog.cache import (
    completed_rows as completed_rows,
    index_row_bytes as index_row_bytes,
    packed_region_row_bytes as packed_region_row_bytes,
)
from mindie_agent.sim.catalog.cache_format import (
    CacheFormat as CacheFormat,
    cache_format as cache_format,
)
from mindie_agent.sim.catalog.context_parallel import (
    dsa_cp_token_ranges as dsa_cp_token_ranges,
    owned_positions as owned_positions,
    split_causal_pairs as split_causal_pairs,
    split_pcp_pairs as split_pcp_pairs,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from mindie_agent.sim.prediction.operators.sparse_indexer.batch_prefix_indexer import RECIPE_NAME as BATCH_INDEXER_RECIPE
from mindie_agent.sim.prediction.engine import Allocation
from mindie_agent.sim.prediction.memory_traffic import (
    SELECTOR_IDENTITY_FIELDS,
    TrafficPlan,
    union_selected_sector_bytes,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    DEFAULT_SECTOR_BYTES,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
)
from .generic_latent_attention_views import (
    BF16_OPERAND_FORMAT as BF16_OPERAND_FORMAT,
    CANDIDATE_BYTES as CANDIDATE_BYTES,
    DEFAULT_BLOCK_SIZE as DEFAULT_BLOCK_SIZE,
    EMPTY_INDEX_ROWS as EMPTY_INDEX_ROWS,
    FP32_BYTES as FP32_BYTES,
    INDEX_IDENTITY_COMPRESSION as INDEX_IDENTITY_COMPRESSION,
    INDEX_NO_ROWS as INDEX_NO_ROWS,
    INDEX_QUERY_TILE as INDEX_QUERY_TILE,
    INT32_BYTES as INT32_BYTES,
    MIN_INDEX_FACTOR as MIN_INDEX_FACTOR,
    MIN_LOG_TOPK as MIN_LOG_TOPK,
    PACKED_INDEX_ARITHMETIC_DTYPE as PACKED_INDEX_ARITHMETIC_DTYPE,
    UNQUANTIZED_INDEX_DTYPES as UNQUANTIZED_INDEX_DTYPES,
    _index_owner_rows as _index_owner_rows,
    attention_tensor_view as attention_tensor_view,
    attention_view_record as attention_view_record,
    dsa_cp_prefill_parts as dsa_cp_prefill_parts,
    index_arithmetic_dtype as index_arithmetic_dtype,
    index_cache_dtype as index_cache_dtype,
    index_cache_format as index_cache_format,
    index_cache_is_packed as index_cache_is_packed,
    index_key_window as index_key_window,
    index_operands_quantized as index_operands_quantized,
    kv_sweeps as kv_sweeps,
    owned_completed_rows as owned_completed_rows,
    owned_store_rows as owned_store_rows,
    selected_pairs as selected_pairs,
    semantic_index_selection as semantic_index_selection,
    sharded_index_visible_rows as sharded_index_visible_rows,
    sparse_over_parts as sparse_over_parts,
    stack_compressor_kind as stack_compressor_kind,
    unique_index_key_rows as unique_index_key_rows,
    view_causal_pairs as view_causal_pairs,
    visible_parts as visible_parts,
    window_cache_read as window_cache_read,
    window_tile_rows as window_tile_rows,
)
from mindie_agent.sim.prediction.mechanism import OperatorPlan, Work
from .mla_structure import declare_indexer as declare_indexer
from mindie_agent.sim.prediction.ownership import read_role, unit_group as unit_group
from mindie_agent.sim.prediction.program import (
    KernelProgram, ParallelProgram, PipelinePhase, PipelineTemplate,
    PipelineTemplateProgram, Stage,
)

KEY_TILE = 128
MIN_BATCH_MEMBERS = 2
_DEFAULT_QUERY_KEY_DIM = 576
_DEFAULT_LATENT_DIM = 512
_CUBE_HEAD_ALIGNMENT = 16
_MAX_PV_OPERAND_BYTES = 64 * 1024
_BF16_ELEMENT_BYTES = 2
_CUBE_FLOPS_PER_MAC = 2
_ONLINE_VECTOR_OPS_PER_ROW = 2
_FINALIZE_VECTOR_OPS_PER_ELEMENT = 2
_QK_VECTOR_OPS_PER_HEAD_PAIR = 4
_ONLINE_VECTOR_OPS_PER_HEAD_PAIR = 8
_PV_VECTOR_OPS_PER_HEAD_PAIR = 2
_UPDATE_VECTOR_OPS_PER_OUTPUT_ELEMENT = 4
_MIN_COHORT_TEMPLATE_ITEMS = 4
_MAX_FLAT_TEMPLATE_TILES = 48
_SINGLE_SHARED_L2_UNITS = 1
_DEFAULT_REUSE_STREAM = "main"
_DEFAULT_KV_RESIDENCY = "hbm_cold"
_L2_WARM_RESIDENCY = "l2_warm"
_PARTIAL_L2_WARM_RESIDENCY = "partial_l2_warm"
_ONCHIP_RESIDENCY = "onchip_resident"
_KV_ACCESS_DIRECTION = "read"
_KV_ACCESS_PIPE = "mte2_aic"
_VALID_KV_RESIDENCIES = frozenset({
    _DEFAULT_KV_RESIDENCY,
    _L2_WARM_RESIDENCY,
    _ONCHIP_RESIDENCY,
})
_UNPROVEN_SELECTOR_BASES = frozenset({
    "unproven_selector_backing_per_query_gather",
    "unproven_backing_per_owner_refill",
})
_BATCH_PER_SEQUENCE_SCHEDULE_KEYS = frozenset({
    "query_rows", "keys", "sequences", "q_bytes", "output_bytes",
    "kv_unique_bytes", "kv_logical_bytes", "kv_refill_bytes",
    "kv_hbm_read_bytes", "kv_l2_hit_bytes", "cert_kv_hbm_read_bytes",
    "residency_basis", "owners", "batch",
    "alloc_id", "kv_alloc_id", "kv_tensor_id",
    "tensor_version", "kv_version", "rank",
    "lifetime", "kv_lifetime",
    "selection_identities", "kv_identities",
    "selection_lists", "block_table",
    "kv_base_byte", "kv_base_bytes",
    "kv_residency", "initial_residency", "kv_residencies",
})
_BATCH_SCALAR_BACKING_KEYS = frozenset({
    "alloc_id", "kv_alloc_id", "kv_tensor_id",
    "tensor_version", "kv_version", "rank",
    "lifetime", "kv_lifetime",
    "kv_base_byte", "kv_residency", "initial_residency",
})


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _validate_identity(item: object) -> tuple[str, int, int, str]:
    if not isinstance(item, (tuple, list)) or len(item) != SELECTOR_IDENTITY_FIELDS:
        raise ModelingError("generic_latent_kv_identity_invalid")
    alloc, ver, rank, lifetime = item
    if (not isinstance(alloc, str)
            or not _is_nonneg_int(ver)
            or not _is_nonneg_int(rank)
            or not isinstance(lifetime, str)):
        raise ModelingError("generic_latent_kv_identity_invalid")
    return (alloc, ver, rank, lifetime)


def _validate_residency(value: object) -> str:
    if not isinstance(value, str) or value not in _VALID_KV_RESIDENCIES:
        raise ModelingError("generic_latent_kv_residency_invalid")
    return value


def _effective_l2_bytes(geometry) -> tuple[int, bool]:
    """Return ``(effective_l2_bytes, shared_l2_available)`` for ``geometry``."""
    if geometry is None:
        return 0, False
    buffer_units = dict(getattr(geometry, "buffer_units", {}) or {})
    l2_units = (
        int(buffer_units["l2"]) if "l2" in buffer_units else _SINGLE_SHARED_L2_UNITS
    )
    if l2_units != _SINGLE_SHARED_L2_UNITS:
        return 0, False
    admission = getattr(geometry, "admission_memory_view", None)
    if admission is not None and hasattr(geometry, "usable_l2_bytes"):
        eff = max(0, int(geometry.usable_l2_bytes()))
        return eff, eff > 0
    phys = getattr(geometry, "physical_mechanisms", None)
    hierarchy = getattr(phys, "memory_hierarchy", None) if phys is not None else None
    if hierarchy is not None and hasattr(hierarchy, "effective_l2_bytes"):
        eff = max(0, int(hierarchy.effective_l2_bytes))
        return eff, eff > 0
    raw_l2 = getattr(geometry, "raw_l2_bytes", 0)
    if raw_l2:
        eff = max(0, int(raw_l2))
        return eff, eff > 0
    buffers = dict(getattr(geometry, "buffers", {}) or {})
    if "l2" in buffers:
        eff = max(0, int(buffers["l2"]))
        return eff, eff > 0
    return 0, False


def _runtime_l2_bytes(
    runtime, schedule: Mapping[str, object] | None = None, *, die: int = 0,
) -> tuple[int, bool]:
    """Resolve optional shared L2 capacity during ``batch_ops``."""
    if schedule is not None and "effective_l2_bytes" in schedule:
        raw_eff = schedule["effective_l2_bytes"]
        if not _is_nonneg_int(raw_eff):
            raise ModelingError("generic_latent_effective_l2_invalid")
        return raw_eff, raw_eff > 0
    if runtime is None:
        return 0, False
    raw_eff = 0
    for attr in ("memory_hierarchy", "hierarchy"):
        hierarchy = getattr(runtime, attr, None)
        if hierarchy is not None and hasattr(hierarchy, "effective_l2_bytes"):
            raw_eff = max(0, int(hierarchy.effective_l2_bytes))
            break
    if not raw_eff:
        l2_raw = getattr(runtime, "l2_capacity_bytes", 0)
        if l2_raw:
            raw_eff = max(0, int(l2_raw))
    admission = getattr(runtime, "admission_memory_view", None)
    if admission is not None and admission.has_die(die):
        eff = max(0, int(admission.effective_l2_bytes(die)))
        if raw_eff > 0:
            eff = min(raw_eff, eff)
        return eff, eff > 0
    return raw_eff, raw_eff > 0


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
    periodic_runs: tuple,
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
        return SectorCoverage(intervals=ivs, _canonical=True) if ivs else SectorCoverage()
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
        reuse_key=ReuseKey(rank, alloc, ver, lifetime or _DEFAULT_REUSE_STREAM),
    )


def _admission_query(
    admission,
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
    res_cov = admission.resident_coverage_for(pattern, aligned_bytes=aligned_bytes)
    warm_cov = _intersect_sector_coverage(req_cov, res_cov)
    if not has_shared_l2:
        return warm_cov, 0, aligned_bytes
    hit, miss = admission.preview_access(pattern, aligned_bytes=aligned_bytes)
    return warm_cov, hit, miss


def _coverage_union_plan(
    cov: SectorCoverage,
    fallback_plans: Sequence[AddressRunPlan],
    sector_bytes: int,
) -> AddressRunPlan:
    """Build an ``AddressRunPlan`` spanning the exact sectors of ``cov``."""
    if not cov.periodic:
        runs = tuple(AddressRun(lo, 1, hi - lo, hi - lo) for lo, hi in cov.intervals)
        return AddressRunPlan(runs, sector_bytes=sector_bytes)
    return AddressRunPlan(
        tuple(run for plan in fallback_plans for run in plan.runs),
        sector_bytes=sector_bytes,
    )


def _group_first_miss_bytes(
    admission,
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
        adm_cov = SectorCoverage(intervals=residual_ivs, _canonical=True)
    adm_bytes = adm_cov.measure_bytes()
    if adm_bytes <= 0:
        return exp_bytes
    if admission is None or not has_shared_l2 or not admission.has_die(ident[2]):
        return exp_bytes + adm_bytes
    union_plan = _coverage_union_plan(
        adm_cov, tuple(plans[i] for i in adm_miss_idxs), sector_bytes,
    )
    pattern = _kv_access_pattern(ident, union_plan, adm_bytes)
    _, union_miss = admission.preview_access(pattern, aligned_bytes=adm_bytes)
    if exp_bytes > 0 and (adm_cov.periodic or exp_cov.periodic):
        return max(exp_bytes, union_miss)
    return exp_bytes + union_miss


def _default_backing_identity(
    raw: Mapping[str, object], op_meta: Mapping[str, object], default_rank: int,
) -> tuple[str, int, int, str]:
    alloc = raw.get("alloc_id", raw.get("kv_alloc_id", raw.get("kv_tensor_id", op_meta.get("kv_alloc_id", ""))))
    ver = raw.get("tensor_version", raw.get("kv_version", op_meta.get("kv_tensor_version", 0)))
    rank = raw.get("rank", default_rank)
    lifetime = raw.get("lifetime", raw.get("kv_lifetime", op_meta.get("kv_lifetime", "")))
    return _validate_identity((alloc, ver, rank, lifetime))


def _resolve_sequence_identities(
    raw: Mapping[str, object], op_meta: Mapping[str, object], count: int, default_rank: int,
) -> tuple[tuple[str, int, int, str], ...]:
    raw_ids = raw.get("selection_identities", raw.get("kv_identities"))
    if raw_ids is not None:
        ids = tuple(_validate_identity(item) for item in raw_ids)
        if len(ids) != count:
            raise ModelingError("generic_latent_kv_identity_invalid")
        return ids
    default_id = _default_backing_identity(raw, op_meta, default_rank)
    return (default_id,) * count


def _resolve_explicit_residencies(
    raw: Mapping[str, object],
    op_meta: Mapping[str, object],
    count: int,
) -> tuple[str | None, ...]:
    """Return explicit per-sequence residency declarations (``None`` defers to admission view)."""
    raw_list = raw.get("kv_residencies")
    if raw_list is not None:
        items = tuple(raw_list)
        if len(items) != count:
            raise ModelingError("generic_latent_kv_residency_invalid")
        return tuple(
            None if item is None else _validate_residency(item)
            for item in items
        )
    scalar = raw.get("kv_residency", raw.get("initial_residency", op_meta.get("initial_residency")))
    if scalar is not None:
        return (_validate_residency(scalar),) * count
    return (None,) * count


def _selection_list_plan(addrs: tuple[int, ...], kv_row: int, sector_bytes: int) -> AddressRunPlan:
    runs: list[AddressRun] = []
    start = end = None
    for addr in addrs:
        if not _is_nonneg_int(addr):
            raise ModelingError("generic_latent_selection_list_invalid")
        if addr != end:
            if start is not None:
                runs.append(AddressRun(start, (end - start) // kv_row, kv_row, kv_row))
            start = addr
        end = addr + kv_row
    if start is not None:
        runs.append(AddressRun(start, (end - start) // kv_row, kv_row, kv_row))
    return AddressRunPlan(tuple(runs), sector_bytes=sector_bytes)


def _block_table_plan(
    blocks: tuple[int, ...], keys: int, block_size: int, kv_row: int, sector_bytes: int,
) -> AddressRunPlan:
    if keys <= 0:
        return AddressRunPlan((), sector_bytes=sector_bytes)
    n_needed = math.ceil(keys / block_size)
    if len(blocks) < n_needed or any(not _is_nonneg_int(blk) for blk in blocks):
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
    return AddressRunPlan(tuple(runs), sector_bytes=sector_bytes)


def _build_sequence_plans(
    raw: Mapping[str, object],
    sequences: tuple[tuple[int, int], ...],
    kv_row: int,
    sector_bytes: int,
) -> tuple[tuple[AddressRunPlan, ...], tuple[int, ...]]:
    count = len(sequences)
    raw_lists = raw.get("selection_lists")
    if raw_lists is not None:
        lists = tuple(tuple(row) for row in raw_lists)
        if len(lists) != count:
            raise ModelingError("generic_latent_selection_list_invalid")
        plans = []
        logical_rows = []
        for (q, keys), addrs in zip(sequences, lists):
            if q <= 0 or (keys <= 0 and not addrs):
                plans.append(AddressRunPlan((), sector_bytes=sector_bytes))
                logical_rows.append(0)
                continue
            plans.append(_selection_list_plan(addrs, kv_row, sector_bytes))
            logical_rows.append(len(addrs))
        return tuple(plans), tuple(logical_rows)
    raw_table = raw.get("block_table")
    if raw_table is not None:
        table = tuple(tuple(row) for row in raw_table)
        block_size = raw.get("block_size", raw.get("page_size", 0))
        if len(table) != count or type(block_size) is not int or block_size < 1:
            raise ModelingError("generic_latent_block_table_invalid")
        plans = []
        logical_rows = []
        for (q, keys), blocks in zip(sequences, table):
            if q <= 0 or keys <= 0:
                plans.append(AddressRunPlan((), sector_bytes=sector_bytes))
                logical_rows.append(0)
                continue
            plans.append(_block_table_plan(blocks, keys, block_size, kv_row, sector_bytes))
            logical_rows.append(keys)
        return tuple(plans), tuple(logical_rows)
    raw_bases = raw.get("kv_base_bytes")
    if raw_bases is not None:
        bases = tuple(raw_bases)
        if len(bases) != count or any(not _is_nonneg_int(b) for b in bases):
            raise ModelingError("generic_latent_kv_base_invalid")
    else:
        scalar_base = raw.get("kv_base_byte", 0)
        if not _is_nonneg_int(scalar_base):
            raise ModelingError("generic_latent_kv_base_invalid")
        bases = (scalar_base,) * count
    plans = []
    logical_rows = []
    for (q, keys), base_byte in zip(sequences, bases):
        if q <= 0 or keys <= 0:
            plans.append(AddressRunPlan((), sector_bytes=sector_bytes))
            logical_rows.append(0)
            continue
        plans.append(AddressRunPlan(
            (AddressRun(base_byte, keys, kv_row, kv_row),),
            sector_bytes=sector_bytes,
        ))
        logical_rows.append(keys)
    return tuple(plans), tuple(logical_rows)


def _schedule(op, geometry=None):
    op_meta = dict(op.metadata)
    raw = op_meta.get("latent_attention_schedule")
    if not isinstance(raw, dict):
        raise ModelingError("generic_latent_schedule_metadata_required")
    heads = int(raw["heads"])
    qk_dim = int(raw.get("qk_dim", _DEFAULT_QUERY_KEY_DIM))
    latent_dim = int(raw.get("latent_dim", _DEFAULT_LATENT_DIM))
    dv = int(raw.get("dv", latent_dim))
    kv_row = int(raw["kv_row_bytes"])
    if min(heads, qk_dim, latent_dim, dv, kv_row) <= 0:
        raise ModelingError("generic_latent_schedule_geometry_invalid")
    sector_bytes = raw.get("sector_bytes", DEFAULT_SECTOR_BYTES)
    if type(sector_bytes) is not int or sector_bytes < 1:
        raise ModelingError("generic_latent_kv_identity_invalid")
    sequences = raw.get("sequences")
    if sequences is None:
        raw_lists = raw.get("selection_lists")
        if raw_lists is not None:
            q_default = int(raw.get("query_rows", 1))
            sequences = tuple((q_default, len(row)) for row in raw_lists)
        else:
            sequences = ((int(raw.get("query_rows", 1)), int(raw.get("keys", 0))),)
    sequences = tuple((int(q), int(keys)) for q, keys in sequences)
    if not sequences or any(q < 0 or keys < 0 for q, keys in sequences):
        raise ModelingError("generic_latent_schedule_sequence_invalid")
    geom_rank = getattr(geometry, "rank", None)
    default_rank = int(geom_rank) if geom_rank is not None else 0
    all_identities = _resolve_sequence_identities(raw, op_meta, len(sequences), default_rank)
    all_plans, all_logical_rows = _build_sequence_plans(raw, sequences, kv_row, sector_bytes)
    all_explicit_residencies = _resolve_explicit_residencies(raw, op_meta, len(sequences))
    active_indices = tuple(i for i, (q, _) in enumerate(sequences) if q > 0)
    if not active_indices:
        return None
    active = tuple(sequences[i] for i in active_indices)
    identities = tuple(all_identities[i] for i in active_indices)
    explicit_residencies = tuple(all_explicit_residencies[i] for i in active_indices)
    plans = tuple(all_plans[i] for i in active_indices)
    logical_rows = tuple(all_logical_rows[i] for i in active_indices)
    shared_l2_proven = bool(raw.get("resident", raw.get("shared_l2_resident", False)))
    return_lse = bool(raw.get("return_lse", False))
    return (
        heads, qk_dim, latent_dim, dv, kv_row, active, return_lse,
        identities, explicit_residencies, plans, logical_rows, sector_bytes, shared_l2_proven,
    )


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
    admission=None,
) -> dict:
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


def _tile_share(total_bytes: float, keys: int, start: int, count: int) -> float:
    """Conserve ``total_bytes`` exactly across key tiles without ULP drift."""
    if total_bytes <= 0 or keys <= 0 or count <= 0:
        return 0.0
    total_int = int(total_bytes)
    if total_bytes == total_int and total_int % keys == 0:
        return (total_int // keys) * count
    prev = total_bytes * (start / keys) if start > 0 else 0.0
    if start + count >= keys:
        return max(0.0, total_bytes - prev)
    return max(0.0, total_bytes * ((start + count) / keys) - prev)


def _bf16_subtile_wave(geometry):
    datapath = getattr(geometry, "datapath", None)
    waves = tuple(getattr(datapath, "subtile_wave", ()) or ()) if datapath is not None else ()
    for wave in waves:
        if getattr(wave, "native_mode", "") == "bf16":
            return wave
    return None


def _tile_cube_issued_flops(
    m_rows: int, count: int, qk_dim: int, latent_dim: int, wave=None,
) -> tuple[int, int]:
    """Issued BF16 Cube FLOPs for one QK + PV key tile using device subtile wave geometry."""
    if wave is not None:
        qk_m, qk_n, qk_k = wave.issued_shape(m_rows, count, qk_dim)
        pv_m, pv_n, pv_k = wave.issued_shape(m_rows, latent_dim, count)
        return _CUBE_FLOPS_PER_MAC * qk_m * qk_n * qk_k, _CUBE_FLOPS_PER_MAC * pv_m * pv_n * pv_k
    align = _CUBE_HEAD_ALIGNMENT
    m_al = ((m_rows + align - 1) // align) * align
    k_al = ((count + align - 1) // align) * align
    qk_k_al = ((qk_dim + align - 1) // align) * align
    pv_n_al = ((latent_dim + align - 1) // align) * align
    return (_CUBE_FLOPS_PER_MAC * m_al * k_al * qk_k_al,
            _CUBE_FLOPS_PER_MAC * m_al * pv_n_al * k_al)


def _alloc(context, core, cores, tag, heads, q, q_bytes, kv_tile, latent_dim, dv, qk_dim):
    m_rows = q * heads
    ham = ((m_rows + _CUBE_HEAD_ALIGNMENT - 1) // _CUBE_HEAD_ALIGNMENT) * _CUBE_HEAD_ALIGNMENT
    pv_keys = max(1, min(KEY_TILE, _MAX_PV_OPERAND_BYTES // max(1, latent_dim * _BF16_ELEMENT_BYTES)))
    pv_l0 = pv_keys * latent_dim * _BF16_ELEMENT_BYTES
    specs = (
        ("q_l1", "l1", q_bytes),
        ("kv_l1", "l1", kv_tile),
        ("acc_ub", "ub", m_rows * dv * FP32_BYTES + m_rows * KEY_TILE * FP32_BYTES),
        ("qk_l0a", "l0a", ham * min(KEY_TILE, max(1, qk_dim)) * _BF16_ELEMENT_BYTES),
        ("pv_l0b", "l0b", pv_l0),
        ("out_l0c", "l0c", ham * dv * FP32_BYTES),
    )
    items = []
    for label, pool, size in specs:
        if pool not in context.pool_names or size <= 0:
            continue
        p_units = max(1, int(context.pool_units.get(pool, cores)))
        items.append(Allocation(f"{label}_{tag}", context.pool_names[pool], size,
                                (core % p_units,)))
    return tuple(items)


def _item_stages(context, core, cores, tag, heads, qk_dim, latent_dim, dv,
                 q, keys, kv_row, q_bytes, out_bytes, *, after=(), wave=None,
                 kv_owner_read=None, kv_owner_hbm=None):
    read = read_role(context.resource_names)
    place = context.owned(core, cores, (read, "vector", "mte3", "cube"))
    if keys == 0:
        fin = f"zero_out{tag}"
        return [Stage(fin, context.bind(Work(
            resources={"hbm": out_bytes, "mte3": out_bytes})),
            after=after, placement=place)], fin
    kv_tile = min(KEY_TILE, keys) * kv_row
    alloc = _alloc(context, core, cores, tag, heads, q, q_bytes, kv_tile, latent_dim, dv, qk_dim)
    m_rows = q * heads
    owner_read = float(keys * kv_row) if kv_owner_read is None else float(kv_owner_read)
    owner_hbm = owner_read if kv_owner_hbm is None else float(kv_owner_hbm)

    def tile(index):
        start = index * KEY_TILE
        count = min(KEY_TILE, keys - start)
        tile_read = _tile_share(owner_read, keys, start, count)
        tile_hbm = _tile_share(owner_hbm, keys, start, count)
        load_resources = {read: tile_read} if tile_read > 0 else {}
        if tile_hbm > 0:
            load_resources["hbm"] = tile_hbm
        qk_i, pv_i = _tile_cube_issued_flops(m_rows, count, qk_dim, latent_dim, wave)
        return (
            Stage(f"key_load{tag}_{index}", context.bind(Work(
                resources=load_resources)), placement=place),
            Stage(f"qk{tag}_{index}", context.bind(Work(
                matrix={"bf16": qk_i},
                resources={"vector": _QK_VECTOR_OPS_PER_HEAD_PAIR * count * m_rows})),
                  after=(f"key_load{tag}_{index}",), placement=place),
            Stage(f"online{tag}_{index}", context.bind(Work(
                resources={"vector": _ONLINE_VECTOR_OPS_PER_HEAD_PAIR * count * m_rows
                           + _ONLINE_VECTOR_OPS_PER_ROW * m_rows})),
                  after=(f"qk{tag}_{index}",), placement=place),
            Stage(f"pv{tag}_{index}", context.bind(Work(
                matrix={"bf16": pv_i},
                resources={"vector": _PV_VECTOR_OPS_PER_HEAD_PAIR * count * m_rows})),
                  after=(f"online{tag}_{index}",), placement=place),
            Stage(f"update{tag}_{index}", context.bind(Work(
                resources={"vector": _UPDATE_VECTOR_OPS_PER_OUTPUT_ELEMENT * m_rows * dv})),
                  after=(f"pv{tag}_{index}",), placement=place),
        )

    stages = [Stage(f"alloc{tag}", acquire=alloc, after=after, placement=place),
              Stage(f"q_load{tag}", context.bind(Work(
                  resources={"hbm": q_bytes, read: q_bytes})),
                    after=(f"alloc{tag}",), placement=place)]
    previous = f"q_load{tag}"
    for index in range((keys + KEY_TILE - 1) // KEY_TILE):
        for stage in tile(index):
            # The rolling KV slot may not be overwritten before the preceding
            # update consumed it; each tile's four stages stay causal.
            stages.append(replace(stage, after=(previous,)))
            previous = stage.name
    fin = f"finalize{tag}"
    stages.append(Stage(fin, context.bind(Work(
        resources={"vector": _FINALIZE_VECTOR_OPS_PER_ELEMENT * m_rows * dv,
                   "hbm": out_bytes, "mte3": out_bytes})),
        after=(previous,), placement=place, free=alloc))
    return stages, fin


def _max_heads_per_owner(heads, q, keys, qk_dim, latent_dim, dv, kv_row, geometry):
    buffers = dict(getattr(geometry, "buffers", {}) or {})
    alignment = _CUBE_HEAD_ALIGNMENT

    def cap(pool):
        if pool not in buffers:
            return None
        return int(buffers[pool])

    limit = heads
    ub_cap = cap("ub")
    if ub_cap is not None:
        ub_per_head = q * (dv + KEY_TILE) * FP32_BYTES
        limit = min(limit, max(1, ub_cap // max(1, ub_per_head)))
    l0c_cap = cap("l0c")
    if l0c_cap is not None:
        l0c_per_row = dv * FP32_BYTES
        max_rows = (l0c_cap // max(1, l0c_per_row) // alignment) * alignment
        if l0c_cap < alignment * l0c_per_row:
            max_rows = max(1, l0c_cap // max(1, l0c_per_row))
        limit = min(limit, max(1, max_rows // max(1, q)))
    l0a_cap = cap("l0a")
    if l0a_cap is not None:
        qk_panel = min(KEY_TILE, max(1, qk_dim)) * _BF16_ELEMENT_BYTES
        max_rows = (l0a_cap // max(1, qk_panel) // alignment) * alignment
        if l0a_cap < alignment * qk_panel:
            max_rows = max(1, l0a_cap // max(1, qk_panel))
        limit = min(limit, max(1, max_rows // max(1, q)))
    l1_cap = cap("l1")
    kv_tile = min(KEY_TILE, keys) * kv_row
    if l1_cap is not None and l1_cap > kv_tile:
        limit = min(limit, max(1, (l1_cap - kv_tile) // max(1, q * qk_dim * _BF16_ELEMENT_BYTES)))
    if limit >= heads:
        return heads
    return (max(alignment, (limit // alignment) * alignment)
            if limit >= alignment else max(1, limit))


def _split_disjoint_cohorts(core_ids, context, cores, roles, pool_specs):
    """Split a core cohort if any two cores share a physical pipe or buffer pool unit."""
    if len(core_ids) <= 1:
        return (tuple(core_ids),)
    per_core = [context.owned(c, cores, roles) for c in core_ids]
    for r in {name for mapping in per_core for name in mapping}:
        seen = set()
        for mapping in per_core:
            units = mapping.get(r, ())
            if seen.intersection(units):
                return tuple((c,) for c in core_ids)
            seen.update(units)
    for pool in pool_specs:
        if pool not in context.pool_names:
            continue
        p_units = max(1, int(context.pool_units.get(pool, cores)))
        mapped = [c % p_units for c in core_ids]
        if len(set(mapped)) != len(mapped):
            return tuple((c,) for c in core_ids)
    return (tuple(core_ids),)


def _widen_stage_for_cohort(stage, sub_cores, context, cores, roles, pool_units_by_phys):
    """Widen one single-core stage symmetrically across disjoint ``sub_cores``."""
    k = len(sub_cores)
    if k <= 1:
        return stage
    per_core = [context.owned(c, cores, roles) for c in sub_cores]
    placement = {}
    cohort_members = {}
    for res, single_units in stage.placement.items():
        members = tuple(mapping.get(res, single_units) for mapping in per_core)
        placement[res] = tuple(dict.fromkeys(u for grp in members for u in grp))
        cohort_members[res] = members

    def _widen_allocs(allocs):
        if not allocs:
            return ()
        out = []
        for a in allocs:
            p_units = pool_units_by_phys[a.pool]
            out.append(replace(a, units=tuple(c % p_units for c in sub_cores)))
        return tuple(out)

    return replace(
        stage,
        work={r: v * k for r, v in stage.work.items()},
        caps={r: v * k for r, v in stage.caps.items()},
        deliveries=tuple((r, v * k) for r, v in stage.deliveries),
        placement=placement,
        acquire=_widen_allocs(stage.acquire),
        free=_widen_allocs(stage.free),
        cohort_size=k,
        cohort_widened=tuple(placement),
        cohort_members=cohort_members,
    )


def _template_item_stages(context, core, cores, heads, qk_dim, latent_dim, dv,
                          q, keys, kv_row, q_bytes, out_bytes, *, wave=None,
                          kv_owner_read=None, kv_owner_hbm=None):
    """Single-item stage tuple with uniform terminal stage name ``done`` for periodic templates."""
    stages, fin = _item_stages(
        context, core, cores, 0, heads, qk_dim, latent_dim, dv,
        q, keys, kv_row, q_bytes, out_bytes, after=(), wave=wave,
        kv_owner_read=kv_owner_read, kv_owner_hbm=kv_owner_hbm,
    )
    if fin != "done":
        stages[-1] = replace(stages[-1], name="done")
    stages[0] = replace(stages[0], previous=("done",))
    return tuple(stages)


def build(op, geometry):
    """[Cohesive-Pipeline] Lower dense generic latent attention geometry, work, and L2/HBM residency in one pass."""
    parsed = _schedule(op, geometry)
    if parsed is None:
        return OperatorPlan(Work(), lambda context: KernelProgram(()),
                            metadata={"generic_latent_attention": {"idle": 1}})
    (
        heads, qk_dim, latent_dim, dv, kv_row, sequences, return_lse,
        identities, explicit_residencies, plans, logical_rows, sector_bytes, shared_l2_proven,
    ) = parsed
    declared_roles = set(getattr(geometry, "resource_units", ()) or ()) or {"mte2"}
    read = read_role(declared_roles)
    wave = _bf16_subtile_wave(geometry)
    lse_row_bytes = FP32_BYTES if return_lse else 0
    total = Work()
    logical = issued = 0
    total_q = total_out = 0
    vector_ops_per_pair = (_QK_VECTOR_OPS_PER_HEAD_PAIR + _ONLINE_VECTOR_OPS_PER_HEAD_PAIR
                           + _PV_VECTOR_OPS_PER_HEAD_PAIR)

    head_step_cache: dict[tuple[int, int], int] = {}
    seq_head_slices: list[tuple[int, ...]] = []
    head_owners_per_seq: list[int] = []
    for q, keys in sequences:
        if keys == 0:
            seq_head_slices.append((heads,))
            head_owners_per_seq.append(1)
            continue
        head_step = head_step_cache.get((q, keys))
        if head_step is None:
            head_step = _max_heads_per_owner(
                heads, q, keys, qk_dim, latent_dim, dv, kv_row, geometry,
            )
            head_step_cache[(q, keys)] = head_step
        slices = tuple(min(head_step, heads - h_start) for h_start in range(0, heads, head_step))
        seq_head_slices.append(slices)
        head_owners_per_seq.append(len(slices))

    effective_l2, has_shared_l2 = _effective_l2_bytes(geometry)
    kv_plan = _reconcile_latent_kv(
        head_owners_per_seq=tuple(head_owners_per_seq),
        identities=identities,
        explicit_residencies=explicit_residencies,
        plans=plans,
        logical_rows_per_seq=logical_rows,
        kv_row=kv_row,
        sector_bytes=sector_bytes,
        effective_l2=effective_l2,
        has_shared_l2=has_shared_l2,
        shared_l2_proven=shared_l2_proven,
        admission=getattr(geometry, "admission_memory_view", None),
    )
    owner_items = []
    item_counts: dict[tuple[int, int, int, float, float], int] = {}
    for seq_idx, (q, keys) in enumerate(sequences):
        owner_read = float(kv_plan["owner_reads"][seq_idx])
        owner_hbm = float(kv_plan["owner_hbms"][seq_idx])
        for h_cur in seq_head_slices[seq_idx]:
            item = (q, keys, h_cur, owner_read, owner_hbm)
            owner_items.append(item)
            item_counts[item] = item_counts.get(item, 0) + 1

    for (q, keys, h_cur, owner_read, owner_hbm), mult in item_counts.items():
        if keys == 0:
            out_bytes = q * h_cur * (latent_dim * _BF16_ELEMENT_BYTES + lse_row_bytes)
            total_out += out_bytes * mult
            w_zero = Work(resources={"hbm": out_bytes, "mte3": out_bytes})
            total += w_zero if mult == 1 else w_zero.scaled(mult)
            continue
        m_cur = q * h_cur
        q_bytes = m_cur * qk_dim * _BF16_ELEMENT_BYTES
        out_bytes = m_cur * (latent_dim * _BF16_ELEMENT_BYTES + lse_row_bytes)
        total_q += q_bytes * mult
        total_out += out_bytes * mult
        logical += _CUBE_FLOPS_PER_MAC * keys * m_cur * (qk_dim + latent_dim) * mult
        item_issued = sum(
            sum(_tile_cube_issued_flops(
                m_cur, min(KEY_TILE, keys - start), qk_dim, latent_dim, wave,
            ))
            for start in range(0, keys, KEY_TILE)
        )
        issued += item_issued * mult
        tiles = (keys + KEY_TILE - 1) // KEY_TILE
        vector = (vector_ops_per_pair * keys * m_cur
                  + _ONLINE_VECTOR_OPS_PER_ROW * m_cur * tiles
                  + _UPDATE_VECTOR_OPS_PER_OUTPUT_ELEMENT * m_cur * dv * tiles
                  + _FINALIZE_VECTOR_OPS_PER_ELEMENT * m_cur * dv)
        kv_res = {read: owner_read} if owner_read > 0 else {}
        if owner_hbm > 0:
            kv_res["hbm"] = owner_hbm
        item_work = (
            Work(resources={"hbm": q_bytes, read: q_bytes})
            + Work(resources=kv_res)
            + Work(matrix={"bf16": item_issued})
            + Work(resources={"vector": vector})
            + Work(resources={"hbm": out_bytes, "mte3": out_bytes})
        )
        total += item_work if mult == 1 else item_work.scaled(mult)

    def program(context):
        cores = max(1, int(context.core_count))
        active = min(cores, len(owner_items))
        per_core_items = [owner_items[core::cores] for core in range(active)]
        max_len = max((len(items) for items in per_core_items), default=0)
        max_tiles = max(((keys + KEY_TILE - 1) // KEY_TILE for _, keys, _, _, _ in item_counts), default=0)
        if max_len >= _MIN_COHORT_TEMPLATE_ITEMS and max_tiles <= _MAX_FLAT_TEMPLATE_TILES:
            roles = (read_role(context.resource_names), "vector", "mte3", "cube")
            pool_specs = ("l1", "ub", "l0a", "l0b", "l0c")
            pool_units_by_phys = {
                context.pool_names[p]: max(1, int(context.pool_units.get(p, cores)))
                for p in pool_specs if p in context.pool_names
            }
            cohorts = {}
            for core, items in enumerate(per_core_items):
                runs = []
                for item in items:
                    if runs and runs[-1][0] == item:
                        runs[-1][1] += 1
                    else:
                        runs.append([item, 1])
                key = tuple((item, cnt) for item, cnt in runs)
                cohorts.setdefault(key, []).append(core)
            progs = []
            for runs_key, core_group in cohorts.items():
                for sub_cores in _split_disjoint_cohorts(core_group, context, cores, roles, pool_specs):
                    c0 = sub_cores[0]
                    phases = []
                    for p_idx, ((q, keys, h_cur, owner_read, owner_hbm), run_len) in enumerate(runs_key):
                        base_stages = _template_item_stages(
                            context, c0, cores, h_cur, qk_dim, latent_dim, dv,
                            q, keys, kv_row, q * h_cur * qk_dim * _BF16_ELEMENT_BYTES,
                            q * h_cur * (latent_dim * _BF16_ELEMENT_BYTES + lse_row_bytes),
                            wave=wave, kv_owner_read=owner_read, kv_owner_hbm=owner_hbm,
                        )
                        widened = tuple(
                            _widen_stage_for_cohort(st, sub_cores, context, cores, roles, pool_units_by_phys)
                            for st in base_stages
                        )
                        phases.append(PipelinePhase(f"items{p_idx}", widened, run_len))
                    progs.append(PipelineTemplateProgram(PipelineTemplate(c0, 1, tuple(phases))))
            return KernelProgram((Stage("owners", program=ParallelProgram(tuple(progs))),))
        per_core = []
        for core in range(active):
            chain = []
            prev = ()
            for tag in range(core, len(owner_items), cores):
                q, keys, h_cur, owner_read, owner_hbm = owner_items[tag]
                stages, fin = _item_stages(
                    context, core, cores, tag, h_cur, qk_dim, latent_dim, dv,
                    q, keys, kv_row, q * h_cur * qk_dim * _BF16_ELEMENT_BYTES,
                    q * h_cur * (latent_dim * _BF16_ELEMENT_BYTES + lse_row_bytes),
                    after=prev, wave=wave, kv_owner_read=owner_read, kv_owner_hbm=owner_hbm,
                )
                chain.extend(stages)
                prev = (fin,)
            per_core.append(KernelProgram(tuple(chain)))
        return KernelProgram((Stage("owners", program=ParallelProgram(tuple(per_core))),))

    kv_traffic = TrafficPlan(
        logical_read_bytes=float(kv_plan["kv_logical_bytes"]),
        hbm_read_bytes=float(kv_plan["kv_hbm_read_bytes"]),
        hbm_write_bytes=0.0,
        l2_hit_bytes=float(kv_plan["kv_l2_hit_bytes"]),
        private_refill_bytes=float(kv_plan["kv_refill_bytes"]),
        index_bytes=0.0,
        scale_bytes=0.0,
        working_set_bytes=float(kv_plan["kv_unique_bytes"]),
        residency_basis=kv_plan["residency_basis"],
        cert_hbm_read_bytes=float(kv_plan["cert_kv_hbm_read_bytes"]),
    )
    realized_hbm_bytes = float(total.resources.get("hbm", 0.0))
    cert_hbm_bytes = float(total_q) + float(kv_plan["cert_kv_hbm_read_bytes"]) + float(total_out)
    return OperatorPlan(
        total, program,
        metadata={"generic_latent_attention": {
            "heads": heads, "batch": len(sequences), "sequences": sequences,
            "key_tile": KEY_TILE, "qk_dim": qk_dim, "latent_dim": latent_dim,
            "dv": dv, "kv_row_bytes": kv_row,
            "q_bytes": total_q,
            "kv_unique_bytes": kv_plan["kv_unique_bytes"],
            "kv_logical_bytes": kv_plan["kv_logical_bytes"],
            "kv_refill_bytes": kv_plan["kv_refill_bytes"],
            "kv_hbm_read_bytes": kv_plan["kv_hbm_read_bytes"],
            "kv_l2_hit_bytes": kv_plan["kv_l2_hit_bytes"],
            "cert_kv_hbm_read_bytes": kv_plan["cert_kv_hbm_read_bytes"],
            "cert_hbm_bytes": cert_hbm_bytes,
            "realized_hbm_bytes": realized_hbm_bytes,
            "head_owners_per_sequence": kv_plan["head_owners_per_sequence"],
            "total_head_owners": len(owner_items),
            "residency_basis": kv_plan["residency_basis"],
            "kv_identities": kv_plan["identities"],
            "kv_residencies": kv_plan["residencies"],
            "kv_traffic_plan": kv_traffic.to_dict(),
            "output_bytes": total_out, "logical_flops": logical,
            "issued_flops": issued,
            "return_lse": return_lse,
            "source_scope": "generic_one_query_owner_online_qk_softmax_pv",
        }},
    )


def _member_sequences(view, item: Mapping[str, object]) -> tuple[tuple[int, int], ...]:
    raw_seqs = item.get("sequences")
    if raw_seqs is not None:
        return tuple((int(q), int(k)) for q, k in raw_seqs)
    return ((int(view.q_len), int(item["keys"])),)


def _merge_batched_selectors(
    members, schedules, seq_counts: tuple[int, ...], schedule: dict,
) -> bool:
    has_sel = [s.get("selection_lists") is not None for s in schedules]
    has_blk = [s.get("block_table") is not None for s in schedules]
    if any(has_sel) and not all(has_sel):
        return False
    if any(has_blk) and not all(has_blk):
        return False
    if all(has_sel):
        schedule["selection_lists"] = tuple(
            tuple(row) for s in schedules for row in s["selection_lists"]
        )
    elif all(has_blk):
        schedule["block_table"] = tuple(
            tuple(row) for s in schedules for row in s["block_table"]
        )
    elif any("kv_base_bytes" in s or "kv_base_byte" in s for s in schedules):
        merged_bases = []
        for s, cnt in zip(schedules, seq_counts):
            if "kv_base_bytes" in s:
                merged_bases.extend(s["kv_base_bytes"])
            else:
                merged_bases.extend((s.get("kv_base_byte", 0),) * cnt)
        schedule["kv_base_bytes"] = tuple(merged_bases)
    merged_ids = []
    merged_res: list[str | None] = []
    any_explicit_res = False
    for op, s, cnt in zip(members, schedules, seq_counts):
        op_meta = dict(op.metadata)
        merged_ids.extend(_resolve_sequence_identities(s, op_meta, cnt, 0))
        explicit = _resolve_explicit_residencies(s, op_meta, cnt)
        if any(item is not None for item in explicit):
            any_explicit_res = True
        merged_res.extend(explicit)
    for key in _BATCH_SCALAR_BACKING_KEYS:
        schedule.pop(key, None)
    if any(ident[0] or ident[1] or ident[2] or ident[3] for ident in merged_ids):
        schedule["selection_identities"] = tuple(merged_ids)
    if any_explicit_res:
        schedule["kv_residencies"] = tuple(merged_res)
    else:
        schedule.pop("kv_residencies", None)
    return True


def batch_ops(ops, outputs, *, runtime, views, prefix):
    """[Cohesive-Pipeline] Aggregate same-DP dense decode requests into one structural invocation."""
    if runtime is None or len(outputs) < MIN_BATCH_MEMBERS or len(outputs) != len(views):
        return outputs
    if runtime.parallel.pcp != 1 and any(v.phase == "prefill" for v in views):
        return outputs
    policy = getattr(runtime, "attention_policy", None)
    if policy is not None:
        fused = (policy.get("fused_batch") if hasattr(policy, "get")
                 else getattr(policy, "fused_batch", None))
        if fused is False:
            return outputs
    if "attention" in runtime.kernels.get("families", {}):
        return outputs
    by_id = {op.op_id: op for op in ops}
    decode_pairs = [
        (v, by_id[out_id])
        for v, out_id in zip(views, outputs)
        if v.q_len == 1 and v.phase == "decode" and out_id in by_id
        and dict(by_id[out_id].metadata).get("program_kind") == "dense_latent_attention_generic"
        and not by_id[out_id].plan_required
        and by_id[out_id].recipe not in runtime.kernels.get("recipes", {})
    ]
    if len(decode_pairs) < MIN_BATCH_MEMBERS:
        return outputs
    decode_views = [v for v, _ in decode_pairs]
    members = [op for _, op in decode_pairs]
    ids = {op.op_id for op in members}
    schedules = [dict(op.metadata).get("latent_attention_schedule") for op in members]
    if any(item is None for item in schedules):
        return outputs
    common = [{key: value for key, value in item.items()
               if key not in _BATCH_PER_SEQUENCE_SCHEDULE_KEYS}
              for item in schedules]
    if any(item != common[0] for item in common[1:]):
        return outputs
    per_member_seqs = tuple(
        _member_sequences(v, item) for v, item in zip(decode_views, schedules)
    )
    seq_counts = tuple(len(seq_group) for seq_group in per_member_seqs)
    sequences = tuple(pair for seq_group in per_member_seqs for pair in seq_group)
    meta = dict(members[0].metadata)
    schedule = dict(meta["latent_attention_schedule"])
    if not _merge_batched_selectors(members, schedules, seq_counts, schedule):
        return outputs
    activation_bytes = dtype_bytes(members[0].dtype or "bf16")
    qk_width = int(schedule.get("qk_dim", _DEFAULT_QUERY_KEY_DIM))
    latent_width = int(schedule.get("latent_dim", _DEFAULT_LATENT_DIM))
    kv_row = int(schedule["kv_row_bytes"])
    sector_bytes = int(schedule.get("sector_bytes", DEFAULT_SECTOR_BYTES))
    lse_row_bytes = FP32_BYTES if bool(schedule.get("return_lse", False)) else 0
    identities = _resolve_sequence_identities(schedule, meta, len(sequences), 0)
    plans, logical_rows = _build_sequence_plans(schedule, sequences, kv_row, sector_bytes)
    explicit_residencies = _resolve_explicit_residencies(schedule, meta, len(sequences))
    default_die = identities[0][2] if identities else 0
    effective_l2, has_shared_l2 = _runtime_l2_bytes(runtime, schedule, die=default_die)
    shared_l2_proven = bool(schedule.get("resident", schedule.get("shared_l2_resident", False)))
    kv_plan = _reconcile_latent_kv(
        head_owners_per_seq=(1,) * len(sequences),
        identities=identities,
        explicit_residencies=explicit_residencies,
        plans=plans,
        logical_rows_per_seq=logical_rows,
        kv_row=kv_row,
        sector_bytes=sector_bytes,
        effective_l2=effective_l2,
        has_shared_l2=has_shared_l2,
        shared_l2_proven=shared_l2_proven,
        admission=getattr(runtime, "admission_memory_view", None),
    )
    q_total_bytes = sum(q * schedule["heads"] * qk_width * activation_bytes for q, _ in sequences)
    out_total_bytes = sum(
        q * schedule["heads"] * (latent_width * activation_bytes + lse_row_bytes)
        for q, _ in sequences
    )
    schedule.update({
        "sequences": sequences,
        "batch": len(sequences),
        "query_rows": sum(q for q, _ in sequences),
        "keys": max(keys for _, keys in sequences),
        "owners": len(sequences),
        "kv_unique_bytes": kv_plan["kv_unique_bytes"],
        "kv_logical_bytes": kv_plan["kv_logical_bytes"],
        "kv_refill_bytes": kv_plan["kv_refill_bytes"],
        "kv_hbm_read_bytes": kv_plan["kv_hbm_read_bytes"],
        "kv_l2_hit_bytes": kv_plan["kv_l2_hit_bytes"],
        "cert_kv_hbm_read_bytes": kv_plan["cert_kv_hbm_read_bytes"],
        "residency_basis": kv_plan["residency_basis"],
        "q_bytes": q_total_bytes,
        "output_bytes": out_total_bytes,
    })
    meta["latent_attention_schedule"] = schedule
    if "kv_residencies" in schedule:
        unique_res = set(schedule["kv_residencies"])
        if len(unique_res) == 1 and None not in unique_res:
            meta["initial_residency"] = next(iter(unique_res))
        else:
            meta.pop("initial_residency", None)
    else:
        meta.pop("initial_residency", None)
    if "attention_traffic_plan" in meta:
        meta["attention_traffic_plan"] = TrafficPlan(
            logical_read_bytes=float(kv_plan["kv_logical_bytes"]),
            hbm_read_bytes=float(kv_plan["kv_hbm_read_bytes"]),
            hbm_write_bytes=0.0,
            l2_hit_bytes=float(kv_plan["kv_l2_hit_bytes"]),
            private_refill_bytes=float(kv_plan["kv_refill_bytes"]),
            index_bytes=float(sum(
                dict(op.metadata).get("attention_traffic_plan", {}).get("index_bytes", 0.0)
                for op in members
            )),
            scale_bytes=float(sum(
                dict(op.metadata).get("attention_traffic_plan", {}).get("scale_bytes", 0.0)
                for op in members
            )),
            working_set_bytes=float(kv_plan["kv_unique_bytes"]),
            residency_basis=kv_plan["residency_basis"],
            cert_hbm_read_bytes=float(kv_plan["cert_kv_hbm_read_bytes"]),
        ).to_dict()
    view = dict(meta.get("attention_tensor_view", {}))
    if view:
        view["query_shape"] = (sum(q for q, _ in sequences), schedule["heads"],
                               qk_width)
        view["output_shape"] = (schedule["heads"], sum(q for q, _ in sequences),
                                latent_width)
        view["batch_count"] = len(sequences)
        meta["attention_tensor_view"] = view
    meta["latent_batch_boundary"] = "generic_single_invocation_private_query_owners"
    meta["latent_sequence_requests"] = tuple(v.request_id for v in decode_views)
    meta["latent_batch_members"] = tuple(op.recipe for op in members)
    non_kv_hbm = 0.0
    for op, item in zip(members, schedules):
        op_m = dict(op.metadata)
        tp = op_m.get("attention_traffic_plan")
        member_kv_hbm = (
            float(tp.get("hbm_read_bytes", 0.0)) if isinstance(tp, Mapping)
            else float(item.get("kv_hbm_read_bytes", item.get("kv_unique_bytes", 0.0)))
        )
        non_kv_hbm += max(0.0, float(op.hbm_bytes) - member_kv_hbm)
    batched_hbm = non_kv_hbm + float(kv_plan["kv_hbm_read_bytes"])
    shape = (len(sequences), schedule["heads"], qk_width)
    batched = replace(
        members[0], op_id=prefix + ".latent_attention_batch",
        recipe="latent_attention0",
        requests=tuple(dict.fromkeys(req for op in members for req in op.requests)),
        deps=tuple(dict.fromkeys(dep for op in members for dep in op.deps)),
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        flops=sum(op.flops for op in members), vector_ops=sum(op.vector_ops for op in members),
        hbm_bytes=batched_hbm,
        mte2_bytes=sum(op.mte2_bytes for op in members),
        mte3_bytes=sum(op.mte3_bytes for op in members), metadata=tuple(meta.items()))
    first = next(i for i, op in enumerate(ops) if op.op_id in ids)
    ops[:] = [op for op in ops if op.op_id not in ids]
    ops.insert(first, batched)
    new_outputs = []
    inserted = False
    for out_id in outputs:
        if out_id in ids:
            if not inserted:
                new_outputs.append(batched.op_id)
                inserted = True
        else:
            new_outputs.append(out_id)
    return new_outputs


def batch_general_mla_ops(ops, outputs, *, views, prefix, runtime, policy):
    """Combine compatible analytic MLA work in a non-eager invocation."""
    runtime_meta = dict(getattr(runtime, "metadata", ()) or ())
    raw_eager = bool(runtime_meta.get("raw_eager")
                     or runtime_meta.get("execution_policy", {}).get("raw_eager"))
    if len(outputs) < MIN_BATCH_MEMBERS or raw_eager:
        return outputs
    cfg_fam = runtime.kernels.get("families", {}) if runtime else {}
    cfg_rec = runtime.kernels.get("recipes", {}) if runtime else {}
    if "attention" in cfg_fam:
        return outputs
    by_id = {op.op_id: op for op in ops}
    members = [by_id[out_id] for out_id in outputs if out_id in by_id]
    if (len(members) != len(outputs)
            or any(op.plan_required or op.source_boundary or op.recipe in cfg_rec
                   for op in members)):
        return outputs
    # Dense schedules use batch_ops; sparse analytic work preserves every
    # query and its geometry below, including explicit indexed programs.
    first_phase = members[0].phase
    if any(op.phase != first_phase for op in members) or any(
            dict(op.metadata).get("program_kind") == "dense_latent_attention_generic"
            for op in members):
        return outputs
    ids = {op.op_id for op in members}
    reqs = tuple(dict.fromkeys(req for op in members for req in op.requests))
    deps = tuple(dict.fromkeys(dep for op in members for dep in op.deps))
    first_meta = dict(members[0].metadata)
    geometries = [dict(op.metadata).get("indexed_attention_geometry") for op in members]
    if all(geometries):
        geometry = dict(geometries[0])
        sequences = tuple(pair for item in geometries for pair in
                          item.get("sequences", ((item.get("query"), item.get("context")),)))
        geometry.pop("query", None)
        geometry.pop("context", None)
        geometry["sequences"] = sequences
        first_meta["indexed_attention_geometry"] = geometry
    for key in ("indexed_gather_rows", "dense_window_sweep_rows",
                "selection_index_read_bytes"):
        first_meta[key] = sum(dict(op.metadata).get(key, 0) for op in members)
    tensor = dict(first_meta.get("attention_tensor_view", {}))
    for key in ("query_shape", "query_rope_shape", "output_shape"):
        if key in tensor:
            axis = 1 if key == "output_shape" and tensor["kind"] == "dense_paged_latent" else 0
            shape = list(tensor[key])
            shape[axis] = sum(dict(op.metadata)["attention_tensor_view"][key][axis]
                              for op in members)
            tensor[key] = tuple(shape)
    if tensor:
        tensor["batch_count"] = len(members)
        first_meta["attention_tensor_view"] = tensor
    traffic = dict(first_meta.get("attention_traffic_plan", {}))
    if traffic:
        member_traffics = [dict(op.metadata).get("attention_traffic_plan", {}) for op in members]
        bases = tuple(str(tp.get("residency_basis", "")) for tp in member_traffics)
        for key in traffic:
            if key == "residency_basis":
                continue
            if key == "cert_hbm_read_bytes" and all(b in _UNPROVEN_SELECTOR_BASES for b in bases):
                traffic[key] = max(
                    float(tp.get(key, tp.get("hbm_read_bytes", 0.0)))
                    for tp in member_traffics
                )
            else:
                traffic[key] = sum(
                    float(tp.get(key, 0.0)) for tp in member_traffics
                )
        if "cert_hbm_read_bytes" in traffic and "hbm_read_bytes" in traffic:
            traffic["cert_hbm_read_bytes"] = min(
                float(traffic["cert_hbm_read_bytes"]),
                float(traffic["hbm_read_bytes"]),
            )
        if len(set(bases)) > 1:
            traffic["residency_basis"] = "mixed_batched_residency"
        first_meta["attention_traffic_plan"] = traffic
    first_meta["request_shapes"] = tuple((v.q_len, v.context) for v in views)
    first_meta["logical_pairs"] = sum(
        float(dict(op.metadata).get("logical_pairs", 0.0)) for op in members)
    first_meta["kv_sweeps"] = sum(
        int(dict(op.metadata).get("kv_sweeps", 0)) for op in members)
    first_shape = members[0].semantic_shape
    total_q = sum(int(op.semantic_shape[0]) for op in members)
    max_kv = max(int(op.semantic_shape[1]) for op in members)
    sem_shape = (total_q, max_kv, *first_shape[2:])
    loc_kv = sum(int(op.local_shape[1]) for op in members)
    loc_shape = (total_q, loc_kv, *members[0].local_shape[2:])
    batched = replace(
        members[0], op_id=prefix + ".latent_attention_batch",
        recipe="latent_attention0", requests=reqs, deps=deps,
        semantic_shape=sem_shape, local_shape=loc_shape,
        padded_shape=sem_shape, launch_shape=sem_shape,
        flops=sum(op.flops for op in members),
        vector_ops=sum(op.vector_ops for op in members),
        hbm_bytes=sum(op.hbm_bytes for op in members),
        mte2_bytes=sum(op.mte2_bytes for op in members),
        mte3_bytes=sum(op.mte3_bytes for op in members),
        metadata=tuple(first_meta.items()),
    )
    first_idx = next(i for i, op in enumerate(ops) if op.op_id in ids)
    ops[:] = [op for op in ops if op.op_id not in ids]
    ops.insert(first_idx, batched)
    return [batched.op_id]
