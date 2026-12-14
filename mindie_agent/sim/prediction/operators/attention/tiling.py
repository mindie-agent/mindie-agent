# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host split plans for ordinary grouped-query and multi-head FIA."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from math import ceil, isqrt, sqrt

from mindie_agent.sim.schema.common import ModelingError

COST_M_WEIGHT = 6
COST_M_GRANULARITY = 16
COST_S2_WEIGHT = 10
COST_S2_GRANULARITY = 64
FA_TOLERANCE_RATIO = 2
MIN_CORE_OFFSET_NUM = 1
MIN_CORE_OFFSET_DEN = 4
MIN_CORE_ROUND_NUM = 1
MIN_CORE_ROUND_DEN = 2
ARCH22_GQA_DECODE_MAX_S1 = 16
ARCH22_GQA_GROUP_STEP = 5
ARCH22_GQA_SINNER_TABLE = (8192, 4096, 2048)
ARCH22_GQA_M_BASE_THRESHOLDS = (
    (512, 512),
    (1024, 256),
    (2048, 128),
    (4096, 64),
)
ARCH22_GQA_M_BASE_FALLBACK = 32
ARCH22_ALIGN_ELEMS = 16
ARCH22_CV_RATIO = 2
ARCH22_WIDE_PANEL = 256
ARCH22_PFA_WIDE_DIM_THRESHOLD = 200
ARCH22_PFA_WIDE_SOUTER = 64
ARCH22_PFA_STD_SOUTER = 128
ARCH22_PFA_STD_SINNER = 256
ARCH22_PFA_WIDE_SINNER = 512
ARCH22_PFA_D512_SINNER = 256
ARCH22_PFA_UB_SOUTER_ROWS = 8
ARCH22_MIN_M_TILE = 16
ARCH22_MIN_S2_TILE = 64
ARCH22_L1_BYTES = 512 * 1024
ARCH22_L0C_BYTES = 128 * 1024
ARCH22_UB_BYTES = 192 * 1024
ARCH22_L1_K_SLOTS_D512 = 2
ARCH22_L1_K_SLOTS_STD = 1
ARCH22_UB_BUFFER_SLOTS = 2
ARCH22_FD_M_BASE = 8
ARCH22_ANTIQUANT_M_TILE = 16
ARCH22_ANTIQUANT_S2_128 = 512
ARCH22_ANTIQUANT_S2_256 = 256
ARCH22_ANTIQUANT_S2_512 = 128
ARCH22_FD_MIN_KV_TILES = 2
ARCH22_FD_BN_RATIO = 0.4
ARCH22_FAI_FD_MAX_CORES = 26
ARCH22_FAI_FD_S2_BLOCK = ARCH22_PFA_WIDE_SINNER
ARCH22_FAI_FD_Q_TILE = ARCH22_PFA_STD_SOUTER
ARCH22_FAI_FD_N_SPLIT_HELPER = ARCH22_CV_RATIO
ARCH22_FAI_FD_COST_M_WEIGHT = 10
ARCH22_FAI_FD_CORE_LAUNCH_COST = 36
ARCH22_FAI_FD_MIN_KV = 1024
ARCH22_FAI_FD_LONG_BN_RATIO = 0.8
ARCH22_SPARSE_MODE_ALL_MASK = 1
ARCH22_SPARSE_MODE_BAND = 4
ARCH22_INNER_PRECISE_LOW = 1
ARCH35_CV_RATIO = 2
ARCH35_SOUTER_64 = 64
ARCH35_SOUTER_32 = 32
ARCH35_SOUTER_16 = 16
ARCH35_SINNER_128 = 128
ARCH35_SINNER_256 = 256
ARCH35_SINNER_512 = 512
ARCH35_SINNER_1024 = 1024
ARCH35_SMALL_DIM = 64
ARCH35_FD_GQA_MIN_KV = 2048
ARCH35_FD_BN_RATIO = 0.4
ARCH35_MX_FD_TOLERANCE = 10
ARCH35_MX_FD_LEAST = 2
ARCH35_GQA_DIM_128 = 128
ARCH35_WIDE_PANEL = 256
ARCH35_L2_PRESSURE_FACTOR = 2
ARCH35_BF16_BYTES = 2
ARCH35_PFA_MERGE_QG_LIMIT = 64
ARCH35_FD_TOLERANCE_BLOCKS = 9
ARCH35_FD_LEAST_BLOCKS = 0
FP32_BYTES_SC = 4
ONLINE_STATS_BYTES_PER_ROW = 8
FIA_TILE_HALVING_DIVISOR = 2
FIA_WIDTH_BUCKETS_SC = (64, 128, 192, 256, 512)
FIA_DTYPE_ALIASES_SC = {"bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16"}


@dataclass(frozen=True, slots=True)
class Arch22FaiFdCoreSpan:
    """One core's contiguous S2 512-block slice on the Arch22 FAI FlashDecode itinerary."""

    core_idx: int
    start_batch: int
    start_n1: int
    start_s1: int
    start_s2: int
    end_batch: int
    end_n1: int
    end_s1: int
    end_s2: int
    s2_blocks: int
    cost: int


@dataclass(frozen=True, slots=True)
class Arch22FaiFdSplitNode:
    """One split (batch, n1, s1) row requiring cross-core LSE/O merge."""

    batch_idx: int
    n1_idx: int
    s1_idx: int
    q_rows: int
    head_count: int
    split_num: int

    @property
    def row_count(self) -> int:
        return self.q_rows * self.head_count


@dataclass(frozen=True, slots=True)
class Arch22FaiFdPlan:
    """Arch22 FAI FlashDecode S2 512-block core sizing and partial-only split plan."""

    initial_cores: int
    used_cores: int
    total_blocks: int
    total_cost: int
    max_core_cost: int
    max_blocks_per_core: int
    max_splits_per_row: int
    split_rows: int
    partial_rows: int
    reduce_vec_cores: int
    core_spans: tuple[Arch22FaiFdCoreSpan, ...]
    split_nodes: tuple[Arch22FaiFdSplitNode, ...]


@dataclass(frozen=True, slots=True)
class CorePartition:
    """Resolved CANN host-tiling decision for one FIA GQA or MLA call."""

    m_tile: int
    s2_tile: int
    used_cores: int
    fd_splits_per_row: int
    fd_enabled: bool
    s1_out_split: bool
    pfa_merge: bool
    max_core_cost: int
    total_blocks: int
    max_blocks_per_core: int = 0
    ub_souter_rows: int = 0
    tiling_key: str = ""
    c2_via_gm: bool = False
    l1_footprint_bytes: int = 0
    ub_footprint_bytes: int = 0
    l0_footprint_bytes: int = 0
    merge_group: bool = True
    legacy: bool = False
    fd_used_vec_num: int = 0
    fai_fd_plan: Arch22FaiFdPlan | None = None


def _width_bucket_tag(dim: int) -> str:
    for limit in FIA_WIDTH_BUCKETS_SC:
        if dim <= limit:
            return f"d{limit}"
    return f"d{dim}"


def _tiling_key(arch_tag: str, *, is_decode: bool, head_dim: int, v_head_dim: int, dtype: str) -> str:
    phase_tag = "dec" if is_decode else "pref"
    token = dtype.strip().lower()
    if not token:
        raise ModelingError("fia_tiling_key_requires_dtype")
    norm_dtype = FIA_DTYPE_ALIASES_SC.get(token) or token
    return f"{arch_tag}_{phase_tag}_{_width_bucket_tag(head_dim)}_{_width_bucket_tag(v_head_dim)}_{norm_dtype}"


def block_cost(m_rows: int, s2_cols: int) -> int:
    """CANN split_core CalcCost(m, n) = 6*ceil(m/16) + 10*ceil(n/64)."""
    return (
        COST_M_WEIGHT * ceil(m_rows / COST_M_GRANULARITY)
        + COST_S2_WEIGHT * ceil(s2_cols / COST_S2_GRANULARITY)
    )


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _min_search_cores(total_blocks: int, max_cores: int) -> int:
    # Exact integer equivalent of floor(sqrt(total_blocks + 0.25) + 0.5)
    root = isqrt(total_blocks * MIN_CORE_OFFSET_DEN + MIN_CORE_OFFSET_NUM)
    candidate = (root + MIN_CORE_ROUND_NUM) // MIN_CORE_ROUND_DEN
    return max(1, min(candidate, max_cores))


@dataclass(frozen=True, slots=True)
class _RowSpec:
    tiles: int
    normal_cost: int
    tail_cost: int
    m_rows: int = 1

    @property
    def total_cost(self) -> int:
        if self.tiles <= 0:
            return 0
        return (self.tiles - 1) * self.normal_cost + self.tail_cost

    def tile_cost(self, idx: int) -> int:
        return self.tail_cost if idx == self.tiles - 1 else self.normal_cost


def _eval_split_plan(
    rows: tuple[_RowSpec, ...], core_num: int, *, stream_k: bool, cost_limit: int | None = None,
) -> tuple[int, int, int, tuple[tuple[int, int], ...]]:
    """Replay CANN CalcSplitPlan; return (used_cores, max_cost, max_splits, fd_tasks)."""
    total_cost = sum(r.total_cost for r in rows)
    if core_num <= 0 or total_cost <= 0:
        return 1, 0, 1, ()
    max_row_cost = max((r.total_cost for r in rows), default=0)
    row_idx = tile_idx = used = max_cost = 0
    rem_row_tiles, rem_row_cost = rows[0].tiles, rows[0].total_cost
    unassigned = total_cost
    splits_per_row = [0] * len(rows)

    def advance_row() -> None:
        nonlocal row_idx, tile_idx, rem_row_tiles, rem_row_cost
        splits_per_row[row_idx] += 1
        row_idx += 1
        if row_idx < len(rows):
            tile_idx, rem_row_tiles, rem_row_cost = 0, rows[row_idx].tiles, rows[row_idx].total_cost

    for c_idx in range(core_num):
        if cost_limit is not None and max_cost > cost_limit:
            fd_tasks = tuple((rows[i].m_rows, c) for i, c in enumerate(splits_per_row) if c > 1)
            return used, max_cost, max(splits_per_row, default=1), fd_tasks
        if row_idx >= len(rows) or unassigned <= 0:
            break
        avg = unassigned // (core_num - c_idx)
        limit = avg if stream_k else max(avg, max_row_cost)
        cur_cost = cur_blocks = 0
        # 1. Assign whole rows while within half of the row's final block cost.
        while row_idx < len(rows) and tile_idx == 0:
            if limit + rows[row_idx].tail_cost // FA_TOLERANCE_RATIO >= cur_cost + rem_row_cost:
                cur_cost, cur_blocks = cur_cost + rem_row_cost, cur_blocks + rem_row_tiles
                advance_row()
            else:
                break
        # 2. Assign individual S2 tiles when streamK / FlashDecode is active.
        if stream_k and row_idx < len(rows):
            took_cur_row = False
            while row_idx < len(rows):
                t_cost = rows[row_idx].tile_cost(tile_idx)
                if limit + t_cost // FA_TOLERANCE_RATIO >= cur_cost + t_cost:
                    cur_cost, cur_blocks, tile_idx = cur_cost + t_cost, cur_blocks + 1, tile_idx + 1
                    rem_row_tiles, rem_row_cost = rem_row_tiles - 1, rem_row_cost - t_cost
                    if rem_row_tiles == 0:
                        took_cur_row = False
                        advance_row()
                    else:
                        took_cur_row = True
                else:
                    break
            if took_cur_row and row_idx < len(rows):
                splits_per_row[row_idx] += 1
        # 3. Force at least one block (or row if no streamK) to guarantee progress.
        if cur_blocks == 0 and row_idx < len(rows):
            if stream_k:
                t_cost = rows[row_idx].tile_cost(tile_idx)
                cur_cost, cur_blocks, tile_idx = cur_cost + t_cost, cur_blocks + 1, tile_idx + 1
                rem_row_tiles, rem_row_cost = rem_row_tiles - 1, rem_row_cost - t_cost
                if rem_row_tiles == 0:
                    advance_row()
                else:
                    splits_per_row[row_idx] += 1
            else:
                cur_cost, cur_blocks = cur_cost + rem_row_cost, cur_blocks + rem_row_tiles
                advance_row()
        used += 1
        max_cost = max(max_cost, cur_cost)
        unassigned -= cur_cost

    if row_idx < len(rows) and unassigned > 0:
        max_cost = max(max_cost, unassigned)
    max_splits = max(1, max(splits_per_row, default=1))
    fd_tasks = tuple((rows[i].m_rows, c) for i, c in enumerate(splits_per_row) if c > 1)
    return max(1, used), max_cost, max_splits, fd_tasks


def _arch22_fd_used_vecs(fd_tasks: tuple[tuple[int, int], ...], used_cores: int) -> int:
    """Replay Arch22 SplitFD active reduce AIV count (gS1BaseSizeOfFd=8)."""
    if not fd_tasks:
        return 0
    total_head_splits = sum(ceil(max(1, m_rows) / ARCH22_FD_M_BASE) for m_rows, _ in fd_tasks)
    return max(1, min(total_head_splits, max(1, used_cores) * ARCH22_CV_RATIO))


def _arch35_fd_used_vecs(fd_tasks: tuple[tuple[int, int], ...], used_cores: int) -> int:
    """Replay Arch35 split_core_v2::SplitFD active reduce AIV count."""
    if not fd_tasks:
        return 0
    max_vec, fd_num = max(1, used_cores * ARCH35_CV_RATIO), len(fd_tasks)
    if fd_num >= max_vec:
        return max_vec
    total_load = sum(max(1, m_rows) * splits for m_rows, splits in fd_tasks)
    empty, avg_load, used_vec = max_vec - fd_num, max(1, ceil(total_load / max_vec)), 0
    for m_rows, s2_splits in fd_tasks:
        rows_eff = max(1, m_rows)
        if empty == 0:
            used_vec += 1
            continue
        cur = max(1, (s2_splits * rows_eff) // avg_load)
        cur = min(ceil(rows_eff / ceil(rows_eff / cur)), empty + 1)
        used_vec, empty = used_vec + cur, empty - (cur - 1)
    return max(1, used_vec)


def _search_split_core(
    rows: tuple[_RowSpec, ...], aic_count: int, *, stream_k: bool,
    fd_tolerance_blocks: int, fd_least_blocks: int, full_block_cost: int,
) -> tuple[int, int, int, bool, tuple[tuple[int, int], ...]]:
    total_blocks = sum(r.tiles for r in rows)
    if total_blocks <= 0:
        return 1, 0, 1, False, ()
    max_core = min(aic_count, total_blocks)
    best_used, best_cost, best_splits = 1, sys.maxsize, 1
    best_fd_tasks: tuple[tuple[int, int], ...] = ()
    for cores in range(_min_search_cores(total_blocks, max_core), max_core + 1):
        used, max_cost, max_splits, fd_tasks = _eval_split_plan(rows, cores, stream_k=stream_k, cost_limit=best_cost)
        if max_cost < best_cost:
            best_used, best_cost, best_splits, best_fd_tasks = used, max_cost, max_splits, fd_tasks
    fd_enabled = stream_k and best_splits > 1
    if fd_enabled and (fd_tolerance_blocks > 0 or fd_least_blocks > 0):
        no_used, no_cost, _, _ = _eval_split_plan(rows, best_used, stream_k=False)
        if not (no_cost > fd_least_blocks * full_block_cost and (no_cost - fd_tolerance_blocks * full_block_cost) > best_cost):
            return no_used, no_cost, 1, False, ()
    return best_used, best_cost, best_splits, fd_enabled, best_fd_tasks if fd_enabled else ()


def _build_rows(
    sequences: tuple[tuple[int, int], ...], num_kv_heads: int, group_size: int, m_tile: int, s2_tile: int,
    *, causal: bool = False, is_s1g: bool = True, window: int = 0,
) -> tuple[_RowSpec, ...]:
    rows: list[_RowSpec] = []
    for q_len, kv_len in sequences:
        if q_len <= 0 or kv_len <= 0:
            continue
        total_m = q_len * group_size
        m_rects = ceil(total_m / m_tile)
        eff_kv = min(kv_len, window) if (window > 0 and q_len == 1) else kv_len
        full_tiles = ceil(eff_kv / s2_tile)
        tail_s2 = eff_kv - (full_tiles - 1) * s2_tile
        for _ in range(num_kv_heads):
            for r_idx in range(m_rects):
                m_first = r_idx * m_tile
                m_rows = min(m_tile, total_m - m_first)
                if causal:
                    # Right-aligned causal upper bound per M-tile (isS1G vs BNSD).
                    m_last = m_first + m_rows - 1
                    s1_last = (
                        m_last // group_size if is_s1g
                        else (m_last % q_len if m_first // q_len == m_last // q_len else q_len)
                    )
                    s2_last = s1_last + (kv_len - q_len)
                    if s2_last < 0:
                        continue
                    s2_span = min(s2_last, kv_len - 1) + 1
                    if window > 0:
                        s2_span = min(s2_span, window + max(0, q_len - 1))
                    tiles = ceil(s2_span / s2_tile)
                    row_tail_s2 = s2_span - (tiles - 1) * s2_tile
                else:
                    tiles, row_tail_s2 = full_tiles, tail_s2
                rows.append(_RowSpec(tiles, block_cost(m_rows, s2_tile), block_cost(m_rows, row_tail_s2), m_rows))
    return tuple(rows)


def _arch22_prefill_footprints(
    m_tile: int, s2_tile: int, head_dim: int, v_head_dim: int, ub_souter_rows: int,
) -> tuple[int, int, int]:
    """Compute Arch22 per-AIC (L1, L0C) and per-AIV UB footprints in bytes."""
    k_panel, v_panel = min(head_dim, ARCH22_WIDE_PANEL), min(v_head_dim, ARCH22_WIDE_PANEL)
    k_slots = ARCH22_L1_K_SLOTS_D512 if max(head_dim, v_head_dim) > ARCH22_WIDE_PANEL else ARCH22_L1_K_SLOTS_STD
    l1_req = (m_tile * head_dim + k_slots * s2_tile * k_panel + m_tile * s2_tile) * ARCH35_BF16_BYTES
    l0c_req = m_tile * max(s2_tile, v_panel) * FP32_BYTES_SC
    ub_rows = max(1, min(ub_souter_rows, max(1, m_tile // ARCH22_CV_RATIO)))
    ub_req = ARCH22_UB_BUFFER_SLOTS * ub_rows * (
        s2_tile * (FP32_BYTES_SC + ARCH35_BF16_BYTES) + v_head_dim * FP32_BYTES_SC + ONLINE_STATS_BYTES_PER_ROW
    )
    return l1_req, l0c_req, ub_req


def _fit_arch22_prefill_tile(
    *, head_dim: int, v_head_dim: int, max_s2: int, block_size: int, paged: bool,
    l1_cap: int, l0c_cap: int, ub_cap: int,
) -> tuple[int, int, int, int, int, int]:
    """Select Arch22 PFA/FIA prefill (m_base, s_inner, ub_souter_rows) fitting SRAM."""
    aligned_d = _align_up(max(head_dim, v_head_dim), ARCH22_ALIGN_ELEMS)
    ub_rows = ARCH22_PFA_UB_SOUTER_ROWS
    if aligned_d >= ARCH22_PFA_WIDE_DIM_THRESHOLD:
        m_base = ARCH22_PFA_WIDE_SOUTER
        s_start = ARCH22_PFA_D512_SINNER if max(head_dim, v_head_dim) > ARCH22_WIDE_PANEL else ARCH22_PFA_WIDE_SINNER
    else:
        m_base, s_start = ARCH22_PFA_STD_SOUTER, ARCH22_PFA_STD_SINNER
    s_inner = min(s_start, max(ARCH22_MIN_S2_TILE, max_s2))
    if paged and block_size > 0 and s_inner > block_size and s_inner % block_size != 0:
        s_inner = max(block_size, (s_inner // block_size) * block_size)
    while True:
        l1_req, l0c_req, ub_req = _arch22_prefill_footprints(m_base, s_inner, head_dim, v_head_dim, ub_rows)
        if l1_req <= l1_cap and l0c_req <= l0c_cap and ub_req <= ub_cap:
            break
        if s_inner > ARCH22_MIN_S2_TILE:
            s_inner = max(ARCH22_MIN_S2_TILE, s_inner // FIA_TILE_HALVING_DIVISOR)
            if paged and block_size > 0 and s_inner > block_size and s_inner % block_size != 0:
                s_inner = max(block_size, (s_inner // block_size) * block_size)
        elif m_base > ARCH22_MIN_M_TILE:
            m_base = max(ARCH22_MIN_M_TILE, m_base // FIA_TILE_HALVING_DIVISOR)
            ub_rows = min(ub_rows, max(1, m_base // ARCH22_CV_RATIO))
        else:
            break
    s_inner = min(s_inner, max(1, max_s2))
    l1_req, l0c_req, ub_req = _arch22_prefill_footprints(m_base, s_inner, head_dim, v_head_dim, ub_rows)
    return m_base, s_inner, ub_rows, l1_req, l0c_req, ub_req


@dataclass(frozen=True, slots=True)
class _FaiFdBatchParams:
    q_len: int
    kv_len: int
    q_n_tile: int
    q_n_blocks_per_group: int
    q_n_blocks: int
    q_s_tile: int
    q_s_blocks: int
    k_s_tile: int
    k_s_blocks: int

    def q_rows(self, s1_idx: int) -> int:
        return self.q_s_tile if s1_idx < self.q_s_blocks - 1 else (self.q_len - s1_idx * self.q_s_tile) * self.q_n_tile

    def s2_cost(self, s1_idx: int, s2_idx: int) -> int:
        s2_len = self.k_s_tile if s2_idx < self.k_s_blocks - 1 else self.kv_len - s2_idx * self.k_s_tile
        return arch22_fai_fd_block_cost(self.q_rows(s1_idx), s2_len)

    def s1_cost(self, s1_idx: int) -> int:
        if self.k_s_blocks <= 0:
            return 0
        m_rows = self.q_rows(s1_idx)
        tail_kv = self.kv_len - (self.k_s_blocks - 1) * self.k_s_tile
        return (self.k_s_blocks - 1) * arch22_fai_fd_block_cost(m_rows, self.k_s_tile) + arch22_fai_fd_block_cost(m_rows, tail_kv)

    def n1_rest_cost(self, s1_start: int) -> int:
        return sum(self.s1_cost(s1) for s1 in range(s1_start, self.q_s_blocks))

    def batch_rest_cost(self, n1_start: int, s1_start: int) -> int:
        extra = (self.q_n_blocks - n1_start - 1) * self.n1_rest_cost(0) if self.q_n_blocks > n1_start + 1 else 0
        return self.n1_rest_cost(s1_start) + extra

    def tolerance(self) -> int:
        return arch22_fai_fd_block_cost(self.q_rows(0), self.k_s_tile) // FA_TOLERANCE_RATIO


def arch22_fai_fd_block_cost(m_rows: int, s2_len: int) -> int:
    """Arch22 FAI FlashDecode 512-block work: 10*ceil(m/16) + 10*ceil(s/64)."""
    return (
        ARCH22_FAI_FD_COST_M_WEIGHT * ceil(m_rows / COST_M_GRANULARITY)
        + COST_S2_WEIGHT * ceil(s2_len / COST_S2_GRANULARITY)
    )


def _fai_fd_batch_params(q_len: int, kv_len: int, num_kv_heads: int, group: int) -> _FaiFdBatchParams:
    raw = ((ARCH22_FAI_FD_Q_TILE // q_len) // ARCH22_FAI_FD_N_SPLIT_HELPER) * ARCH22_FAI_FD_N_SPLIT_HELPER if q_len > 0 else ARCH22_FAI_FD_Q_TILE
    q_n_tile = max(1, min(raw, group))
    per_group = ceil(group / q_n_tile)
    return _FaiFdBatchParams(
        q_len, kv_len, q_n_tile, per_group, per_group * num_kv_heads, ARCH22_FAI_FD_Q_TILE,
        ceil(q_len / ARCH22_FAI_FD_Q_TILE) if q_len > 0 else 1,
        ARCH22_FAI_FD_S2_BLOCK, ceil(kv_len / ARCH22_FAI_FD_S2_BLOCK) if kv_len > 0 else 0,
    )


def _fai_fd_is_eligible(
    *, sequences: tuple[tuple[int, int], ...], num_heads: int, num_kv_heads: int, head_dim: int, v_head_dim: int,
    paged: bool, aic_count: int, layout: str, dtype: str, window: int, sinks: bool, antiquant: bool,
    sparse_mode: int, full_mask: bool, inner_precise: int, rope_head_dim: int,
    min_q_seqlen: int | None, batch_count: int | None,
) -> tuple[bool, bool]:
    """Return (is_tnd_d256_fai_path, fai_fd_eligible) per Arch22 host routing rules."""
    is_path = (
        layout == "TND" and not antiquant and rope_head_dim == 0
        and head_dim == v_head_dim == ARCH22_WIDE_PANEL
        and sparse_mode != ARCH22_SPARSE_MODE_ALL_MASK and dtype.strip().lower() in FIA_DTYPE_ALIASES_SC
    )
    if not is_path or not sequences:
        return is_path, False
    group = num_heads // num_kv_heads
    min_q = min((q for q, _ in sequences), default=0) if min_q_seqlen is None else min_q_seqlen
    max_q = max((q for q, _ in sequences), default=0)
    max_kv = max((kv for _, kv in sequences), default=0)
    num_tasks = (len(sequences) if batch_count is None else batch_count) * num_kv_heads
    is_long = num_tasks <= ARCH22_FAI_FD_LONG_BN_RATIO * aic_count and max_kv >= ARCH22_FAI_FD_S2_BLOCK * aic_count
    is_short = num_tasks <= ARCH22_FD_BN_RATIO * aic_count and max_kv >= ARCH22_FAI_FD_MIN_KV
    eligible = (
        paged and not full_mask and not window and sparse_mode != ARCH22_SPARSE_MODE_BAND and not sinks
        and inner_precise != ARCH22_INNER_PRECISE_LOW and min_q > 0 and max_q <= ARCH22_GQA_DECODE_MAX_S1
        and max_q * group <= ARCH22_FAI_FD_Q_TILE and max_kv >= ARCH22_FAI_FD_MIN_KV and (is_long or is_short)
    )
    return True, eligible


def plan_arch22_fai_fd(
    *, sequences: tuple[tuple[int, int], ...], num_heads: int, num_kv_heads: int, aic_count: int,
) -> Arch22FaiFdPlan:
    """Compute exact Arch22 FAI FlashDecode S2 512-block core sizing and split nodes."""
    group = num_heads // num_kv_heads
    batch_params = tuple(_fai_fd_batch_params(q, kv, num_kv_heads, group) for q, kv in sequences)
    total_cost = sum(p.q_n_blocks * p.n1_rest_cost(0) for p in batch_params)
    total_blocks = sum(p.q_n_blocks * p.q_s_blocks * p.k_s_blocks for p in batch_params)
    if not batch_params or total_blocks == 0 or total_cost == 0:
        return Arch22FaiFdPlan(1, 1, 0, 0, 0, 0, 1, 0, 0, 0, (), ())
    max_core = min(aic_count, total_blocks, ARCH22_FAI_FD_MAX_CORES)
    best_core = max(1, min(int(sqrt(total_cost / ARCH22_FAI_FD_CORE_LAUNCH_COST) + 0.5), max_core))
    non_empty_end = len(batch_params)
    while non_empty_end > 0 and batch_params[non_empty_end - 1].k_s_blocks == 0:
        non_empty_end -= 1
    now_b = now_n1 = now_s1 = now_s2 = max_cost = 0
    remaining_cost = total_cost
    raw_ranges: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    last_p = batch_params[-1]
    last_end = (len(batch_params) - 1, last_p.q_n_blocks - 1, last_p.q_s_blocks - 1, last_p.k_s_blocks)

    def advance(cur: _FaiFdBatchParams) -> None:
        nonlocal now_b, now_n1, now_s1, now_s2
        if now_s2 == cur.k_s_blocks:
            now_s1, now_s2 = now_s1 + 1, 0
        if now_s1 == cur.q_s_blocks:
            now_n1, now_s1, now_s2 = now_n1 + 1, 0, 0
        if now_n1 == cur.q_n_blocks:
            now_b, now_n1, now_s1, now_s2 = now_b + 1, 0, 0, 0

    def record(start: tuple[int, int, int, int], end: tuple[int, int, int, int], limit: int, res: int) -> None:
        nonlocal remaining_cost, max_cost
        consumed = max(0, limit - res)
        remaining_cost = max(0, remaining_cost - consumed)
        max_cost = max(max_cost, consumed)
        raw_ranges.append((*start, *end, consumed))

    for core_idx in range(best_core):
        limit = remaining_cost // (best_core - core_idx)
        res, start_pos = limit, (now_b, now_n1, now_s1, now_s2)
        cur = batch_params[now_b]
        while now_s2 < cur.k_s_blocks and res > 0:
            res, now_s2 = res - cur.s2_cost(now_s1, now_s2), now_s2 + 1
        end_pos = (now_b, now_n1, now_s1, now_s2)
        advance(cur)
        if now_b >= non_empty_end or res <= 0:
            record(start_pos, last_end if now_b >= non_empty_end else end_pos, limit, res)
            if now_b >= non_empty_end:
                break
            continue
        while now_b < len(batch_params) and res > 0:
            cur = batch_params[now_b]
            rest = cur.batch_rest_cost(now_n1, now_s1)
            if res + cur.tolerance() < rest:
                break
            res, now_b, now_n1, now_s1, now_s2 = res - rest, now_b + 1, 0, 0, 0
        if now_b < non_empty_end:
            cur = batch_params[now_b]
            while now_n1 < cur.q_n_blocks and res > 0:
                rest = cur.n1_rest_cost(now_s1)
                if res + cur.tolerance() < rest:
                    break
                res, now_n1, now_s1, now_s2 = res - rest, now_n1 + 1, 0, 0
            advance(cur)
        if now_b < non_empty_end:
            cur = batch_params[now_b]
            while now_s1 < cur.q_s_blocks and res > 0:
                cost_s1 = cur.s1_cost(now_s1)
                if res + cur.tolerance() < cost_s1:
                    break
                res, now_s1, now_s2 = res - cost_s1, now_s1 + 1, 0
            advance(cur)
        if now_b < non_empty_end:
            cur = batch_params[now_b]
            while now_s2 < cur.k_s_blocks and res > 0:
                res, now_s2 = res - cur.s2_cost(now_s1, now_s2), now_s2 + 1
            end_pos = (now_b, now_n1, now_s1, now_s2)
            advance(cur)
        if now_b >= non_empty_end:
            record(start_pos, last_end, limit, res)
            break
        record(start_pos, end_pos, limit, res)

    core_spans: list[Arch22FaiFdCoreSpan] = []
    split_counts: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    split_order: list[tuple[int, int, int]] = []
    for core_idx, (sb, sn1, ss1, ss2, eb, en1, es1, es2, consumed) in enumerate(raw_ranges):
        core_blocks = 0
        for b_idx in range(sb, eb + 1):
            p = batch_params[b_idx]
            for n1_idx in range(sn1 if b_idx == sb else 0, (en1 if b_idx == eb else p.q_n_blocks - 1) + 1):
                c_ss1 = ss1 if (b_idx == sb and n1_idx == sn1) else 0
                c_es1 = es1 if (b_idx == eb and n1_idx == en1) else p.q_s_blocks - 1
                for s1_idx in range(c_ss1, c_es1 + 1):
                    c_ss2 = ss2 if (b_idx == sb and n1_idx == sn1 and s1_idx == ss1) else 0
                    c_es2 = es2 if (b_idx == eb and n1_idx == en1 and s1_idx == es1) else p.k_s_blocks
                    covered = max(0, c_es2 - c_ss2)
                    core_blocks += covered
                    if 0 < covered < p.k_s_blocks:
                        key = (b_idx, n1_idx, s1_idx)
                        if key not in split_counts:
                            h_lo = (n1_idx % p.q_n_blocks_per_group) * p.q_n_tile
                            q_lo = s1_idx * p.q_s_tile
                            split_counts[key] = (min(q_lo + p.q_s_tile, p.q_len) - q_lo, min(h_lo + p.q_n_tile, group) - h_lo, 1)
                            split_order.append(key)
                        else:
                            q_r, h_c, cnt = split_counts[key]
                            split_counts[key] = (q_r, h_c, cnt + 1)
        core_spans.append(Arch22FaiFdCoreSpan(core_idx, sb, sn1, ss1, ss2, eb, en1, es1, es2, core_blocks, consumed))
    split_nodes = tuple(Arch22FaiFdSplitNode(*k, *split_counts[k]) for k in split_order)
    used_cores = max(1, len(core_spans))
    reduce_vecs = min(
        used_cores * ARCH22_CV_RATIO,
        sum(ARCH22_CV_RATIO if n.row_count >= ARCH22_CV_RATIO else 1 for n in split_nodes),
    ) if split_nodes else 0
    return Arch22FaiFdPlan(
        best_core, used_cores, total_blocks, total_cost, max_cost,
        max((s.s2_blocks for s in core_spans), default=0), max((n.split_num for n in split_nodes), default=1),
        sum(n.row_count * (n.split_num - 1) for n in split_nodes),
        sum(n.row_count * n.split_num for n in split_nodes),
        reduce_vecs, tuple(core_spans), split_nodes,
    )


def resolve_arch22_fia_gqa_tiling(
    *, sequences: tuple[tuple[int, int], ...], num_heads: int, num_kv_heads: int, block_size: int,
    paged: bool, aic_count: int, layout: str, causal: bool = False, head_dim: int = ARCH35_GQA_DIM_128,
    v_head_dim: int | None = None, is_decode: bool | None = None, dtype: str = "bf16",
    l1_bytes: int | None = None, l0c_bytes: int | None = None, ub_bytes: int | None = None,
    window: int = 0, sinks: bool = False, antiquant: bool = False, sparse_mode: int = 0,
    full_mask: bool = False, inner_precise: int = 0, rope_head_dim: int = 0,
    min_q_seqlen: int | None = None, batch_count: int | None = None,
) -> CorePartition:
    """Replay Arch22 FiaTilingNonQuant + FAI wide-D/SWA/C8 + split_core::SplitCore."""
    dv, group = head_dim if v_head_dim is None else v_head_dim, num_heads // num_kv_heads
    max_s1, max_s2 = max((q for q, _ in sequences), default=1), max((kv for _, kv in sequences), default=1)
    is_ifa, token_layout = max_s1 == 1, layout in {"TND", "NTD"}
    is_decode_eff = (max_s1 <= ARCH22_GQA_DECODE_MAX_S1 and not token_layout) if is_decode is None else bool(is_decode)
    wide_dim = head_dim > ARCH35_GQA_DIM_128 or dv > ARCH35_GQA_DIM_128
    splitfuse = token_layout and (paged or block_size > 0) and (is_decode_eff or len(sequences) > 1)
    is_tnd_d256_fai_path, fai_fd_eligible = _fai_fd_is_eligible(
        sequences=sequences, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, v_head_dim=dv,
        paged=paged, aic_count=aic_count, layout=layout, dtype=dtype, window=window, sinks=sinks, antiquant=antiquant,
        sparse_mode=sparse_mode, full_mask=full_mask, inner_precise=inner_precise,
        rope_head_dim=rope_head_dim, min_q_seqlen=min_q_seqlen, batch_count=batch_count,
    )
    l1_cap = l1_bytes if (l1_bytes is not None and l1_bytes > 0) else ARCH22_L1_BYTES
    l0c_cap = l0c_bytes if (l0c_bytes is not None and l0c_bytes > 0) else ARCH22_L0C_BYTES
    ub_cap = ub_bytes if (ub_bytes is not None and ub_bytes > 0) else ARCH22_UB_BYTES
    ub_souter_rows, merge_group = 0, True
    if antiquant:
        merge_group, m_base, max_dim = is_ifa, ARCH22_ANTIQUANT_M_TILE, max(head_dim, dv)
        s_inner = (
            ARCH22_ANTIQUANT_S2_128 if max_dim <= ARCH35_GQA_DIM_128 else
            ARCH22_ANTIQUANT_S2_256 if max_dim <= ARCH22_WIDE_PANEL else ARCH22_ANTIQUANT_S2_512
        )
        if paged and block_size > 0 and s_inner > block_size and s_inner % block_size != 0:
            s_inner = (s_inner // block_size) * block_size
        eff_m = min(m_base, max_s1 * (group if merge_group else 1))
        l1_req, l0c_req, ub_req = _arch22_prefill_footprints(
            eff_m, min(s_inner, max(1, max_s2)), head_dim, dv, max(1, eff_m // ARCH22_CV_RATIO),
        )
    elif is_tnd_d256_fai_path:
        m_base, s_inner, ub_souter_rows = ARCH22_FAI_FD_Q_TILE, min(ARCH22_FAI_FD_S2_BLOCK, max(1, max_s2)), ARCH22_PFA_UB_SOUTER_ROWS
        l1_req, l0c_req, ub_req = _arch22_prefill_footprints(min(m_base, max_s1 * group), s_inner, head_dim, dv, ub_souter_rows)
    elif is_decode_eff and not splitfuse and not wide_dim and max_s1 <= ARCH22_GQA_DECODE_MAX_S1:
        s_inner = ARCH22_GQA_SINNER_TABLE[min(group // ARCH22_GQA_GROUP_STEP, len(ARCH22_GQA_SINNER_TABLE) - 1)]
        if paged and block_size > 0 and s_inner > block_size and s_inner % block_size != 0:
            s_inner = (s_inner // block_size) * block_size
        s_inner = min(s_inner, max(1, max_s2))
        aligned = _align_up(s_inner, ARCH22_ALIGN_ELEMS)
        m_base = next((m_val for limit, m_val in ARCH22_GQA_M_BASE_THRESHOLDS if aligned <= limit), ARCH22_GQA_M_BASE_FALLBACK)
        eff_m = min(m_base, max_s1 * group)
        l1_req, l0c_req, ub_req = _arch22_prefill_footprints(eff_m, s_inner, head_dim, dv, max(1, eff_m // ARCH22_CV_RATIO))
    else:
        m_base, s_inner, ub_souter_rows, l1_req, l0c_req, ub_req = _fit_arch22_prefill_tile(
            head_dim=head_dim, v_head_dim=dv, max_s2=max_s2, block_size=block_size, paged=paged,
            l1_cap=l1_cap, l0c_cap=l0c_cap, ub_cap=ub_cap,
        )
    streams, packed = (num_kv_heads, group) if merge_group else (num_heads, 1)
    rows = _build_rows(sequences, streams, packed, m_base, s_inner, causal=causal, is_s1g=layout != "BNSD", window=window)
    fai_route, total_blocks = antiquant or wide_dim or bool(window) or sinks, sum(r.tiles for r in rows)
    pfa_merge, fd_used_vec_num = False, 0
    fai_fd_plan: Arch22FaiFdPlan | None = None
    max_blocks_per_core_override: int | None = None
    if fai_route:
        if is_tnd_d256_fai_path and fai_fd_eligible:
            fai_fd_plan = plan_arch22_fai_fd(
                sequences=sequences, num_heads=num_heads, num_kv_heads=num_kv_heads, aic_count=aic_count,
            )
            used, splits = fai_fd_plan.used_cores, fai_fd_plan.max_splits_per_row
            fd_on, max_cost = bool(fai_fd_plan.split_nodes), fai_fd_plan.max_core_cost
            total_blocks, max_blocks_per_core_override = fai_fd_plan.total_blocks, fai_fd_plan.max_blocks_per_core
            fd_used_vec_num = fai_fd_plan.reduce_vec_cores
        elif is_tnd_d256_fai_path:
            used, splits, fd_on = min(aic_count, max(1, len(rows))), 1, False
            max_cost = max((r.total_cost for r in rows), default=0)
        else:
            pfa_merge = (
                group > 1 and max_s1 * group < ARCH35_PFA_MERGE_QG_LIMIT
                and (antiquant or all(qlen == max_s1 for qlen, _ in sequences))
            )
            row_count = len(rows)
            used, splits, fd_on = min(aic_count, max(1, row_count)), 1, False
            min_fd_kv = ARCH35_FD_GQA_MIN_KV if group > 1 else ARCH22_FD_MIN_KV_TILES * s_inner
            if (is_ifa and not pfa_merge and not (window or sinks or full_mask)
                    and sparse_mode != ARCH22_SPARSE_MODE_ALL_MASK and inner_precise != ARCH22_INNER_PRECISE_LOW
                    and row_count > 0 and row_count < ARCH22_FD_BN_RATIO * aic_count and max_s2 >= min_fd_kv):
                splits = max(1, min(aic_count // row_count, max_s2 // max(ARCH22_PFA_STD_SINNER, s_inner)))
                used, fd_on = min(aic_count, row_count * splits), splits > 1
                if fd_on:
                    fd_used_vec_num = _arch22_fd_used_vecs(tuple((r.m_rows, splits) for r in rows), used)
            max_cost = max((r.total_cost for r in rows), default=0)
    else:
        if splitfuse and is_decode_eff and (l1_req > l1_cap or l0c_req > l0c_cap or ub_req > ub_cap):
            raise ValueError("arch22_paged_fia_decode_tile_exceeds_sram")
        allow_stream_k = not splitfuse or len(sequences) * num_kv_heads < aic_count
        used, max_cost, splits, fd_on, fd_tasks = _search_split_core(
            rows, aic_count, stream_k=allow_stream_k, fd_tolerance_blocks=0, fd_least_blocks=0,
            full_block_cost=block_cost(min(max_s1 * group, m_base), s_inner),
        )
        fd_used_vec_num = _arch22_fd_used_vecs(fd_tasks, used) if fd_on else 0
    max_bpc = max_blocks_per_core_override if max_blocks_per_core_override is not None else ceil(total_blocks / max(1, used))
    return CorePartition(
        m_tile=m_base, s2_tile=s_inner, used_cores=used, fd_splits_per_row=splits, fd_enabled=fd_on,
        s1_out_split=False, pfa_merge=pfa_merge, max_core_cost=max_cost, total_blocks=total_blocks,
        max_blocks_per_core=max_bpc, ub_souter_rows=ub_souter_rows,
        tiling_key=_tiling_key("arch22_fia", is_decode=is_decode_eff, head_dim=head_dim, v_head_dim=dv, dtype=dtype),
        c2_via_gm=True, l1_footprint_bytes=l1_req, ub_footprint_bytes=ub_req, l0_footprint_bytes=l0c_req,
        merge_group=merge_group, legacy=fai_route, fd_used_vec_num=fd_used_vec_num, fai_fd_plan=fai_fd_plan,
    )


def resolve_arch35_fia_gqa_tiling(
    *, sequences: tuple[tuple[int, int], ...], num_heads: int, num_kv_heads: int,
    head_dim: int, v_head_dim: int, block_size: int, paged: bool, aic_count: int,
    l2_bytes: int, causal: bool, window: int, sinks: bool, antiquant: bool,
    mxfp8: bool, qfa_merge: bool, dtype: str, layout: str, is_decode: bool,
) -> CorePartition:
    """Route ordinary Arch35 GQA across refactored and legacy FIA tilers."""
    group = num_heads // num_kv_heads
    batch_heads = len(sequences) * num_kv_heads
    q = max(qlen for qlen, _ in sequences)
    kv = max(klen for _, klen in sequences)
    # GetS2SizeForPageAttention uses the maximum *actual* block count.
    # The entire reservation applies only to maximum-workspace queries.
    eff_s2 = _align_up(kv, block_size) if paged else kv
    bn = min(batch_heads, aic_count)
    footprint = bn * eff_s2 * (head_dim + v_head_dim) * ARCH35_BF16_BYTES
    # fia_tiling_nonquant_gqa.cpp:105-174,359-389. A right-aligned
    # causal mask is supported. L2 here is the raw platform capacity.
    priority28 = (
        not (window or sinks or antiquant or mxfp8) and head_dim == v_head_dim == ARCH35_GQA_DIM_128
        and dtype in FIA_DTYPE_ALIASES_SC and layout in {"TND", "BSH", "BSND", "BNSD"}
        and ARCH35_L2_PRESSURE_FACTOR * footprint < l2_bytes
    )
    is_ifa = q == 1
    # ComputeLoopParams: IFA can merge G and S1 without being PFA-merged.
    # Only CheckPFAMergeSupport excludes the legacy FlashDecode path.
    pfa = (not priority28 and not mxfp8 and group > 1
           and q * group < ARCH35_PFA_MERGE_QG_LIMIT
           and (antiquant or all(qlen == q for qlen, _ in sequences)))
    merge = (qfa_merge if mxfp8 else is_ifa if antiquant else priority28 or pfa or is_ifa)
    wide = v_head_dim > ARCH35_GQA_DIM_128
    if mxfp8:
        outer = ARCH35_SOUTER_64
        inner = ARCH35_SINNER_256 if v_head_dim == ARCH35_WIDE_PANEL else ARCH35_SINNER_512
    elif antiquant:
        # fused_infer_attention_score_tiling_impl.cpp:882-910, CV ratio 2.
        outer = ARCH35_SOUTER_32 if merge and not is_ifa else ARCH35_SOUTER_16
        if head_dim <= ARCH35_SMALL_DIM:
            inner = ARCH35_SINNER_512 if merge and not is_ifa else ARCH35_SINNER_1024
        else:
            inner = (ARCH35_SINNER_512 if head_dim <= ARCH35_GQA_DIM_128 else
                     ARCH35_SINNER_256 if head_dim <= ARCH35_WIDE_PANEL else ARCH35_SINNER_128)
    else:
        small_head = (q <= ARCH35_SOUTER_64 and eff_s2 > ARCH35_SINNER_128
                      and (not window or window > ARCH35_SINNER_128))
        merged_layout = pfa and layout in {"TND", "BSH", "BSND"}
        short_tile = ((not wide and (small_head or merged_layout)) or
                      (wide and not is_ifa and merged_layout and v_head_dim <= ARCH35_WIDE_PANEL))
        outer = ARCH35_SOUTER_32 if short_tile else ARCH35_SOUTER_64
        inner = ARCH35_SINNER_256 if short_tile else ARCH35_SINNER_128
    m = outer * ARCH35_CV_RATIO
    streams, packed = (num_kv_heads, group) if merge else (num_heads, 1)
    out_split = False
    splits = 1
    max_cost = 0
    # Priority-28 and MXFP8 use split_core_v2 with different FD criteria.
    fd_used_vec_num = 0
    if priority28 or mxfp8:
        rows = _build_rows(sequences, streams, packed, m, inner, causal=causal, is_s1g=layout != "BNSD")
        used, max_cost, splits, fd, fd_tasks = _search_split_core(
            rows, aic_count, stream_k=priority28 or qfa_merge,
            fd_tolerance_blocks=ARCH35_FD_TOLERANCE_BLOCKS if priority28 else ARCH35_MX_FD_TOLERANCE,
            fd_least_blocks=ARCH35_FD_LEAST_BLOCKS if priority28 else ARCH35_MX_FD_LEAST,
            full_block_cost=block_cost(min(q * packed, m), inner),
        )
        blocks = sum(row.tiles for row in rows)
        fd_used_vec_num = _arch35_fd_used_vecs(fd_tasks, used) if fd else 0
    else:
        # Priority-999 CheckS1OutSplit counts the longest live KV
        # sequences first, stopping after at most one group per AIC.
        if not (window or sinks or merge or antiquant) and q >= m:
            live = sum(klen * min(num_kv_heads, aic_count - idx * num_kv_heads)
                       for idx, klen in enumerate(sorted((kv for _, kv in sequences), reverse=True))
                       if idx * num_kv_heads < aic_count)
            out_split = (live * (head_dim + v_head_dim) * ARCH35_BF16_BYTES * ARCH35_L2_PRESSURE_FACTOR >= l2_bytes)
        blocks = streams * sum(ceil(qlen * packed / m) for qlen, _ in sequences)
        used = min(aic_count, blocks)
        # ApplySplitStrategy: isIFAFlag_ && !pfaMergeFlag_ && CheckFlashDecode.
        # The local PFA merge gate remains in force for sliding windows and sinks.
        loop_count = batch_heads * ceil(group / outer)
        min_kv = 2 * inner if antiquant else ARCH35_SINNER_256
        if (is_ifa and not pfa and loop_count < ARCH35_FD_BN_RATIO * aic_count
                and kv >= min_kv and (group == 1 or kv >= ARCH35_FD_GQA_MIN_KV)):
            # SplitS2 rounds after multiplying B*N by G + Souter - 1.
            loops = batch_heads * (group + outer - 1) // outer
            splits = max(1, min(aic_count // loops, eff_s2 // max(ARCH35_SINNER_256, inner)))
            used = min(aic_count, blocks * splits)
        fd = splits > 1
        if fd:
            fd_tasks = tuple(
                (min(m, qlen * packed - r_idx * m), splits)
                for qlen, _ in sequences
                for _ in range(streams)
                for r_idx in range(ceil(qlen * packed / m))
            )
            fd_used_vec_num = _arch35_fd_used_vecs(fd_tasks, used)
    return CorePartition(
        m_tile=m, s2_tile=inner, used_cores=used, fd_splits_per_row=splits,
        fd_enabled=fd, s1_out_split=out_split, pfa_merge=pfa, merge_group=merge,
        legacy=not (priority28 or mxfp8), max_core_cost=max_cost, total_blocks=blocks,
        max_blocks_per_core=ceil(blocks / max(1, used)), ub_souter_rows=outer,
        tiling_key=_tiling_key("arch35_fia", is_decode=is_decode, head_dim=head_dim, v_head_dim=v_head_dim, dtype=dtype),
        c2_via_gm=wide,
        fd_used_vec_num=fd_used_vec_num,
    )
