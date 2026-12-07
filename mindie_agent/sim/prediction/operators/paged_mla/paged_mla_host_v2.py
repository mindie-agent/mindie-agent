# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source SplitCoreV2 ownership for q1 dense, unmasked paged MLA.

[Role] Select AIC KV segments and AIV reduction heads from actual geometry.
[Invariants] Integer dimension scores select ownership, never elapsed service.
  Zero-KV graph padding changes storage/endpoints, not active attention work.
[Timeouts & Locks] O(batch + owners) storage; bounded physical-core search.
[Side-Effect Policy] Pure metadata; no observations, compiler or device access.
"""
import sys
from collections import Counter
from dataclasses import dataclass
from math import gcd, isqrt
from typing import TypedDict

from mindie_agent.sim.ir import DieMicroarchSpec

FD_FULL_S2_COST = 20
FD_MIN_SAVED_TILE_COST = 9
FD_M_BLOCK_COST = 6
FD_M_BLOCK_ROWS = 16
FD_S2_BLOCK_COST = 10
FD_S2_BLOCK_ROWS = 64
FIA_DECODE_KEY_TILE = 128
INVERSE_TRIANGULAR_DISCRIMINANT_SCALE = 4

POLICY = 'source_split_core_v2'
SOURCE = {
    'repository': 'cann/ops-transformer',
    'revision': 'a3925fd49cd256ad478d2faf983bf2961b8ae2c8',
    'path': 'attention/common/op_host/split_core_v2.cpp',
    'sha256': '2281771228e15ce82b6881417679a57e0dacc69662f5e51217588041809fc78d',
    'caller': 'attention/fused_infer_attention_score/op_host/arch35/fia_tiling_nonquant_mla.cpp',
    'caller_lines': '297-309,359-361',
    'domain': 'q1; N2=1; heads<=64; no mask; M64/KV128; fdTolerance=9',
}


class _SplitTask(TypedDict):
    sequence: int
    m_tile: int
    splits: int


class _NativeHostDispatch(TypedDict):
    used_aic: int
    ends: list[list[int]]
    fd: list[_SplitTask]
    fd_aiv: list[list[int]]


class SourceDispatch(TypedDict):
    contexts: list[int]
    heads: int
    aic_owner_segments: list[list[list[int]]]
    aiv_merge_segments: list[list[int]]
    native_host: _NativeHostDispatch


def source_dispatch(
    contexts: tuple[int, ...], heads: int, cores: int, capacity: int | None = None,
) -> SourceDispatch:
    """Specialize the original batch/row/block assignment to one M row.

    q1 with <=64 heads has one M tile per sequence, so whole-batch and
    whole-row assignment coincide. No tensor or tile list is materialized.
    The source's no-FD alternative and FD head partition remain independent.
    """
    if not contexts or cores < 1:
        raise ValueError("paged_mla_dispatch_owner_domain")
    sizes = tuple((c + FIA_DECODE_KEY_TILE) // FIA_DECODE_KEY_TILE for c in contexts)
    normal = FD_M_BLOCK_COST * ((heads + (FD_M_BLOCK_ROWS - 1)) // FD_M_BLOCK_ROWS) + FD_FULL_S2_COST
    tails = tuple(FD_M_BLOCK_COST * ((heads + (FD_M_BLOCK_ROWS - 1)) // FD_M_BLOCK_ROWS) + FD_S2_BLOCK_COST * (((c % FIA_DECODE_KEY_TILE) + FD_S2_BLOCK_ROWS) // FD_S2_BLOCK_ROWS)
                  for c in contexts)
    costs = tuple((n - 1) * normal + tail for n, tail in zip(sizes, tails, strict=True))
    total = sum(costs)

    def assign(count: int, stream_k: bool) -> tuple[list[list[int]], int]:
        seq = tile = 0
        remaining, maximum, ends = total, 0, []
        for owner in range(count):
            if seq == len(sizes):
                break
            limit = remaining // (count - owner)
            if not stream_k:
                limit = max(limit, max(costs))
            assigned = blocks = 0
            while seq < len(sizes):
                whole = costs[seq] - tile * normal
                if assigned + whole > limit + tails[seq] // 2:
                    break
                assigned += whole
                blocks += sizes[seq] - tile
                seq, tile = seq + 1, 0
            if seq < len(sizes) and stream_k:
                current = tails[seq] if tile == sizes[seq] - 1 else normal
                take = max(0, (limit + current // 2 - assigned) // current)
                assigned += take * current
                blocks += take
                tile += take
                if blocks == 0:
                    assigned, tile = current, tile + 1
                    if tile == sizes[seq]:
                        seq, tile = seq + 1, 0
            remaining -= assigned
            maximum = max(maximum, assigned)
            ends.append([seq, 0, tile])
        return ends, maximum

    maximum = min(cores, sum(sizes))
    minimum = min((isqrt(INVERSE_TRIANGULAR_DISCRIMINANT_SCALE * sum(sizes) + 1) + 1) // 2, maximum)
    best, best_cost = assign(minimum, True)
    for count in range(minimum + 1, maximum + 1):
        ends, cost = assign(count, True)
        if cost < best_cost:
            best, best_cost = ends, cost

    def owners(ends: list[list[int]]) -> list[list[list[int]]]:
        previous, result = (0, 0), []
        for seq, _, tile in ends:
            rows = []
            for index in range(previous[0], min(seq + 1, len(sizes))):
                start = previous[1] if index == previous[0] else 0
                end = tile if index == seq else sizes[index]
                if end > start:
                    rows.append([index, start, end - start])
            result.append(rows)
            previous = seq, tile
        return result

    assigned = owners(best)
    counts = Counter(row[0] for rows in assigned for row in rows)
    if any(n > 1 for n in counts.values()):
        no_fd, no_fd_cost = assign(len(best), False)
        # CheckChooseWithFd uses the actual M row, not the capacity M64.
        if no_fd_cost - FD_MIN_SAVED_TILE_COST * normal <= best_cost:
            best, assigned = no_fd, owners(no_fd)
            counts = Counter(row[0] for rows in assigned for row in rows)

    fd: list[_SplitTask] = [{'sequence': seq, 'm_tile': 0, 'splits': n}
          for seq, n in sorted(counts.items()) if n > 1]
    fd_aiv, merge = [], []
    if fd:
        vectors = 2 * len(best)
        average = (sum(row['splits'] * heads for row in fd) + vectors - 1) // vectors
        empty = vectors - len(fd)
        for task, row in enumerate(fd):
            if not empty:
                width, count = heads, 1
            else:
                count = max(row['splits'] * heads // average, 1)
                width = (heads + count - 1) // count
                count = min((heads + width - 1) // width, empty + 1)
            for index in range(count):
                start = index * width
                length = width if index + 1 < count else heads - start
                fd_aiv.append([task, start, length])
                merge.append([row['sequence'], start, length])
            empty -= count - 1

    # The source traverses trailing zero-KV rows before the terminal endpoint.
    best[-1][0] = len(contexts) if capacity is None else capacity
    return {'contexts': list(contexts), 'heads': heads,
            'aic_owner_segments': assigned, 'aiv_merge_segments': merge,
            'native_host': {'used_aic': len(best), 'ends': best, 'fd': fd, 'fd_aiv': fd_aiv}}


FP32_BYTES = 4
CUBE_FACE_ROWS = 16
NZ_BLOCK_BYTES = 32


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def align_bytes(value: int, alignment: int = NZ_BLOCK_BYTES) -> int:
    return ceil_div(value, alignment) * alignment


# Upstream CANN FIA & FlashMLA broadcast 8 FP32 copies each of max and sum (64 B/head).
FD_SOFTMAX_STATE_SCALARS = 16
FD_REDUCE_HEAD_GRAIN = 8


# CANN split_core / split_core_v2 host tiling constants (split_core.cpp, split_core_v2.cpp).
FIA_COST_M_WEIGHT = 6
FIA_COST_M_GRAIN = 16
FIA_COST_S2_WEIGHT = 10
FIA_COST_S2_GRAIN = 64
FIA_TOLERANCE_DIVISOR = 2
FIA_MIN_CORE_OFFSET_NUM = 1
FIA_MIN_CORE_OFFSET_DEN = 4
FIA_MIN_CORE_ROUND_NUM = 1
FIA_MIN_CORE_ROUND_DEN = 2
FIA_ARCH22_M_TILE = 256
FIA_ARCH22_M_TILE_MIN = 128
FIA_ARCH22_S2_TILE = 512
FIA_ARCH35_M_TILE = 64
FIA_ARCH35_S2_TILE = 128
FIA_ARCH35_FD_TOLERANCE_BLOCKS = 9


# Arch35 FIA MLA CopyKeyAndRopeTile issues two plane copies (fia_block_cube_noquant_mla.h:257,270).
ARCH35_MLA_PLANE_COPY_CALLS = 2


def fixpipe_rectangle_bytes(rows: int, columns: int) -> int:
    """Dual-destination FixPipe divides even M rows across the two AIVs."""
    return align_bytes(rows, 2) * align_bytes(columns * FP32_BYTES)


def decode_block_faces(
    arch: DieMicroarchSpec, m_tiles: int, n_tiles: int, operand_face_bytes: int,
) -> tuple[int, int]:
    """Size the M/N block in faces with K streamed in whole fractals."""
    accumulator_faces = arch.l0c_bytes // (CUBE_FACE_ROWS ** 2 * FP32_BYTES)
    m_limit = min(m_tiles, arch.l0a_bytes // operand_face_bytes)
    n_limit = min(n_tiles, arch.l0b_bytes // operand_face_bytes)
    if min(accumulator_faces, m_limit, n_limit) <= 0:
        raise ValueError("mla_decode_tile_exceeds_l0_capacity")
    # Start from a balanced accumulator and use spare capacity when one axis is short.
    m_faces = min(m_limit, max(isqrt(accumulator_faces), accumulator_faces // n_limit))
    n_faces = min(n_limit, accumulator_faces // m_faces)
    return m_faces, n_faces


@dataclass(frozen=True, slots=True)
class _FiaRowSpec:
    seq: int
    m_block: int
    m_rows: int
    tiles: int
    normal_cost: int
    tail_cost: int
    total_cost: int


@dataclass(frozen=True, slots=True)
class _FiaHostPlan:
    """Resolved CANN SplitCore / SplitCore_v2 host schedule for FIA MLA."""

    m_tile: int
    s2_tile: int
    used_cores: int
    fd_enabled: bool
    max_splits: int
    core_slices: tuple[tuple[tuple[int, int, int, int], ...], ...]
    row_splits: dict[tuple[int, int], int]
    fd_reducers: tuple[tuple[tuple[int, int, int, int, int], ...], ...]


def _fia_block_cost(m_rows: int, s2_cols: int) -> int:
    return (
        FIA_COST_M_WEIGHT * ceil_div(m_rows, FIA_COST_M_GRAIN)
        + FIA_COST_S2_WEIGHT * ceil_div(s2_cols, FIA_COST_S2_GRAIN)
    )


def _eval_fia_split_core(
    rows: tuple[_FiaRowSpec, ...],
    batch_ends: tuple[int, ...],
    core_num: int,
    *,
    stream_k: bool,
    cost_limit: int | None = None,
) -> tuple[int, int, tuple[tuple[tuple[int, int, int, int], ...], ...], list[int]]:
    """Replay CANN SplitCore / SplitCore_v2 (AssignByBatch -> Row -> Block -> Force)."""
    n_rows = len(rows)
    total_cost = sum(r.total_cost for r in rows)
    if core_num <= 0 or total_cost <= 0 or n_rows == 0:
        return 1, 0, ((),), [1] * n_rows
    max_m_cost = max(r.total_cost for r in rows)
    batch_of = [0] * n_rows
    batch_costs = [0] * len(batch_ends)
    batch_blocks = [0] * len(batch_ends)
    batch_last = [0] * len(batch_ends)
    prev_end = 0
    for b_idx, b_end in enumerate(batch_ends):
        for r_i in range(prev_end, b_end):
            batch_of[r_i] = b_idx
            batch_costs[b_idx] += rows[r_i].total_cost
            batch_blocks[b_idx] += rows[r_i].tiles
        batch_last[b_idx] = rows[b_end - 1].tail_cost
        prev_end = b_end

    r_idx = tile_idx = 0
    b_idx = 0
    b_rem_cost, b_rem_blocks = batch_costs[0], batch_blocks[0]
    r_rem_cost, r_rem_tiles = rows[0].total_cost, rows[0].tiles
    unassigned = total_cost
    max_cost = 0
    splits = [0] * n_rows
    all_slices: list[tuple[tuple[int, int, int, int], ...]] = []

    def _reload_row() -> None:
        nonlocal b_idx, b_rem_cost, b_rem_blocks, r_rem_cost, r_rem_tiles
        if r_idx >= n_rows:
            return
        new_b = batch_of[r_idx]
        if new_b != b_idx:
            b_idx = new_b
            b_rem_cost, b_rem_blocks = batch_costs[b_idx], batch_blocks[b_idx]
        r_rem_cost, r_rem_tiles = rows[r_idx].total_cost, rows[r_idx].tiles

    for c_idx in range(core_num):
        if cost_limit is not None and max_cost > cost_limit:
            return len(all_slices), max_cost, tuple(all_slices), splits
        if r_idx >= n_rows or unassigned <= 0:
            break
        avg = unassigned // (core_num - c_idx)
        limit = avg if stream_k else max(avg, max_m_cost)
        cur_cost = cur_blocks = 0
        c_slices: list[tuple[int, int, int, int]] = []

        # 1. AssignByBatch
        while r_idx < n_rows and cur_cost + b_rem_cost <= limit + batch_last[b_idx] // FIA_TOLERANCE_DIVISOR:
            b_end = batch_ends[b_idx]
            for k in range(r_idx, b_end):
                st = tile_idx if k == r_idx else 0
                cnt = rows[k].tiles - st
                if cnt > 0:
                    c_slices.append((rows[k].seq, rows[k].m_block, st, cnt))
                    splits[k] += 1
            cur_cost += b_rem_cost
            cur_blocks += b_rem_blocks
            r_idx, tile_idx = b_end, 0
            _reload_row()

        # 2. AssignByRow
        while r_idx < n_rows and cur_cost + r_rem_cost <= limit + rows[r_idx].tail_cost // FIA_TOLERANCE_DIVISOR:
            r = rows[r_idx]
            c_slices.append((r.seq, r.m_block, tile_idx, r_rem_tiles))
            splits[r_idx] += 1
            cur_cost += r_rem_cost
            cur_blocks += r_rem_tiles
            b_rem_cost -= r_rem_cost
            b_rem_blocks -= r_rem_tiles
            r_idx, tile_idx = r_idx + 1, 0
            _reload_row()

        # 3. AssignByBlock
        if stream_k and r_idx < n_rows:
            r = rows[r_idx]
            st = tile_idx
            while tile_idx < r.tiles:
                t_cost = r.tail_cost if tile_idx == r.tiles - 1 else r.normal_cost
                if cur_cost + t_cost <= limit + t_cost // FIA_TOLERANCE_DIVISOR:
                    cur_cost += t_cost
                    cur_blocks += 1
                    tile_idx += 1
                    r_rem_cost -= t_cost
                    r_rem_tiles -= 1
                    b_rem_cost -= t_cost
                    b_rem_blocks -= 1
                else:
                    break
            if tile_idx > st:
                c_slices.append((r.seq, r.m_block, st, tile_idx - st))
                splits[r_idx] += 1
                if tile_idx == r.tiles:
                    r_idx, tile_idx = r_idx + 1, 0
                    _reload_row()

        # 4. ForceAssign
        if cur_blocks == 0 and r_idx < n_rows:
            r = rows[r_idx]
            if stream_k:
                t_cost = r.tail_cost if tile_idx == r.tiles - 1 else r.normal_cost
                c_slices.append((r.seq, r.m_block, tile_idx, 1))
                splits[r_idx] += 1
                cur_cost += t_cost
                cur_blocks = 1
                tile_idx += 1
                r_rem_cost -= t_cost
                r_rem_tiles -= 1
                b_rem_cost -= t_cost
                b_rem_blocks -= 1
                if tile_idx == r.tiles:
                    r_idx, tile_idx = r_idx + 1, 0
                    _reload_row()
            else:
                c_slices.append((r.seq, r.m_block, tile_idx, r_rem_tiles))
                splits[r_idx] += 1
                cur_cost += r_rem_cost
                cur_blocks += r_rem_tiles
                b_rem_cost -= r_rem_cost
                b_rem_blocks -= r_rem_tiles
                r_idx, tile_idx = r_idx + 1, 0
                _reload_row()

        all_slices.append(tuple(c_slices))
        max_cost = max(max_cost, cur_cost)
        unassigned -= cur_cost

    return max(1, len(all_slices)), max_cost, tuple(all_slices), splits


def _assign_fia_fd_reducers(
    fd_tasks: tuple[tuple[int, int, int, int], ...],
    used_cores: int,
    aiv_per_aic: int,
    *,
    is_arch35: bool,
) -> tuple[tuple[tuple[int, int, int, int, int], ...], ...]:
    """Replay CANN SplitFD AIV assignment (split_core.cpp:659, split_core_v2.cpp:625)."""
    if not fd_tasks:
        return ()
    max_vectors = max(1, used_cores * max(1, aiv_per_aic))
    if is_arch35:
        total_load = sum(m_rows * sp for _, _, m_rows, sp in fd_tasks)
        avg_load = max(1, ceil_div(total_load, max_vectors))
        empty_vecs = max(0, max_vectors - len(fd_tasks))
        groups: list[tuple[tuple[int, int, int, int, int], ...]] = []
        for seq, m_block, m_rows, sp in fd_tasks:
            if empty_vecs == 0:
                groups.append(((seq, m_block, 0, m_rows, sp),))
                continue
            v_num = max(1, (sp * m_rows) // avg_load)
            avg_m = ceil_div(m_rows, v_num)
            v_num = min(ceil_div(m_rows, avg_m), empty_vecs + 1)
            for vid in range(v_num):
                h_off = vid * avg_m
                ch_h = min(avg_m, m_rows - h_off)
                groups.append(((seq, m_block, h_off, ch_h, sp),))
            empty_vecs -= v_num - 1
        return tuple(groups)

    units: list[tuple[int, int, int, int, int]] = []
    for seq, m_block, m_rows, sp in fd_tasks:
        parts = ceil_div(m_rows, FD_REDUCE_HEAD_GRAIN)
        for p in range(parts):
            h_off = p * FD_REDUCE_HEAD_GRAIN
            units.append((seq, m_block, h_off, min(FD_REDUCE_HEAD_GRAIN, m_rows - h_off), sp))
    vectors = min(len(units), max_vectors)
    load = sum(u[4] for u in units)
    threshold = load / vectors
    current = 0
    a22_groups: list[tuple[tuple[int, int, int, int, int], ...]] = []
    cur_group: list[tuple[int, int, int, int, int]] = []
    for unit in units:
        sp = unit[4]
        if (current > 0 and len(a22_groups) + 1 < vectors
                and sp > (threshold - current) * FIA_TOLERANCE_DIVISOR):
            a22_groups.append(tuple(cur_group))
            load -= current
            threshold = load / (vectors - len(a22_groups))
            current = 0
            cur_group = []
        cur_group.append(unit)
        current += sp
    if cur_group:
        a22_groups.append(tuple(cur_group))
    return tuple(a22_groups)


def resolve_fia_host_plan(
    *,
    sequences: tuple[tuple[int, int], ...],
    physical_heads: int,
    aic_count: int,
    aiv_per_aic: int = 2,
    is_arch35: bool,
    page_size: int = 0,
    paged: bool = False,
    s2_tile: int | None = None,
) -> _FiaHostPlan:
    """Replay CANN Arch22/Arch35 FIA MLA tiling, SplitCore, and SplitFD reducer mapping."""
    batch = len(sequences)
    max_s1 = max((q for q, _ in sequences), default=1)
    if is_arch35:
        resolved_s2 = (
            min(FIA_ARCH35_S2_TILE, int(s2_tile))
            if s2_tile is not None and int(s2_tile) > 0
            else FIA_ARCH35_S2_TILE
        )
        m_tile, s2_tile_width, tol = FIA_ARCH35_M_TILE, resolved_s2, FIA_ARCH35_FD_TOLERANCE_BLOCKS
    else:
        s2_tile_width = (
            min(FIA_ARCH22_S2_TILE, int(s2_tile))
            if s2_tile is not None and int(s2_tile) > 0
            else FIA_ARCH22_S2_TILE
        )
        # fia_tiling_nonquant_mla.cpp:277-282 rounds S2 down to a multiple of PA blockSize.
        if paged and page_size > 0 and s2_tile_width > page_size and s2_tile_width % page_size != 0:
            s2_tile_width = (s2_tile_width // page_size) * page_size
        m_tile = FIA_ARCH22_M_TILE
        same_kv = len({kv for _, kv in sequences}) == 1
        s1_g = max_s1 * physical_heads
        if batch > 0 and aic_count > 0 and batch % aic_count != 0 and same_kv:
            lcm_val = (batch // gcd(batch, aic_count)) * aic_count
            split_of_s1g = lcm_val // batch
            if split_of_s1g > 0 and s1_g % split_of_s1g == 0:
                cand = s1_g // split_of_s1g
                if FIA_ARCH22_M_TILE_MIN <= cand <= m_tile:
                    m_tile = cand
        tol = 0

    rows_list: list[_FiaRowSpec] = []
    batch_ends: list[int] = []
    for seq, (q_len, kv_len) in enumerate(sequences):
        if q_len <= 0 or kv_len <= 0:
            continue
        total_m = q_len * physical_heads
        m_blocks = ceil_div(total_m, m_tile)
        tiles = ceil_div(kv_len, s2_tile_width)
        tail_s2 = kv_len - (tiles - 1) * s2_tile_width
        for m_idx in range(m_blocks):
            m_rows = min(m_tile, total_m - m_idx * m_tile)
            n_cost = _fia_block_cost(m_rows, s2_tile_width)
            t_cost = _fia_block_cost(m_rows, tail_s2)
            rows_list.append(_FiaRowSpec(seq, m_idx, m_rows, tiles, n_cost, t_cost, (tiles - 1) * n_cost + t_cost))
        batch_ends.append(len(rows_list))
    rows = tuple(rows_list)
    b_ends = tuple(batch_ends)
    total_blocks = sum(r.tiles for r in rows)
    if total_blocks <= 0:
        return _FiaHostPlan(m_tile, s2_tile_width, 1, False, 1, ((),), {}, ())

    max_core = min(aic_count, total_blocks)
    root = isqrt(total_blocks * FIA_MIN_CORE_OFFSET_DEN + FIA_MIN_CORE_OFFSET_NUM)
    min_core = max(1, min((root + FIA_MIN_CORE_ROUND_NUM) // FIA_MIN_CORE_ROUND_DEN, max_core))
    best_used, best_cost, best_splits = 1, sys.maxsize, [1] * len(rows)
    best_slices: tuple[tuple[tuple[int, int, int, int], ...], ...] = ((),)
    for cores in range(min_core, max_core + 1):
        used, m_cost, slices, splits = _eval_fia_split_core(
            rows, b_ends, cores, stream_k=True, cost_limit=best_cost,
        )
        if m_cost < best_cost:
            best_used, best_cost, best_slices, best_splits = used, m_cost, slices, splits

    fd_on = max(best_splits, default=1) > 1
    if fd_on and tol > 0:
        no_used, no_cost, no_slices, no_splits = _eval_fia_split_core(rows, b_ends, best_used, stream_k=False)
        full_cost = _fia_block_cost(min(max_s1 * physical_heads, m_tile), s2_tile_width)
        if not ((no_cost - tol * full_cost) > best_cost):
            best_used, best_slices, best_splits, fd_on = no_used, no_slices, no_splits, False

    row_splits = {(r.seq, r.m_block): sp for r, sp in zip(rows, best_splits, strict=True)}
    fd_tasks = tuple(
        (r.seq, r.m_block, r.m_rows, sp)
        for r, sp in zip(rows, best_splits, strict=True) if sp > 1
    )
    fd_reducers = _assign_fia_fd_reducers(fd_tasks, best_used, aiv_per_aic, is_arch35=is_arch35)
    return _FiaHostPlan(
        m_tile, s2_tile_width, best_used, fd_on, max(best_splits, default=1),
        best_slices, row_splits, fd_reducers,
    )
