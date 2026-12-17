# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compression windows and physical S1/S2 ownership for LightningIndexer.

[Role] Distinguish a V1 whole-row assignment from QLI V2 metadata splits.
[Invariants] Only contiguous, nonempty panel ranges become Cube work. The
  final partial panel is clipped to the valid cache rows before any traffic
  is charged. Sentinel top-k slots never become KV rows.
[Timeouts & Locks] Linear in query groups and owners, not Q times K.
[Side-Effect Policy] Pure integer arithmetic on immutable geometry.

The operator geometry follows ops-transformer 9.3.0, attention/
lightning_indexer/op_kernel/arch22/lightning_indexer_kernel_arch22.h
(InitTilingData and SplitCore), and quant_lightning_indexer_v2_metadata/
op_kernel_aicpu/quant_lightning_indexer_v2_metadata_aicpu.cpp
(CalcSplitInfo, CalcCost and AssignBlockToCore).
"""

from __future__ import annotations

from dataclasses import dataclass

from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.ir.total_values import Slot

# V1 preserves an integral 8k candidate store per AIV. For k above 2k
# the host assigns an entire query group to one Cube without an S2 cut.
V1_S2_ROWS = 512
V1_S1_ROWS = 8
V1_TOPK_LIMIT = 2048
_V1_CANDIDATE_CAPACITY = 8192
_QLI_S1_ROWS = 4
_QLI_SMALL_S1_ROWS = 2
_QLI_SMALL_S1_THRESHOLD = 6144
_QLI_ARCH22_S2_ROWS = 2048
_QLI_ARCH35_S2_ROWS = 128
# QLI metadata enables cross-core reduction only above five S2 panels.
_LD_MIN_PANELS = 5
_V2_LARGE_HEADS = 32
# Dimensionless scheduler costs in units of 16 rows and 64 columns.
_COST_M_TILE = 16
_COST_N_TILE = 64
_COST_M_WEIGHT = 6
_COST_N_WEIGHT = 10


@dataclass(frozen=True, slots=True)
class IndexPartition:
    """The same query can have several disjoint fragments on separate AICs."""

    widths: tuple[int, ...]
    segments: tuple[tuple[int, range], ...]


@dataclass(frozen=True, slots=True)
class IndexSchedule:
    group_size: int
    panel_rows: int
    groups: tuple[IndexPartition, ...]
    aic: tuple[int, ...]
    aiv: tuple[int, ...]

    @property
    def split_groups(self) -> tuple[IndexPartition, ...]:
        return tuple(group for group in self.groups if len(group.segments) > 1)


def _ceil(rows: int, width: int) -> int:
    return (rows + width - 1) // width


@dataclass(frozen=True, slots=True)
class CompressionWindow:
    """CONTINUOUS cache mode. History counts D-wide streams, not full 2*coff rows."""

    completed: int
    history: int
    groups: int
    pages: int


def compression_window(
    *, tokens: int, ratio: int, expansion: int, page: int, batch: int,
    spans: tuple[tuple[int, int], ...], declared: int, history: Slot[int],
) -> CompressionWindow:
    """CompressorBlockVector::ReadState / SaveState, including overlap.

    As for index_schedule, each span gives query count and total length
    *including* the current tokens. The first incomplete block needs the
    suffix in the cache. With overlap the left block uses the other D-wide
    half. Missing predecessors at the beginning of a request are zero-filled
    on chip. A projected pool can carry just a completion count, in which
    case charge only the history needed to complete those groups.
    """
    if min(tokens, ratio, expansion, page, batch) <= 0 or declared < 0:
        raise ValueError("compressor_window_invalid_extent")
    if not spans and history.present and batch == 1:
        spans = ((tokens, history.value + tokens),)
    if not spans:
        previous = max(0, declared * ratio - tokens)
        groups = max(_ceil(tokens, ratio), min(batch, tokens), declared)
        return CompressionWindow(declared, previous * expansion, groups, max(min(batch, tokens), _ceil(tokens, page)))
    if sum(q for q, _ in spans) != tokens or any(q < 0 or end < q for q, end in spans):
        raise ValueError("compressor_request_span_mismatch")
    completed = fetched = groups = pages = 0
    for q, end in spans:
        if not q:
            continue
        start = end - q
        base = start // ratio * ratio
        done = end // ratio - start // ratio
        completed += done
        groups += _ceil(end - base, ratio)
        first = start
        if done:
            first = base
            fetched += start - base
            if expansion > 1:
                first = max(0, base - ratio)
                # A second completed group also uses the initial partial
                # block's left-half channels, independent of its right half.
                left_end = min(start, (end // ratio - 1) * ratio)
                fetched += (expansion - 1) * (left_end - first)
        pages += _ceil(end, page) - first // page
    return CompressionWindow(completed, fetched, groups, pages)


_FP32_BLOCK_ELEMENTS = 8   # 32 B DataCopy block
_FP32_REPEAT_ELEMENTS = 64  # 256 B Vector repeat


def compressor_vector_owners(groups: int, width: int, aivs: int, *, split_k: bool) -> int:
    """Arch35 compressor_block_vec.h CalcGroupInfo / CalcTaskDistribution."""
    max_columns = 1 << (aivs.bit_length() - 1)
    columns = min(max_columns, 1 << (_ceil(aivs, groups) - 1).bit_length())
    chunk = max(width // columns, _FP32_REPEAT_ELEMENTS if split_k else _FP32_BLOCK_ELEMENTS)
    lanes = max(1, min(columns, width // chunk))
    return lanes * min(aivs // lanes, groups)


def _group_widths(
    spec: SparseIndexerKernelSpec, spans: tuple[tuple[int, int], ...], size: int,
) -> tuple[tuple[int, ...], ...]:
    result: list[tuple[int, ...]] = []
    for count, context in spans:
        for start in range(0, count, size):
            widths = tuple(
                min(spec.scanned_rows, max(0, context - count + row + 1 if spec.causal else context)
                    // spec.compress_ratio)
                for row in range(start, min(count, start + size))
            )
            if widths[-1]:
                result.append(widths)
    return tuple(result)


def _v1_owners(widths: tuple[tuple[int, ...], ...], cores: int, split: bool) -> tuple[IndexPartition, ...]:
    """Balance consecutive whole 512-key panels, or whole groups for large k."""
    counts = tuple(_ceil(group[-1], V1_S2_ROWS) if split else 1 for group in widths)
    base, extra = divmod(sum(counts), cores)
    owner = 0
    capacity = base + (owner < extra)
    result: list[IndexPartition] = []
    for group, count in zip(widths, counts, strict=True):
        pieces: list[tuple[int, range]] = []
        consumed = 0
        while consumed < count:
            take = min(capacity, count - consumed)
            start = consumed * V1_S2_ROWS
            consumed += take
            stop = group[-1] if consumed == count else consumed * V1_S2_ROWS
            pieces.append((owner, range(start, stop)))
            capacity -= take
            if not capacity:
                owner += 1
                capacity = base + (owner < extra)
        result.append(IndexPartition(group, tuple(pieces)))
    return tuple(result)


def _qli_owners(
    widths: tuple[tuple[int, ...], ...], heads: int, panel: int, cores: int, split: bool,
) -> tuple[IndexPartition, ...]:
    """Partition a cost prefix at panel boundaries using half-block tolerance.

    Full-width panels in a row have the same cost. A run-length calculation
    preserves the metadata scheduler's rounding without iterating every key.
    """
    row_costs: list[tuple[int, int, int]] = []
    for group in widths:
        full, tail = divmod(group[-1], panel)
        head_cost = _COST_M_WEIGHT * _ceil(len(group) * heads, _COST_M_TILE)
        cost = head_cost + _COST_N_WEIGHT * _ceil(panel, _COST_N_TILE)
        final = head_cost + _COST_N_WEIGHT * _ceil(tail, _COST_N_TILE) if tail else 0
        row_costs.append((full, cost, final))
    remaining = sum(full * cost + final for full, cost, final in row_costs)
    largest = max((full * cost + final for full, cost, final in row_costs), default=0)
    minimum = 0 if split else largest
    owner = used = 0
    limit = max(minimum, remaining // cores)
    result: list[IndexPartition] = []
    for group, (full, cost, final) in zip(widths, row_costs, strict=True):
        pieces: list[tuple[int, range]] = []
        start = 0
        while start < group[-1]:
            finish = group[-1]
            amount = full * cost + final
            last = final or cost
            if used + amount > limit + last // 2:
                take = min(full, max(0, (limit - used + cost // 2) // cost)) if split else 0
                # A core may not be skipped when less than one block fits.
                if not take and not used:
                    take = min(full, 1)
                if take:
                    finish = start + take * panel
                    amount = take * cost
                elif used:
                    finish = start
                    amount = 0
            if finish > start:
                pieces.append((owner, range(start, finish)))
                used += amount
                remaining -= amount
                full -= (finish - start) // panel
                start = finish
            if start < group[-1]:
                owner += 1
                if owner >= cores:
                    raise ValueError("indexer_metadata_core_overflow")
                limit = max(minimum, remaining // (cores - owner))
                used = 0
        result.append(IndexPartition(group, tuple(pieces)))
    return tuple(result)


def index_schedule(
    spec: SparseIndexerKernelSpec, spans: tuple[tuple[int, int], ...],
    aic: tuple[int, ...], aiv: tuple[int, ...], *, arch35: bool, v2: bool,
) -> IndexSchedule:
    """Apply actual stream partitions and allocate one vector lane for one S1 row."""
    if not aic or not aiv or spec.topk_items < 1 or spec.compress_ratio < 1:
        raise ValueError("indexer_schedule_requires_nonempty_partition")
    quantized = spec.query_dtype not in {"bf16", "fp16"}
    if arch35 or v2:
        small = (spec.topk_items > _QLI_SMALL_S1_THRESHOLD if v2 and quantized
                 else spec.topk_items > V1_TOPK_LIMIT or (v2 and spec.index_heads > _V2_LARGE_HEADS))
        size = _QLI_SMALL_S1_ROWS if arch35 and small else _QLI_S1_ROWS
        panel = _QLI_ARCH35_S2_ROWS if arch35 else _QLI_ARCH22_S2_ROWS
    else:
        size = V1_S1_ROWS if spec.topk_items <= V1_TOPK_LIMIT else (
            2 * (_V1_CANDIDATE_CAPACITY // spec.topk_items)
        )
        panel = V1_S2_ROWS
    if not size:
        raise ValueError("indexer_v1_candidate_store_overflow")
    widths = _group_widths(spec, spans, size)
    if v2:
        maximum = max((group[-1] for group in widths), default=0)
        split = not quantized or (maximum >= spec.topk_items and maximum > _LD_MIN_PANELS * panel)
        groups = _qli_owners(widths, spec.index_heads, panel, len(aic), split)
    else:
        groups = _v1_owners(widths, len(aic), not arch35 and spec.topk_items <= V1_TOPK_LIMIT)
    owners: set[int] = set()
    lanes: set[int] = set()
    for group in groups:
        for owner, _ in group.segments:
            owners.add(owner)
            for subcore in range(min(len(group.widths), 2)):
                lanes.add(2 * aic[owner] + subcore)
    if not lanes.issubset(aiv):
        raise ValueError("indexer_paired_vector_partition_incomplete")
    return IndexSchedule(size, panel, groups, tuple(aic[i] for i in sorted(owners)), tuple(sorted(lanes)))
