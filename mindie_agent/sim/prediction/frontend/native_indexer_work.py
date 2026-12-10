# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute declared native indexer tile geometry and operation counts."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from typing_extensions import TypeIs

from mindie_agent.sim.ir.leaf_specs import pool_index_publication_work, pool_index_wave_work
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.mechanism import Work
from mindie_agent.sim.prediction.runtime.memory_physics import (
    DirectionalAccessRecord,
    SectorCoverage,
)
from mindie_agent.sim.schema.common import dtype_bytes

BF16_ELEMENT_BYTES = 2


FP32_ELEMENT_BYTES = 4


POOL_KEY_BLOCK = 1024


INDEXER_WAVE_ROWS = 32


PKI_S1_BASE_SIZE = 4


PKI_S1_BASE_SIZE_SMALL = 2


PKI_S2_BASE_SIZE = 128


PKI_TOPK_6K = 6144


PKI35_S1_BASE_SIZE_DEFAULT = 8


PKI35_S2_BASE_SIZE = 128


PKI_BASE_TOPK = 2048


PKI_SPARSE_COUNT_8K = 8192


PKI_ALL_TAIL_ACTIVE_CORES = 1


SCORE_HEAD_REDUCE_MULTIPLIER = 3


TOPK_MERGE_OPS = 64


SELECTION_OPS = 2


RING_NORM_OPS = 8


_FP8_SCORE_DTYPES = frozenset({"fp8", "fp8_e4m3"})


POOL_LEDGER = "pool_key_indexer_work"


QUANT_LEDGER = "quant_indexer_arch35_work"


KEYPOOL_LEDGER = "cann_key_pool_work"


class _PoolIndexerLedger(TypedDict):
    query_rows: int
    wave_rows: int
    waves: int
    heads: int
    width: int
    score_dtype: str
    score_pairs: float
    wave_cache_bytes: float
    output_bytes: float
    weight_bytes: float
    output_width: int
    wave_cache_bytes_by_wave: NotRequired[Sequence[float] | None]
    wave_score_pairs: NotRequired[Sequence[float] | None]
    scanned_pools_by_wave: NotRequired[tuple[int, ...]]
    wave_descale_bytes: NotRequired[float]
    pool_row_bytes: NotRequired[float]
    l2_rescan_bytes: NotRequired[float]
    evicted_hbm_reload_bytes: NotRequired[float]
    sort_selected: NotRequired[bool]
    sparse_count: NotRequired[int]
    index_output_width: NotRequired[int]
    compulsory_pool_hbm_bytes: NotRequired[float]


class _QuantIndexerLedger(TypedDict):
    query_rows: int
    wave_rows: int
    waves: int
    blocks: int
    heads: int
    width: int
    keys: int
    key_row_bytes: int
    output_bytes: float
    row_completed_keys: NotRequired[Sequence[int] | Sequence[tuple[int, int]] | None]
    completed_keys: NotRequired[int]
    payload_keys: NotRequired[int]
    wave_key_ranges: NotRequired[Sequence[Sequence[tuple[int, int]]] | None]


class _KeyPoolLedger(TypedDict):
    pool_size: int
    width: int
    hidden_bytes: float
    weight_bytes: float
    projection_flops: float
    completed_pools: int
    projection_output_bytes: NotRequired[float]
    query_lengths: NotRequired[Sequence[int] | None]
    contexts_by_request: NotRequired[Sequence[int] | None]
    completed_pools_by_request: NotRequired[Sequence[int] | None]
    batch: NotRequired[int]
    steps: NotRequired[int]


class _PoolWaveWork(TypedDict):
    rows: int
    dtype: str
    pairs: float
    wave_mte2_cache: float
    wave_l2_rescan: float
    wave_evicted_hbm: float
    aic_read: float
    aiv_read: float
    sort_ops: float
    stream: dict[str, float]
    tiles: dict[str, float]


class _QuantTileWork(TypedDict):
    rows: int
    active_rows: int
    valid_keys: int
    cube: dict[str, float]
    reduce: dict[str, float]


class _KeyPoolStepWork(TypedDict):
    read: dict[str, float]
    norm: dict[str, float]
    write: dict[str, float]


def resolve_pool_key_tiling(
    *,
    query_rows: int,
    request_s1_s2: tuple[tuple[int, int], ...],
    topk: int,
    pool_size: int,
    aic_count: int,
    arch_family: str = "A5",
) -> dict[str, int | bool]:
    """Bind CANN ``PoolKeyIndexer`` block partition (incl. 1-core all-tail).

    Grounded in ``pool_key_indexer_tiling.cpp:798,1090-1160`` and
    ``pool_key_indexer_kernel_arch35.h:391``.
    """
    q_rows = max(0, int(query_rows))
    pool = max(1, int(pool_size))
    sparse_count = max(1, int(topk) // pool)
    aics = max(1, int(aic_count))
    if str(arch_family).upper() == "A5":
        s2_base = PKI35_S2_BASE_SIZE
        s1_base = (
            max(PKI_S1_BASE_SIZE_SMALL, (PKI_SPARSE_COUNT_8K // sparse_count) * 2)
            if sparse_count > PKI_BASE_TOPK
            else PKI35_S1_BASE_SIZE_DEFAULT
        )
    else:
        s2_base = PKI_S2_BASE_SIZE
        s1_base = PKI_S1_BASE_SIZE_SMALL if sparse_count > PKI_TOPK_6K else PKI_S1_BASE_SIZE
    total_blocks = sum(
        math.ceil(int(s1) / s1_base) * math.ceil(int(s2) / s2_base)
        for s1, s2 in request_s1_s2
        if int(s1) > 0 and int(s2) > 0
    )
    if total_blocks == 0:
        active_cores = PKI_ALL_TAIL_ACTIVE_CORES
        all_tail = True
        wave_rows = max(1, q_rows)
    else:
        min_blk_per_core = total_blocks // aics
        rem_cores = total_blocks % aics
        active_cores = rem_cores if min_blk_per_core == 0 else aics
        all_tail = False
        wave_rows = max(1, min(max(1, q_rows), active_cores * s1_base))
    waves = indexer_waves(q_rows, wave_rows) if q_rows > 0 else 0
    return {
        "s1_base_size": int(s1_base),
        "s2_base_size": int(s2_base),
        "total_block_num": int(total_blocks),
        "active_cores": int(active_cores),
        "all_tail": bool(all_tail),
        "wave_rows": int(wave_rows),
        "waves": int(waves),
        "sparse_count": int(sparse_count),
    }


def pool_key_compulsory_union_bytes(
    pool_intervals: tuple[tuple[str, int, int], ...],
) -> tuple[int, tuple[DirectionalAccessRecord, ...]]:
    """Union shared physical pool intervals across waves via L2 ``SectorCoverage``."""
    by_alloc: dict[str, list[tuple[int, int]]] = {}
    for alloc_id, lo, hi in pool_intervals:
        ilo, ihi = int(lo), int(hi)
        if ihi > ilo:
            by_alloc.setdefault(str(alloc_id), []).append((ilo, ihi))
    total_bytes = 0
    records: list[DirectionalAccessRecord] = []
    for alloc_id, spans in sorted(by_alloc.items()):
        cov = SectorCoverage(intervals=tuple(spans))
        measured = int(cov.measure_bytes())
        total_bytes += measured
        records.append(DirectionalAccessRecord(
            direction="read",
            die=0,
            allocation_id=alloc_id,
            tensor_version=0,
            sector_bytes=1,
            ranges=tuple(spans),
            sector_coverage=Slot.of(cov),
            dram_miss_bytes=measured,
            dram_sector_bytes=measured,
        ))
    return total_bytes, tuple(records)


def _wave_rows(rows: int, index: int, wave_rows: int) -> int:
    return max(0, min(wave_rows, rows - index * wave_rows))


def _waves(rows: int, wave_rows: int) -> int:
    return max(1, int(math.ceil(float(rows) / float(wave_rows)))) if rows else 1


def indexer_waves(query_rows: int | float | str, wave_rows: int | float | str = INDEXER_WAVE_ROWS) -> int:
    """`W_T = ceil(T / C_AIC)`; the only wave count a 32-AIC owner grid has."""
    return _waves(int(query_rows), int(wave_rows))


def key_blocks(keys: int | float | str) -> int:
    """`N_blk = ceil(K / 1024)`; the only key-block count the cache grid has."""
    return max(1, int(math.ceil(float(keys) / float(POOL_KEY_BLOCK))))


def _matrix_free(values: Mapping[str, float], dtype: str) -> dict[str, float]:
    return {key: value for key, value in values.items() if key != dtype}


def wave_key_ranges_from_spans(
    request_spans: Sequence[tuple[tuple[tuple[int, int], ...], int, str]], wave_rows: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Derive per-wave distinct interval fragments for an explicit core count."""
    wave_rows = max(1, int(wave_rows))
    prefixes: dict[str, int]
    private: dict[int, tuple[int, int]]
    waves: list[tuple[tuple[int, int], ...]] = []
    batch, prefixes, private = 0, {}, {}

    def flush() -> None:
        waves.append(tuple((0, n) for n in prefixes.values()) + tuple(private.values()))
        prefixes.clear()
        private.clear()

    for request, (runs, extent, key) in enumerate(request_spans):
        for count, n in runs:
            rem = int(count)
            while rem > 0:
                room = wave_rows - (batch % wave_rows)
                take = min(rem, room)
                p = min(n, extent)
                if p:
                    prefixes[key] = max(prefixes.get(key, 0), p)
                if n > p:
                    private[request] = (extent, max(n, private.get(request, (0, 0))[1]))
                batch += take
                rem -= take
                if batch % wave_rows == 0:
                    flush()
    if batch % wave_rows:
        flush()
    return tuple(waves)


def _wave_pool_cache_bytes(ledger: _PoolIndexerLedger, index: int) -> float:
    series = ledger.get("wave_cache_bytes_by_wave")
    if series is not None and index < len(series):
        return float(series[index])
    return float(ledger["wave_cache_bytes"])


def _pool_wave_work(ledger: _PoolIndexerLedger, index: int) -> _PoolWaveWork:
    """Declared per-wave service of one AIC window, in physical units."""
    rows = _wave_rows(int(ledger["query_rows"]), index, int(ledger["wave_rows"]))
    heads, width = int(ledger["heads"]), int(ledger["width"])
    dtype = str(ledger["score_dtype"])
    elem_bytes = float(dtype_bytes(dtype))
    wave_pairs = ledger.get("wave_score_pairs")
    if wave_pairs is not None and index < len(wave_pairs):
        pairs = float(wave_pairs[index])
    else:
        pairs = float(ledger["score_pairs"]) * float(rows) / float(
            max(1, int(ledger["query_rows"])))
    wave_mte2_cache = _wave_pool_cache_bytes(ledger, index)
    wave_descale = float(ledger.get("wave_descale_bytes", 0.0))
    query_payload = float(rows) * heads * width * elem_bytes
    query_scale = (
        float(rows) * heads * FP32_ELEMENT_BYTES
        if dtype in _FP8_SCORE_DTYPES
        else (float(rows) * heads * BF16_ELEMENT_BYTES if dtype == "int8" else 0.0)
    )
    query_bytes = query_payload + query_scale
    pool_row_bytes = float(ledger.get("pool_row_bytes", 0) or 0)
    payload_row_bytes = float(width) * elem_bytes
    if pool_row_bytes > 0.0:
        wave_pools = wave_mte2_cache / pool_row_bytes
        key_payload = wave_pools * min(pool_row_bytes, payload_row_bytes)
        key_scale = max(0.0, wave_mte2_cache - key_payload)
    else:
        key_payload = wave_mte2_cache
        key_scale = 0.0
    aic_read = query_payload + key_payload
    aiv_read = query_scale + key_scale + wave_descale
    scanned_pools = pairs / float(max(1, heads))
    mte1_bytes = (query_payload + scanned_pools * width * elem_bytes) if pairs > 0.0 else 0.0
    waves = max(1, int(ledger.get("waves", 1) or 1))
    wave_l2_rescan = float(ledger.get("l2_rescan_bytes", 0.0)) / float(waves)
    wave_evicted_hbm = float(ledger.get("evicted_hbm_reload_bytes", 0.0)) / float(waves)
    sort_selected = bool(ledger.get("sort_selected", False))
    sparse_count = int(ledger.get("sparse_count", 0) or 0)
    wave_scans = ledger.get("scanned_pools_by_wave")
    matrix_ops: float
    head_ops: float
    sort_ops: float
    if wave_scans is not None:
        matrix_ops, head_ops, sort_ops = pool_index_wave_work(
            wave_scans[index], rows, heads, width, sparse_count, sort_selected,
        )
    else:
        matrix_ops, head_ops = 2.0 * pairs * width, pairs * SCORE_HEAD_REDUCE_MULTIPLIER
        sort_ops = (scanned_pools + float(rows * sparse_count)) if (sort_selected and scanned_pools > 0.0) else 0.0
    return {
        "rows": rows,
        "dtype": dtype,
        "pairs": pairs,
        "wave_mte2_cache": wave_mte2_cache,
        "wave_l2_rescan": wave_l2_rescan,
        "wave_evicted_hbm": wave_evicted_hbm,
        "aic_read": aic_read,
        "aiv_read": aiv_read,
        "sort_ops": sort_ops,
        "stream": {
            "hbm": wave_descale + query_bytes + wave_evicted_hbm,
            "mte2": aic_read + aiv_read,
        },
        "tiles": {
            dtype: float(matrix_ops),
            "mte1": mte1_bytes,
            "vector": float(head_ops),
        },
    }


def _pool_selection_work(ledger: _PoolIndexerLedger) -> dict[str, float]:
    output = float(ledger["output_bytes"])
    idx_cols = int(ledger.get("index_output_width", ledger["output_width"]))
    return {
        "hbm": output + float(ledger["weight_bytes"]),
        "mte3": output,
        "vector": float(pool_index_publication_work(ledger["query_rows"], idx_cols)),
    }


def pool_key_indexer_work(ledger: _PoolIndexerLedger, *, include_l2: bool = False) -> Work:
    """Total declared work of the pooled indexer (1x compulsory fill + waves + selection)."""
    compulsory_pool_hbm = float(ledger.get("compulsory_pool_hbm_bytes", 0.0))
    total = Work({}, {"hbm": compulsory_pool_hbm}) if compulsory_pool_hbm > 0.0 else Work()
    for index in range(int(ledger["waves"])):
        wave = _pool_wave_work(ledger, index)
        wave_res = {**wave["stream"], **_matrix_free(wave["tiles"], wave["dtype"])}
        if wave["sort_ops"] > 0.0:
            wave_res["vector"] = float(wave_res.get("vector", 0.0)) + float(wave["sort_ops"])
        if include_l2 and wave["wave_l2_rescan"] > 0.0:
            wave_res["l2"] = float(wave["wave_l2_rescan"])
        total = total + Work({wave["dtype"]: wave["tiles"][wave["dtype"]]}, wave_res)
    selection = _pool_selection_work(ledger)
    return total + Work({}, dict(selection))


def _flat_completed_keys(
    runs: Sequence[int] | Sequence[tuple[int, int]],
) -> TypeIs[Sequence[int]]:
    return isinstance(runs[0], int)


def _wave_row_keys(ledger: _QuantIndexerLedger, wave_index: int) -> tuple[int, ...]:
    """Completed keys of every query row in one 32-AIC wave."""
    rows = _wave_rows(int(ledger["query_rows"]), wave_index,
                      int(ledger["wave_rows"]))
    runs = ledger.get("row_completed_keys")
    if not runs:
        return (int(ledger.get("completed_keys", ledger["keys"])),) * rows
    begin = wave_index * int(ledger["wave_rows"])
    end = begin + rows
    if _flat_completed_keys(runs):
        return tuple(int(value) for value in runs[begin:end])
    values, position = [], 0
    for count, value in runs:
        count = int(count)
        lo, hi = max(begin, position), min(end, position + count)
        if hi > lo:
            values.extend([int(value)] * (hi - lo))
        position += count
        if position >= end:
            break
    return tuple(values)


def _quant_tile_work(ledger: _QuantIndexerLedger, index: int) -> _QuantTileWork:
    """Declared per-(wave, key block) service, in physical units."""
    wave = index // int(ledger["blocks"])
    rows = _wave_rows(int(ledger["query_rows"]), wave,
                      int(ledger["wave_rows"]))
    heads, width = int(ledger["heads"]), int(ledger["width"])
    block = index % int(ledger["blocks"])
    # Each query row scans its own completed keys; one wave advances together.
    row_valids = [
        max(0, min(POOL_KEY_BLOCK, key - block * POOL_KEY_BLOCK))
        for key in _wave_row_keys(ledger, wave)]
    active_rows = sum(1 for value in row_valids if value > 0)
    valid = max(row_valids, default=0)
    tile_pairs = sum(row_valids)
    query_bytes = active_rows * heads * (width + 2 * FP32_ELEMENT_BYTES) if block == 0 else 0
    start = block * POOL_KEY_BLOCK
    stop = start + POOL_KEY_BLOCK
    ranges = ledger.get("wave_key_ranges")
    fragments = (
        ranges[wave]
        if ranges is not None and len(ranges) == int(ledger["waves"])
        else ((0, start + valid),)
    )
    unique = sum(max(0, min(hi, stop) - max(lo, start)) for lo, hi in fragments)
    query_heads = active_rows * heads if block == 0 else 0
    cube_input = (query_heads + unique) * width
    vector_input = (2 * query_heads + unique) * FP32_ELEMENT_BYTES
    return {
        "rows": rows,
        "active_rows": active_rows,
        "valid_keys": valid,
        "cube": {
            "fp8_e4m3": float(tile_pairs) * 2.0 * heads * width,
            # The cold cache rows are filled once; a wave rescans them from L2.
            "hbm": query_bytes,
            # The operand fetch includes this block's key rows and scales.
            "mte2_aic": cube_input,
            "mte2_aiv": vector_input,
        },
        "reduce": {
            "vector": float(tile_pairs) * (
                float(SCORE_HEAD_REDUCE_MULTIPLIER * heads - 1) + TOPK_MERGE_OPS
            ),
        },
    }


def arch35_indexer_work(ledger: _QuantIndexerLedger) -> Work:
    """Total declared work of the arch35 indexer, summed from its key blocks."""
    tiles = int(ledger["waves"]) * int(ledger["blocks"])
    total = Work()
    for index in range(tiles):
        parts = _quant_tile_work(ledger, index)
        total = total + Work({"fp8_e4m3": parts["cube"]["fp8_e4m3"]},
                             {**_matrix_free(parts["cube"], "fp8_e4m3"), **parts["reduce"]})
    payload = int(ledger.get("payload_keys", ledger.get("completed_keys", ledger["keys"])))
    fill = float(payload) * int(ledger["key_row_bytes"])
    total = total + Work({}, {
        "mte3": float(ledger["output_bytes"]),
        "hbm": float(ledger["output_bytes"]) + fill,
    })
    return total


def _keypool_step_work(ledger: _KeyPoolLedger) -> _KeyPoolStepWork:
    pool, width = int(ledger["pool_size"]), int(ledger["width"])
    ring = float(pool) * 2 * width * FP32_ELEMENT_BYTES
    # AIV reads this token's FP32 key & gate projections written by AIC Fixpipe.
    proj_token_read = (
        2.0 * width * FP32_ELEMENT_BYTES
        if float(ledger.get("projection_output_bytes", 0.0)) > 0.0
        else 0.0
    )
    return {
        "read": {"hbm": ring + proj_token_read, "mte2_aiv": ring + proj_token_read},
        "norm": {"vector": float(pool) * width * RING_NORM_OPS},
        "write": {"hbm": ring, "mte3": ring},
    }


def _merged(*parts: Mapping[str, float]) -> dict[str, float]:
    """Additive merge of physical unit maps; a repeated role sums, never wins."""
    total: dict[str, float] = {}
    for part in parts:
        for name, amount in part.items():
            total[name] = total.get(name, 0.0) + float(amount)
    return total


def _keypool_request_schedules(ledger: _KeyPoolLedger) -> tuple[tuple[int, int, int], ...]:
    """Per-request `(ring_steps, context, completed_pools)` preserving batch totals."""
    raw_lengths = ledger.get("query_lengths")
    if raw_lengths is not None:
        lengths = tuple(max(0, int(q)) for q in raw_lengths)
    else:
        batch = max(0, int(ledger.get("batch", 0)))
        steps = max(0, int(ledger.get("steps", 0)))
        lengths = (steps,) * batch
    count = len(lengths)
    raw_contexts = ledger.get("contexts_by_request")
    if raw_contexts is not None and len(raw_contexts) == count:
        contexts = tuple(max(0, int(c)) for c in raw_contexts)
    else:
        contexts = (0,) * count
    raw_pools = ledger.get("completed_pools_by_request")
    if raw_pools is not None and len(raw_pools) == count:
        pools = tuple(max(0, int(p)) for p in raw_pools)
    elif count > 0:
        total_pools = max(0, int(ledger.get("completed_pools", 0)))
        base, rem = divmod(total_pools, count)
        pools = tuple(base + (1 if idx < rem else 0) for idx in range(count))
    else:
        pools = ()
    return tuple(zip(lengths, contexts, pools, strict=True))


def _keypool_projection_resources(ledger: _KeyPoolLedger) -> dict[str, float]:
    proj_in = float(ledger["hidden_bytes"]) + float(ledger["weight_bytes"])
    proj_out = float(ledger.get("projection_output_bytes", 0.0))
    res = {"hbm": proj_in + proj_out, "mte2": proj_in}
    if proj_out > 0.0:
        res["fixpipe"] = proj_out
    return res


def key_pool_work(ledger: _KeyPoolLedger) -> Work:
    """Total declared work of the KeyPool producer program."""
    schedules = _keypool_request_schedules(ledger)
    total_steps = sum(seq_steps for seq_steps, _, _ in schedules)
    step = _keypool_step_work(ledger)
    per_step = Work({}, _merged(step["read"], step["norm"], step["write"]))
    total = per_step.scaled(float(total_steps))
    total = total + Work(
        {"bf16": float(ledger["projection_flops"])},
        _keypool_projection_resources(ledger),
    )
    commit = _keypool_commit_work(ledger)
    return total + Work({}, dict(commit))


def _keypool_commit_work(ledger: _KeyPoolLedger, pools: int | None = None) -> dict[str, float]:
    pool_count = int(ledger["completed_pools"]) if pools is None else int(pools)
    width = int(ledger["width"])
    commit_bytes = float(pool_count) * width * BF16_ELEMENT_BYTES
    return {
        "hbm": commit_bytes,
        "mte3": commit_bytes,
        "vector": float(pool_count) * int(ledger["pool_size"]) * width * RING_NORM_OPS,
    }
