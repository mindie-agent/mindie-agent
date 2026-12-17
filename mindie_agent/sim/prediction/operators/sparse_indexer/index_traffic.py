# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared sparse-index scans and typed operand traffic.

[Role] Count visible query/key pairs, aligned rows, metadata and output slots.
[Invariants] Selected cache data is consumed downstream by attention.
[Side-Effect Policy] Pure arithmetic on sealed geometry."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from typing import Literal

from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import (
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    PipeCapTerm,
    PipeName,
)
from mindie_agent.sim.ir.leaf_specs import (
    SparseIndexerKernelSpec,
    SpecializedVectorAbi,
    visible_index_pairs,
    visible_index_rows,
)
from mindie_agent.sim.ir.op_enums import AccessDirection, OperandName, OperandTag
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import align_up, dtype_bytes
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.step import MS_PER_SECOND

_ACC_BYTES = 4
_QLI_SCORE_BYTES = 2
_INDEX_BYTES = 4
_SCORE_INDEX_BYTES = _ACC_BYTES + _INDEX_BYTES


_SORT32_WIDTH = 32
_SORT_MERGE_FAN_IN = 4
_MERGE_BUFFERS = 2
_FLOPS_PER_TERAFLOP = 1_000_000_000_000
_CUBE_ROW_ALIGNMENT = 16


def _ceil_div(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


def _payload_bytes(width: int, dtype: str) -> int:
    # Composite MX dtype_bytes includes its E8M0 side plane. Load2DMX
    # carries the packed payload and these scales through separate operands.
    if dtype in {"mxfp4", "fp4_e2m1"}:
        return _ceil_div(width, 2)
    if dtype == "mxfp8":
        return width
    return _bytes(1, width, dtype)


def _bytes(rows: int, width: int, dtype: str) -> int:
    return rows * ceil(width * dtype_bytes(dtype))


_PRECISIONS: tuple[ComputePrecision, ...] = (
    "bf16", "fp16", "fp32", "hf32", "int8", "int4", "fp8_e4m3", "fp8_e5m2",
    "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1",
)


def _precision(dtype: str) -> ComputePrecision:
    return operator_choice(parse_dtype_code(dtype).value, _PRECISIONS)


@dataclass(frozen=True, slots=True)
class _Scan:
    pairs: int
    issued_rows: int
    candidates: int
    largest: int
    key_bytes: int
    aligned_key_bytes: int
    reused_key_bytes: int
    page_entries: int
    sort_wave_passes: int
    spans: tuple[tuple[int, int], ...]


def _sort32_element_passes(width: int) -> int:
    runs = _ceil_div(width, _SORT32_WIDTH)
    padded = runs * _SORT32_WIDTH
    passes = tails = 0
    while runs > 1:
        full, tail = divmod(runs, _SORT_MERGE_FAN_IN)
        tails += bool(tail)
        runs = full + bool(tail)
        passes += 1
    # The running merge reads the final ping-pong destination directly.
    return padded * (1 + passes) + tails * _SORT32_WIDTH


def _running_sort_passes(width: int, tile: int, topk: int) -> int:
    full, tail = divmod(width, tile)
    passes = full * _sort32_element_passes(tile) + _sort32_element_passes(tail)
    # One streaming merge consumes the retained prefix and the next sorted run.
    updates = max(0, full - 1)
    growing = min(updates, topk // tile)
    passes += growing * (growing + 1) // 2 * tile + (updates - growing) * topk + updates * tile
    if full and tail:
        passes += min(topk, full * tile) + align_up(tail, _SORT32_WIDTH)
    return passes


def _aligned_key_extent(spec: SparseIndexerKernelSpec, rows: int, key_row: int, sector: int) -> int:
    if spec.layout_key.startswith("PA_"):
        full, tail = divmod(rows, spec.page_size)
        return full * align_up(spec.page_size * key_row, sector) + align_up(tail * key_row, sector)
    return align_up(rows * key_row, sector)


def _scan(spec: SparseIndexerKernelSpec, sharded: bool, l2_bytes: int, key_row: int,
          sector: int, aiv_count: int, sort_tile: int) -> _Scan:
    paged = spec.layout_key.startswith("PA_")
    if paged and spec.page_size <= 0:
        raise ValueError("sparse_indexer_invalid_page_size")
    if spec.request_spans:
        spans = spec.request_spans
    else:
        base, extra = divmod(spec.query_tokens, spec.batch_size)
        context = spec.scanned_rows * spec.compress_ratio + spec.residual_tokens
        spans = tuple((base + (request < extra), context) for request in range(spec.batch_size))
    if sum(queries for queries, _ in spans) != spec.query_tokens:
        raise ValueError("sparse_indexer_query_span_mismatch")
    # MSA emits block maxima. Lightning selects individual cache rows.
    block = spec.block_size if spec.variant == SpecializedVectorAbi.BLOCK_MAX_INDEX.value else 1
    compression = spec.compress_ratio
    pairs = issued = candidates = largest = keys = aligned_keys = reused = pages = 0
    wave_passes = wave_width = retained_rows = 0
    free_lanes = aiv_count
    for queries, context in spans:
        rows = min(spec.scanned_rows, max(0, context) // compression)
        if not queries or not rows:
            continue
        padded_rows = _ceil_div(rows, _CUBE_ROW_ALIGNMENT)
        blocks = _ceil_div(rows, block)
        if spec.causal:
            start = max(1, context - queries + 1)
            end = context + 1
            pairs += visible_index_pairs(queries, context, compression, rows, causal=True)
            shift = compression * (_CUBE_ROW_ALIGNMENT - 1)
            issued += visible_index_rows(
                start + shift, end + shift, compression * _CUBE_ROW_ALIGNMENT, padded_rows,
            ) * _CUBE_ROW_ALIGNMENT
            shift = compression * (block - 1)
            candidates += visible_index_rows(start + shift, end + shift, compression * block, blocks)
        else:
            pairs += queries * rows
            issued += queries * padded_rows * _CUBE_ROW_ALIGNMENT
            candidates += queries * blocks
        keys += rows * key_row
        extent = _aligned_key_extent(spec, rows, key_row, sector)
        aligned_keys += extent
        if paged:
            pages += _ceil_div(rows, spec.page_size)
        if spec.shared_prefix and not sharded:
            reused += _aligned_key_extent(spec, min(retained_rows, rows), key_row, sector)
            retained_rows = max(retained_rows, rows) if extent <= l2_bytes else 0
        largest = max(largest, rows)

        # Each row's selection runs on one AIV. A wave drains when its
        # widest row is done, including a partially filled final wave.
        if not sort_tile:
            continue
        if spec.causal:
            first = max(0, queries - context + compression - 1)
            queries -= min(first, queries)
        completed, tail = divmod(queries + aiv_count - free_lanes, aiv_count)
        if completed and spec.causal:
            for wave in range(completed):
                last_position = context - queries + free_lanes + wave * aiv_count
                width = _ceil_div(min(rows, last_position // compression), block)
                wave_passes += _running_sort_passes(max(width, wave_width), sort_tile, spec.topk_items)
                wave_width = 0
        elif completed:
            wave_passes += (_running_sort_passes(max(blocks, wave_width), sort_tile, spec.topk_items)
                            + (completed - 1) * _running_sort_passes(blocks, sort_tile, spec.topk_items))
            wave_width = 0
        if tail:
            wave_width = max(wave_width, blocks)
        free_lanes = aiv_count - tail

    if wave_width:
        wave_passes += _running_sort_passes(wave_width, sort_tile, spec.topk_items)
    return _Scan(pairs, issued, candidates, largest, keys, aligned_keys, reused, pages, wave_passes, spans)


def _l2_residency_bytes(arch: DieMicroarchSpec) -> int:
    # An admitted hit needs an independently schedulable L2 service pipe.
    if any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s):
        arch.chip_pipe_rate("l2")
        return int(arch.l2_bytes * arch.l2_effective_fraction)
    return 0


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _access(die: int, direction: Literal["read", "write"], size: int, sector: int, *,
            hit: int = 0, cube: bool = False, aligned_bytes: int | None = None,
            operand_port: Slot[PortName] = EMPTY_SLOT) -> tuple[DirectionalHbmAccess, ...]:
    if not size:
        return ()
    pipe: PipeName = "mte3" if direction == "write" else "mte2_aic" if cube else "mte2_aiv"
    aligned = size if aligned_bytes is None else aligned_bytes
    return (DirectionalHbmAccess(die, direction, size, aligned, hit, aligned - hit, sector, aligned - hit, pipe,
                                 operand_port=operand_port),)


def _input_metadata(
    op: PhysicalKernelOp, die: int, sector: int, weights: int, pages: int,
    *, inline_scales: bool = True,
) -> tuple[DirectionalHbmAccess, ...]:
    ports = op.input_ports
    sizes: defaultdict[Slot[PortName], int] = defaultdict(int)
    for size, port in (
        (weights, _operand_port(ports, "weights", "head_weights", "index_weights")),
        (pages, _operand_port(ports, "block_table", "page_table")),
        # Inline scales are sideband storage outside the payload's address range.
        (sum(port.scale_bytes for port in ports if inline_scales and not port.onchip_ub_resident), EMPTY_SLOT),
    ):
        sizes[port] += size
    return tuple(access for port, size in sizes.items()
                 for access in _access(die, "read", size, sector, operand_port=port))


def compressor_transfer(
    die: int, arch: DieMicroarchSpec, port: TensorPortContract | None,
    direction: Literal["read", "write"], size: int, *, copies: int = 1, reusable: bool = False,
    cube: bool = False,
) -> tuple[DirectionalHbmAccess, ...]:
    """One logical plane with its own sector and burst boundaries.

    The input state can be an entire paged allocation. The operator
    addresses only its requested ranges, also on an in-place write.
    """
    if not size or not copies or (port is not None and port.onchip_ub_resident):
        return ()
    sector = arch.l2_sector_bytes
    aligned = align_up(size, sector)
    cold = 1 if reusable else copies
    pipe: PipeName = "mte3" if direction == AccessDirection.WRITE.value else "mte2_aic" if cube else "mte2_aiv"
    return (DirectionalHbmAccess(
        die, direction, size * copies, aligned * copies, aligned * (copies - cold), aligned * cold,
        sector, align_up(size, arch.hbm_burst_granule_bytes) * cold, pipe,
        operand_port=Slot.of(PortName(port.port_name)) if port is not None else EMPTY_SLOT,
    ),)


def compressor_metadata(
    op: PhysicalKernelOp, arch: DieMicroarchSpec, pages: int, batch: int,
) -> tuple[DirectionalHbmAccess, ...]:
    accesses: list[DirectionalHbmAccess] = []
    names = {p.port_name for p in op.input_ports}
    bound = {p.scales.bound_port for p in op.input_ports if p.scales.bound_port and p.scale_bytes}
    for port in op.input_ports:
        name = port.port_name
        if name in {OperandName.STATE_BLOCK_TABLE.value, OperandName.BLOCK_TABLE.value, OperandName.PAGE_TABLE.value}:
            size = pages * _INDEX_BYTES
        elif name in {OperandName.START_POS.value, OperandName.SEQUSED.value, OperandName.SEQ_USED.value, OperandName.CU_SEQLENS.value}:
            size = (batch + (name == OperandName.CU_SEQLENS.value)) * _INDEX_BYTES
        elif OperandTag.SCALE.value in name or name in bound:
            size = port.payload_bytes
        elif port.scales.bound_port in names or f"{name}_scale" in names or f"{name}_descale" in names:
            continue
        else:
            size = port.scale_bytes
        accesses.extend(compressor_transfer(op.occurrence_key[2], arch, port, "read", size))
    return tuple(accesses)


def pool_scale_traffic(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, arch: DieMicroarchSpec, pairs: int,
) -> tuple[DirectionalHbmAccess, ...]:
    """CANN PoolKeyIndexer FP8 takes FP32 per-head/per-pool descales, INT8 takes FP16."""
    if spec.query_dtype not in {DTypeCode.FP8_E4M3, DTypeCode.INT8}:
        return ()
    width = _ACC_BYTES if spec.query_dtype == DTypeCode.FP8_E4M3 else _ACC_BYTES // 2
    reads: list[DirectionalHbmAccess] = []
    for key, name, elements in (("q", "query", spec.query_tokens * spec.index_heads), ("k", "key", pairs)):
        aliases = {f"{key}_descale", f"{key}_scale", f"{name}_scale"}
        operand = next((p for p in op.input_ports if p.port_name in {key, name, f"index_{key}"}), None)
        if operand is not None and operand.scales.bound_port:
            aliases.add(operand.scales.bound_port)
        scale = next((p for p in op.input_ports if p.port_name in aliases), None)
        if scale is None and operand is not None and operand.onchip_ub_resident and operand.scale_bytes:
            continue
        reads.extend(compressor_transfer(op.occurrence_key[2], arch, scale, "read", elements * width))
    return tuple(reads)


def compressor_pool_caps(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, active: int, work: int, exps: int,
) -> tuple[PipeCapTerm, ...]:
    """Serial pointwise work and exponentiation in SoftmaxDnVF.

    D lanes hold independent heads. The reductions across the compressed
    rows are vector max/add instructions, not a horizontal row reduction.
    """
    alu = _primitive_rate(hw, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    sfu = _primitive_rate(hw, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
    if not (work and exps and sfu and alu):
        return _aiv_alu_caps(hw, arch, active)
    service = (work - exps) / alu + exps / sfu
    return (PipeCapTerm("aiv", active * work / (service * MS_PER_SECOND)),)


_SCORE_PORT_NAMES = ("candidate_scores", "sparse_values", "values", "scores")


def _index_output(
    op: PhysicalKernelOp, die: int, sector: int, output: int, *, fused: bool, value_bytes: int = 0,
) -> tuple[DirectionalHbmAccess, ...]:
    ports = op.output_ports
    scores = _operand_port(ports, *_SCORE_PORT_NAMES)
    if not fused:
        port = scores if scores.present else _operand_port(ports, "output", "out")
        return _access(die, "write", output, sector, operand_port=port)
    indices = _operand_port(ports, "sparse_indices", "indices", "topk_indices", "output", "out")
    if value_bytes and (indices.present or scores.present):
        return (*_access(die, "write", output - value_bytes, sector, operand_port=indices),
                *_access(die, "write", value_bytes, sector, operand_port=scores))
    return _access(die, "write", output, sector, operand_port=indices)


def _arch22_merge_passes(retained: tuple[int, ...], topk: int) -> int:
    """Merge sorted pair runs in owner order with global row indices as the tie-break.

    Merge up to three new runs into the retained prefix at a time. Only the
    best K pairs advance and the two retained buffers swap roles.
    """
    width, *remaining = retained
    fan_in = _SORT_MERGE_FAN_IN - 1
    passes = 0
    for start in range(0, len(remaining), fan_in):
        items = width + sum(remaining[start:start + fan_in])
        passes += items
        width = min(items, topk)
    return passes


def _primitive_rate(hw: ResolvedHardwareEnv, primitive: PrimitiveId, metric: str) -> float:
    band = hw.primitive_band(primitive, metric)
    if not band.found:
        band = hw.primitive_band(primitive, metric, stat="certified_upper_capacity")
    return band.value if band.found and band.value > 0 else 0.0


def _aiv_copy_caps(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, direction: Literal["read", "write"], active: int,
) -> tuple[PipeCapTerm, ...]:
    rate = (_primitive_rate(hw, "P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
            if direction == "read" else _primitive_rate(hw, "P04_mte3_store", "mte3_store_bytes_per_s_per_aiv"))
    if rate <= 0:
        return ()
    pipe: PipeName = "mte2_aiv" if direction == "read" else "mte3"
    chip_rate = arch.resolve_chip_rate(rate, "per_aiv", active_units=Slot.of(active))
    return (PipeCapTerm(pipe, chip_rate / MS_PER_SECOND, rate_scope="chip_total"),)


def _aiv_alu_caps(hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, active: int) -> tuple[PipeCapTerm, ...]:
    rate = _primitive_rate(hw, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    if rate <= 0:
        return ()
    chip_rate = arch.resolve_chip_rate(rate, "per_aiv", active_units=Slot.of(active))
    return (PipeCapTerm("aiv", chip_rate / MS_PER_SECOND, rate_scope="chip_total"),)


def _sort_latency_ms(items: int, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, active: int) -> float:
    rate = _primitive_rate(hw, "P10_sort_topk", "sort_elems_per_s_per_aiv")
    if not items or rate <= 0:
        return 0.0
    return items * MS_PER_SECOND / arch.resolve_chip_rate(rate, "per_aiv", active_units=Slot.of(active))
