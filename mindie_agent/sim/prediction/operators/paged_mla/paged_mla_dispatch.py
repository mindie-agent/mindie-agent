# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit paged MLA host-owner metadata and complete partition validation.

[Role] Preserve CPU host dispatch output separately from kernel tile mechanics.
[Invariants] AIC segments partition each sequence's real KV tiles exactly once.
  AIV ranges partition each split output's physical heads exactly once. Context
  identity is explicit; a declaration for one geometry cannot price another.
[Timeouts & Locks] O(owners + segments + batch), no tile expansion or locks.
[Side-Effect Policy] Pure immutable metadata only; no source compilation or I/O.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain, pairwise, repeat
from math import ceil, lcm
from typing import Literal, cast

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams, PagedAttentionParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes

FIA_DECODE_KEY_TILE = 128


@dataclass(frozen=True)
class Dispatch:
    owners: tuple
    merges: tuple

    @classmethod
    def parse(cls, raw, contexts, heads):
        if raw is None:
            return None
        if tuple(raw['contexts']) != contexts or raw['heads'] != heads:
            raise ModelingError('paged_mla_dispatch_geometry_mismatch')
        owners = tuple(tuple(tuple(span) for span in rows) for rows in raw['aic_owner_segments'])
        merges = tuple(tuple(span) for span in raw['aiv_merge_segments'])
        if not owners or any(not spans for spans in owners) or len(merges) > 2*len(owners):
            raise ModelingError('paged_mla_dispatch_owner_domain')
        kv = defaultdict(list)
        for spans in owners:
            for span in spans:
                if (len(span) != 3 or any(type(x) is not int for x in span)
                        or not 0 <= span[0] < len(contexts) or span[1] < 0 or span[2] < 1):
                    raise ModelingError('paged_mla_dispatch_invalid_kv_segment')
                kv[span[0]].append((span[1],span[1]+span[2]))
        cls._cover(kv, {i:(c+FIA_DECODE_KEY_TILE)//FIA_DECODE_KEY_TILE for i,c in enumerate(contexts)}, 'kv')
        output = defaultdict(list)
        for span in merges:
            if (len(span) != 3 or any(type(x) is not int for x in span)
                    or span[0] not in kv or len(kv[span[0]]) <= 1
                    or span[1] < 0 or span[2] < 1):
                raise ModelingError('paged_mla_dispatch_invalid_fd_segment')
            output[span[0]].append((span[1],span[1]+span[2]))
        cls._cover(output, {i:heads for i,spans in kv.items() if len(spans)>1}, 'fd')
        return cls(owners,merges)

    @staticmethod
    def _cover(spans, sizes, kind):
        if set(spans) != set(sizes):
            raise ModelingError(f'paged_mla_dispatch_{kind}_coverage')
        for sequence, size in sizes.items():
            cursor = 0
            for start,end in sorted(spans[sequence]):
                if start != cursor:
                    raise ModelingError(f'paged_mla_dispatch_{kind}_overlap_or_gap')
                cursor = end
            if cursor != size:
                raise ModelingError(f'paged_mla_dispatch_{kind}_extent')

    def jobs(self):
        counts = Counter(span[0] for rows in self.owners for span in rows)
        return tuple(tuple((*span,counts[span[0]]) for span in rows) for rows in self.owners)


_PAGED_IMPLEMENTATIONS = frozenset({
    "paged_mla_attention", "paged_mla_attention_membase", "paged_mla_qfa",
    "flash_mla_tnd_pa_bbnd_ntd", "tilelang_dsl.flash_mla_with_kvcache",
    "flash_mla::sparse_prefill_fwd", "flash_mla::sparse_decode_fwd",
    "aclnn_mixed_quant_sparse_flash_mla", "tilelang_dsl.mixed_quant_sparse_flash_mla",
    "sparse_flash_mla", "paired_int8_c8_sfa_analytic", "paired_fp8_qsfa_analytic",
})
_SPARSE_FLASH = frozenset({"flash_mla::sparse_prefill_fwd", "flash_mla::sparse_decode_fwd"})
_DENSE_FLASH = frozenset({"flash_mla_tnd_pa_bbnd_ntd", "tilelang_dsl.flash_mla_with_kvcache"})
_MIXED_SPARSE = frozenset({"aclnn_mixed_quant_sparse_flash_mla", "tilelang_dsl.mixed_quant_sparse_flash_mla"})
_FP8 = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8"})
_FP4 = frozenset({"mxfp4", "fp4_e2m1"})
_CACHE_PORTS = frozenset({"kv_cache", "latent_cache", "ori_kv", "cmp_kv"})
_STATIC_SCALE_PORTS = frozenset({"kv_scale", "key_scale", "value_scale", "value_scale_reciprocal"})
_INDEX_PORTS = frozenset({"indices", "topk_indices", "sparse_indices", "cmp_sparse_indices", "index_k"})


def _div_up(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _precision(dtype: str) -> ComputePrecision:
    return cast(ComputePrecision, {"bfloat16": "bf16", "float16": "fp16", "fp8": "fp8_e4m3",
                                   "w8a8": "int8", "int8_c8": "int8"}.get(dtype, dtype))


@dataclass(frozen=True, slots=True)
class _CacheRows:
    primary: int
    secondary: int
    auxiliary: int
    dequant_width: int = 0
    packed_page_alignment: int = 1
    resident: bool = False


def _cache_rows(spec: AttentionKernelSpec, mla: MlaParams, op: PhysicalKernelOp) -> _CacheRows:
    abi = op.abi_binding.implementation_id
    mode, dtype = spec.fa_quant_mode, spec.kv_dtype
    qk = mla.kv_lora_rank + mla.qk_rope_head_dim
    scale_bytes = sum(port.physical_bytes for port in op.input_ports if port.port_name in _STATIC_SCALE_PORTS
                      and not port.onchip_ub_resident)
    cache_ports = tuple(port for port in op.input_ports if port.port_name in _CACHE_PORTS)
    resident = bool(cache_ports) and all(port.onchip_ub_resident for port in cache_ports)
    if mode == "turboquant_v4" or spec.kv_layout == "TURBOQUANT_V4":
        return _CacheRows(258, 258, scale_bytes, mla.kv_lora_rank, 256, resident)
    if mode == "turboquant_sfa" or spec.kv_layout == "TURBOQUANT_SFA":
        return _CacheRows(386, 386, scale_bytes, mla.kv_lora_rank, resident=resident)
    if abi in _SPARSE_FLASH:
        if dtype in _FP8 | _FP4:
            return _CacheRows(528, 288 if dtype in _FP4 else 528, scale_bytes, 512, resident=resident)
        return _CacheRows(1024, 1024, scale_bytes, resident=resident)
    if abi in _MIXED_SPARSE and dtype in _FP8 | _FP4:
        if "mqsmla_dsl_544_320" in op.abi_binding.active_feature_flags:
            return _CacheRows(544, 320, scale_bytes, mla.kv_lora_rank, resident=resident)
        # RoPE, NoPE, one BF16 scale per 64 NoPE elements, then pad to 32 B.
        packed = align_up(2 * mla.qk_rope_head_dim + mla.kv_lora_rank + 2 * _div_up(mla.kv_lora_rank, 64), 32)
        return _CacheRows(packed, packed, scale_bytes, mla.kv_lora_rank, resident=resident)
    if mode == "mxfp8_qfa" or spec.kv_layout == "C8_MXFP":
        # K and V both carry MX scales. Static V scale and reciprocal are separate ports.
        width = qk + mla.v_head_dim
        row = width + 2 * (_div_up(qk, 64) + _div_up(mla.v_head_dim, 64))
        return _CacheRows(row, row, scale_bytes, width, resident=resident)
    if mode == "int8_c8" or dtype in {"int8", "int8_c8", "w8a8"}:
        row = mla.kv_lora_rank + 2 * mla.qk_rope_head_dim
        # Static scale and reciprocal are one FP32 value per latent/RoPE lane.
        auxiliary = scale_bytes if any(port.port_name in _STATIC_SCALE_PORTS for port in op.input_ports) else 8 * qk
        return _CacheRows(row, row, auxiliary, mla.kv_lora_rank, resident=resident)
    if dtype in _FP8 and spec.kv_layout == "PACKED_LATENT":
        return _CacheRows(608, 608, scale_bytes, mla.kv_lora_rank, resident=resident)
    row = ceil(qk * dtype_bytes(dtype))
    return _CacheRows(row, row, scale_bytes, mla.kv_lora_rank if dtype in _FP8 | _FP4 else 0, resident=resident)


def _query_rows(spec: AttentionKernelSpec, paged: PagedAttentionParams) -> Iterator[tuple[int, int, int, int]]:
    if not spec.sequences and spec.query_tokens and paged.selected_tokens is None and not paged.selection_lists:
        raise ValueError("paged_mla_requires_sequence_or_selection_geometry")
    sequences = spec.sequences or ((spec.query_tokens, paged.selected_tokens or 0),)
    query = 0
    for request, (q_count, kv_count) in enumerate(sequences):
        if q_count < 0 or kv_count < 0:
            raise ValueError("paged_mla_negative_sequence_length")
        for position in range(q_count):
            end = max(0, kv_count - q_count + position + 1) if spec.causal and spec.sequences else kv_count
            if paged.selection_lists:
                end = len(paged.selection_lists[query])
            limit = paged.selected_tokens if paged.selected_tokens is not None else end
            window = spec.window_size if not paged.cmp_bank_tokens else 0
            keys = min(end, limit, window or end)
            yield query, request, end - keys, keys
            query += 1


def _aligned_span(address: int, size: int, sector: int) -> int:
    return (_div_up(address + size, sector) - address // sector) * sector if size else 0


def _selection_traffic(addresses: tuple[int, ...], width: int, sector: int, pairs: bool) -> tuple[int, int, int]:
    starts = tuple(address for address in addresses if address >= 0)
    if pairs:
        # A pair-copy always issues two row transfers. A masked odd tail reuses its last row.
        starts += starts[-1:] if len(starts) % 2 else ()
    aligned = sum(_aligned_span(address, width, sector) for address in starts)
    # Repeated sectors within one paired request are served by L2 after the first fetch.
    hits = sum(max(0, min(_div_up(left + width, sector), _div_up(right + width, sector))
                   - max(left // sector, right // sector)) * sector
               for left, right in zip(starts[::2], starts[1::2], strict=True)) if pairs else 0
    return len(starts) * width, aligned, hits


def _page_traffic(start: int, count: int, width: int, page_size: int, stride: int, sector: int,
                  table: tuple[int, ...]) -> tuple[int, int]:
    if not count:
        return 0, 0
    page, offset = divmod(start, page_size)
    first = min(page_size - offset, count)
    full, tail = divmod(count - first, page_size)
    if not table and stride % sector == 0:
        aligned = (_aligned_span(offset * width, first * width, sector)
                   + full * _aligned_span(0, page_size * width, sector) + _aligned_span(0, tail * width, sector))
        return count * width, aligned
    extents = chain(((offset, first),), repeat((0, page_size), full), ((0, tail),) if tail else ())
    aligned = sum(_aligned_span((table[index] if table else index) * stride + begin * width,
                               size * width, sector)
                  for index, (begin, size) in enumerate(extents, start=page))
    return count * width, aligned


def _index_bytes(port: TensorPortContract, soc_arch: str) -> int:
    if port.port_name != "index_k":
        return port.physical_bytes
    expected = ("fp8_e4m3", "fp32") if soc_arch == "A5" else ("int8", "fp16")
    if (_precision(port.dtype), port.scale_dtype) != expected:
        raise ValueError(f"paged_mla_index_k_dtype_mismatch:{soc_arch}:{expected}")
    return port.physical_bytes + port.scale_bytes


def _cache_precision(spec: AttentionKernelSpec, abi: str, hw: ResolvedHardwareEnv) -> ComputePrecision:
    dtype = _precision(spec.query_dtype)
    if abi == "paired_int8_c8_sfa_analytic":
        dtype = "int8"
    elif abi == "paired_fp8_qsfa_analytic":
        dtype = "fp8_e4m3"
    elif abi == "paged_mla_qfa" or spec.fa_quant_mode == "mxfp8_qfa":
        dtype = "mxfp8"
    if abi in _SPARSE_FLASH and dtype not in {"bf16", "fp16"}:
        raise ValueError("flash_mla_sparse_requires_16bit_query")
    hw.native_cube_peak_tflops(dtype)
    if hw.soc_arch != "A5" and (spec.kv_dtype in _FP8 | _FP4 or spec.fa_quant_mode in {"fp8", "mxfp8_qfa"}):
        raise ValueError(f"paged_mla_cache_precision_unsupported:{hw.soc_arch}:{spec.kv_dtype}")
    return dtype


@dataclass(frozen=True, slots=True)
class _Work:
    useful_qk: int
    useful_pv: int
    qk: int
    pv: int
    softmax: int
    update: int
    score_fixpipe: int
    value_fixpipe: int
    kv_logical: int
    kv_aligned: int
    kv_hits: int
    dequant_ops: int
    gather_entries: int
    partial_bytes: int
    qb_tiles: int


def _measure(spec: AttentionKernelSpec, paged: PagedAttentionParams, mla: MlaParams, cache: _CacheRows,
             abi: str, sector: int) -> _Work:
    sparse_flash = abi in _SPARSE_FLASH
    stock_flash = abi in _DENSE_FLASH
    mixed = abi in _MIXED_SPARSE
    head_tile, key_tile = (64, 64) if sparse_flash else ((96, 112) if stock_flash else (64, 128))
    if paged.s2_base_size and not (sparse_flash or stock_flash):
        key_tile = min(paged.s2_base_size, key_tile)
    qk_width = 512 if sparse_flash else mla.kv_lora_rank + mla.qk_rope_head_dim
    value_width = 512 if sparse_flash else mla.kv_lora_rank
    heads = spec.num_q_heads
    groups = _div_up(heads, head_tile)
    issued_heads = groups * head_tile if sparse_flash else align_up(heads, 16)
    useful_qk = useful_pv = qk = pv = softmax = update = score = value = 0
    logical = aligned = hits = dequant = entries = partial = qb_tiles = 0
    for query, request, start, keys in _query_rows(spec, paged):
        # Separate banks do not share their tail tile. Both update the same online state.
        two_banks = sparse_flash or mixed
        original = min(keys, paged.ori_bank_tokens) if two_banks and paged.ori_bank_tokens else keys
        compressed = min(keys - original, paged.cmp_bank_tokens) if two_banks else 0
        if two_banks and paged.cmp_bank_tokens and not paged.ori_bank_tokens:
            original, compressed = 0, min(keys, paged.cmp_bank_tokens)
        original_slots, compressed_slots = original, compressed
        valid = original + compressed
        selections = paged.selection_lists[query] if paged.selection_lists else ()
        if selections:
            original = sum(address >= 0 for address in selections[:original])
            compressed = sum(address >= 0 for address in selections[valid - compressed:valid])
        tiles = _div_up(original, key_tile) + _div_up(compressed, key_tile)
        if sparse_flash and spec.phase != "prefill" and keys:
            tiles = max(2, _div_up(original, key_tile)) + _div_up(compressed, key_tile)
        if not tiles:
            continue
        qb_tiles += tiles * groups
        splits = min(tiles, paged.kv_splits)
        padded_keys = tiles * key_tile if sparse_flash or mixed else align_up(original, 16) + align_up(compressed, 16)
        real_keys = original + compressed
        useful_qk += 2 * heads * real_keys * qk_width
        useful_pv += 2 * heads * real_keys * value_width
        qk += 2 * issued_heads * padded_keys * align_up(qk_width, 16)
        pv += 2 * issued_heads * padded_keys * align_up(value_width, 16)
        if sparse_flash:
            score += groups * 16_384 * tiles
            # Without a per-tile max witness, model the branch where every live tile rescales.
            value += groups * 131_072 * tiles
        else:
            score += align_up(heads, 2) * align_up(padded_keys, 16) * 4
            value += align_up(heads, 2) * align_up(value_width, 16) * 4 * tiles
        if sparse_flash:
            softmax += heads * (5 * padded_keys + 4 * tiles)
        else:
            softmax += heads * (8 * real_keys + 26 * splits + 32 * (tiles - splits))
        update += heads * value_width * (3 * tiles + 2 * (splits - 1))
        if paged.has_sinks:
            softmax += heads * 4
        if splits > 1:
            partial += 4 * heads * (value_width + 2) * splits
        entries += real_keys if selections or spec.variant == "dsa_sparse_mla" else 0
        for bank, (count, width, offset, slots) in enumerate((
            (original, cache.primary, 0, original_slots),
            (compressed, cache.secondary, original_slots, compressed_slots),
        )):
            if not count:
                continue
            if selections:
                row_logical, row_aligned, row_hits = _selection_traffic(
                    selections[offset:offset + slots], width, sector, sparse_flash)
                hits += row_hits * groups
            else:
                stride = align_up(paged.page_size * width, lcm(cache.packed_page_alignment, width))
                table = (paged.bank_page_map[bank] if len(paged.bank_page_map) > bank else
                         paged.block_table[request] if paged.block_table else ())
                begin = start if not two_banks else (start // paged.cmp_ratio if bank else start)
                row_logical, row_aligned = _page_traffic(begin, count, width, paged.page_size, stride, sector, table)
            logical += row_logical * groups
            aligned += row_aligned * groups
            dequant += row_logical // width * cache.dequant_width * groups
    return _Work(useful_qk, useful_pv, qk, pv, softmax, update, score, value, logical, aligned,
                 hits, dequant, entries, partial, qb_tiles)


def _traffic(die: int, direction: Literal["read", "write"], logical: int, aligned: int, sector: int,
             pipe: PipeName, *, hits: int = 0) -> DirectionalHbmAccess:
    return DirectionalHbmAccess(die, direction, logical, aligned, hits, aligned - hits, sector, aligned - hits, pipe)


def _stage_work(stages: tuple[LeafStageSpec, ...]) -> ResourceWorkTerms:
    cube = Counter[ComputePrecision]()
    vector = Counter[ComputePrecision]()
    for stage in stages:
        for dtype, amount in stage.work.aic_flops:
            cube[dtype] += amount
        for dtype, amount in stage.work.aiv_ops_by_dtype:
            vector[dtype] += amount
    access = tuple(access for stage in stages for access in stage.hbm_accesses)
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()), aiv_ops=sum(vector.values()), aiv_ops_by_dtype=tuple(vector.items()),
        mte1_bytes=sum(stage.work.mte1_bytes for stage in stages),
        mte2_aic_bytes=sum(a.aligned_bytes for a in access if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in access if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=sum(a.aligned_bytes for a in access if a.copy_pipe == "mte3"),
        fixpipe_bytes=sum(stage.work.fixpipe_bytes for stage in stages),
        hbm_read_bytes=sum(a.miss_bytes for a in access if a.direction == "read"),
        hbm_write_bytes=sum(a.miss_bytes for a in access if a.direction == "write"),
        l2_bytes=sum(a.hit_bytes for a in access),
    )


@dataclass(frozen=True, slots=True)
class PagedMlaPhysics:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = op.spec
        if spec.kind != "attention" or spec.paged is None or spec.mla is None:
            raise ValueError("paged_mla_requires_paged_attention_spec")
        paged, mla = spec.paged, spec.mla
        arch = hw.microarch
        if arch is None:
            raise ValueError("paged_mla_requires_microarchitecture")
        if min(paged.page_size, paged.kv_splits, paged.cmp_ratio, spec.num_q_heads, mla.kv_lora_rank) < 1:
            raise ValueError("paged_mla_invalid_geometry")
        if paged.selection_lists and len(paged.selection_lists) != spec.query_tokens:
            raise ValueError("paged_mla_selection_count_mismatch")
        abi = op.abi_binding.implementation_id
        if abi in _SPARSE_FLASH | _DENSE_FLASH | _MIXED_SPARSE and hw.soc_arch != "A5":
            raise ValueError(f"paged_mla_a5_implementation_required:{abi}")
        if abi in _SPARSE_FLASH and (mla.kv_lora_rank != 512 or spec.num_kv_heads != 1):
            raise ValueError("flash_mla_sparse_geometry_unsupported")
        if abi in _SPARSE_FLASH and spec.kv_dtype in _FP4 and (
                spec.flash_mla_ub is None or spec.flash_mla_ub.bytes_per_aiv < 259_264):
            raise ValueError("flash_mla_fp4_requires_pinned_ub_allocation")
        precision = _cache_precision(spec, abi, hw)
        peak = hw.native_cube_peak_tflops(precision)
        cache = _cache_rows(spec, mla, op)
        sector = arch.l2_sector_bytes
        work = _measure(spec, paged, mla, cache, abi, sector)
        die = op.occurrence_key[2]
        heads = spec.query_tokens * spec.num_q_heads if work.qb_tiles else 0
        q_width = 512 if abi in _SPARSE_FLASH else mla.kv_lora_rank + mla.qk_rope_head_dim
        q_bytes = ceil(heads * q_width * dtype_bytes(precision))
        query_port = next((port for port in op.input_ports if port.port_name in {"q", "query"}), None)
        if query_port is not None:
            q_bytes = 0 if query_port.onchip_ub_resident else query_port.physical_bytes + query_port.scale_bytes
        index_ports = tuple(port for port in op.input_ports if port.port_name in _INDEX_PORTS)
        indices = (sum(_index_bytes(port, hw.soc_arch) for port in index_ports if not port.onchip_ub_resident)
                   if index_ports else 4 * work.gather_entries)
        tables = 4 * sum(map(len, paged.block_table)) + 4 * sum(map(len, paged.bank_page_map)) if heads else 0
        inputs = q_bytes + indices + tables + (cache.auxiliary if heads else 0)
        output = ceil(heads * (mla.kv_lora_rank * dtype_bytes(_precision(spec.output_dtype))
                              + 4 * spec.return_lse))
        if op.output_ports:
            output = sum(port.physical_bytes + port.scale_bytes for port in op.output_ports
                         if not port.onchip_ub_resident)
        partial = work.partial_bytes
        if paged.atomic_split_decode:
            # Read/modify/write the destination instead of materializing split scratch.
            output += partial
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        aic_count = len(stream.aic_core_partition) or arch.aic_count
        aiv_count = len(stream.aiv_core_partition) or arch.aiv_count
        gather_pipe: PipeName = "mte2_aiv" if work.gather_entries or cache.dequant_width or abi in _SPARSE_FLASH else "mte2_aic"
        hbm_rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s")
        caps = (PipeCapTerm("hbm_r", hbm_rate / 1_000),) if hbm_rate is not None else ()
        paired_ns = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns") or 0.0
        handoff = paired_ns * _div_up(work.qb_tiles, min(aic_count, max(1, aiv_count // 2))) / 1e6
        operand = ceil((work.qk + work.pv) * dtype_bytes(precision) / (2 * 16))
        reads = (_traffic(die, "read", inputs, align_up(inputs, sector), sector, "mte2_aic"),)
        if not cache.resident:
            reads += (_traffic(die, "read", work.kv_logical, work.kv_aligned, sector, gather_pipe,
                               hits=work.kv_hits),)
        stages = (
            LeafStageSpec("fetch", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work.dequant_ops),)),
                          caps=caps, hbm_accesses=reads),
            LeafStageSpec("qk", ResourceWorkTerms(aic_flops=((precision, work.qk),), mte1_bytes=operand,
                                                   fixpipe_bytes=work.score_fixpipe)),
            LeafStageSpec("softmax", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work.softmax),)), latency_ms=handoff),
            LeafStageSpec("pv", ResourceWorkTerms(aic_flops=((precision, work.pv),), fixpipe_bytes=work.value_fixpipe)),
            LeafStageSpec("update", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work.update),)), latency_ms=handoff,
                          hbm_accesses=(_traffic(die, "write", partial, align_up(partial, sector), sector, "mte3"),)
                          if partial and not paged.atomic_split_decode else ()),
            LeafStageSpec("commit", hbm_accesses=(
                _traffic(die, "read", partial, align_up(partial, sector), sector, "mte2_aiv"),
                _traffic(die, "write", output, align_up(output, sector), sector, "mte3"),
            )),
        )
        total = _stage_work(stages)
        compute = max(total.total_aic_flops / (1e6 * peak), total.vector_time_us(dict(hw.vector_peaks_tflops)))
        read = total.hbm_read_bytes / (1e3 * arch.hbm_read_gbps)
        write = total.hbm_write_bytes / (1e3 * arch.hbm_write_gbps)
        hbm = max(read + arch.hbm_rw_alpha * write, write + arch.hbm_rw_alpha * read)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi, op.abi_binding.aclnn_symbol, "MIX",
            op.capture_eligibility or CaptureEligibility(
                True, op.capture_mode, "device_kernel" if op.capture_mode == "eager" else "aclgraph_replay"),
            TheoreticalLowerBound(compute, hbm, 0.0, l_star_us=max(compute, hbm)),
            hw.primitive_binding.manifest_sha256, op.abi_binding.upstream_source_ref,
        )
        edges = tuple(SyncEdge(src.stage_id, dst.stage_id, "paired_ffts" if dst.stage_id in {"softmax", "update"}
                               else "data") for src, dst in pairwise(stages))
        wave = TileWaveSpec(0, (0,), (WavePhaseSpec("paged_attention", stages, edges),), slots_depth=2)
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi, "periodic_waves", total, lineage, stream,
            emitted_ports=op.output_ports, tile_waves=(wave,), use_c11_wave_accel=True,
            memory_delta=MemoryFootprintDelta(
                workspace_peak_bytes=0 if paged.atomic_split_decode else partial,
                ub_peak_bytes=spec.flash_mla_ub.bytes_per_aiv if spec.flash_mla_ub is not None else 0,
                l2_hit_bytes=round(total.l2_bytes), l2_miss_bytes=round(total.total_hbm_bytes),
                hbm_read_bytes=round(total.hbm_read_bytes), hbm_write_bytes=round(total.hbm_write_bytes),
            ), useful_flops=((precision, work.useful_qk + work.useful_pv),),
        )


PAGED_MLA_LEAF = LeafKernelDescriptor(
    "paged_mla", frozenset({"attention"}), _PAGED_IMPLEMENTATIONS, PagedMlaPhysics(),
    declared_feature_flags=frozenset({"mqsmla_dsl_544_320", "enable_prefix_caching"}),
    supports_periodic_waves=True,
    upstream_sources=("cann/ops-transformer/attention/flash_mla", "DeepSeek/FlashMLA"),
)
