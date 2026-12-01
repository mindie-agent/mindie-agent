# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense Ascend GEMM and SplitK from typed geometry and hardware primitives."""

from dataclasses import dataclass, replace
from math import gcd
from typing import cast

from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    BufferAllocation,
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import dtype_bytes

_FRACTAL = 16
_SLOTS = 2
_ACCUMULATOR_BYTES = 4
_MX_GROUP = 32
_NZ = frozenset({"NZ", "FRACTAL_NZ", "INT8NZ"})
_ALIASES = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "w8a8": "int8",
    "w4a8": "int8", "fp8": "fp8_e4m3", "fp8_e4m3fn": "fp8_e4m3",
    "float8_e4m3fn": "fp8_e4m3", "float8_e5m2": "fp8_e5m2", "hif8": "hifloat8",
    "mx_fp8": "mxfp8", "mxfp8_e4m3": "mxfp8", "mx_fp4": "mxfp4", "mxfp4_e2m1": "mxfp4",
}


def _ceil(value: int, width: int) -> int:
    return (value + width - 1) // width


def _align(value: int, width: int) -> int:
    return _ceil(value, width) * width


def _bits(dtype: str) -> int:
    dtype = _ALIASES.get(dtype, dtype)
    if dtype == "mxfp4":
        return 4
    if dtype == "mxfp8":
        return 8
    return int(8 * dtype_bytes(dtype))


def _packed(elements: int, bits: int) -> int:
    return _ceil(elements * bits, 8)


def _sizes(size: int, tile: int) -> tuple[tuple[int, int], ...]:
    count, tail = divmod(size, tile)
    return tuple((width, repeats) for width, repeats in ((tile, count), (tail, bool(tail))) if repeats)


def _floor_sum(rows: int, stride: int, offset: int, granule: int) -> int:
    """Sum the sector indices of arithmetic-progression row addresses."""
    result = 0
    while True:
        step, stride = divmod(stride, granule)
        base, offset = divmod(offset, granule)
        result += rows * base + rows * (rows - 1) // 2 * step
        extent = rows * stride + offset
        if extent < granule:
            return result
        rows, offset = divmod(extent, granule)
        granule, stride = stride, granule


def _rectangle(rows: int, width: int, stride: int, offset: int, granule: int) -> int:
    end = offset + width + granule - 1
    sectors = _floor_sum(rows, stride, end, granule) - _floor_sum(rows, stride, offset, granule)
    if stride - width < granule:
        # An aligned sector shared by two rows of one DMA is fetched once.
        sectors -= _floor_sum(rows - 1, stride, end, granule) - _floor_sum(
            rows - 1, stride, offset + stride, granule,
        )
    return sectors * granule


def _address_classes(size: int, tile: int, step: int, granule: int):
    count, tail = divmod(size, tile)
    period = granule // gcd(step, granule)
    for start in range(min(count, period)):
        yield tile, start * step % granule, _ceil(count - start, period)
    if tail:
        yield tail, count * step % granule, 1


@dataclass(frozen=True, slots=True)
class _Operand:
    rows: int
    cols: int
    bits: int
    tile_rows: int
    tile_cols: int

    def transfers(self, granule: int) -> int:
        """Sector union per 2D DMA, folded by the periodic starting address."""
        stride = _packed(self.cols, self.bits)
        return sum(
            row_count * col_count * _rectangle(rows, _packed(cols, self.bits), stride, r + c, granule)
            for rows, r, row_count in _address_classes(self.rows, self.tile_rows, self.tile_rows * stride, granule)
            for cols, c, col_count in _address_classes(
                self.cols, self.tile_cols, _packed(self.tile_cols, self.bits), granule,
            )
        )

    @property
    def logical_bytes(self) -> int:
        return self.rows * _packed(self.cols, self.bits)


def _operand(rows: int, cols: int, tr: int, tc: int, bits: int, nz: bool, transpose: bool) -> _Operand:
    if transpose:
        rows, cols, tr, tc = cols, rows, tc, tr
    if nz:
        # A physical NZ panel is a run of 32-byte C0 rows, grouped by the C1 axis.
        c0 = 256 // bits
        return _Operand(_ceil(cols, c0), _align(rows, _FRACTAL) * c0, bits,
                        max(1, _ceil(tc, c0)), _align(tr, _FRACTAL) * c0)
    return _Operand(rows, cols, bits, tr, tc)


def _panel_k(request: int, quantum: int, bytes_per_quantum: int, capacity: int) -> int:
    return min(_align(request, quantum), capacity // bytes_per_quantum * quantum)


def _scale_bytes(rows: int, k: int, dtype: str, port: TensorPortContract | None) -> int:
    if port is not None and port.scale_bytes:
        return port.scale_bytes
    if _ALIASES.get(dtype, dtype) in {"mxfp4", "mxfp8"}:
        return rows * 2 * _ceil(k, 2 * _MX_GROUP)
    return 0


@dataclass(frozen=True, slots=True)
class _Tile:
    m: int
    n: int
    k: int
    a: int
    b: int
    l1: int
    c: int
    quantum: int


def _tile(spec: MatrixKernelSpec, arch: DieMicroarchSpec, rows: int, a: int, b: int,
          mx_a: bool, mx_b: bool, dequant_b: bool) -> _Tile:
    # Each MMAD consumes complete 32-byte K fractals. MX scale pairs span 64 K elements.
    quantum = max(256 // a, 256 // b, 2 * _MX_GROUP if mx_a or mx_b else 1)
    a_row = _packed(quantum, a) + (2 * _ceil(quantum, 64) if mx_a else 0)
    b_row = _packed(quantum, b) + (2 * _ceil(quantum, 64) if mx_b else 0)
    max_m = arch.l0a_bytes // (_SLOTS * a_row * _FRACTAL) * _FRACTAL
    max_n = arch.l0b_bytes // (_SLOTS * b_row * _FRACTAL) * _FRACTAL
    if not max_m or not max_n:
        raise ValueError("matrix_onchip_capacity_cannot_hold_one_k_fractal")
    tm = min(max_m, _align(min(rows, spec.tile_m or 128), _FRACTAL))
    tn = min(max_n, _align(min(spec.n, spec.tile_n or 128), _FRACTAL))
    while tm * tn * _ACCUMULATOR_BYTES > arch.l0c_bytes:
        if tm >= tn:
            tm = _align(tm // 2, _FRACTAL)
        else:
            tn = _align(tn // 2, _FRACTAL)
        if tm == tn == _FRACTAL and tm * tn * _ACCUMULATOR_BYTES > arch.l0c_bytes:
            raise ValueError("matrix_l0c_cannot_hold_one_fractal")
    aq, bq = tm * a_row, tn * b_row
    # Mixed-B decoding holds the incoming packed panel and the expanded Cube panel in L1.
    l1q = aq + bq + (_packed(tn * quantum, 4) if dequant_b else 0)
    tk = min(
        _panel_k(min(spec.k, spec.tile_k or 128), quantum, _SLOTS * aq, arch.l0a_bytes),
        _panel_k(min(spec.k, spec.tile_k or 128), quantum, _SLOTS * bq, arch.l0b_bytes),
        _panel_k(min(spec.k, spec.tile_k or 128), quantum, _SLOTS * l1q, arch.l1_bytes),
    )
    if not tk:
        raise ValueError("matrix_onchip_capacity_cannot_hold_one_k_fractal")
    panels = _SLOTS * (tk // quantum)
    return _Tile(tm, tn, tk, panels * aq, panels * bq, panels * l1q,
                 tm * tn * _ACCUMULATOR_BYTES, quantum)


def _strided_rate(hw: ResolvedHardwareEnv, row: int, stride: int, *, bypass: bool) -> float | None:
    if row >= stride:
        return None
    return next((p.bps_p50 for p in hw.primitive_binding.strided_cold_surface
                 if p.l2_cached != bypass and p.row_bytes == row and p.stride_bytes == stride), None)


def _read(die: int, useful: int, aligned: int, misses: int, granule: int, *, bypass: bool = False,
          vector: bool = False) -> DirectionalHbmAccess:
    return DirectionalHbmAccess(die, "read", useful, aligned, aligned - misses, misses, granule,
                                misses, "mte2_aiv" if vector else "mte2_aic", bypass)


def _sum_work(stages: tuple[LeafStageSpec, ...], precision: ComputePrecision) -> ResourceWorkTerms:
    vector = tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype)
    cube = sum(stage.work.total_aic_flops for stage in stages)
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    return ResourceWorkTerms(
        aic_flops=((precision, cube),) if cube else (), aiv_ops=sum(ops for _, ops in vector),
        aiv_ops_by_dtype=vector, mte1_bytes=sum(stage.work.mte1_bytes for stage in stages),
        mte2_aic_bytes=sum(access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aiv"),
        mte3_bytes=sum(access.aligned_bytes for access in accesses if access.copy_pipe == "mte3"),
        fixpipe_bytes=sum(stage.work.fixpipe_bytes for stage in stages)
        + sum(access.aligned_bytes for access in accesses if access.copy_pipe == "fixpipe"),
        hbm_read_bytes=sum(access.miss_bytes for access in accesses if access.direction == "read"),
        hbm_write_bytes=sum(access.miss_bytes for access in accesses if access.direction == "write"),
        l2_bytes=sum(access.hit_bytes for access in accesses) + sum(stage.work.l2_bytes for stage in stages),
    )


def _bound(work: ResourceWorkTerms, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec) -> TheoreticalLowerBound:
    rates = dict(arch.pipe_rates_per_s)
    cube = sum(ops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, ops in work.aic_flops)
    compute = max(cube, work.vector_time_us(dict(hw.vector_peaks_tflops)),
                  work.fixpipe_bytes * 1e6 / rates["fixpipe"] if work.fixpipe_bytes else 0)
    read = work.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
    write = work.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
    hbm = max(read, write) + arch.hbm_rw_alpha * min(read, write)
    l2 = work.l2_bytes * 1e6 / rates["l2"] if work.l2_bytes else 0
    return TheoreticalLowerBound(compute, max(hbm, l2), 0, l_star_us=max(compute, hbm, l2))


@dataclass(frozen=True, slots=True)
class DenseMatrixLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        if op.spec.kind != "matrix" or op.spec.grouped is not None or op.hccl_group is not None:
            raise ValueError(f"dense_matrix_binding_invalid:{op.occurrence_key}")
        spec = op.spec
        arch = hw.microarch
        if arch is None:
            raise ValueError("matrix_microarchitecture_required")
        if min(spec.m, spec.n, spec.k, spec.padded_m, spec.tile_m, spec.tile_n, spec.tile_k) < 0 or spec.split_k < 1:
            raise ValueError(f"matrix_geometry_invalid:{op.occurrence_key}")
        precision = cast(ComputePrecision, "hf32" if spec.is_hf32 else _ALIASES.get(spec.compute_dtype, spec.compute_dtype))
        abi = op.abi_binding
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        capture = op.capture_eligibility or CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "device_kernel")
        rows = max(spec.m, spec.padded_m)
        stages, delta = self._stages(op, hw, arch, spec, stream, rows, precision) if rows and spec.n and spec.k else (
            (), MemoryFootprintDelta(),
        )
        work = _sum_work(stages, precision)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX" if work.total_aiv_ops else "AIC" if stages else "LAUNCH", capture, _bound(work, hw, arch),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, stream, op.output_ports,
            stages=stages, sync_edges=tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in zip(stages, stages[1:], strict=False)),
            memory_delta=replace(delta, hbm_read_bytes=int(work.hbm_read_bytes), hbm_write_bytes=int(work.hbm_write_bytes),
                                 l2_hit_bytes=sum(access.hit_bytes for stage in stages for access in stage.hbm_accesses),
                                 l2_miss_bytes=int(work.hbm_read_bytes)),
            useful_flops=((precision, 2 * spec.m * spec.n * spec.k),) if stages else (),
        )

    def _stages(self, op, hw, arch, spec, stream, rows, precision):
        hw.native_cube_peak_tflops(precision)
        die = op.occurrence_key[2]
        a_bits, b_bits, out_bits = _bits(spec.dtype_a), _bits(spec.dtype_b), _bits(spec.output_dtype)
        mx = spec.mx_quant
        a_port = op.input_ports[0] if op.input_ports else None
        b_port = op.input_ports[1] if len(op.input_ports) > 1 else None
        scale_a = _scale_bytes(rows, spec.k, spec.dtype_a, a_port)
        scale_b = _scale_bytes(spec.n, spec.k, spec.dtype_b, b_port)
        mx_a = bool(mx and mx.act_mx_scaled) or _ALIASES.get(spec.dtype_a, spec.dtype_a).startswith("mxfp")
        mx_b = bool(mx and mx.weight_mx_scaled) or _ALIASES.get(spec.dtype_b, spec.dtype_b).startswith("mxfp")
        mixed_b = (mx_a and mx_b and a_bits == 8 and b_bits == 4) or bool(mx and mx.dequant_before_compute)
        tile = _tile(spec, arch, rows, a_bits, a_bits if mixed_b else b_bits, mx_a, mx_b, mixed_b)
        # Split boundaries are whole Cube K fractals, with a single physical tail.
        quantum = tile.quantum
        k_fractals = _ceil(spec.k, quantum)
        splits = min(spec.split_k, k_fractals)
        slice_fractals, larger_slices = divmod(k_fractals, splits)
        slice_gcd = quantum if larger_slices else slice_fractals * quantum
        panel_k = gcd(tile.k, slice_gcd) if splits > 1 else tile.k
        if panel_k < tile.k:
            tile = replace(tile, k=panel_k, a=tile.a * panel_k // tile.k,
                           b=tile.b * panel_k // tile.k, l1=tile.l1 * panel_k // tile.k)
        ma, nb = _ceil(rows, tile.m), _ceil(spec.n, tile.n)
        units = (stream.aic_core_partition or tuple(range(arch.aic_count)))[:ma * nb * splits]
        read, working_set, l2_capacity = self._operands(
            op, hw, arch, spec, rows, tile, ma, nb, units, a_port, b_port,
            a_bits, b_bits, scale_a, scale_b, mixed_b,
        )
        burst, granule = arch.hbm_burst_granule_bytes, arch.l2_sector_bytes
        vector_stages = ()
        ub = 0
        if mixed_b:
            ub = _packed(tile.n * panel_k, b_bits) + _packed(tile.n * panel_k, a_bits)
            if ub > arch.ub_bytes:
                raise ValueError(f"matrix_dequant_ub_capacity:{ub}>{arch.ub_bytes}")
            vector_stages = (LeafStageSpec("decode_weight", ResourceWorkTerms(
                aiv_ops_by_dtype=(("fp32", spec.n * spec.k * ma),),
            ), allocations=(BufferAllocation("weight_decode", "ub", ub),)),)
        issued_m = sum(_align(size, _FRACTAL) * count for size, count in _sizes(rows, tile.m))
        issued_n = sum(_align(size, _FRACTAL) * count for size, count in _sizes(spec.n, tile.n))
        issued_k = k_fractals * quantum
        l0_bytes = (issued_m * nb * issued_k * a_bits + issued_n * ma * issued_k * (a_bits if mixed_b else b_bits)) // 8
        l0_bytes += (issued_m * nb * 2 * _ceil(issued_k, 64) if mx_a else 0)
        l0_bytes += (issued_n * ma * 2 * _ceil(issued_k, 64) if mx_b else 0)
        p02 = tuple(rate for metric in ("l1_to_l0a_bytes_per_s_per_aic", "l1_to_l0b_bytes_per_s_per_aic")
                    if (rate := hw.primitive_band("P02_load_data", metric)) is not None)
        # MTE1's shared fallback row services both operands; directional rates limit it conservatively.
        mte_caps = (PipeCapTerm("mte1", min(p02) / 1000),) if p02 else ()
        load = LeafStageSpec("load_l0", ResourceWorkTerms(mte1_bytes=l0_bytes), caps=mte_caps,
                             placement=(PipePlacement("mte1", units),), allocations=(
                                 BufferAllocation("a_l1", "l1", tile.l1, units),
                                 BufferAllocation("a_l0", "l0a", tile.a, units),
                                 BufferAllocation("b_l0", "l0b", tile.b, units),
                             ))
        cube = LeafStageSpec("mmad", ResourceWorkTerms(aic_flops=((precision, 2 * issued_m * issued_n * issued_k),)),
                             placement=(PipePlacement("aic", units),),
                             allocations=(BufferAllocation("partial_c", "l0c", tile.c, units),))
        fix_rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
        fix_caps = (PipeCapTerm("fixpipe", fix_rate / 1000),) if fix_rate else ()
        output_port = op.output_ports[0] if op.output_ports else None
        output_bytes = output_port.physical_bytes if output_port and output_port.physical_bytes else _packed(rows * spec.n, out_bits)
        output_bytes += output_port.scale_bytes if output_port else 0
        write_bytes = _align(output_bytes, burst)
        workspace = max(op.workspace_bytes, rows * spec.n * splits * _ACCUMULATOR_BYTES if splits > 1 else 0)
        stages = (read, *vector_stages, load, cube)
        if splits > 1:
            partial_bytes = rows * spec.n * splits * _ACCUMULATOR_BYTES
            partial_dram = _align(partial_bytes, granule)
            resident = working_set + partial_dram <= l2_capacity
            misses = 0 if resident else partial_dram
            # Fixpipe publishes every FP32 partial before the AIV reduction can read it.
            partial_write = DirectionalHbmAccess(die, "write", partial_bytes, partial_dram, 0, misses,
                                                 granule, misses, "fixpipe")
            partial_read = _read(die, partial_bytes, partial_dram, misses, granule, vector=True)
            stages += (LeafStageSpec("write_partials", ResourceWorkTerms(l2_bytes=partial_dram if resident else 0),
                                     hbm_accesses=(partial_write,), caps=fix_caps,
                                     placement=(PipePlacement("fixpipe", units),)),)
            reduce_ops = (splits - 1 + spec.has_bias) * rows * spec.n
            if spec.output_dtype not in {"fp32", "float32"}:
                reduce_ops += rows * spec.n
            ub = max(ub, _ACCUMULATOR_BYTES * min(tile.n * tile.m, arch.ub_bytes // (2 * _ACCUMULATOR_BYTES)) * 2)
            stages += (LeafStageSpec("reduce_partials", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", reduce_ops),)),
                                     hbm_accesses=(partial_read,), allocations=(BufferAllocation("merge", "ub", ub),)),)
        if spec.has_bias:
            size = op.input_ports[2].physical_bytes if len(op.input_ports) > 2 else _packed(spec.n, out_bits)
            aligned = _align(size, granule)
            stages = (replace(read, hbm_accesses=(*read.hbm_accesses, _read(die, size, aligned, aligned, granule))), *stages[1:])
        pipe = "mte3" if splits > 1 else "fixpipe"
        output = DirectionalHbmAccess(die, "write", output_bytes, write_bytes, 0, write_bytes, burst, write_bytes, pipe)
        nominal_write = arch.hbm_write_gbps * 1e9
        write_rate = min(nominal_write, hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s") or nominal_write)
        write_caps = (PipeCapTerm("hbm_w", write_rate / 1000),)
        if splits == 1:
            write_caps += fix_caps
        stages += (LeafStageSpec("store", hbm_accesses=(output,), caps=write_caps,
                                placement=(PipePlacement("fixpipe", units),) if splits == 1 else ()),)
        return stages, MemoryFootprintDelta(workspace_peak_bytes=workspace, l1_peak_bytes=tile.l1,
            l0a_peak_bytes=tile.a, l0b_peak_bytes=tile.b, l0c_peak_bytes=tile.c, ub_peak_bytes=ub,
            l2_working_set_bytes=working_set)


    @staticmethod
    def _operands(op, hw, arch, spec, rows, tile, ma, nb, units, a_port, b_port,
                  a_bits, b_bits, scale_a, scale_b, mixed_b):
        die = op.occurrence_key[2]
        granule = arch.l2_sector_bytes
        burst = arch.hbm_burst_granule_bytes
        bypass = spec.l2_weight_cache_disable
        weight_granule = burst if bypass else granule
        a = _operand(rows, spec.k, tile.m, tile.k, a_bits,
                     (a_port.storage_format if a_port else spec.layout_a) in _NZ, spec.transpose_a)
        b = _operand(spec.k, spec.n, tile.k, tile.n, b_bits,
                     (b_port.storage_format if b_port else spec.layout_b) in _NZ, spec.transpose_b)
        a_copy, b_copy = a.transfers(granule), b.transfers(weight_granule)
        # An L2 hit requires an independently schedulable L2 resource in the bound hardware.
        l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if "l2" in dict(arch.pipe_rates_per_s) else 0
        deepgemm = op.abi_binding.abi_id.startswith("deepgemm_ascend.")
        if deepgemm and (min(4, ma) * _packed(tile.m * spec.k, a_bits)
                         + min(8, nb) * _packed(tile.n * spec.k, b_bits)) <= l2_capacity:
            # 4x8 persistent swizzle reuses each A panel across N and B across M within the superrow.
            a_groups, b_groups = _ceil(nb, 8), _ceil(ma, 4)
        elif a_copy + (0 if bypass else b_copy) + scale_a + scale_b <= l2_capacity:
            a_groups = b_groups = 1
        else:
            a_groups, b_groups = nb, ma
        if bypass:
            b_groups = ma
        working_set = a_copy + scale_a + (0 if bypass else b_copy + scale_b)
        a_access = _read(die, a.logical_bytes * nb, a_copy * nb, a_copy * a_groups, granule)
        b_access = _read(die, b.logical_bytes * ma, b_copy * ma, b_copy * b_groups, weight_granule,
                         bypass=bypass, vector=mixed_b)
        scale_access = tuple(
            _read(die, size * copies, _align(size, sector) * copies, _align(size, sector) * groups,
                  sector, bypass=skip, vector=vec)
            for size, copies, groups, sector, skip, vec in (
                (scale_a, nb, a_groups, granule, False, False),
                (scale_b, ma, b_groups, weight_granule, bypass, mixed_b),
            ) if size
        )
        nominal_read = arch.hbm_read_gbps * 1e9
        read_rate = min(nominal_read, hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s") or nominal_read)
        row = _packed(b.tile_cols, b_bits)
        stride = _packed(b.cols, b_bits)
        measured = _strided_rate(hw, row, stride, bypass=bypass)
        if measured is not None and measured > 0 and b_access.miss_bytes:
            # Surface bandwidth counts useful payload. Convert once to the aligned service basis.
            read_rate = min(read_rate, measured * b_access.aligned_bytes / b_access.logical_bytes)
        read = LeafStageSpec("load_operands", hbm_accesses=(a_access, b_access, *scale_access),
                             caps=(PipeCapTerm("hbm_r", read_rate / 1000),),
                             placement=(PipePlacement("mte2_aic", units),))
        return read, working_set, l2_capacity


MATRIX_DESCRIPTOR = LeafKernelDescriptor(
    "matrix", frozenset({"matrix"}),
    frozenset({
        "matrix", "dense_gemm", "matmul", "MatMulV3", "QuantBatchMatmulV3", "matrix_composite",
        "aclnnMatmul", "aclnnMm", "aclnnQuantMatmulV5", "aclnnQuantBatchMatmulV3",
        "qkv_projection_composite", "output_projection_composite", "gate_up_projection_composite",
        "down_projection_composite", "logits_composite",
        *(f"deepgemm_ascend.{variant}_{layout}" for variant in ("bf16_gemm", "fp8_fp4_gemm")
          for layout in ("nt", "nn", "tn", "tt")),
    }),
    DenseMatrixLeaf(),
    declared_feature_flags=frozenset({"local_projection_tp", "weight_nz_mode"}),
    upstream_sources=("ops-nn/matmul/mat_mul_v3", "ops-nn/matmul/quant_batch_matmul_v3", "catlass/gemm"),
)
