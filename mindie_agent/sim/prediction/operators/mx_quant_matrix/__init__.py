# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed MX matrix execution and physical traffic accounting."""

from dataclasses import dataclass

from mindie_agent.sim.ir import (
    DieMicroarchSpec,
    PostLoadWeightABI,
    PrimitiveId,
    ResolvedHardwareEnv,
)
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
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MxQuantEpilogueParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp

_MX_GROUP = 32
_MX_PAIR = 2 * _MX_GROUP
_MX_SCALE_BYTES_PER_CYCLE = 32  # P02 LoadData scale path on MX-capable Cube.
_SWIZZLE_M, _SWIZZLE_N = 4, 8

_BITS = {
    "int4": 4,
    "int4_pack": 4,
    "mxfp4": 4,
    "fp4_e2m1": 4,
    "int8": 8,
    "w8a8": 8,
    "w4a8": 8,
    "fp8": 8,
    "mxfp8": 8,
    "fp8_e4m3": 8,
    "fp8_e5m2": 8,
    "hifloat8": 8,
    "bf16": 16,
    "fp16": 16,
    "fp32": 32,
    "hf32": 32,
    "int32": 32,
}
_PRECISION: dict[str, ComputePrecision] = {
    "bf16": "bf16",
    "fp16": "fp16",
    "int8": "int8",
    "int4": "int4",
    "w8a8": "int8",
    "w4a8": "int8",
    "fp8": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "hifloat8": "hifloat8",
    "mxfp8": "mxfp8",
    "mxfp4": "mxfp4",
    "fp4_e2m1": "fp4_e2m1",
    "fp32": "fp32",
    "hf32": "hf32",
}
_SCALE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4, "int64": 8, "e8m0": 1, "ue8m0": 1, "fp8_e8m0": 1}
_MX_DTYPES = {"mxfp4", "fp4_e2m1", "mxfp8"}
_NZ = {"NZ", "FRACTAL_NZ"}
_ACTIVATION_OPS = {"none": 0, "silu": 5, "swiglu": 6, "situ": 6, "gelu": 9, "geglu": 10}
_ACTIVATION_PORTS = frozenset({"a", "x", "x1", "activation", "input", "input_tensor"})
_WEIGHT_PORTS = frozenset({"b", "x2", "weight", "weights"})


def _ceil(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


def _align(value: int, unit: int) -> int:
    return _ceil(value, unit) * unit


def _group_rows(spec: MatrixKernelSpec) -> tuple[int, ...]:
    group = spec.grouped
    if group is None:
        return (spec.m,)
    if group.group_rows:
        return group.group_rows
    if group.group_list_type == "count":
        return group.group_list
    if group.group_list_type == "cumsum" and group.group_list:
        return tuple(
            end - start
            for start, end in zip((0, *group.group_list[:-1]), group.group_list, strict=True)
        )
    if group.routing is not None:
        return group.routing.per_expert_token_counts
    if spec.m:
        raise ValueError("mx_matrix_group_rows_required")
    return ()


def _port(
    ports: tuple[TensorPortContract, ...], names: frozenset[str]
) -> TensorPortContract | None:
    return next((port for port in ports if port.port_name in names), None)


def _operand(
    dtype: str, layout: str, mx: bool, group_size: int, scale_bytes: int
) -> PostLoadWeightABI:
    nz = layout in _NZ
    return PostLoadWeightABI(
        "matrix_operand",
        dtype,
        dtype,
        "FRACTAL_NZ" if nz else "ND",
        nz_m_align=16 if nz else 1,
        nz_k_align=256 // _BITS[dtype] if nz else 1,
        scale_group_size=_MX_GROUP if mx else group_size,
        scale_elem_bytes=1 if mx else scale_bytes,
        scale_pair_padded=mx,
    )


def _matrix_bytes(abi: PostLoadWeightABI, rows: int, k: int) -> tuple[int, int]:
    payload, padding, scales = abi.physical_matrix_bytes(rows, k, _BITS[abi.resident_format])
    return payload + padding, scales


@dataclass(frozen=True, slots=True)
class _Panels:
    requests: int
    misses: int
    scales: int


def _panels(
    abi: PostLoadWeightABI, rows: int, k: int, tile: int, partners: int, unique: int
) -> _Panels:
    full, tail = divmod(rows, tile)
    payload, scales = _matrix_bytes(abi, tile, k)
    tail_payload, tail_scales = _matrix_bytes(abi, tail, k)
    all_scales = full * scales + tail_scales
    size = full * payload + tail_payload + all_scales
    return _Panels(size * partners, size * unique, all_scales * partners)


def _cap(
    hw: ResolvedHardwareEnv,
    cores: int,
    pipe: PipeName,
    primitive: PrimitiveId,
    metric: str,
) -> tuple[PipeCapTerm, ...]:
    rate = hw.primitive_band(primitive, metric) or hw.primitive_band(
        primitive, metric, stat="certified_upper_capacity"
    )
    return (PipeCapTerm(pipe, cores * rate / 1000),) if rate else ()


def _output(
    spec: MatrixKernelSpec,
    mx: MxQuantEpilogueParams,
    op: PhysicalKernelOp,
    rows: int,
    width: int,
) -> tuple[int, tuple[TensorPortContract, ...]]:
    dtype = mx.epilogue_quant_dtype or spec.output_dtype
    output = _port(op.output_ports, frozenset({"output", "out", "y", "activation", "tensor"}))
    if output is None and len(op.output_ports) == 1:
        (output,) = op.output_ports
    payload = _ceil(rows * width * _BITS[dtype], 8)
    scale_shape = (rows, _ceil(width, _MX_PAIR), 2) if dtype in _MX_DTYPES else ()
    scale_bytes = rows * 2 * _ceil(width, _MX_PAIR) if scale_shape else 0
    if output is not None:
        physical = output.physical_bytes + max(output.scale_bytes, scale_bytes)
        return physical, op.output_ports
    if op.output_ports:
        raise ValueError("mx_matrix_output_port_missing")
    plane = "e8m0_block1x32" if scale_shape else mx.epilogue_scale_plane
    return payload + scale_bytes, (
        TensorPortContract(
            "output",
            "ND",
            dtype,
            (rows, width),
            (rows, width),
            payload,
            payload,
            plane,
            "e8m0" if scale_shape else "",
            scale_shape,
            scale_bytes,
            _MX_GROUP if scale_shape else 0,
            quant_already_materialized=bool(mx.epilogue_quant_dtype),
        ),
    )


@dataclass(frozen=True, slots=True)
class _OperandTraffic:
    left: _Panels
    right: _Panels
    tile_count: int
    working_set: int


def _operand_traffic(
    spec: MatrixKernelSpec, arch: DieMicroarchSpec, rows: tuple[int, ...],
    a_abi: PostLoadWeightABI, b_abi: PostLoadWeightABI, deepgemm: bool,
) -> _OperandTraffic:
    group = spec.grouped
    tile_m = _align(spec.tile_m or (group.base_m if group else 0) or 128, 16)
    tile_n = _align(spec.tile_n or (group.base_n if group else 0) or 128, 16)
    n_tiles = _ceil(spec.n, tile_n)
    max_a, max_b = (
        sum(_matrix_bytes(abi, extent, spec.k))
        for abi, extent in (
            (a_abi, min(tile_m, max(rows))),
            (b_abi, min(tile_n, spec.n)),
        )
    )
    swizzle_m, swizzle_n = (
        (_SWIZZLE_M, _SWIZZLE_N)
        if deepgemm
        else (1, 1)
    )
    working_set = (
        min(swizzle_m, _ceil(max(rows), tile_m)) * max_a + min(swizzle_n, n_tiles) * max_b
    )
    reuse = working_set <= arch.l2_bytes * arch.l2_effective_fraction
    a_requests = b_requests = a_misses = b_misses = a_scales = b_scales = m_tiles = 0
    for row in rows:
        if not row:
            continue
        physical_rows = row if group else max(row, spec.padded_m)
        m_count = _ceil(physical_rows, tile_m)
        m_tiles += m_count
        left = _panels(
            a_abi,
            physical_rows,
            spec.k,
            tile_m,
            n_tiles,
            _ceil(n_tiles, swizzle_n) if reuse else n_tiles,
        )
        right = _panels(
            b_abi,
            spec.n,
            spec.k,
            tile_n,
            m_count,
            _ceil(m_count, swizzle_m)
            if reuse and not spec.l2_weight_cache_disable
            else m_count,
        )
        a_requests += left.requests
        a_misses += left.misses
        b_requests += right.requests
        b_misses += right.misses
        a_scales += left.scales
        b_scales += right.scales
    return _OperandTraffic(
        _Panels(a_requests, a_misses, a_scales), _Panels(b_requests, b_misses, b_scales),
        m_tiles * n_tiles, working_set,
    )


def _read_access(
    rank: int, sector: int, burst: int, panel: _Panels, copy: PipeName, bypass: bool,
) -> DirectionalHbmAccess:
    aligned = _align(panel.requests, sector)
    misses = _align(panel.misses, sector)
    return DirectionalHbmAccess(rank, "read", panel.requests, aligned, aligned - misses,
                                misses, sector, _align(panel.misses, burst), copy, bypass)


def _stage_dag(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, aic: tuple[int, ...], aiv: tuple[int, ...],
    accesses: tuple[DirectionalHbmAccess, ...], cast: tuple[tuple[ComputePrecision, int], ...],
    vector: tuple[tuple[ComputePrecision, int], ...], widen_bytes: int, scale_bytes: int,
    read: ResourceWorkTerms, load: ResourceWorkTerms, cube: ResourceWorkTerms,
    publish: ResourceWorkTerms, store: ResourceWorkTerms,
) -> tuple[LeafStageSpec, ...]:
    stages = [LeafStageSpec("gm_read", read, hbm_accesses=accesses)]
    if cast:
        stages.append(LeafStageSpec(
            "unpack_weight", ResourceWorkTerms(aiv_ops_by_dtype=cast, mte3_bytes=widen_bytes),
            placement=(PipePlacement("aiv", aiv), PipePlacement("mte3", aiv)),
        ))
    stages.extend((
        LeafStageSpec("load_operands", load,
                      latency_ms=scale_bytes * 1000 / (_MX_SCALE_BYTES_PER_CYCLE * arch.clock_hz * len(aic)),
                      latency_from_first_service=True, placement=(PipePlacement("mte1", aic),)),
        LeafStageSpec("mmad", cube, placement=(PipePlacement("aic", aic),)),
        LeafStageSpec("fixpipe", publish, placement=(PipePlacement("fixpipe", aic),),
                      caps=_cap(hw, len(aic), "fixpipe", "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")),
    ))
    if vector:
        stages.append(LeafStageSpec("epilogue", ResourceWorkTerms(aiv_ops_by_dtype=vector),
                                    placement=(PipePlacement("aiv", aiv),)))
    stages.append(LeafStageSpec("gm_write", store))
    return tuple(stages)


class MxQuantMatrix:
    """Lower a resolved matrix ABI to a bounded sequence of resource stages."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = op.spec
        if spec.kind != "matrix":
            raise ValueError(f"mx_matrix_spec_required:{spec.kind}")
        arch = hw.microarch
        if arch is None:
            raise ValueError("mx_matrix_microarchitecture_required")
        if min(spec.m, spec.n, spec.k) < 0 or spec.split_k != 1:
            raise ValueError("mx_matrix_invalid_geometry_or_split_k")
        mx = spec.mx_quant or MxQuantEpilogueParams()
        a = _port(op.input_ports, _ACTIVATION_PORTS)
        b = _port(op.input_ports, _WEIGHT_PORTS)
        a_abi = _operand(
            spec.dtype_a,
            a.storage_format if a else spec.layout_a,
            mx.act_mx_scaled
            or spec.dtype_a in _MX_DTYPES
            or bool(a and a.scale_plane == "e8m0_block1x32"),
            mx.activation_scale_group_size,
            _SCALE_BYTES.get(a.scale_dtype, 0) if a else 0,
        )
        b_abi = _operand(
            spec.dtype_b,
            b.storage_format if b else spec.layout_b,
            mx.weight_mx_scaled
            or spec.dtype_b in _MX_DTYPES
            or bool(b and b.scale_plane == "e8m0_block1x32"),
            mx.weight_scale_group_size,
            _SCALE_BYTES.get(b.scale_dtype if b else mx.weight_scale_dtype, 0),
        )
        precision = _PRECISION[spec.compute_dtype]
        if precision == "fp8_e4m3" and a_abi.scale_pair_padded and b_abi.scale_pair_padded:
            precision = "mxfp8"
        cube_peak = hw.native_cube_peak_tflops(precision)
        if a_abi.scale_pair_padded or b_abi.scale_pair_padded:
            hw.native_cube_peak_tflops("mxfp4" if _BITS[precision] == 4 else "mxfp8")
        rows = _group_rows(spec)
        if any(row < 0 for row in rows) or sum(rows) != spec.m:
            raise ValueError("mx_matrix_group_rows_mismatch")
        gated = (
            mx.epilogue_activation in {"swiglu", "geglu", "situ"}
            or spec.variant == "gate_up_situ_mx"
        )
        if gated and spec.n % 2:
            raise ValueError("mx_matrix_gate_requires_even_width")
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager",
            op.capture_mode,
            "device_kernel",
        )
        work, memory, stages, ports = self._stages(
            op,
            spec,
            hw,
            arch,
            mx,
            rows,
            precision,
            stream,
            gated,
            a_abi,
            b_abi,
            bool(a and a.onchip_ub_resident),
            bool(b and b.onchip_ub_resident),
        )
        compute_us = max(
            work.total_aic_flops / (cube_peak * 1e6),
            work.vector_time_us(dict(hw.vector_peaks_tflops)),
        )
        read_us = memory.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
        write_us = memory.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
        hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key,
            op.source_logical_ids,
            op.family,
            op.abi_binding.implementation_id,
            op.abi_binding.aclnn_symbol,
            "MIX" if work.total_aiv_ops else "AIC",
            capture,
            TheoreticalLowerBound(compute_us, hbm_us, 0, l_star_us=max(compute_us, hbm_us)),
            hw.primitive_binding.manifest_sha256,
            op.abi_binding.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key,
            op.family,
            op.abi_binding.implementation_id,
            "dag",
            work,
            lineage,
            stream,
            emitted_ports=ports,
            stages=stages,
            memory_delta=memory,
            sync_edges=tuple(
                SyncEdge(a.stage_id, b.stage_id) for a, b in zip(stages, stages[1:], strict=False)
            ),
            useful_flops=((precision, 2 * spec.m * spec.n * spec.k),),
        )

    def _stages(
        self,
        op: PhysicalKernelOp,
        spec: MatrixKernelSpec,
        hw: ResolvedHardwareEnv,
        arch: DieMicroarchSpec,
        mx: MxQuantEpilogueParams,
        rows: tuple[int, ...],
        precision: ComputePrecision,
        stream: StreamOverlapContract,
        gated: bool,
        a_abi: PostLoadWeightABI,
        b_abi: PostLoadWeightABI,
        a_resident: bool,
        b_resident: bool,
    ) -> tuple[
        ResourceWorkTerms,
        MemoryFootprintDelta,
        tuple[LeafStageSpec, ...],
        tuple[TensorPortContract, ...],
    ]:
        if not spec.m or not spec.n or not spec.k:
            return ResourceWorkTerms(), MemoryFootprintDelta(), (), ()
        group = spec.grouped
        deepgemm = op.abi_binding.implementation_id.startswith("deepgemm_")
        traffic = _operand_traffic(spec, arch, rows, a_abi, b_abi, deepgemm)
        left, right = traffic.left, traffic.right
        mx_cube = precision in _MX_DTYPES or a_abi.scale_pair_padded
        rank = op.occurrence_key[2]
        sector = arch.l2_sector_bytes
        fix_width = 4 if precision in {"int4", "int8"} or spec.output_dtype == "fp32" else 2
        epilogue = gated or mx.epilogue_activation != "none" or bool(mx.epilogue_quant_dtype)
        active_rows = spec.m if group else max(spec.m, spec.padded_m)
        output_rows = (
            max(active_rows, group.allocated_rows) if group and deepgemm else active_rows
        )
        output_width = spec.n // 2 if gated else spec.n
        output_bytes, ports = _output(spec, mx, op, output_rows, output_width)
        fix = (
            active_rows * spec.n * fix_width
            if epilogue
            else _ceil(active_rows * spec.n * _BITS[spec.output_dtype], 8)
        )
        k_issued = _align(spec.k, _MX_PAIR if mx_cube else 256 // _BITS[precision])
        m_issued = sum(_align(row, 16) for row in rows) if group else _align(output_rows, 16)
        issued = 2 * m_issued * _align(spec.n, 16) * k_issued
        aic = (stream.aic_core_partition or tuple(range(arch.aic_count)))[: traffic.tile_count]
        aiv = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        widen = mx.dequant_before_compute or (_BITS[spec.dtype_b] == 4 and _BITS[precision] == 8)
        widen_ops = (right.requests - right.scales) * 2 if widen else 0
        vector_dtype = "fp16" if _weight_is_float(spec.dtype_b) else "int8"
        cast = ((vector_dtype, widen_ops),) if widen_ops else ()
        activation = (
            "situ" if gated and mx.epilogue_activation == "none" else mx.epilogue_activation
        )
        vector_ops = active_rows * output_width * _ACTIVATION_OPS[activation]
        if mx.epilogue_quant_dtype:
            # Abs, max reduction, scale selection, multiplication and conversion per output block.
            vector_ops += 4 * active_rows * output_width
        vector = (("fp32", vector_ops),) if vector_ops else ()
        accesses = tuple(
            _read_access(rank, sector, arch.hbm_burst_granule_bytes, panel, copy, bypass)
            for panel, copy, bypass, resident in (
                (left, "mte2_aic", False, a_resident),
                (right, "mte2_aiv" if widen else "mte2_aic", spec.l2_weight_cache_disable, b_resident),
            )
            if panel.requests and not resident
        )
        read = sum(int(access.dram_service_bytes) for access in accesses)
        hit = sum(access.hit_bytes for access in accesses)
        write = (
            _align(output_bytes, arch.hbm_burst_granule_bytes)
            if any(not port.onchip_ub_resident for port in ports)
            else 0
        )
        # Fixpipe accounts for the L0C publication even when the AIV consumes it locally.
        widened_bytes = widen_ops + right.scales if widen else 0
        move = left.requests + (widened_bytes if widen else right.requests)
        store = ResourceWorkTerms(
            mte3_bytes=output_bytes if epilogue and write else 0, hbm_write_bytes=write
        )
        read_work = ResourceWorkTerms(hbm_read_bytes=read)
        load = ResourceWorkTerms(mte1_bytes=move)
        cube = ResourceWorkTerms(aic_flops=((precision, issued),))
        publish = ResourceWorkTerms(fixpipe_bytes=fix)
        stages = _stage_dag(hw, arch, aic, aiv, accesses, cast, vector, widened_bytes,
                            left.scales + right.scales if mx_cube else 0, read_work, load, cube, publish, store)
        total = ResourceWorkTerms(
            aic_flops=cube.aic_flops,
            aiv_ops_by_dtype=cast + vector,
            mte1_bytes=move,
            mte2_aic_bytes=sum(
                access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aic"
            ),
            mte2_aiv_bytes=sum(
                access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aiv"
            ),
            mte3_bytes=store.mte3_bytes + widened_bytes,
            fixpipe_bytes=fix,
            hbm_read_bytes=read,
            hbm_write_bytes=write,
            l2_bytes=hit,
        )
        memory = MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes,
            l2_working_set_bytes=traffic.working_set,
            l2_hit_bytes=hit,
            l2_miss_bytes=sum(access.miss_bytes for access in accesses),
            hbm_read_bytes=read,
            hbm_write_bytes=write,
        )
        return total, memory, stages, ports


def _weight_is_float(dtype: str) -> bool:
    return dtype in _MX_DTYPES or dtype.startswith("fp")


MX_QUANT_MATRIX_DESCRIPTOR = LeafKernelDescriptor(
    family_name="mx_quant_matrix",
    supported_spec_kinds=frozenset({"matrix"}),
    owned_implementation_ids=frozenset(
        {
            "ascend_prepared_mx32_matrix",
            "ascend_w4a8_msd",
            "ascend_w4a8_msd_grouped_down",
            "grouped_gate_up_situ_mxfp4_source",
            "mxfp4_gemm",
            "mxfp8_gemm",
            "deepgemm_mx8",
            "deepgemm_mx4",
            "deepgemm_mx8w4",
        }
    ),
    kernel=MxQuantMatrix(),
    declared_feature_flags=frozenset({"activation_quant_fusion"}),
    upstream_sources=("vllm-ascend/quantization/methods", "DeepGEMM-Ascend"),
)
