# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Grouped matrix and SwiGLU-quant physics for the typed Hub evaluator."""

from dataclasses import dataclass
from typing import cast

from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    ScalePlaneKind,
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
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

_FUSION = "gmm_swiglu_quant_fusion"
_FUSED = "grouped_matmul_swiglu_quant_v2"
_DEQUANT = "ascend_grouped_int32_dequant_swiglu"
_MX_BITS = {"mxfp4": 4, "mxfp8": 8}
_DTYPES = {"w8a8": "int8", "w4a8": "int8", "fp8": "fp8_e4m3", "fp4": "fp4_e2m1",
           "fp8_e4m3fn": "fp8_e4m3", "mx_fp4": "mxfp4", "mx_fp8": "mxfp8",
           "mxfp4_e2m1": "mxfp4", "mxfp8_e4m3": "mxfp8"}


def _ceildiv(value: int, block: int) -> int:
    return (value + block - 1) // block


def _align(value: int, block: int) -> int:
    return _ceildiv(value, block) * block


def _dtype(value: str) -> str:
    return _DTYPES.get(value, canonical_format(value))


def _bits(dtype: str) -> int:
    return _MX_BITS[dtype] if dtype in _MX_BITS else int(8 * dtype_bytes(dtype))


def _row_bytes(columns: int, bits: int) -> int:
    return _ceildiv(columns * bits, 8)


def _groups(spec: MatrixKernelSpec, group: GroupedMatrixParams) -> tuple[int, ...]:
    routing = group.routing
    rows = group.group_rows or (routing.per_expert_token_counts if routing is not None else ())
    if group.group_list:
        match group.group_list_type:
            case "cumsum":
                ends = group.group_list
                counts = tuple(b - a for a, b in zip((0, *ends[:-1]), ends, strict=True))
            case "count":
                counts = group.group_list
            case "key_value":
                if len(group.group_list) % 2:
                    raise ValueError("grouped_matrix_incomplete_key_value_list")
                keys = group.group_list[::2]
                values = group.group_list[1::2]
                if min(keys) < 0 or any(a >= b for a, b in zip(keys[:-1], keys[1:], strict=True)):
                    raise ValueError("grouped_matrix_invalid_expert_keys")
                values_by_key = dict(zip(keys, values, strict=True))
                counts = tuple(values_by_key.get(i, 0) for i in range(max(len(rows), keys[-1] + 1)))
            case _:
                raise ValueError("grouped_matrix_unexpected_group_list")
        if rows and rows != counts:
            raise ValueError("grouped_matrix_group_list_routing_mismatch")
        rows = counts
    if not rows and group.group_list_type == "none":
        rows = (spec.m,)
    if not rows and spec.m:
        raise ValueError("grouped_matrix_requires_expert_rows")
    allocated = group.allocated_rows or spec.padded_m or spec.m
    if any(row < 0 for row in rows) or sum(rows) > allocated:
        raise ValueError("grouped_matrix_invalid_expert_rows")
    if routing is not None and rows != routing.per_expert_token_counts:
        raise ValueError("grouped_matrix_routing_mismatch")
    return rows


def _scale_row(width: int, dtype: str, group_size: int, scale_dtype: str, *, mx: bool) -> int:
    if mx:
        return 2 * _ceildiv(width, 64)
    if group_size:
        return _ceildiv(width, group_size) * _row_bytes(1, _bits(scale_dtype or dtype))
    return 0


def _operand_bytes(rows: int, columns: int, dtype: str, *, nz: bool, transpose: bool) -> int:
    bits = _bits(dtype)
    if nz:
        outer, inner = (rows, columns) if transpose else (columns, rows)
        return _align(outer, 16) * _row_bytes(_align(inner, 256 // bits), bits)
    return rows * _row_bytes(columns, bits) if transpose else columns * _row_bytes(rows, bits)


@dataclass(frozen=True, slots=True)
class _MatrixWork:
    issued: int
    useful: int
    activation_bytes: int
    weight_bytes: int
    activation_hits: int
    weight_hits: int
    mte1_bytes: int
    l1: int
    l0a: int
    l0b: int
    l0c: int
    active_cores: int


def _matrix_work(spec: MatrixKernelSpec, group: GroupedMatrixParams, rows: tuple[int, ...],
                 arch: DieMicroarchSpec, compute: str,
                 epilogue: MxQuantEpilogueParams, available_cores: int) -> _MatrixWork:
    a = _dtype(spec.dtype_a)
    b = "int4" if spec.dtype_b == "w4a8" else _dtype(spec.dtype_b)
    a_bits, b_bits = _bits(a), _bits(b)
    fractal_k = 256 // _bits(compute)
    tile_m = min(_align(spec.tile_m or group.base_m or 128, 16), _align(max(rows), 16))
    tile_n = min(_align(spec.tile_n or group.base_n or 256, 16), _align(spec.n, 16))
    tile_m = min(tile_m, arch.l0c_bytes // (64 * 4) * 16)
    tile_n = min(tile_n, arch.l0c_bytes // (tile_m * 4 * 16) * 16)
    a_cube_bits, b_cube_bits = (a_bits, b_bits) if not epilogue.dequant_before_compute else (
        _bits(compute), _bits(compute))
    k_limit = min(arch.l0a_bytes * 8 // (tile_m * a_cube_bits),
                  arch.l0b_bytes * 8 // (tile_n * b_cube_bits))
    tile_k = min(_align(spec.tile_k or epilogue.l1_k_tile or 256, fractal_k),
                 k_limit // fractal_k * fractal_k, _align(spec.k, fractal_k))
    if tile_k == 0:
        raise ValueError("grouped_matrix_tile_exceeds_l0_capacity")
    l0a = tile_m * _row_bytes(tile_k, a_cube_bits)
    l0b = tile_n * _row_bytes(tile_k, b_cube_bits)
    a_mx = a in _MX_BITS or epilogue.act_mx_scaled
    b_mx = b in _MX_BITS or epilogue.weight_mx_scaled
    a_scale = _scale_row(spec.k, a, epilogue.activation_scale_group_size,
                         spec.activation_scale_format or "fp32", mx=a_mx)
    b_scale = _scale_row(spec.k, b, epilogue.weight_scale_group_size,
                         epilogue.weight_scale_dtype or spec.weight_scale_format or "fp32", mx=b_mx)
    if not a_scale and spec.activation_scale_format:
        a_scale = _row_bytes(1, _bits(spec.activation_scale_format))
    if not b_scale and spec.weight_scale_format:
        b_scale = _row_bytes(1, _bits(spec.weight_scale_format))
    active = tuple(r for r in rows if r)
    weight = _operand_bytes(spec.n, spec.k, b, nz=spec.layout_b in {"NZ", "FRACTAL_NZ"},
                            transpose=spec.transpose_b) + spec.n * (b_scale + 4 * spec.has_bias)
    activation = tuple(_operand_bytes(r, spec.k, a, nz=spec.layout_a in {"NZ", "FRACTAL_NZ"},
                                      transpose=not spec.transpose_a) + r * a_scale for r in active)
    m_tiles = tuple(_ceildiv(r, tile_m) for r in active)
    n_tiles = _ceildiv(spec.n, tile_n)
    issued_m = sum(_align(r, 16) for r in active)
    issued_n = _align(spec.n, 16)
    issued_k = _align(spec.k, fractal_k)
    if spec.split_k > 1:
        raise ValueError("grouped_matrix_split_k_requires_partial_output_contract")
    # A panel can be shared only while the active expert's working set fits in L2.
    capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
    a_hits = sum(a_bytes * (n_tiles - 1) for a_bytes in activation if weight + a_bytes <= capacity)
    b_hits = sum(weight * (tiles - 1) for tiles, a_bytes in zip(m_tiles, activation, strict=True)
                 if not spec.l2_weight_cache_disable and weight + a_bytes <= capacity)
    return _MatrixWork(
        2 * issued_m * issued_n * issued_k, 2 * sum(active) * spec.n * spec.k,
        sum(activation) * n_tiles, weight * sum(m_tiles), a_hits, b_hits,
        (issued_m * _row_bytes(issued_k, a_cube_bits) * n_tiles
         + issued_n * _row_bytes(issued_k, b_cube_bits) * sum(m_tiles)
         + (issued_m * n_tiles * a_scale if a_mx else 0)
         + (issued_n * sum(m_tiles) * b_scale if b_mx else 0)),
        l0a + l0b, l0a, l0b, tile_m * tile_n * 4,
        min(available_cores, n_tiles * sum(m_tiles)),
    )


def _read(die: int, arch: DieMicroarchSpec, logical: int, hits: int = 0, *,
          vector: bool = False, bypass: bool = False) -> DirectionalHbmAccess:
    misses = logical - hits
    return DirectionalHbmAccess(die, "read", logical, logical, hits, misses, arch.l2_sector_bytes,
                                misses, "mte2_aiv" if vector else "mte2_aic", l2_bypass=bypass)


def _write(die: int, arch: DieMicroarchSpec, size: int, *, vector: bool) -> DirectionalHbmAccess:
    return DirectionalHbmAccess(die, "write", size, size, 0, size, arch.l2_sector_bytes,
                                size, "mte3" if vector else "fixpipe")


def _output(op: PhysicalKernelOp, spec: MatrixKernelSpec, epilogue: MxQuantEpilogueParams,
            rows: int, width: int, *, gated: bool) -> tuple[TensorPortContract, int]:
    dtype = _dtype(epilogue.epilogue_quant_dtype or ("int8" if gated else spec.output_dtype)) if gated else _dtype(spec.output_dtype)
    plane: ScalePlaneKind = epilogue.epilogue_scale_plane if gated else "none"
    if gated and plane == "none":
        plane = "e8m0_block1x32" if dtype in _MX_BITS else "per_token_fp32"
    if plane not in {"none", "per_token_fp32", "e8m0_block1x32"}:
        raise ValueError(f"grouped_moe_unsupported_output_scale_plane:{plane}")
    scale_width = 2 * _ceildiv(width, 64) if plane == "e8m0_block1x32" else int(plane == "per_token_fp32")
    scale_dtype = "e8m0" if plane == "e8m0_block1x32" else "fp32" if scale_width else ""
    scale_element_bytes = _bits(scale_dtype) // 8 if scale_width else 0
    scale_bytes = rows * scale_width * scale_element_bytes
    payload = rows * _row_bytes(width, _bits(dtype))
    allocated = max(rows, spec.padded_m, spec.grouped.allocated_rows if spec.grouped is not None else 0)
    port = TensorPortContract(
        "output", "ND", dtype, (rows, width), (allocated, width), payload,
        allocated * _row_bytes(width, _bits(dtype)), plane, scale_dtype,
        (allocated, scale_width) if scale_width else (), allocated * scale_width * scale_element_bytes,
        32 if plane == "e8m0_block1x32" else 0,
        producer_op_id=op.occurrence_key[-1], producer_port_name="output", quant_already_materialized=bool(scale_width),
    )
    return port, payload + scale_bytes


def _epilogue_ops(live: int, width: int, *, mx_output: bool, scaled_inputs: bool, smooth_scale: bool) -> int:
    items = live * width
    # SiLU: negate, exp, add, divide, then multiply by the other half.
    # Quantization: abs, reduction, scale, normalize and cast.
    scale_groups = live * (2 * _ceildiv(width, 64) if mx_output else 1)
    reductions = items - (live * _ceildiv(width, 32) if mx_output else live)
    aiv_ops = 5 * items + 3 * items + reductions + scale_groups + 4 * items * scaled_inputs
    return aiv_ops + items * smooth_scale


@dataclass(frozen=True, slots=True)
class GroupedMoeKernel:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        match op.spec:
            case MatrixKernelSpec(grouped=GroupedMatrixParams() as group) as spec:
                return _program(op, hw, spec, group)
            case _:
                raise ValueError("grouped_moe_requires_grouped_matrix_spec")


def _program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MatrixKernelSpec,
             group: GroupedMatrixParams) -> LeafExecutionProgram:
    arch = hw.microarch
    if arch is None:
        raise ValueError("grouped_moe_requires_microarchitecture")
    abi = op.abi_binding
    die = op.occurrence_key[2]
    fused = abi.implementation_id == _FUSED
    dequant = spec.variant == "dequant_swiglu_quant"
    gated = fused or dequant
    if _FUSION in abi.active_feature_flags and not fused:
        raise ValueError("grouped_moe_fusion_requires_fused_abi")
    if min(spec.m, spec.n, spec.k) < 0 or not spec.n or (not dequant and not spec.k):
        raise ValueError("grouped_moe_invalid_matrix_shape")
    epilogue = spec.mx_quant or MxQuantEpilogueParams()
    if gated and (spec.n % 2 or epilogue.epilogue_activation not in {"none", "swiglu"}):
        raise ValueError("grouped_moe_swiglu_requires_paired_columns")
    rows = _groups(spec, group)
    live = sum(rows)
    width = spec.n // 2 if gated else spec.n
    port, output_bytes = _output(op, spec, epilogue, live, width, gated=gated)
    stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
    capture = op.capture_eligibility or CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "device_kernel")
    stages: list[LeafStageSpec] = []
    stages_access: list[DirectionalHbmAccess] = []
    edges: list[SyncEdge] = []

    def append(stage: LeafStageSpec) -> None:
        if stages:
            edges.append(SyncEdge(stages[-1].stage_id, stage.stage_id))
        stages.append(stage)
        stages_access.extend(stage.hbm_accesses)

    matrix = None
    issued = useful = ()
    aiv_ops = fixpipe = mte1 = ub = 0
    cube_us = vector_us = 0.0
    accumulator = live * spec.n * 4
    group_words = len(group.group_list) or len(rows)
    group_access = (() if group.group_list_type == "none" or not group_words else
                    (_read(die, arch, group_words * 8, vector=dequant),))
    if live and not dequant:
        precision = cast(ComputePrecision, _dtype(spec.compute_dtype))
        peak = hw.native_cube_peak_tflops(precision)
        matrix = _matrix_work(spec, group, rows, arch, precision, epilogue,
                              len(stream.aic_core_partition) or arch.aic_count)
        issued, useful = ((precision, matrix.issued),), ((precision, matrix.useful),)
        cube_us = matrix.issued / (peak * 1e6)
        mte1 = matrix.mte1_bytes
        append(LeafStageSpec("load", hbm_accesses=(*group_access,
            _read(die, arch, matrix.activation_bytes, matrix.activation_hits),
            _read(die, arch, matrix.weight_bytes, matrix.weight_hits, bypass=spec.l2_weight_cache_disable))))
        # Cube issue declines when fewer tiles than cores are available.
        cube_ms = cube_us * arch.aic_count / matrix.active_cores / 1_000
        append(LeafStageSpec("cube", ResourceWorkTerms(aic_flops=issued, mte1_bytes=mte1),
                             latency_ms=cube_ms, latency_from_first_service=True))
        if fused:
            fixpipe = accumulator
            if arch.has_l0c_to_ub:
                append(LeafStageSpec("fixpipe_to_ub", ResourceWorkTerms(fixpipe_bytes=accumulator)))
            else:
                append(LeafStageSpec("fixpipe_to_gm", hbm_accesses=(_write(die, arch, accumulator, vector=False),)))
    elif group_access:
        append(LeafStageSpec("groups", hbm_accesses=group_access))

    if gated and live:
        items = live * width
        aiv_ops = _epilogue_ops(live, width, mx_output=port.scale_plane == "e8m0_block1x32",
                                scaled_inputs=dequant or _dtype(spec.compute_dtype) == "int8",
                                smooth_scale=epilogue.has_smooth_scale)
        read = []
        if dequant or not arch.has_l0c_to_ub:
            read.append(_read(die, arch, accumulator, vector=True))
        if dequant:
            read.append(_read(die, arch, live * 4 + sum(r > 0 for r in rows) * spec.n * 4, vector=True))
        if epilogue.has_smooth_scale:
            read.append(_read(die, arch, sum(r > 0 for r in rows) * width * 4, vector=True))
        if read:
            append(LeafStageSpec("load_epilogue", hbm_accesses=tuple(read)))
        vector_terms = (("fp32", aiv_ops),)
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=vector_terms)
        vector_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
        sfu = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
        aiv_cores = min(live, len(stream.aiv_core_partition) or arch.aiv_count)
        sfu_ms = items * 1_000 / (sfu * aiv_cores) if sfu else 0.0
        append(LeafStageSpec("swiglu_quant", vector_work, latency_ms=max(
            sfu_ms, vector_us * arch.aiv_count / aiv_cores / 1_000), latency_from_first_service=True))
        ub = min(width, 16) * 12  # One FP32 gate, value and output vector fragment.
    if output_bytes:
        append(LeafStageSpec("store", hbm_accesses=(_write(die, arch, output_bytes, vector=gated),)))
        if not gated:
            fixpipe = output_bytes
    hbm_read = sum(access.miss_bytes for access in stages_access if access.direction == "read")
    hbm_write = sum(access.miss_bytes for access in stages_access if access.direction == "write")
    hits = sum(access.hit_bytes for access in stages_access)
    read_us = hbm_read / (arch.hbm_read_gbps * 1_000)
    write_us = hbm_write / (arch.hbm_write_gbps * 1_000)
    hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
    compute_us = max(cube_us, vector_us)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX" if gated and not dequant else "AIV" if dequant else "AIC", capture,
        TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us)),
        primitive_manifest_sha256=hw.primitive_binding.manifest_sha256, upstream_source_ref=abi.upstream_source_ref,
    )
    work = ResourceWorkTerms(
        aic_flops=issued, aiv_ops_by_dtype=(("fp32", aiv_ops),) if aiv_ops else (), mte1_bytes=mte1,
        mte2_aic_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=output_bytes if gated else 0, fixpipe_bytes=fixpipe, hbm_read_bytes=hbm_read,
        hbm_write_bytes=hbm_write, l2_bytes=hits,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, stream,
        emitted_ports=(port,), stages=tuple(stages), sync_edges=tuple(edges), useful_flops=useful,
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, accumulator if fused and not arch.has_l0c_to_ub else 0),
            l1_peak_bytes=matrix.l1 if matrix else 0, l0a_peak_bytes=matrix.l0a if matrix else 0,
            l0b_peak_bytes=matrix.l0b if matrix else 0, l0c_peak_bytes=matrix.l0c if matrix else 0,
            ub_peak_bytes=ub, l2_hit_bytes=hits, l2_miss_bytes=hbm_read + hbm_write,
            hbm_read_bytes=hbm_read, hbm_write_bytes=hbm_write,
        ),
    )


GROUPED_MOE_DESCRIPTOR = LeafKernelDescriptor(
    "grouped_moe", frozenset({"matrix"}),
    frozenset({"grouped_gemm", "catlass_grouped_gemm_bf16", _FUSED, _DEQUANT}),
    GroupedMoeKernel(), declared_feature_flags=frozenset({_FUSION}),
)
