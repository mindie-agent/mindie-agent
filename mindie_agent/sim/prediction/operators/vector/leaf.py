# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed AIV execution for vector normalization, quantization, and selection."""

from dataclasses import dataclass
from math import ceil
from typing import cast

from mindie_agent.sim.ir import PrimitiveId, ResolvedHardwareEnv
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
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import SpecializedVectorAbi, VectorNormKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

_NORM = frozenset({"rmsnorm", "add_rmsnorm", "add_rmsnorm_quant", SpecializedVectorAbi.UNIT_OFFSET_RMS, "layernorm"})
_QUANT = frozenset({"quantize", "add_rmsnorm_quant", "swiglu_quant"})
_GATED = frozenset({"swiglu", "swiglu_quant", "silu_mul"})
_MX_BYTES = {"mxfp8": 1.0, "mxfp4": 0.5}


@dataclass(frozen=True, slots=True)
class _VectorWork:
    alu: float = 0
    reduction: int = 0
    special: int = 0
    sort: int = 0
    read: float = 0
    write: float = 0
    active_cores: int = 0
    ub_bytes: int = 0


def _bytes_per_element(dtype: str) -> float:
    mode = canonical_format(dtype)
    return _MX_BYTES[mode] if mode in _MX_BYTES else dtype_bytes(mode)


def _port_bytes(ports: tuple[TensorPortContract, ...]) -> int:
    separate_scales = {port.producer_op_id for port in ports
                       if port.port_name in {"activation_scales", "scale"}
                       or port.producer_port_name in {"activation_scales", "scale"}}
    return sum(port.physical_bytes + (0 if port.producer_op_id in separate_scales else port.scale_bytes)
               for port in ports if not port.onchip_ub_resident)


def _quant_work(spec: VectorNormKernelSpec) -> tuple[int, int, int, int]:
    rows, width = spec.rows, spec.width
    plane = spec.quant_scale_plane
    mx = plane == "e8m0_block1x32" or canonical_format(spec.output_dtype) in _MX_BYTES
    groups = rows * ceil(width / (32 if mx else spec.quant_group_size or width)) if width else 0
    if plane == "per_channel_fp32":
        return 2 * rows * width, 0, 4 * width, 0
    if mx or plane in {"per_group_fp16", "per_token_fp32"} or spec.quant_group_size:
        # Absolute value, group maximum, reciprocal scale, multiply, conversion.
        scale_bytes = rows * align_up(ceil(width / 32), 2) if mx else groups * (2 if plane == "per_group_fp16" else 4)
        return 3 * rows * width + groups, rows * width - groups, 0, scale_bytes
    return rows * width, 0, 0, 0


def _deepselect(spec: VectorNormKernelSpec, arch: ResolvedHardwareEnv) -> _VectorWork:
    topk = spec.deepselect_topk
    if topk is None:
        raise ValueError("deepselect_requires_work_witness")
    microarch = arch.microarch
    precision = canonical_format(spec.input_dtype)
    if microarch is None or not microarch.simt_supported or precision not in {"bf16", "fp32"}:
        raise ValueError("deepselect_requires_a5_bf16_or_fp32")
    lengths = topk.valid_lengths
    if len(lengths) != spec.rows or any(length > spec.width for length in lengths) or not 0 < spec.top_k <= spec.width:
        raise ValueError("deepselect_invalid_row_geometry")
    witness = topk.work_witness
    element_bytes = int(dtype_bytes(precision))
    selected = sum(min(spec.top_k, length) for length in lengths)
    read = sum(lengths) * element_bytes
    write = selected * (4 * ("indices" in topk.output_modes) + element_bytes * ("values" in topk.output_modes))
    if witness.output_write_bytes not in {0, write} or (witness.input_read_bytes and witness.input_read_bytes < read):
        raise ValueError("deepselect_byte_witness_mismatch")
    # The first scan visits all valid inputs. The witness gives candidate visits
    # for lower-byte refinement. Sorted output also needs a local ordering pass.
    scans = sum(lengths) + sum(sum(counts) for counts in witness.candidates_by_pass)
    if topk.sort_policy == "sorted":
        scans += sum(n * (n - 1).bit_length() for length in lengths if (n := min(spec.top_k, length)))
    ub = microarch.ub_bytes
    return _VectorWork(sort=scans, read=witness.input_read_bytes or read, write=write,
                       active_cores=sum(length > 0 for length in lengths), ub_bytes=ub if scans else 0)


def _pointwise_work(spec: VectorNormKernelSpec, declared: ResourceWorkTerms) -> _VectorWork:
    n = spec.rows * spec.width
    read = n * _bytes_per_element(spec.input_dtype)
    write = n * _bytes_per_element(spec.output_dtype)
    if spec.variant in _GATED:
        return _VectorWork(alu=4 * n, special=n, read=2 * read, write=write)
    if spec.variant == "topk_sort":
        return _VectorWork(sort=n, read=read, write=write)
    if spec.variant in {"gather_d", "indexed_gather"} and spec.gather_src_width:
        indices = n if spec.variant == "gather_d" else spec.rows
        return _VectorWork(read=read + indices * spec.gather_index_dtype_bytes, write=write)
    if spec.variant in {"cast", "dequantize", "quantize"}:
        return _VectorWork(alu=0 if spec.variant == "quantize" else n, read=read, write=write)
    # Irregular gather/scatter, pad, ring, and sampling use the Hub's
    # explicit work declaration for geometry outside the vector spec.
    return _VectorWork(alu=declared.total_aiv_ops, read=declared.hbm_read_bytes, write=declared.mte3_bytes)


def _vector_work(spec: VectorNormKernelSpec, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> _VectorWork:
    if spec.deepselect_topk is not None or op.abi_binding.implementation_id.startswith("deepselect_topk"):
        return _deepselect(spec, hw)
    rows, width = spec.rows, spec.width
    if rows < 0 or width < 0:
        raise ValueError("vector_negative_shape")
    if not rows or not width:
        return _VectorWork()
    n = rows * width
    item = _bytes_per_element(spec.input_dtype)
    residual = spec.has_residual_add or spec.variant == "add_rmsnorm"
    if spec.variant in _NORM:
        layernorm = spec.variant == "layernorm"
        # RMS: square, sum, mean, epsilon, rsqrt, activation and gamma multiply.
        # LayerNorm additionally centers the input and computes its mean.
        alu = (3 * n + 2 * rows) + (n + rows if layernorm else 0)
        reduction = (n - rows) * (2 if layernorm else 1)
        special = rows
        alu += n * (residual + spec.has_bias + (spec.variant == SpecializedVectorAbi.UNIT_OFFSET_RMS))
        read = width * item * (1 + spec.has_bias) + n * item * (1 + residual)
        write = n * _bytes_per_element(spec.output_dtype) + n * item * residual
        work = _VectorWork(alu, reduction, special, read=read, write=write)
    else:
        work = _pointwise_work(spec, op.declared_work)
    alu, reduction, read, write = work.alu, work.reduction, work.read, work.write
    if spec.variant in _QUANT:
        q_alu, q_reduce, q_read, scale_write = _quant_work(spec)
        alu += q_alu + n * spec.has_smooth_scale
        reduction += q_reduce
        read += q_read + width * item * spec.has_smooth_scale
        write += scale_write
    if spec.has_residual_add and spec.input_dtype != "fp32":
        # A persistent FP32 residual may be bound separately from the activation.
        residual_ports = tuple(port for port in op.input_ports if port.port_name == "residual")
        if residual_ports:
            read += _port_bytes(residual_ports) - n * item
    read -= sum(port.physical_bytes + port.scale_bytes for port in op.input_ports
                if port.onchip_ub_resident and port.port_name != "residual")
    if op.output_ports:
        write = _port_bytes(op.output_ports)
    return _VectorWork(alu, reduction, work.special, work.sort, read, write, rows)


@dataclass(frozen=True, slots=True)
class VectorPhysicsKernel:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = cast(VectorNormKernelSpec, op.spec)
        if spec.kind != "vector_norm" or spec.rotary is not None or op.hccl_group is not None:
            raise ValueError(f"vector_leaf_binding_mismatch:{op.occurrence_key}")
        arch = hw.microarch
        if arch is None:
            raise ValueError("vector_requires_die_microarchitecture")
        work = _vector_work(spec, op, hw)
        precision = cast(ComputePrecision, canonical_format(spec.compute_dtype))
        peaks = dict(hw.vector_peaks_tflops)
        vector_peak = peaks[precision] if precision in peaks else peaks["vector"]
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        active = min(work.active_cores, len(stream.aiv_core_partition) or arch.aiv_count)
        read, write = ceil(work.read), ceil(work.write)
        if min(read, write) < 0:
            raise ValueError("vector_port_traffic_exceeds_input_geometry")
        fixpipe = op.declared_work.fixpipe_bytes
        operations = work.alu + work.reduction + work.special + work.sort
        sector = arch.l2_sector_bytes
        read_copy = align_up(read, sector)
        write_copy = align_up(write, sector)
        # P01 moves controller bursts on cold accesses. Zero-sized tensor
        # planes emit no transaction.
        read_dram = align_up(read, arch.hbm_burst_granule_bytes)
        write_dram = align_up(write, arch.hbm_burst_granule_bytes)
        fixed_write = ceil(fixpipe)
        total_write = write_dram + fixed_write
        total = ResourceWorkTerms(
            aiv_ops=operations, aiv_ops_by_dtype=((precision, operations),) if operations else (),
            mte2_aiv_bytes=read_copy, mte3_bytes=write_copy, fixpipe_bytes=fixpipe,
            hbm_read_bytes=read_dram, hbm_write_bytes=total_write,
        )
        stages: list[LeafStageSpec] = []
        die = op.occurrence_key[2]
        if read:
            access = DirectionalHbmAccess(die, "read", read, read_copy, 0, read_copy, sector, read_dram, "mte2_aiv")
            stages.append(LeafStageSpec("read", hbm_accesses=(access,)))
        _compute_stages(stages, hw, work, precision, vector_peak, active, spec.deepselect_topk is not None)
        if write:
            access = DirectionalHbmAccess(die, "write", write, write_copy, 0, write_copy, sector, write_dram, "mte3")
            stages.append(LeafStageSpec("write", hbm_accesses=(access,)))
        if fixpipe:
            stages.append(LeafStageSpec("fixpipe", ResourceWorkTerms(fixpipe_bytes=fixpipe, hbm_write_bytes=fixed_write)))
        floor_ms = dict(arch.invocation_floors_ms).get("vector", 0.0) if stages else 0.0
        if spec.pad_two_launch and write:
            stages.insert(0, LeafStageSpec("pad_initialize", latency_ms=floor_ms, keep_empty=True))
        r_us = read_dram / (arch.hbm_read_gbps * 1_000)
        w_us = total_write / (arch.hbm_write_gbps * 1_000)
        hbm_us = max(r_us + arch.hbm_rw_alpha * w_us, w_us + arch.hbm_rw_alpha * r_us)
        compute_us = operations / (vector_peak * 1e6)
        if fixpipe:
            compute_us = max(compute_us, fixpipe * 1e6 / dict(arch.pipe_rates_per_s)["fixpipe"])
        capture = op.capture_eligibility or CaptureEligibility(True, op.capture_mode, "device_kernel")
        floor_us = floor_ms * 1_000
        bound = TheoreticalLowerBound(compute_us, hbm_us, 0, floor_us,
                                      l_star_us=max(compute_us, hbm_us, floor_us))
        abi = op.abi_binding
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
            abi.aclnn_symbol, "AIV", capture, bound, hw.primitive_binding.manifest_sha256,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage, stream,
            emitted_ports=op.output_ports, stages=tuple(stages),
            sync_edges=tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in zip(stages, stages[1:], strict=False)),
            floor=LowerBoundFloor(minimum_ms=floor_ms, provenance="hardware_invocation"),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes, ub_peak_bytes=work.ub_bytes,
                                              l2_miss_bytes=read_copy + write_copy,
                                              hbm_read_bytes=read_dram, hbm_write_bytes=total_write),
        )


def _compute_stages(stages, hw, work, precision, peak, active, deepselect):
    primitives: tuple[tuple[str, float, PrimitiveId, str, str | None], ...] = (
        ("alu", work.alu, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv", None),
        ("reduce", work.reduction, "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv", None),
        ("sfu", work.special, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv", None),
        ("sort", work.sort, "P10_sort_topk", "sort_elems_per_s_per_aiv",
         "masked_hist256" if deepselect else "sort32_mrgsort4"),
    )
    arch = hw.microarch
    for name, count, primitive, metric, mode in primitives:
        if not count:
            continue
        rate = hw.primitive_band(primitive, metric, mode=mode)
        if rate is None and mode is not None:
            rate = hw.primitive_band(primitive, metric, mode=mode, stat="certified_upper_capacity")
        service_per_s = peak * 1e12 / arch.aiv_count
        if rate is not None:
            service_per_s = min(service_per_s, rate)
        stages.append(LeafStageSpec(
            name, ResourceWorkTerms(aiv_ops=count, aiv_ops_by_dtype=((precision, count),)),
            caps=(PipeCapTerm("aiv", service_per_s * active * (dict(hw.vector_peaks_tflops)["vector"] / peak) / 1_000),),
        ))


VECTOR_DESCRIPTOR = LeafKernelDescriptor(
    "vector", frozenset({"vector_norm"}),
    frozenset({"rmsnorm_composite", "add_rmsnorm", "add_rmsnorm_composite", "rmsnorm_quant_composite",
               "add_rmsnorm_quant_composite", "quantize_composite", "cast_composite", "swiglu",
               "swiglu_composite", "swiglu_quant_composite", "topk_composite", "ring_attention_update",
               "deepselect_topk_bf16", "deepselect_topk_fp32"}),
    VectorPhysicsKernel(),
    declared_feature_flags=frozenset({"add_rmsnorm_quant_fusion", "fp32_residual_norm_fusion",
                                      "unit_offset_rmsnorm_fusion"}),
    upstream_sources=("cann/ops-nn:norm", "vllm-ascend:compilation/passes/norm_quant_fusion_pass.py"),
)
