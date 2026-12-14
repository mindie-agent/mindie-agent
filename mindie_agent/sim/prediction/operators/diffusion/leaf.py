# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Track A physics for diffusion attention and block operators."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import ceil, prod
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.ir.hardware import hbm_service_time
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
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import DiffusionKernelSpec, DiffusionSparseAttnParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import UnmodeledCapabilityError, dtype_bytes

_SPARSE_MASK_INDEX_BYTES: Final = 4
_RMS_NORM_OPS_PER_ELEMENT: Final = 4
_LAYER_NORM_OPS_PER_ELEMENT: Final = 7
_LAYER_NORM_OPS_PER_ROW: Final = 3
_QKV_TENSOR_COUNT: Final = 3
_ADALAYERNORM_STAT_BYTES: Final = 4
_MX_QUANT_GROUP_SIZE: Final = 32
_GELU_OPS_PER_ELEMENT: Final = 5
_SILU_OPS_PER_ELEMENT: Final = 5
_SWIGLU_OPS_PER_ELEMENT: Final = 6
_SOFTMAX_OPS_PER_SCORE = 5
_DEFERRED_ABI_TOKENS = ("superkernel", "load3d", "nddma", "dcci", "updatablegraph", "sqcq")
_CUSTOM_ABI_IDS: Final = {
    "rainfusion": "RainFusionBlockSparseAttention",
    "ada_bsa": "AdaBlockSparseAttention",
    "eagle_bsa": "EagleBlockSparseAttention",
    "eagle_qbsa": "EagleQuantBlockSparseAttention",
    "adalayernorm": "AdaLayerNormFused",
    "norm_rope_concat": "RmsNormRopeConcatFused",
    "laurel": "LaurelLowRankResidual",
    "quant_four_over_six_a5": "QuantFourOverSixA5",
    "eagle_ffn": "CatlassMatmulAddFfn",
}


@dataclass(frozen=True, slots=True)
class _DiffusionAbi:
    implementation: str
    catalog_id: str
    symbols: tuple[str, ...]


_CUSTOM_SYMBOL_ALIASES = {
    "rainfusion": (cann_symbols.RainFusionAttention,),
    "adalayernorm": (cann_symbols.AdaLayerNorm, cann_symbols.AdaLayerNormV2),
}


def _custom_abi(name: str, catalog_id: str) -> _DiffusionAbi:
    signature = DEFAULT_ABI_REGISTRY.get(catalog_id)
    aliases = signature.aliases if signature is not None else _CUSTOM_SYMBOL_ALIASES.get(name, ())
    return _DiffusionAbi(f"mindie_sd_{name}", catalog_id, (catalog_id, *aliases))


def _attention_abi_id(op_type: str) -> str:
    from mindie_agent.contracts.abi_registry import resolve_captured_signature

    signature = resolve_captured_signature(DEFAULT_ABI_REGISTRY, op_type=op_type, name=None)
    if signature is None:
        raise RuntimeError(f"diffusion_attention_signature_missing:{op_type}")
    return signature.abi_id


_CUSTOM_ABIS = {name: _custom_abi(name, catalog_id) for name, catalog_id in _CUSTOM_ABI_IDS.items()}
_GENERIC_BLOCK_SPARSE = _attention_abi_id("GenericBlockSparseAttention")
_ABI_BY_VARIANT = {
    "block_sparse": _DiffusionAbi(
        _GENERIC_BLOCK_SPARSE, _GENERIC_BLOCK_SPARSE,
        (_GENERIC_BLOCK_SPARSE, _attention_abi_id("BlockSparseAttention")),
    ),
    "rainfusion_attention": _CUSTOM_ABIS["rainfusion"],
    **{name: abi for name, abi in _CUSTOM_ABIS.items() if name != "rainfusion"},
}


def _tensor_bytes(elements: int, dtype: str) -> int:
    return ceil(elements * dtype_bytes("fp8_e4m3" if dtype == "fp8_e4m3fn" else dtype))


def _port_traffic(ports: tuple[TensorPortContract, ...], default: int) -> int:
    if not ports:
        return default
    return sum(port.physical_bytes + port.scale_bytes for port in ports if not port.onchip_ub_resident)


def _kv_traffic(port: TensorPortContract | None, rows: int, width: int, dtype: str) -> int:
    if port is None:
        return _tensor_bytes(rows * width, dtype)
    if not rows or port.onchip_ub_resident:
        return 0
    # NZ splits the head width across tile axes. Its logical shape gives the row count.
    is_nz = port.storage_format.upper().startswith(("NZ", "FRACTAL_NZ"))
    shape = port.logical_shape if is_nz else port.physical_shape
    stored_rows = prod(shape[:-1]) if shape else 0
    if not stored_rows:
        raise ValueError(f"diffusion_kv_port_has_no_rows:{port.port_name}")
    return sum((size * rows + stored_rows - 1) // stored_rows
               for size in (port.physical_bytes, port.scale_bytes))


def _precision(dtype: str) -> ComputePrecision:
    if dtype in {"w8a8", "uint8"}:
        return "int8"
    if dtype in {"fp8", "fp8_e4m3fn"}:
        return "fp8_e4m3"
    match dtype:
        case ("bf16" | "fp16" | "fp32" | "hf32" | "int8" | "int4" | "fp8_e4m3"
              | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1") as precision:
            return precision
    raise ValueError(f"diffusion_compute_dtype_unsupported:{dtype}")


def _cube_precision(dtype: str, hw: ResolvedHardwareEnv) -> ComputePrecision:
    precision = _precision(dtype)
    native = (
        frozenset(dtype.value for dtype in hw.microarch.value.native_matrix_dtypes)
        if hw.microarch.present else frozenset()
    )
    mode = next((alias for key, alias in reversed(hw.cube_peak_aliases) if key == precision), precision)
    # Older Cube engines execute unpacked floating-point operands on their BF16 path.
    return precision if mode in (native or dict(hw.cube_peaks_tflops)) else "bf16"


def _vector(ops: int, dtype: str, hw: ResolvedHardwareEnv) -> ResourceWorkTerms:
    if not ops:
        return ResourceWorkTerms()
    precision = _precision(dtype)
    equivalent_ops: float = ops
    if precision != "fp32":
        peaks = dict(hw.vector_peaks_tflops)
        baseline, native = peaks.get("fp32", 0.0), peaks.get(precision, 0.0)
        if min(baseline, native) <= 0:
            raise ValueError(f"diffusion_vector_precision_unsupported:{hw.soc_arch}:{precision}")
        equivalent_ops *= baseline / native
    return ResourceWorkTerms(aiv_ops=equivalent_ops, aiv_ops_by_dtype=((precision, ops),))


def _cube(flops: int, dtype: ComputePrecision, fixpipe: int, operands: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(aic_flops=((dtype, flops),), fixpipe_bytes=fixpipe, mte1_bytes=operands)


def _load_vector(size: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte2_aiv_bytes=size, hbm_read_bytes=size)


def _load_cube(size: int, vector_bytes: int = 0) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte2_aic_bytes=size, mte2_aiv_bytes=vector_bytes, hbm_read_bytes=size + vector_bytes)


def _store(size: int, *, from_vector: bool = True) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte3_bytes=size if from_vector else 0, hbm_write_bytes=size)


@dataclass(frozen=True, slots=True)
class _DiffusionStage:
    name: str
    work: ResourceWorkTerms


@dataclass(frozen=True, slots=True)
class _DiffusionDag:
    stages: tuple[_DiffusionStage, ...]
    workspace_bytes: int = 0


def _sparse_pairs(params: DiffusionSparseAttnParams) -> tuple[int, int, int]:
    q, kv = params.q_seq_len, params.kv_seq_len
    bq, bk = params.block_q or q, params.block_k or kv
    q_tiles, kv_tiles = (q + bq - 1) // bq, (kv + bk - 1) // bk
    sequence_slots = q_tiles * kv_tiles
    slots = params.batch_size * sequence_slots
    # The DiT frontend supplies a mask for one sequence, shared across the batch.
    copies = params.batch_size if params.total_block_count == sequence_slots else 1
    total = params.total_block_count * copies or slots
    if not 0 <= params.sparsity_ratio <= 1:
        raise ValueError("diffusion_sparsity_ratio_invalid")
    active = params.active_block_count * copies if params.total_block_count else ceil(total * (1 - params.sparsity_ratio))
    if not 0 <= active <= total or total not in {slots, slots * params.num_heads}:
        raise ValueError("diffusion_sparse_block_count_invalid")
    per_head_mask = total != slots
    visits = active if per_head_mask else active * params.num_heads
    # The sparse Cube instructions issue whole tiles. Dense attention has exact sequence extents.
    if visits == total * (1 if per_head_mask else params.num_heads):
        scores = params.batch_size * params.num_heads * q * kv
        kv_rows = params.batch_size * params.num_heads * q_tiles * kv
    else:
        scores, kv_rows = visits * bq * bk, visits * bk
    return scores, kv_rows, total


def _sparse_dag(op: PhysicalKernelOp, spec: DiffusionKernelSpec, params: DiffusionSparseAttnParams,
                hw: ResolvedHardwareEnv) -> _DiffusionDag:
    q, kv, heads, dim, batch = (params.q_seq_len, params.kv_seq_len, params.num_heads,
                               params.head_dim, params.batch_size)
    if min(q, kv, heads, dim, batch) < 1 or min(params.block_q, params.block_k) < 0:
        raise ValueError("diffusion_sparse_geometry_invalid")
    scores, kv_rows, mask_slots = _sparse_pairs(params)
    queries = batch * heads * q
    q_elements, kv_elements = queries * dim, kv_rows * dim
    # Accept the canonical short roles and the value names used by the DiT frontend.
    roles = {"query": "q", "key": "k", "value": "v"}
    ports = {roles.get(port.port_name, port.port_name): port for port in op.input_ports}
    q_port, k_port, v_port = ports.get("q"), ports.get("k"), ports.get("v")
    q_dtype = q_port.dtype if q_port is not None else params.q_dtype
    k_dtype = k_port.dtype if k_port is not None else params.kv_dtype
    v_dtype = v_port.dtype if v_port is not None else params.kv_dtype
    qk = _cube_precision(q_dtype, hw)
    pv = _cube_precision(spec.output_dtype, hw)
    quantized = spec.variant == "eagle_qbsa"
    if quantized and _precision(v_dtype) == "int8":
        pv = _cube_precision("fp8_e4m3", hw)
    query_ports = () if q_port is None else (q_port,)
    query_bytes = _port_traffic(query_ports, _tensor_bytes(q_elements, q_dtype)) if scores else 0
    input_bytes = query_bytes + _kv_traffic(k_port, kv_rows, dim, k_dtype) + _kv_traffic(v_port, kv_rows, dim, v_dtype)
    # An explicit scale port does not replace an implicit sparse block table.
    aux_ports = tuple(port for role, port in ports.items() if role not in {"q", "k", "v"})
    mask_roles = {"mask", "block_mask", "sparse_block_idx", "sparse_block_count"}
    sparse_mask = _SPARSE_MASK_INDEX_BYTES * mask_slots if params.block_q and params.block_k else 0
    aux_bytes = _port_traffic(aux_ports, 0) + (0 if ports.keys() & mask_roles else sparse_mask)
    lse = params.has_lse or spec.variant == "rainfusion_attention"
    lse_dtype = q_dtype if spec.variant == "rainfusion_attention" else "fp32"
    output_bytes = _port_traffic(op.output_ports, _tensor_bytes(q_elements, spec.output_dtype)
                                 + (_tensor_bytes(queries, lse_dtype) if lse else 0))
    conversions = q_elements if scores and _precision(q_dtype) != qk else 0
    conversions += kv_elements if _precision(k_dtype) != qk else 0
    conversions += kv_elements if _precision(v_dtype) != pv else 0
    qk_load = _tensor_bytes(q_elements + kv_elements, qk) if scores else 0
    stages = (
        _DiffusionStage("load_qkv_and_mask", _load_cube(input_bytes, aux_bytes)),
        _DiffusionStage("prepare_qkv", _vector(conversions, spec.output_dtype, hw)),
        _DiffusionStage("query_key", _cube(2 * scores * dim, qk, 4 * scores, qk_load)),
        _DiffusionStage("online_softmax", _vector(_softmax_ops(scores, queries if lse else 0), "fp32", hw)),
        _DiffusionStage("probability_value", _cube(2 * scores * dim, pv, 4 * q_elements if scores else 0,
                                     _tensor_bytes(scores + kv_elements, pv))),
        _DiffusionStage("store_attention", _store(output_bytes)),
    )
    return _DiffusionDag(stages)


def _softmax_ops(scores: int, lse_rows: int = 0) -> int:
    # One lane operation for each max, subtract, exp, sum and normalize, plus optional LSE.
    return _SOFTMAX_OPS_PER_SCORE * scores + lse_rows


def _norm_ops(norm: str, rows: int, width: int) -> int:
    if norm == "none":
        return 0
    if norm == "rmsnorm":
        return rows * (_RMS_NORM_OPS_PER_ELEMENT * width + 2)
    return rows * (_LAYER_NORM_OPS_PER_ELEMENT * width + _LAYER_NORM_OPS_PER_ROW)


def _adaptive_norm_ops(rows: int, width: int, affine_inputs: int) -> int:
    return _norm_ops("layernorm", rows, width) + (2 + affine_inputs) * rows * width


def _norm_rope_dag(op: PhysicalKernelOp, spec: DiffusionKernelSpec, hw: ResolvedHardwareEnv) -> _DiffusionDag:
    if not spec.norm_rope.present:
        raise ValueError("diffusion_norm_rope_geometry_required")
    params = spec.norm_rope.value
    image, text = params.batch_size * params.image_seq_len, params.batch_size * params.encoder_seq_len
    heads, width = params.num_heads, params.head_dim
    rotated = sum(params.rope_axes)
    if (any(axis <= 0 or axis % 2 for axis in params.rope_axes)
            or rotated > width or min(image, heads, width) < 1 or text < 0):
        raise ValueError("diffusion_norm_rope_geometry_invalid")
    values = (image + text) * heads * width * _QKV_TENSOR_COUNT
    weights = 2 * width * sum((params.norm_type != "none", bool(text) and params.norm_added_type != "none"))
    read = _port_traffic(op.input_ports, _tensor_bytes(values + weights + 2 * image * rotated, spec.dtype))
    write = _port_traffic(op.output_ports, _tensor_bytes(values, spec.output_dtype))
    alu, reduction, sfu, rotation = params.arithmetic()
    return _DiffusionDag((
        _DiffusionStage("load_qkv_norm_rope", _load_vector(read)),
        _DiffusionStage("normalize_qk", _vector(alu + reduction + sfu, "fp32", hw)),
        _DiffusionStage("rotate_qk", _vector(rotation, spec.dtype, hw)),
        _DiffusionStage("store_qkv", _store(write)),
    ))


def _block_dag(op: PhysicalKernelOp, spec: DiffusionKernelSpec, hw: ResolvedHardwareEnv) -> _DiffusionDag:
    if not spec.block.present:
        raise ValueError("diffusion_block_geometry_invalid")
    params = spec.block.value
    if params.tokens < 0 or params.hidden_size < 1:
        raise ValueError("diffusion_block_geometry_invalid")
    rows, width = params.tokens, params.hidden_size
    elements = rows * width
    data = _tensor_bytes(elements, spec.dtype)
    out = _port_traffic(op.output_ports, _tensor_bytes(elements, spec.output_dtype))
    if spec.variant == "adalayernorm":
        modulation = _tensor_bytes((2 + params.has_bias1 + params.has_bias2) * width, spec.dtype)
        read = _port_traffic(op.input_ports, data + modulation)
        arithmetic = _adaptive_norm_ops(rows, width, params.has_bias1 + params.has_bias2)
        if spec.features.present and spec.features.value.use_adalayernorm_v2 and not op.output_ports:
            out += 2 * rows * _ADALAYERNORM_STAT_BYTES
        return _DiffusionDag((_DiffusionStage("load_modulation", _load_vector(read)),
                              _DiffusionStage("adaptive_layer_norm", _vector(arithmetic, "fp32", hw)),
                              _DiffusionStage("store_normalized", _store(out))))
    if spec.variant == "quant_four_over_six_a5":
        group = params.quant_block_size or _MX_QUANT_GROUP_SIZE
        if group != _MX_QUANT_GROUP_SIZE or width % group:
            raise ValueError("diffusion_quant46_requires_aligned_mx_groups")
        padded_groups = ceil(width / group / 2) * 2
        reads = _port_traffic(op.input_ports, data)
        outputs = _port_traffic(op.output_ports, rows * (width // 2 + padded_groups))
        return _DiffusionDag((_DiffusionStage("load_quant_input", _load_vector(reads)),
                              _DiffusionStage("quantize_mxfp4", _vector(4 * rows * padded_groups * group, spec.dtype, hw)),
                              _DiffusionStage("store_payload_and_scales", _store(outputs))))
    laurel = spec.variant == "laurel"
    bottleneck = params.laurel_rank if laurel else params.intermediate_size
    if bottleneck < 1:
        raise ValueError("diffusion_projection_width_required")
    expanded = bottleneck * (2 if not laurel and params.activation == "swiglu" else 1)
    first, second = rows * expanded, rows * bottleneck
    mode = _cube_precision(spec.dtype, hw)
    weights = width * (expanded + bottleneck)
    bias_bytes = _tensor_bytes(params.has_bias1 * expanded + params.has_bias2 * width, spec.dtype)
    load = _port_traffic(op.input_ports, data + (params.packed_weight_bytes or _tensor_bytes(weights, spec.dtype)))
    if not op.input_ports:
        load += bias_bytes
    stages = [_DiffusionStage("load_projection_inputs", _load_cube(load))]
    if mode != _precision(spec.dtype):
        stages.append(_DiffusionStage("unpack_projection_inputs", _vector(elements + weights, mode, hw)))
    stages.append(_DiffusionStage("up_projection", _cube(2 * width * first, mode, 4 * first,
                                           _tensor_bytes(elements + width * expanded, mode))))
    workspace = 0
    if not laurel:
        activation_ops = {"none": 0, "gelu": _GELU_OPS_PER_ELEMENT,
                          "silu": _SILU_OPS_PER_ELEMENT, "swiglu": _SWIGLU_OPS_PER_ELEMENT}[params.activation]
        stages.append(_DiffusionStage("activate", _vector(activation_ops * second + params.has_bias1 * first, "fp32", hw)))
        hidden = _tensor_bytes(second, spec.output_dtype)
        stages.extend((_DiffusionStage("store_hidden", _store(hidden)), _DiffusionStage("reload_hidden", _load_cube(hidden))))
        workspace = hidden
    stages.append(_DiffusionStage("down_projection", _cube(2 * width * second, mode, 4 * elements,
                                             _tensor_bytes(second + width * bottleneck, mode))))
    stages.extend((_DiffusionStage("residual_or_bias", _vector((laurel + params.has_bias2) * elements, "fp32", hw)),
                   _DiffusionStage("store_projection", _store(out))))
    return _DiffusionDag(tuple(stages), workspace)


def _total_work(stages: tuple[LeafStageSpec, ...]) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    return ResourceWorkTerms(
        aic_flops=tuple(term for row in work for term in row.aic_flops),
        aiv_ops=sum(row.aiv_ops for row in work),
        aiv_ops_by_dtype=tuple(term for row in work for term in row.aiv_ops_by_dtype),
        mte1_bytes=sum(row.mte1_bytes for row in work),
        mte2_aic_bytes=sum(row.mte2_aic_bytes for row in work),
        mte2_aiv_bytes=sum(row.mte2_aiv_bytes for row in work),
        mte3_bytes=sum(row.mte3_bytes for row in work),
        fixpipe_bytes=sum(row.fixpipe_bytes for row in work),
        hbm_read_bytes=sum(row.hbm_read_bytes for row in work),
        hbm_write_bytes=sum(row.hbm_write_bytes for row in work),
    )


def _theoretical_bound(work: ResourceWorkTerms, hw: ResolvedHardwareEnv) -> TheoreticalLowerBound:
    cube = sum(flops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, flops in work.aic_flops if flops)
    compute = max(cube, work.vector_time_us(dict(hw.vector_peaks_tflops)))
    if not hw.microarch.present:
        read = write = hw.hbm_peak_gbps
        alpha = 1.0
    else:
        arch = hw.microarch.value
        read, write, alpha = arch.hbm_read_gbps, arch.hbm_write_gbps, arch.hbm_rw_alpha
        if work.fixpipe_bytes:
            compute = max(compute, work.fixpipe_bytes * 1e6 / arch.chip_pipe_rate("fixpipe"))
    read_us, write_us = work.hbm_read_bytes / (read * 1e3), work.hbm_write_bytes / (write * 1e3)
    hbm = hbm_service_time(read_us, write_us, alpha)
    return TheoreticalLowerBound(compute, hbm, 0.0, l_star_us=max(compute, hbm))


def _is_deferred_abi(label: str) -> bool:
    lower = label.casefold()
    compact = re.sub(r"[^a-z0-9]", "", lower)
    return bool(re.search(r"(?<![a-z0-9])sk_", lower)) or any(token in compact for token in _DEFERRED_ABI_TOKENS)


@dataclass(frozen=True, slots=True)
class DiffusionLeaf:
    """Build a local DiT program. Shard exchange is scheduled by the collective leaf."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        binding = op.abi_binding
        labels = (binding.implementation_id, binding.aclnn_symbol, binding.abi_id, op.family,
                  *binding.device_kernel_expansion)
        unsupported = sorted((binding.active_feature_flags - DIFFUSION_DESCRIPTOR.declared_feature_flags) | {label for label in (*labels, *binding.active_feature_flags) if _is_deferred_abi(label)})
        if unsupported:
            raise UnmodeledCapabilityError(
                capability="diffusion", entry="DiffusionLeaf.build_program", code="diffusion_abi_capability_unmodeled",
                message=f"Unsupported diffusion ABI capabilities: {', '.join(unsupported)}",
            )
        abi = op.validate_executable_abi()
        match op.spec:
            case DiffusionKernelSpec() as spec:
                pass
            case _:
                raise ValueError("diffusion_leaf_requires_diffusion_spec")
        expected = _ABI_BY_VARIANT.get(spec.variant)
        if expected is None or abi.implementation_id not in {expected.implementation, expected.catalog_id}:
            raise ValueError(f"diffusion_abi_variant_mismatch:{spec.variant}:{abi.implementation_id}")
        if abi.aclnn_symbol not in expected.symbols:
            raise ValueError(f"diffusion_abi_symbol_mismatch:{spec.variant}:{abi.aclnn_symbol}")
        if spec.variant in {"block_sparse", "rainfusion_attention", "ada_bsa", "eagle_bsa", "eagle_qbsa"}:
            if not spec.sparse_attn.present:
                raise ValueError("diffusion_sparse_geometry_required")
            dag = _sparse_dag(op, spec, spec.sparse_attn.value, hw)
        elif spec.variant == "norm_rope_concat":
            dag = _norm_rope_dag(op, spec, hw)
        else:
            dag = _block_dag(op, spec, hw)
        stages = tuple(LeafStageSpec(stage.name, stage.work, stream_id=op.stream_id, caps=_pipe_caps(stage.work, hw))
                       for stage in dag.stages)
        edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in zip(stages[:-1], stages[1:], strict=True))
        work = _total_work(stages)
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
        ))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX" if work.total_aic_flops and work.total_aiv_ops else "AIC" if work.total_aic_flops else "AIV",
            capture, _theoretical_bound(work, hw), hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        memory = MemoryFootprintDelta(
            workspace_peak_bytes=max(dag.workspace_bytes, op.workspace_bytes),
            l2_miss_bytes=int(work.total_hbm_bytes), hbm_read_bytes=int(work.hbm_read_bytes),
            hbm_write_bytes=int(work.hbm_write_bytes),
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage,
            op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges, memory_delta=memory,
        )


def _pipe_caps(work: ResourceWorkTerms, hw: ResolvedHardwareEnv) -> tuple[PipeCapTerm, ...]:
    if not hw.microarch.present:
        if work.mte1_bytes or work.fixpipe_bytes:
            raise ValueError("diffusion_cube_pipes_require_microarchitecture")
        return ()
    arch = hw.microarch.value
    overlay = dict(hw.rate_overlay.value.rates) if hw.rate_overlay.present else {}
    available = dict(arch.pipe_rates_per_s)
    pipe_work: tuple[tuple[PipeName, float], ...] = (
        ("mte1", work.mte1_bytes), ("mte2_aic", work.mte2_aic_bytes), ("mte2_aiv", work.mte2_aiv_bytes),
        ("fixpipe", work.fixpipe_bytes), ("mte3", work.mte3_bytes),
    )
    caps: list[PipeCapTerm] = []
    for pipe, amount in pipe_work:
        if not amount or (pipe not in available and pipe not in {"mte1", "fixpipe"}):
            continue
        nominal = arch.chip_pipe_rate(pipe)
        calibrated = overlay.get(pipe)
        if pipe == "fixpipe" and calibrated is None:
            per_aic = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic")
            if per_aic.found:
                calibrated = arch.resolve_chip_rate(per_aic.value, "per_aic")
        rate = min(nominal, calibrated) if calibrated is not None else nominal
        # The runtime consumes die-wide service in bytes/ms.
        caps.append(PipeCapTerm(pipe, rate / 1e3))
    return tuple(caps)


DIFFUSION_DESCRIPTOR = LeafKernelDescriptor(
    family_name="diffusion",
    supported_spec_kinds=frozenset({"diffusion"}),
    owned_implementation_ids=frozenset(
        implementation for abi in _ABI_BY_VARIANT.values() for implementation in (abi.implementation, abi.catalog_id)
    ),
    kernel=DiffusionLeaf(),
    declared_feature_flags=frozenset({"diffusion_dit_core", "diffusion_native_custom_ops"}),
    upstream_sources=("Ascend/MindIE-SD",),
)
