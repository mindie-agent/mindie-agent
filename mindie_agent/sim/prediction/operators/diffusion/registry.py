# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MindIE-SD operator declarations.

[Role] Declare MindIE-SD diffusion operator selection.
[Invariants] Only exact names or explicit declarations select custom operators.
[Timeouts & Locks] Bounded local computation. No subprocesses or external locks.
[Side-Effect Policy] Creates local records only. No I/O or device access.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Literal, cast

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
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import DiffusionKernelSpec, DiffusionSparseAttnParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
MINDIE_SD_VENDOR = "mindie_sd"

_MINDIE_SD_REPO = "Ascend/MindIE-SD"
_MINDIE_SD_REV = "9fe772dfb90696e21b5e5d4e92ca07dffab84cf4"

SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/plugin/rainfusionattention.cpp",
        source_sha256="b93f7038895fc9090b347f6da793c7b744c48d4b55a8d3e6115fb5f5e8eaeaf1",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/ops/ada_block_sparse_attention/op_host/ada_block_sparse_attention_def.cpp",
        source_sha256="105e0eea08d20f51d095c4d36a4d26e423bdf8189575118519b802c1c6adb49c",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/ops/eagle_block_sparse_attention/op_host/eagle_block_sparse_attention_def.cpp",
        source_sha256="dbb1022ab1620c1fb1f0e34440e180085b23a53722f6ff9dfc88b58084d65551",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/ops/eagle_quant_block_sparse_attention/op_host/eagle_quant_block_sparse_attention_def.cpp",
        source_sha256="db5020ae4ef6eb4dbcd7dbd4756354653c8a2372872e9bf8ac021b47d20cd385",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/plugin/adalayernorm.cpp",
        source_sha256="d862775cf5193b94b411b0c1edc7ac9e85429407b7f7326a4dbd960d951ce68f",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/ops/norm_rope_concat/op_host/norm_rope_concat_def.cpp",
        source_sha256="6c7fd0d1473073d593117176d7cd0d2b5c0deea8c73ae9c50e9e87fe14c57552",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/plugin/register_ops.cpp",
        source_sha256="861fc97a28905b4e9c2ea39f8cd5641725b7b21f355ca8bb237446b5ae86c08a",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/ops/quant_four_over_six_a5/op_host/quant_four_over_six_a5_def.cpp",
        source_sha256="0266e56885835192fa88810cbf861a5ceb6bb1cf8d7a72ec07324e874c6cef68",
    ),
    SourceRef(
        repository=_MINDIE_SD_REPO,
        revision=_MINDIE_SD_REV,
        relative_path="csrc/ops/eagle_ffn/op_host/eagle_ffn_def.cpp",
        source_sha256="b742ae16a54ac6c84d1452fd29fc1dc8c3fe948c295b00c6389e5ae3e7529880",
    ),
)

_ALL_SOCS = ("Ascend910B", "Ascend910_93", "Ascend950")
_ARCH22_SOCS = ("Ascend910B", "Ascend910_93")
_ARCH35_SOCS = ("Ascend950",)
_ATTENTION_DTYPES = ("bf16", "fp16")
_QUANT_ATTENTION_DTYPES = ("bf16", "fp16", "int8")
_NORM_ROPE_DTYPES = ("bf16", "fp16", "fp32")
_ATTN_FAMILIES = ("rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa", "indexed_attention", "gqa_attention")

MINDIE_SD_CUSTOM_OPS: dict[str, dict[str, Any]] = {
    "rainfusion": {
        "native_kind": "RainFusionBlockSparseAttention", "bound": "cube",
        "supported_socs": _ALL_SOCS, "families": (*_ATTN_FAMILIES, "mindie_sd_rainfusion"),
        "input_dtypes": _ATTENTION_DTYPES,
        "attributes": ("sparsity_ratio", "block_size"),
        "sparse": True,
    },
    "ada_bsa": {
        "native_kind": "AdaBlockSparseAttention", "bound": "cube",
        "supported_socs": _ARCH22_SOCS, "families": (*_ATTN_FAMILIES, "mindie_sd_ada_bsa"),
        "input_dtypes": _ATTENTION_DTYPES,
        "attributes": ("sparsity_ratio", "block_size"),
        "sparse": True,
    },
    "eagle_bsa": {
        "native_kind": "EagleBlockSparseAttention", "bound": "cube",
        "supported_socs": _ARCH22_SOCS, "families": (*_ATTN_FAMILIES, "mindie_sd_eagle_bsa"),
        "input_dtypes": _ATTENTION_DTYPES,
        "attributes": ("sparsity_ratio", "block_size"),
        "sparse": True,
    },
    "eagle_qbsa": {
        "native_kind": "EagleQuantBlockSparseAttention", "bound": "cube",
        "supported_socs": _ARCH35_SOCS, "families": (*_ATTN_FAMILIES, "mindie_sd_eagle_qbsa"),
        "input_dtypes": _QUANT_ATTENTION_DTYPES,
        "attributes": ("sparsity_ratio", "block_size", "kv_dtype"),
        "sparse": True, "quantized_cache": True, "a5_only": True,
    },
    "adalayernorm": {
        "native_kind": "AdaLayerNormFused", "bound": "memory",
        "supported_socs": _ALL_SOCS,
        "families": ("adalayernorm", "mindie_sd_adalayernorm", "rmsnorm", "add_rmsnorm"),
        "input_dtypes": _ATTENTION_DTYPES,
        "attributes": ("gamma_beta_count",),
    },
    "norm_rope_concat": {
        "native_kind": "RmsNormRopeConcatFused", "bound": "memory",
        "supported_socs": _ALL_SOCS,
        "families": ("norm_rope_concat", "mindie_sd_norm_rope_concat", "rmsnorm", "elementwise"),
        "input_dtypes": _NORM_ROPE_DTYPES,
        "attributes": (),
    },
    "laurel": {
        "native_kind": "LaurelLowRankResidual", "bound": "cube",
        "supported_socs": _ALL_SOCS,
        "families": ("laurel", "mindie_sd_laurel", "gemm", "elementwise"),
        "input_dtypes": _ATTENTION_DTYPES,
        "attributes": ("low_rank",),
    },
    "quant_four_over_six_a5": {
        "native_kind": "QuantFourOverSixA5", "bound": "vector",
        "supported_socs": _ARCH35_SOCS,
        "families": ("quant_four_over_six_a5", "mindie_sd_quant_four_over_six_a5",
                     "quantize", "elementwise"),
        "input_dtypes": ("bf16",),
        "attributes": (),
        "a5_only": True,
    },
    "eagle_ffn": {
        "native_kind": "CatlassMatmulAddFfn", "bound": "cube",
        "supported_socs": _ARCH35_SOCS,
        "unfused_fallback_socs": _ARCH22_SOCS,
        "families": ("eagle_ffn", "mindie_sd_eagle_ffn", "gemm", "ffn"),
        "input_dtypes": _ATTENTION_DTYPES,
        "attributes": (),
        "a5_only": True,
    },
}


CAPABILITIES = frozenset({
    "explicit_caller_implementation",
    "mindie_sd",
    "A2",
    "A3",
    "A5",
    "block_sparse_attention",
    "declared_sparsity",
    "declared_work_preserved",
    "ordinary_resource_envelope",
    "a5_mxfp4_quantization",
})


# Shared families require an explicit implementation.
_EXACT_SEMANTIC_ALIASES = {
    "rainfusion": "rainfusion",
    "ada_bsa": "ada_bsa",
    "eagle_bsa": "eagle_bsa",
    "eagle_qbsa": "eagle_qbsa",
    "adalayernorm": "adalayernorm",
    "norm_rope_concat": "norm_rope_concat",
    "laurel": "laurel",
    "quant_four_over_six_a5": "quant_four_over_six_a5",
    "eagle_ffn": "eagle_ffn",
}


def _custom_ops() -> dict[str, dict[str, Any]]:
    return MINDIE_SD_CUSTOM_OPS


def capabilities() -> dict[str, Any]:
    """Machine-readable registry of the declarations behind this wrapper."""
    ops = _custom_ops()
    implementations = ("mindie_sd_custom_ops", *(f"mindie_sd_{name}" for name in ops))
    return {
        "vendor": MINDIE_SD_VENDOR,
        "capabilities": tuple(sorted(CAPABILITIES)),
        "implementations": implementations,
        "semantic_aliases": dict(_EXACT_SEMANTIC_ALIASES),
        "operators": {
            name: {
                "native_kind": spec["native_kind"],
                "bound": spec["bound"],
                "families": tuple(spec["families"]),
                "selector_families": tuple(spec["families"]),
                "direct_only_families": (),
                "supported_socs": tuple(spec["supported_socs"]),
                "input_dtypes": tuple(spec["input_dtypes"]),
                "attributes": tuple(spec["attributes"]),
                "sparse": bool(spec.get("sparse")),
                "quantized_cache": bool(spec.get("quantized_cache")),
            }
            for name, spec in ops.items()
        },
    }


def _normalize_op_name(raw: str | None) -> str | None:
    if raw is None:
        return None
    clean = str(raw).strip().lower().removeprefix("mindie_sd_")
    return clean if clean in _custom_ops() else str(raw).strip()


def _resolve_op_name(op: OpSpec, explicit_op_name: str | None) -> str:
    ops = _custom_ops()
    norm = _normalize_op_name(explicit_op_name)
    if norm is not None:
        if norm not in ops:
            raise ModelingError(f"mindie_sd_custom_op_unknown:{explicit_op_name}")
        return norm
    for candidate in (op.recipe, op.family):
        if candidate in _EXACT_SEMANTIC_ALIASES and _EXACT_SEMANTIC_ALIASES[candidate] in ops:
            return _EXACT_SEMANTIC_ALIASES[candidate]
        normalized = _normalize_op_name(candidate)
        if normalized in ops:
            return normalized
    raise ModelingError(
        f"mindie_sd_custom_op_requires_explicit_name:{op.family}:{op.recipe}")

def _tensor_bytes(elements: int, dtype: str) -> int:
    return ceil(elements * dtype_bytes(dtype))


def _port_traffic(ports: tuple[TensorPortContract, ...], default: int) -> int:
    if not ports:
        return default
    return sum(port.physical_bytes + port.scale_bytes for port in ports if not port.onchip_ub_resident)


def _precision(dtype: str) -> ComputePrecision:
    if dtype in {"w8a8", "uint8"}:
        return "int8"
    if dtype == "fp8":
        return "fp8_e4m3"
    return cast(ComputePrecision, dtype)


def _cube_precision(dtype: str, hw: ResolvedHardwareEnv) -> ComputePrecision:
    precision = _precision(dtype)
    native = hw.microarch.native_matrix_dtypes if hw.microarch is not None else frozenset()
    mode = dict(hw.cube_peak_aliases).get(precision, precision)
    # Older Cube engines execute unpacked floating-point operands on their BF16 path.
    return precision if mode in (native or dict(hw.cube_peaks_tflops)) else "bf16"


def _vector(ops: int, dtype: str) -> ResourceWorkTerms:
    return ResourceWorkTerms(aiv_ops_by_dtype=((_precision(dtype), ops),) if ops else ())


def _cube(flops: int, dtype: ComputePrecision, fixpipe: int, operands: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(aic_flops=((dtype, flops),), fixpipe_bytes=fixpipe, mte1_bytes=operands)


def _load_vector(size: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte2_aiv_bytes=size, hbm_read_bytes=size)


def _load_cube(size: int, vector_bytes: int = 0) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte2_aic_bytes=size, mte2_aiv_bytes=vector_bytes, hbm_read_bytes=size + vector_bytes)


def _store(size: int, *, from_vector: bool = True) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte3_bytes=size if from_vector else 0, hbm_write_bytes=size)


@dataclass(frozen=True, slots=True)
class _DiffusionDag:
    stages: tuple[tuple[str, ResourceWorkTerms], ...]
    workspace_bytes: int = 0


def _sparse_pairs(params: DiffusionSparseAttnParams) -> tuple[int, int, int]:
    q, kv = params.q_seq_len, params.kv_seq_len
    bq, bk = params.block_q or q, params.block_k or kv
    q_tiles, kv_tiles = ceil(q / bq), ceil(kv / bk)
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
    qk = _cube_precision(params.q_dtype, hw)
    pv = _cube_precision(spec.output_dtype, hw)
    quantized = spec.variant == "eagle_qbsa"
    if quantized and _precision(params.kv_dtype) == "int8":
        pv = _cube_precision("fp8_e4m3", hw)
    input_bytes = _tensor_bytes(q_elements, params.q_dtype) + _tensor_bytes(2 * kv_elements, params.kv_dtype)
    # Explicit scale/mask ports carry their actual layout and precision.
    aux_ports = tuple(port for port in op.input_ports if port.port_name not in {"q", "k", "v", "query", "key", "value"})
    sparse_mask = 4 * mask_slots if params.block_q and params.block_k else 0
    aux_bytes = _port_traffic(aux_ports, sparse_mask)
    lse = params.has_lse or spec.variant == "rainfusion_attention"
    lse_dtype = params.q_dtype if spec.variant == "rainfusion_attention" else "fp32"
    output_bytes = _port_traffic(op.output_ports, _tensor_bytes(q_elements, spec.output_dtype)
                                 + (_tensor_bytes(queries, lse_dtype) if lse else 0))
    conversions = (q_elements if _precision(params.q_dtype) != qk else 0)
    conversions += kv_elements if _precision(params.kv_dtype) != qk else 0
    conversions += kv_elements if _precision(params.kv_dtype) != pv else 0
    stages = (
        ("load_qkv_and_mask", _load_cube(input_bytes, aux_bytes)),
        ("prepare_qkv", _vector(conversions, spec.output_dtype)),
        ("query_key", _cube(2 * scores * dim, qk, 4 * scores, _tensor_bytes(q_elements + kv_elements, qk))),
        ("online_softmax", _vector(5 * scores + int(lse) * queries, "fp32")),
        ("probability_value", _cube(2 * scores * dim, pv, 4 * q_elements if scores else 0,
                                     _tensor_bytes(scores + kv_elements, pv))),
        ("store_attention", _store(output_bytes)),
    )
    return _DiffusionDag(stages)


def _norm_ops(norm: str, rows: int, width: int) -> int:
    if norm == "none":
        return 0
    if norm == "rmsnorm":
        return rows * (4 * width + 2)
    return rows * (7 * width + 3)


def _norm_rope_dag(op: PhysicalKernelOp, spec: DiffusionKernelSpec) -> _DiffusionDag:
    params = spec.norm_rope
    if params is None:
        raise ValueError("diffusion_norm_rope_geometry_required")
    image, text = params.batch_size * params.image_seq_len, params.batch_size * params.encoder_seq_len
    heads, width = params.num_heads, params.head_dim
    rotated = sum(params.rope_axes)
    if rotated % 2 or not 0 <= rotated <= width or min(image, heads, width) < 1 or text < 0:
        raise ValueError("diffusion_norm_rope_geometry_invalid")
    values = (image + text) * heads * width * 3
    weights = 2 * width * sum((params.norm_type != "none", bool(text) and params.norm_added_type != "none"))
    read = _port_traffic(op.input_ports, _tensor_bytes(values + weights + 2 * image * rotated, spec.dtype))
    write = _port_traffic(op.output_ports, _tensor_bytes(values, spec.output_dtype))
    norm = _norm_ops(params.norm_type, 2 * image * heads, width)
    norm += _norm_ops(params.norm_added_type, 2 * text * heads, width)
    return _DiffusionDag((
        ("load_qkv_norm_rope", _load_vector(read)),
        ("normalize_qk", _vector(norm, "fp32")),
        ("rotate_qk", _vector(6 * image * heads * rotated, spec.dtype)),
        ("store_qkv", _store(write)),
    ))


def _block_dag(op: PhysicalKernelOp, spec: DiffusionKernelSpec, hw: ResolvedHardwareEnv) -> _DiffusionDag:
    params = spec.block
    if params is None or params.tokens < 0 or params.hidden_size < 1:
        raise ValueError("diffusion_block_geometry_invalid")
    rows, width = params.tokens, params.hidden_size
    elements = rows * width
    data = _tensor_bytes(elements, spec.dtype)
    out = _port_traffic(op.output_ports, _tensor_bytes(elements, spec.output_dtype))
    if spec.variant == "adalayernorm":
        modulation = _tensor_bytes((2 + params.has_bias1 + params.has_bias2) * width, spec.dtype)
        read = _port_traffic(op.input_ports, data + modulation)
        arithmetic = _norm_ops("layernorm", rows, width) + 2 * elements
        arithmetic += (params.has_bias1 + params.has_bias2) * elements
        if spec.features is not None and spec.features.use_adalayernorm_v2 and not op.output_ports:
            out += 2 * rows * 4
        return _DiffusionDag((("load_modulation", _load_vector(read)),
                              ("adaptive_layer_norm", _vector(arithmetic, "fp32")),
                              ("store_normalized", _store(out))))
    if spec.variant == "quant_four_over_six_a5":
        group = params.quant_block_size or 32
        if group != 32 or width % group:
            raise ValueError("diffusion_quant46_requires_aligned_mx_groups")
        padded_groups = ceil(width / group / 2) * 2
        reads = _port_traffic(op.input_ports, data)
        outputs = _port_traffic(op.output_ports, rows * (width // 2 + padded_groups))
        return _DiffusionDag((("load_quant_input", _load_vector(reads)),
                              ("quantize_mxfp4", _vector(4 * rows * padded_groups * group, spec.dtype)),
                              ("store_payload_and_scales", _store(outputs))))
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
    stages = [("load_projection_inputs", _load_cube(load))]
    if mode != _precision(spec.dtype):
        stages.append(("unpack_projection_inputs", _vector(elements + weights, mode)))
    stages.append(("up_projection", _cube(2 * width * first, mode, 4 * first,
                                           _tensor_bytes(elements + width * expanded, mode))))
    workspace = 0
    if not laurel:
        activation_ops = {"none": 0, "gelu": 5, "silu": 5, "swiglu": 6}[params.activation]
        if not op.abi_binding.abi_available:
            up_bytes = _tensor_bytes(first, spec.output_dtype)
            stages.extend((("store_up_projection", _store(up_bytes, from_vector=False)),
                           ("reload_up_projection", _load_vector(up_bytes))))
            workspace = up_bytes
        stages.append(("activate", _vector(activation_ops * second + params.has_bias1 * first, "fp32")))
        hidden = _tensor_bytes(second, spec.output_dtype)
        stages.extend((("store_hidden", _store(hidden)), ("reload_hidden", _load_cube(hidden))))
        workspace = max(workspace, hidden)
    stages.append(("down_projection", _cube(2 * width * second, mode, 4 * elements,
                                             _tensor_bytes(second + width * bottleneck, mode))))
    stages.extend((("residual_or_bias", _vector((laurel + params.has_bias2) * elements, "fp32")),
                   ("store_projection", _store(out))))
    return _DiffusionDag(tuple(stages), workspace)


def _total_work(stages: tuple[LeafStageSpec, ...]) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    return ResourceWorkTerms(
        aic_flops=tuple(term for row in work for term in row.aic_flops),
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
    arch = hw.microarch
    if arch is None:
        read = write = hw.hbm_peak_gbps
        alpha = 1.0
    else:
        read, write, alpha = arch.hbm_read_gbps, arch.hbm_write_gbps, arch.hbm_rw_alpha
        fixpipe = dict(arch.pipe_rates_per_s).get("fixpipe", 0.0)
        if fixpipe:
            compute = max(compute, work.fixpipe_bytes / (fixpipe / 1e6))
    read_us, write_us = work.hbm_read_bytes / (read * 1e3), work.hbm_write_bytes / (write * 1e3)
    hbm = max(read_us + alpha * write_us, write_us + alpha * read_us)
    return TheoreticalLowerBound(compute, hbm, 0.0, l_star_us=max(compute, hbm))


@dataclass(frozen=True, slots=True)
class DiffusionLeaf:
    """Build a local DiT program. Shard exchange is scheduled by the collective leaf."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        match op.spec:
            case DiffusionKernelSpec() as spec:
                pass
            case _:
                raise ValueError("diffusion_leaf_requires_diffusion_spec")
        if spec.variant in {"block_sparse", "rainfusion_attention", "ada_bsa", "eagle_bsa", "eagle_qbsa"}:
            if spec.sparse_attn is None:
                raise ValueError("diffusion_sparse_geometry_required")
            dag = _sparse_dag(op, spec, spec.sparse_attn, hw)
        elif spec.variant == "norm_rope_concat":
            dag = _norm_rope_dag(op, spec)
        else:
            dag = _block_dag(op, spec, hw)
        arch = hw.microarch
        fixpipe_rate = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic")
        caps = (PipeCapTerm("fixpipe", fixpipe_rate * arch.aic_count / 1e3),) if fixpipe_rate and arch else ()
        stages = tuple(LeafStageSpec(name, work, stream_id=op.stream_id, caps=caps if work.fixpipe_bytes else ())
                       for name, work in dag.stages)
        edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in zip(stages, stages[1:], strict=False))
        work = _total_work(stages)
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
        )
        abi = op.abi_binding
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
            op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main"),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges, memory_delta=memory,
        )


DIFFUSION_DESCRIPTOR = LeafKernelDescriptor(
    family_name="diffusion",
    supported_spec_kinds=frozenset({"diffusion"}),
    owned_implementation_ids=frozenset({
        "mindie_sd_rainfusion", "mindie_sd_ada_bsa", "mindie_sd_eagle_bsa", "mindie_sd_eagle_qbsa",
        "mindie_sd_norm_rope_concat", "mindie_sd_adalayernorm", "mindie_sd_laurel", "mindie_sd_eagle_ffn",
        "mindie_sd_quant_four_over_six_a5", "block_sparse_composite",
    }),
    kernel=DiffusionLeaf(),
    declared_feature_flags=frozenset({"diffusion_dit_core", "diffusion_native_custom_ops"}),
    upstream_sources=("Ascend/MindIE-SD",),
)
