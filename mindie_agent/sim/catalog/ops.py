# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Catalog op builders with exact quantized weight/activation byte accounting.

[Role]
  Construct pure L1 SSA ``LogicalOpNode`` records preserving packed FP4/FP8
  weight bytes, activation bytes, compute dtype, output bytes and collective
  payload.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    DTypeCode,
    NodeId,
    PortName,
    ResourceKey,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import PipeWorkTerm, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import SpecializedVectorAbi, int8_dequant_ops_per_output
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    LogicalOpNode,
    LogicalRole,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    WeightQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    MatrixEpilogueContract,
    MemfabricCallDeclaration,
    MemoryAccessDeclaration,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.total_values import JsonObject as CanonicalJsonObject
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model_types import MX_SCALE_GROUP_SIZE, EngramTableSpec, QuantSpec
from mindie_agent.sim.schema.operators import LinearMethod, TensorPrecisionABI

W4A16_DEQUANT_OPS_PER_WEIGHT = 3
W4A16_WEIGHT_FORMATS = frozenset({"int4", "w4a8"})
FP4_FORMATS = frozenset({"mxfp4", "fp4", "fp4_e2m1"})
FP8_FORMATS = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8"})
CUBE_TILE_ALIGN = 16
_HIGH_PRECISION_GEMM_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_FLOAT_DTYPE_CANON = MappingProxyType({"bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16", "fp32": "fp32", "float32": "fp32"})
_LOW_OUTPUT_ACTIVATIONS = frozenset({"int8", "int4", "fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "fp4", "fp4_e2m1", "mxfp4"})
_DTYPE_ALIASES = MappingProxyType({
    "bfloat16": DTypeCode.BF16, "float16": DTypeCode.FP16, "float32": DTypeCode.FP32,
    "fp4": DTypeCode.FP4_E2M1, "fp8": DTypeCode.FP8_E4M3, "w4a8": DTypeCode.INT4, "w8a8": DTypeCode.INT8,
})
_LINEAR_METHOD_BY_NAME: Mapping[str, LinearMethod] = MappingProxyType({
    "dense": "dense", "w8a8": "w8a8", "w4a8": "w4a8", "w4a16": "w4a16", "w8a16": "w8a16",
    "w4a4_laos": "w4a4_laos", "fp8": "fp8", "mx_fp8": "mx_fp8", "mx_fp4": "mx_fp4", "none": "none",
})
_MX_GROUP_SIZE = 32
_MX_SCALE_FORMATS = frozenset({"fp8_e8m0", "ue8m0"})
_MXFP4_WEIGHT_FORMATS = FP4_FORMATS | frozenset({"mx_fp4", "mxfp4_e2m1"})
_MXFP8_FORMATS = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3", "fp8_e4m3", "fp8_e5m2"})


@dataclass(frozen=True, slots=True)
class HostStagingWork(ResourceWorkTerms):
    """Host DDR and CPU work associated with a device transfer."""

    host_read_bytes: float = 0.0
    host_vector_ops: float = 0.0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> CanonicalJsonObject:
        fields = ResourceWorkTerms.canonical_fields(self, encode)
        fields["host_read_bytes"] = encode(self.host_read_bytes)
        fields["host_vector_ops"] = encode(self.host_vector_ops)
        return fields


def device_lookup_lowering(
    table: EngramTableSpec, shards: int, ids: LogicalOpNode, output: tuple[int, int], act_dtype: str,
    lookup_format: DTypeCode, lowering: OpLoweringContract, *, plain_embedding: bool = False,
) -> OpLoweringContract:
    """Declare a resident table and the exact planes consumed by its lookup."""
    rows, width = (table.rows + shards - 1) // shards, table.width
    fields: tuple[TensorGeometry, ...] = ()
    if lookup_format in {DTypeCode.INT8, DTypeCode.MXFP8}:
        scale = DTypeCode.FP32 if lookup_format is DTypeCode.INT8 else DTypeCode.FP8_E8M0
        fields = (TensorGeometry(PortName("scale"), Slot.of(scale), Slot.of((rows, width // MX_SCALE_GROUP_SIZE))),)
    elif lookup_format is not DTypeCode.BF16:
        raise ModelingError(f"engram_device_lookup_format_unsupported:{lookup_format}")
    payload = DTypeCode.FP8_E4M3 if lookup_format is DTypeCode.MXFP8 else lookup_format
    selectors, = ids.logical_outputs
    kernel = cann_symbols.Embedding if plain_embedding else SpecializedVectorAbi.ENGRAM_INT8_LOOKUP.value
    index_role, out_role = ("indices", "out") if plain_embedding else ("ids", "output")
    call = NativeCallDeclaration(
        abi_id=Slot.of(kernel), native_kinds=(kernel,),
        inputs=(
            TensorGeometry(PortName("weight"), Slot.of(payload), Slot.of((rows, width))),
            *fields,
            TensorGeometry(
                PortName(index_role), Slot.of(selectors.dtype), Slot.of((prod(selectors.shape),)),
                producer=Slot.of(NodeId(ids.op_id)), producer_port=Slot.of(PortName(selectors.name)),
            ),
        ),
        outputs=(TensorGeometry(PortName(out_role), Slot.of(parse_dtype_code(act_dtype)), Slot.of(output)),),
    )
    return replace(lowering, native_kind=Slot.of(SymbolName(kernel)), native_implementation=Slot.of(call))


def _with_host_staging_logical(
    node: LogicalOpNode, *, host_read_bytes: float, host_vector_ops: float, transfer_bytes: float,
) -> LogicalOpNode:
    """Attach host lookup and DMA work directly on a pure SSA ``LogicalOpNode``."""
    execution = node.execution
    memory = replace(
        execution.memory,
        memory_accesses=(
            *execution.memory.memory_accesses,
            MemoryAccessDeclaration("host_lookup", "read", host_read_bytes, residency=Slot.of("host")),
        ),
        memfabric_call=Slot.of(MemfabricCallDeclaration(
            direction=Slot.of("h2d"),
            source_scope=Slot.of("host"),
            destination_scope=Slot.of("device"),
            payload_bytes=Slot.of(transfer_bytes),
        )),
    )
    lowering = replace(
        execution.lowering,
        resource_work=Slot.of(HostStagingWork(
            host_read_bytes=host_read_bytes,
            host_vector_ops=host_vector_ops,
            extended=(PipeWorkTerm("h2d_dma", transfer_bytes, "bytes"),),
        )),
    )
    return replace(node, execution=replace(execution, memory=memory, lowering=lowering))


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            return "decode"


def _safe_bytes(dtype: str) -> float:
    return float(dtype_bytes(dtype))


def _dtype_code(dtype: str) -> DTypeCode:
    return _DTYPE_ALIASES.get(dtype) or parse_dtype_code(dtype)


def _tensor_spec(name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorSpec:
    return TensorSpec(name, shape, dtype, int(round(float(prod(shape)) * _safe_bytes(dtype.value))))


def _canonical_float_dtype(dtype: str) -> str:
    key = str(dtype or "").strip().lower()
    if key not in _FLOAT_DTYPE_CANON:
        raise ModelingError(f"quantization_float_activation_dtype_invalid:{dtype!r}")
    return _FLOAT_DTYPE_CANON[key]


def compute_dtype_for(quant: QuantSpec, category: str) -> tuple[str, str]:
    """Return (compute dtype, declared activation dtype) for a category."""
    quant = quant.for_category(category)
    fmt = quant.format_for(category)
    if fmt in _FLOAT_DTYPE_CANON:
        canon = _FLOAT_DTYPE_CANON[fmt]
        return canon, canon
    act = str(quant.activation_format).strip().lower()
    if fmt == "w8a8" or (fmt == "int8" and act == "int8"):
        return "int8", "int8"
    if fmt == "int8":
        canon_act = _canonical_float_dtype(act)
        return canon_act, canon_act
    if fmt in {"int4", "w4a8"}:
        return ("int8", "int8") if act == "int8" else (quant.activation_format, quant.activation_format)
    if fmt in FP4_FORMATS:
        if act in FP4_FORMATS:
            return "mxfp4", quant.activation_format
        if act in FP8_FORMATS:
            return ("fp8_e5m2" if act == "fp8_e5m2" else "fp8_e4m3"), quant.activation_format
        return _canonical_float_dtype(act), quant.activation_format
    if fmt in FP8_FORMATS:
        if act in FP8_FORMATS:
            act_dt = "fp8_e5m2" if act == "fp8_e5m2" else "fp8_e4m3"
            return ("fp8_e5m2" if (act_dt == "fp8_e5m2" or fmt == "fp8_e5m2") else "fp8_e4m3"), act_dt
        canon_act = _canonical_float_dtype(act)
        return canon_act, canon_act
    raise ModelingError(f"compute_format_undeclared:{category}:{fmt}")


def matrix_output_format(
    quant: QuantSpec, category: str, *, activation_dtype: str = "", output_dtype: str = "", prequant: str = "",
) -> str:
    """Resolve the direct output representation of one matrix role."""
    resolved = quant.for_category(category)
    if output_dtype:
        return str(output_dtype)
    if declared := resolved.output_format_for(category, prequant=prequant):
        return str(declared)
    act = activation_dtype or compute_dtype_for(resolved, category)[1]
    return "bf16" if act in _LOW_OUTPUT_ACTIVATIONS else str(act)


def packed_weight_bytes(quant: QuantSpec, rows: int, cols: int, category: str, *, count: int = 1, source: bool = False) -> float:
    return float(quant.matrix_bytes(rows, cols, category, source=source)) * float(max(1, count))


def packed_weight_format(quant: QuantSpec, category: str) -> str:
    return quant.format_for(category)


def _gemm_quant_work(
    *, quant: QuantSpec, fmt: str, act: str, out_dtype: str, compute: str,
    m: int, n: int, k: int, group: int, scale_bytes: float,
    weight_bytes: float, weight_cols: int, weight_elements: float, declaration: OpQuantContract,
) -> tuple[OpQuantContract, float]:
    groupwise_dequant = fmt in W4A16_WEIGHT_FORMATS and compute not in {"int8", "int4"} and m > 0 and weight_elements > 0
    if fmt not in _HIGH_PRECISION_GEMM_FORMATS:
        declaration = replace(
            declaration,
            weight_scale_format=Slot.of(op_enums.parse_scale_format(declaration.weight_scale_format.text_or(quant.execution_weight_scale_format()))),
            weight_scale_bytes=Slot.of(declaration.weight_scale_bytes.value_or(quant.execution_weight_scale_bytes())),
            dequant=Slot.of(op_enums.parse_dequantization("groupwise_fused" if groupwise_dequant else "fused" if fmt in FP4_FORMATS | W4A16_WEIGHT_FORMATS else "none")),
        )
    vector_ops = 0.0
    if groupwise_dequant:
        declaration = replace(declaration, dequant_ops_per_weight=Slot.of(float(W4A16_DEQUANT_OPS_PER_WEIGHT)), dequant_weight_elements=Slot.of(weight_elements))
        vector_ops = W4A16_DEQUANT_OPS_PER_WEIGHT * weight_elements
    if fmt in {"int8", "w8a8"} and act == "int8" and group >= k and out_dtype in _HIGH_PRECISION_GEMM_FORMATS:
        metadata_columns = 1 if quant.execution_int8_weight_metadata() == "scale_only" else 2
        scale_kind: Literal["scale_only", "scale_offset"] = "scale_only" if metadata_columns == 1 else "scale_offset"
        column_width = metadata_columns * quant.execution_weight_scale_bytes()
        column_metadata = weight_bytes * column_width / (int(weight_cols or k) + column_width)
        operations = int8_dequant_ops_per_output(out_dtype)
        vector_ops = float(operations * m * n)
        declaration = replace(declaration, int8_weight_metadata=Slot.of(scale_kind), matrix_epilogue=Slot.of(MatrixEpilogueContract(scale_bytes, column_metadata, operations)))
    return declaration, vector_ops


def precision_abi_for_gemm(
    quant: QuantSpec, category: str, *, activation_dtype: str = "", output_dtype: str = "",
    compute_dtype: str = "", prequant_dtype: str = "", act_group: Slot[int] = EMPTY_SLOT,
    act_scale_format: Slot[str] = EMPTY_SLOT, act_scale_bytes: Slot[float] = EMPTY_SLOT,
) -> TensorPrecisionABI:
    """Resolve the authoritative ``TensorPrecisionABI`` for one GEMM role."""
    resolved = quant.for_category(category)
    fmt = packed_weight_format(resolved, category)
    default_compute, default_act = compute_dtype_for(resolved, category)
    act, compute = str(activation_dtype or default_act), str(compute_dtype or default_compute)
    out_dt = matrix_output_format(resolved, category, activation_dtype=act, output_dtype=output_dtype, prequant=prequant_dtype or resolved.native_format or "")
    if fmt in _HIGH_PRECISION_GEMM_FORMATS:
        method: LinearMethod = "dense"
        weight_block: tuple[int, int] | tuple[()] = ()
        scale_dtype, scale_bytes_int = "", 0
    else:
        raw_method = resolved.linear_method(category)
        if fmt in {"int4", "w4a8"}:
            raw_method = "w4a4_laos" if act == "int4" else "w4a8" if act == "int8" else "w4a16"
        elif fmt == "int8":
            raw_method = "w8a8" if act == "int8" else "w8a16"
        if raw_method not in _LINEAR_METHOD_BY_NAME:
            raise ModelingError(f"linear_method_unsupported:{raw_method}")
        method = _LINEAR_METHOD_BY_NAME[raw_method]
        if method == "w8a16":
            weight_block = ()
        elif fmt in {"mxfp4", "fp4", "fp4_e2m1", "int4", "w4a8"}:
            weight_block = (1, max(1, int(resolved.expert_block)))
        elif len(resolved.weight_block) == 2 and int(resolved.weight_block[0]) > 0 and int(resolved.weight_block[1]) > 0:
            weight_block = (int(resolved.weight_block[0]), int(resolved.weight_block[1]))
        else:
            weight_block = ()
        scale_dtype = str(resolved.execution_weight_scale_format())
        scale_bytes_int = max(0, int(round(float(resolved.execution_weight_scale_bytes()))))
    has_act_scale = (act_scale_bytes.present and act_scale_bytes.value > 0.0) or (not act_scale_bytes.present and act in _LOW_OUTPUT_ACTIVATIONS)
    if has_act_scale:
        eff_act_group = int(act_group.value if act_group.present else (resolved.activation_group_size or 0))
        eff_act_scale = str(
            act_scale_format.value if act_scale_format.present
            else resolved.execution_activation_scale_format(act) if act in {"int8", "int4"}
            else (resolved.activation_scale_format or resolved.scale_format)
        )
        eff_act_pack = f"pack{int(resolved.activation_scale_pack)}" if int(resolved.activation_scale_pack) > 1 else ("scalar" if eff_act_scale else "")
    else:
        eff_act_group, eff_act_scale, eff_act_pack = 0, "", ""
    return TensorPrecisionABI(
        linear_method=method, input_dtype=act, weight_dtype=fmt, output_dtype=out_dt, compute_dtype=compute,
        accum_dtype="int32" if compute in {"int8", "int4"} else "fp32", weight_layout=_layout_name(fmt, resolved),
        weight_block=weight_block, weight_scale_dtype=scale_dtype, weight_scale_bytes=scale_bytes_int,
        weight_offset_dtype=scale_dtype if method == "w8a16" or (method == "w4a16" and not resolved.weight_symmetric) else "",
        weight_quant=WeightQuantContract(storage_scale_format=Slot.of(op_enums.parse_scale_format(resolved.scale_format)) if scale_dtype else EMPTY_SLOT),
        act_group_size=max(0, eff_act_group), act_scale_dtype=eff_act_scale, act_scale_pack=eff_act_pack,
        activation_quant_mode="dynamic_per_token" if (method == "w4a4_laos" and act == "int4") else "none",
    )


def weight_block_slot(abi: TensorPrecisionABI) -> Slot[tuple[int, ...]]:
    """Return active block/group ``weight_block`` slot (omitting per-channel ``(1, 1)`` sentinel)."""
    wb: tuple[int, ...] = abi.weight_block
    return Slot.of(wb) if wb and any(dim > 1 for dim in wb) else EMPTY_SLOT


def weight_only_contract(contract: OpQuantContract, abi: TensorPrecisionABI, n: int, k: int) -> OpQuantContract:
    """Bind the scale and optional offset parameters consumed by weight-only GEMM."""
    # wna16/w8a16.py:45-80 flattens both per-channel tensors after loading.
    # INT4 groupwise callers may explicitly omit the optional offset.
    dims: tuple[int, ...] = ((k + abi.weight_block[-1] - 1) // abi.weight_block[-1], n) if abi.weight_block else (n,)
    metadata_bytes = prod(dims) * abi.weight_scale_bytes * (2 if abi.weight_offset_dtype else 1)
    payload = contract.weight_payload_bytes.value
    return replace(
        contract, weight_scale_shape=Slot.of(dims),
        int8_weight_metadata=Slot.of("scale_offset" if abi.weight_offset_dtype else "scale_only"),
        packed_weight_bytes=Slot.of(round(payload) + metadata_bytes if payload else 0),
    )


def _gemm_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    m: int, n: int, k: int, quant: QuantSpec, category: str, phase: str, family: str = "gemm",
    semantic_family: str = "", weight_count: int = 1, weight_rows: int = 0, weight_cols: int = 0,
    weight_bytes_override: Slot[float] = EMPTY_SLOT, activation_dtype: str = "",
    output_dtype: str = "", prequant_dtype: str = "",
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Build a pure L1 SSA GEMM ``LogicalOpNode``."""
    quant = quant.for_category(category)
    m, n, k = int(m), int(n), int(k)
    if m < 0 or min(n, k) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{op_id}:{m},{n},{k}")
    declared_compute = quant_contract.compute_format.text_or("")
    compute, act = compute_dtype_for(quant, category)
    compute_format_origin = "explicit" if declared_compute else "catalog_default"
    compute = str(declared_compute) if declared_compute else compute
    act = activation_dtype or act
    out_dtype = matrix_output_format(quant, category, activation_dtype=act, output_dtype=output_dtype or "", prequant=prequant_dtype or quant.native_format or "")
    weight_bytes = (
        0.0 if not m else weight_bytes_override.value if weight_bytes_override.present
        else packed_weight_bytes(quant, int(weight_rows or n), int(weight_cols or k), category, count=max(1, int(weight_count)))
    )
    group, scale_format, scale_shape, scale_bytes = activation_scales(quant, act, m, k)
    fmt = packed_weight_format(quant, category)
    unit_shape = (int(weight_rows or n), int(weight_cols or k))
    unit_total = float(quant.matrix_bytes(*unit_shape, category))
    bytes_per_weight = unit_total / float(unit_shape[0] * unit_shape[1]) if unit_total > 0 else 0.0
    weight_elements = weight_bytes / bytes_per_weight if bytes_per_weight > 0 else 0.0
    abi = precision_abi_for_gemm(
        quant, category, activation_dtype=act, output_dtype=out_dtype, compute_dtype=compute,
        prequant_dtype=prequant_dtype or quant.native_format or "",
        act_group=Slot.of(group if scale_bytes > 0 else 0),
        act_scale_format=Slot.of(scale_format if scale_bytes > 0 else ""), act_scale_bytes=Slot.of(scale_bytes),
    )
    quant_contract = replace(
        quant_contract, linear_method=Slot.of(abi.linear_method), precision_abi_signature=Slot.of(abi.abi_signature),
        weight_block=quant_contract.weight_block if quant_contract.weight_block.present else weight_block_slot(abi),
        weight_format=Slot.of(op_enums.parse_numeric_format(fmt)), weight_dtype=Slot.of(_dtype_code(fmt)),
        activation_format=Slot.of(_dtype_code(act)), input_format=Slot.of(op_enums.parse_numeric_format(act)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype)), compute_format=Slot.of(op_enums.parse_numeric_format(compute)),
        compute_format_origin=Slot.of(op_enums.parse_compute_format_origin(compute_format_origin)),
        packed_weight_bytes=Slot.of(int(weight_bytes)),
        weight_payload_bytes=Slot.of(weight_bytes * quant.matrix_payload_bytes(*unit_shape, category) / unit_total) if unit_total > 0 else EMPTY_SLOT,
    )
    if scale_bytes > 0:
        quant_contract = replace(
            quant_contract, activation_group_size=Slot.of(group),
            activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_format)),
            activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes),
        )
    quant_contract, _ = _gemm_quant_work(
        quant=quant, fmt=fmt, act=act, out_dtype=out_dtype, compute=compute, m=m, n=n, k=k, group=group,
        scale_bytes=scale_bytes, weight_bytes=weight_bytes, weight_cols=weight_cols, weight_elements=weight_elements, declaration=quant_contract,
    )
    matrix = execution.matrix.value_or(MatrixExecutionDeclaration())
    if abi.linear_method in {"w8a16", "w4a16"} and family not in {"grouped_gemm", "grouped_moe"}:
        quant_contract = weight_only_contract(quant_contract, abi, n, k)
        matrix = replace(matrix, b_transposed=Slot.of(abi.linear_method != "w8a16"))
    execution = replace(
        execution,
        lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(semantic_family or family)), matrix_groups=Slot.of(max(1, weight_count)), program_kind=Slot.of("matmul")),
        matrix=Slot.of(replace(
            matrix, matrix_shape=matrix.matrix_shape if matrix.matrix_shape.present else Slot.of((m, n, k)),
            quant_category=matrix.quant_category if matrix.quant_category.present else Slot.of(ResourceKey(category)),
        )),
    )
    parsed_family = op_enums.parse_kernel_family(family)
    return LogicalOpNode(
        op_id=op_id, capture_intent=capture_intent, semantic_kind=parsed_family, layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(), logical_outputs=(_tensor_spec("output", (m, n), _dtype_code(out_dtype)),),
        data_deps=deps, control_deps=(), quant_role=parsed_family, semantics=semantics,
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k)), weight_dtype=Slot.of(_dtype_code(fmt))),
        ports=ports, quant=quant_contract, sharding=sharding, execution=execution, capture=capture, provenance=provenance, stage=stage, requests=requests,
    )


def _vector_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    shape: tuple[int, ...], dtype: str, family: str, phase: str, semantic_family: str = "", returns: tuple[str, ...] = (),
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Build a pure L1 SSA vector ``LogicalOpNode``."""
    input_format, output_format = quant_contract.input_format.text_or(dtype), quant_contract.output_format.text_or(dtype)
    out_dt = _dtype_code(output_format)
    primary = _tensor_spec(ports.primary_output.value.value if ports.primary_output.present else "output", shape, out_dt)
    extra = tuple(TensorSpec(name, shape, out_dt, primary.logical_bytes) for name in returns)
    parsed_family = op_enums.parse_kernel_family(family)
    return LogicalOpNode(
        op_id=op_id, capture_intent=capture_intent, semantic_kind=parsed_family, layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(), logical_outputs=(primary, *extra), data_deps=deps, control_deps=(),
        quant_role=parsed_family, semantics=semantics, ports=ports, sharding=sharding, capture=capture, provenance=provenance,
        quant=replace(quant_contract, input_format=Slot.of(op_enums.parse_numeric_format(input_format)), output_format=Slot.of(op_enums.parse_numeric_format(output_format))),
        execution=replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(semantic_family or family)))),
        stage=stage, requests=requests,
    )


def _comm_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    family: str, phase: str, shape: tuple[int, ...], dtype: str = "",
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE, capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Build a pure L1 SSA collective ``LogicalOpNode`` from the declared sharding contract."""
    parsed_family = op_enums.parse_kernel_family(family)
    outputs = (_tensor_spec("output", shape, _dtype_code(dtype)),) if dtype else ()
    return LogicalOpNode(
        op_id=op_id, capture_intent=capture_intent, semantic_kind=parsed_family, layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(), logical_outputs=outputs, data_deps=deps, control_deps=(), quant_role=parsed_family,
        semantics=semantics, ports=ports, quant=quant_contract, sharding=_normalize_comm_sharding(family, sharding),
        execution=execution, capture=capture, provenance=provenance, stage=stage, requests=requests,
    )


def _barrier_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    phase: str, shape: tuple[int, ...],
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> LogicalOpNode:
    """Build a pure L1 SSA barrier ``LogicalOpNode``."""
    return LogicalOpNode(
        op_id=op_id, semantic_kind="barrier", layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(), logical_outputs=(TensorSpec("output", shape, DTypeCode.BF16, 0),),
        data_deps=deps, control_deps=(), quant_role="barrier", semantics=semantics,
        ports=ports, quant=quant_contract, sharding=sharding, execution=execution, capture=capture, provenance=provenance,
        stage=stage, requests=requests,
    )


def _cache_store_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    phase: str, rows: int, row_bytes: float, dtype: str, kind: op_enums.CacheKind,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT, capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> LogicalOpNode:
    """Build a pure L1 SSA cache-store ``LogicalOpNode``."""
    rows_i = max(0, int(rows))
    shape = (max(1, rows_i), max(1, int(row_bytes)))
    return LogicalOpNode(
        op_id=op_id, semantic_kind="cache_store", layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(), logical_outputs=(TensorSpec("output", shape, _dtype_code(dtype), int(round(rows_i * row_bytes))),),
        data_deps=deps, control_deps=(), quant_role="cache_store", semantics=semantics,
        ports=ports, quant=quant_contract, sharding=sharding, capture=capture, provenance=provenance,
        execution=replace(
            execution,
            attention=replace(execution.attention, cache_kind=Slot.of(kind), cache_visible=Slot.of(True)),
            memory=replace(execution.memory, memory_accesses=(*execution.memory.memory_accesses, MemoryAccessDeclaration(kind, "write", rows_i * row_bytes, residency=Slot.of("cache")))),
        ),
        stage=stage, requests=requests,
    )


def activation_scales(quant: QuantSpec, dtype: str, rows: int, cols: int) -> tuple[int, str, tuple[int, ...], float]:
    """Activation scales follow the declared quantization, not weight bytes."""
    if dtype in {"int8", "int4"}:
        group = quant.activation_group_size or cols
        groups = (cols + group - 1) // group
        scale_format = quant.execution_activation_scale_format(dtype)
        return group, scale_format, (rows,) if groups == 1 else (rows, groups), float(rows * groups * dtype_bytes(scale_format))
    if dtype in (FP8_FORMATS | FP4_FORMATS):
        group = quant.activation_group_size or cols
        groups = (cols + group - 1) // group
        scale_format, pack = quant.activation_scale_format or quant.scale_format, quant.activation_scale_pack
        shape = (rows, (groups + pack - 1) // pack, pack) if pack > 1 else (rows, groups)
        return group, scale_format, shape, float(rows * ((groups + pack - 1) // pack) * pack * dtype_bytes(scale_format))
    return 0, "", (), 0.0


def _layout_name(fmt: str, quant: QuantSpec) -> str:
    if fmt in FP4_FORMATS:
        return f"fp4_group{max(1, quant.expert_block)}_packed"
    if fmt in {"int4", "w4a8"}:
        return f"int4_group{int(quant.expert_block)}_packed" if int(quant.expert_block) > 1 else "int4_packed_per_channel"
    if fmt in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        return f"fp8_block{quant.weight_block[0]}x{quant.weight_block[1]}_{quant.scale_format}" if quant.weight_block[0] > 0 else "fp8_rowwise"
    if fmt in {"fp32", "float32"}:
        return "fp32"
    if fmt in {"int8", "w8a8"}:
        return "int8_per_channel"
    return "fp16" if fmt in {"fp16", "float16"} else "bf16"


def _normalize_comm_sharding(family: str, sharding: OpShardingContract) -> OpShardingContract:
    if not sharding.comm_axis.present and sharding.group_axis.present:
        axis = sharding.group_axis.value.value
        axis = "dcp" if axis in {"cp", "dcp_tp", "dcp_dp", "dcp_a2a"} else ("tp_sp" if axis == "tp" and sharding.sequence_parallel.present else axis)
        sharding = replace(sharding, comm_axis=Slot.of(AxisName(axis)))
    if not sharding.comm_group_size.present:
        size = next((w for w in (sharding.dcp_degree.value_or(0), sharding.local_tp_width.value_or(0), len(sharding.group_ranks)) if w > 1), 0)
        steps = sharding.steps.value_or(0)
        if not size and steps > 0:
            size = steps // 2 + 1 if family == "allreduce" and steps >= 2 and steps % 2 == 0 else steps + 1
        if size > 1:
            sharding = replace(sharding, comm_group_size=Slot.of(size))
    return sharding


def effective_linear_method(quant: QuantSpec, category: str) -> str:
    """Resolve the effective linear method after role overrides and exclusions."""
    q = quant.for_category(category)
    wf = str(q.format_for(category) or "").lower().replace("-", "_")
    _, act_raw = compute_dtype_for(q, category)
    af = str(act_raw or "").lower().replace("-", "_")
    if wf in _HIGH_PRECISION_GEMM_FORMATS and af in _HIGH_PRECISION_GEMM_FORMATS:
        return "none"
    sf = str(q.execution_weight_scale_format() or q.scale_format or "").lower().replace("-", "_")
    block = q.weight_block
    group = int(block[1] if isinstance(block, (tuple, list)) and len(block) > 1 else 0)
    mx_scale = sf in _MX_SCALE_FORMATS and group == _MX_GROUP_SIZE and int(q.activation_group_size or 0) == _MX_GROUP_SIZE
    if mx_scale and wf in _MXFP4_WEIGHT_FORMATS:
        return "mx_fp4"
    if mx_scale and wf in _MXFP8_FORMATS and af in _MXFP8_FORMATS:
        return "mx_fp8"
    if wf in {"int4", "w4a8", "w4a16", "int4_weight"}:
        return "w4a8" if af == "int8" else "w4a16"
    if wf in {"int8", "w8a8"} or af == "int8":
        return "w8a8" if (wf == "w8a8" or af == "int8") else "w8a16"
    return "fp8" if wf in {"fp8", "fp8_e4m3", "fp8_e5m2"} else "none"


with_host_staging_logical = _with_host_staging_logical
logical_role = _logical_role
dtype_code = _dtype_code
tensor_spec = _tensor_spec
gemm_logical = _gemm_logical
vector_logical = _vector_logical
comm_logical = _comm_logical
barrier_logical = _barrier_logical
cache_store_logical = _cache_store_logical

__all__ = (
    "HostStagingWork", "activation_scales", "barrier_logical", "cache_store_logical",
    "comm_logical", "compute_dtype_for", "device_lookup_lowering", "dtype_code", "effective_linear_method",
    "gemm_logical", "logical_role", "matrix_output_format", "packed_weight_bytes",
    "packed_weight_format", "precision_abi_for_gemm", "tensor_spec", "vector_logical",
    "weight_block_slot", "with_host_staging_logical",
)
