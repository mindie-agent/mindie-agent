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
  Construct OpSpec records for catalog lowering.  The ordinary generic
  constructors assume dense BF16 weights; these builders distinguish packed
  FP4/FP8 weight bytes, activation bytes, compute dtype, output bytes and
  collective payload so calibration can identify the semantic path.

[Invariants]
  * GEMM work remains 2*M*N*K; packed weight bytes never change logical FLOPs.
  * FP4/MXFP4 compute dtype follows the paired activation format (mxfp4 for FP4
    activations, fp8_e4m3 for FP8 activations, bf16 for BF16/FP16 W4A16).
  * Every op has distinct semantic/local/padded/launch shapes.
  * A cache store is a real dependent event; a shared consumer must depend on
    the producer store or an explicit cross-stage transfer.
  * Collective payloads are logical bytes and are not multiplied by TP twice.

[Timeouts & Locks]
  Pure record construction; no I/O or locks.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, DTypeCode, ResourceKey
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops, OpFamilyId
from mindie_agent.sim.ir.leaf_program import PipeWorkTerm, ResourceWorkTerms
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
    MatrixEpilogueContract,
    MemfabricCallDeclaration,
    MemoryAccessDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.total_values import JsonObject as CanonicalJsonObject
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import (
    LinearMethod,
    OpSpec,
    TensorPrecisionABI,
)

#: Fused groupwise INT4 kernels unpack two nibbles per stored byte, widen the
#: integer to the compute dtype, then multiply by one declared group scale.
W4A16_DEQUANT_OPS_PER_WEIGHT = 3
#: Packed integer weights whose activation stays floating point dequantize
#: in-kernel; the op's compute identity is that activation format.
W4A16_WEIGHT_FORMATS = frozenset({"int4", "w4a8"})
FP4_FORMATS = frozenset({"mxfp4", "fp4", "fp4_e2m1"})
FP8_FORMATS = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8"})
INT8_EPILOGUE_FP32_OPS = 3
INT8_EPILOGUE_CAST_OPS = 4
CUBE_TILE_ALIGN = 16
_VECTOR_ELEMENT_ALIGNMENT = 256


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


def with_host_staging(
    op: OpSpec, *, host_read_bytes: float, host_vector_ops: float, transfer_bytes: float,
) -> OpSpec:
    """Attach host lookup and DMA work without charging it to device HBM or AIV."""
    execution = op.execution
    memory = replace(
        execution.memory,
        memory_accesses=(*execution.memory.memory_accesses, MemoryAccessDeclaration(
            "host_lookup", "read", host_read_bytes, residency=Slot.of("host"),
        )),
        memfabric_call=Slot.of(MemfabricCallDeclaration(
            direction=Slot.of("h2d"), source_scope=Slot.of("host"),
            destination_scope=Slot.of("device"), payload_bytes=Slot.of(transfer_bytes),
        )),
    )
    lowering = replace(execution.lowering, resource_work=Slot.of(HostStagingWork(
        host_read_bytes=host_read_bytes,
        host_vector_ops=host_vector_ops,
        extended=(PipeWorkTerm("h2d_dma", transfer_bytes, "bytes"),),
    )))
    return op.with_execution(replace(execution, memory=memory, lowering=lowering))


def _dtype_code(dtype: str) -> DTypeCode:
    match dtype:
        case "bfloat16":
            return DTypeCode.BF16
        case "float16":
            return DTypeCode.FP16
        case "float32":
            return DTypeCode.FP32
        case "fp4":
            return DTypeCode.FP4_E2M1
        case "fp8":
            return DTypeCode.FP8_E4M3
        case "w4a8":
            return DTypeCode.INT4
        case "w8a8":
            return DTypeCode.INT8
        case _:
            return DTypeCode(dtype)


def _safe_bytes(dtype: str) -> float:
    return float(dtype_bytes(dtype))


_FLOAT_DTYPE_CANON = MappingProxyType({
    "bf16": "bf16", "bfloat16": "bf16",
    "fp16": "fp16", "float16": "fp16",
    "fp32": "fp32", "float32": "fp32",
})


def _canonical_float_dtype(dtype: str) -> str:
    key = str(dtype or "").strip().lower()
    if key not in _FLOAT_DTYPE_CANON:
        raise ModelingError(f"quantization_float_activation_dtype_invalid:{dtype!r}")
    return _FLOAT_DTYPE_CANON[key]


def compute_dtype_for(quant: QuantSpec, category: str) -> tuple[str, str]:
    """Return (compute dtype, declared activation dtype) for a category."""
    quant = quant.for_category(category)
    fmt = quant.format_for(category)
    if fmt in {"fp32", "float32"}:
        return "fp32", "fp32"
    if fmt in {"bf16", "bfloat16"}:
        return "bf16", "bf16"
    if fmt in {"fp16", "float16"}:
        return "fp16", "fp16"
    act = str(quant.activation_format).strip().lower()
    if fmt == "w8a8":
        return "int8", "int8"
    if fmt == "int8":
        if act == "int8":
            return "int8", "int8"
        canon_act = _canonical_float_dtype(act)
        return canon_act, canon_act
    if fmt in {"int4", "w4a8"}:
        # Packed weights do not imply quantized activations or INT8 compute.
        if act == "int8":
            return "int8", "int8"
        return quant.activation_format, quant.activation_format
    if fmt in FP4_FORMATS:
        if act in FP4_FORMATS:
            return "mxfp4", quant.activation_format
        if act in FP8_FORMATS:
            return ("fp8_e5m2" if act == "fp8_e5m2" else "fp8_e4m3"), quant.activation_format
        return _canonical_float_dtype(act), quant.activation_format
    if fmt in FP8_FORMATS:
        if act in FP8_FORMATS:
            act_dt = "fp8_e5m2" if act == "fp8_e5m2" else "fp8_e4m3"
            comp_dt = "fp8_e5m2" if (act_dt == "fp8_e5m2" or fmt == "fp8_e5m2") else "fp8_e4m3"
            return comp_dt, act_dt
        canon_act = _canonical_float_dtype(act)
        return canon_act, canon_act
    raise ModelingError(f"compute_format_undeclared:{category}:{fmt}")


_LOW_OUTPUT_ACTIVATIONS = frozenset({
    "int8", "int4", "fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "fp4", "fp4_e2m1", "mxfp4",
})


def matrix_output_format(
    quant: QuantSpec, category: str, *, activation_dtype: str = "",
    output_dtype: str = "", prequant: str = "",
) -> str:
    """Resolve the direct output representation of one matrix role.

    This is the single pure rule consumed by ``gemm_op`` and the catalog
    format projection.  Caller output wins, then the role's explicit
    QuantSpec output, then the existing MX/4-bit rule, then the normal matrix
    default: low-precision operands produce a BF16 direct result, high
    precision operands produce that operand format.  A downstream BF16/FP16
    stream is not substituted for the direct result; a real cast must be its
    own typed producer.
    """
    resolved = quant.for_category(category)
    if output_dtype:
        return str(output_dtype)
    declared = resolved.output_format_for(category, prequant=prequant)
    if declared:
        return str(declared)
    act = activation_dtype or compute_dtype_for(resolved, category)[1]
    return "bf16" if act in _LOW_OUTPUT_ACTIVATIONS else str(act)


def packed_weight_bytes(
    quant: QuantSpec, rows: int, cols: int, category: str,
    *, count: int = 1, source: bool = False,
) -> float:
    return float(quant.matrix_bytes(rows, cols, category, source=source)) * float(max(1, count))


def packed_weight_format(quant: QuantSpec, category: str) -> str:
    return quant.format_for(category)


def _gemm_quant_work(
    *, quant: QuantSpec, fmt: str, act: str, out_dtype: str, compute: str,
    m: int, n: int, k: int, group: int, scale_bytes: float,
    weight_bytes: float, weight_cols: int, weight_elements: float,
    declaration: OpQuantContract,
) -> tuple[OpQuantContract, float]:
    packed = fmt not in _HIGH_PRECISION_GEMM_FORMATS
    groupwise_dequant = (fmt in W4A16_WEIGHT_FORMATS and compute != "int8"
                         and m > 0 and weight_elements > 0)
    if packed:
        declaration = replace(
            declaration,
            weight_scale_format=Slot.of(op_enums.parse_scale_format(declaration.weight_scale_format.text_or(
                quant.execution_weight_scale_format()))),
            weight_scale_bytes=Slot.of(declaration.weight_scale_bytes.value_or(
                quant.execution_weight_scale_bytes())),
            dequant=Slot.of(op_enums.parse_dequantization("groupwise_fused" if groupwise_dequant else
                            "fused" if fmt in FP4_FORMATS | W4A16_WEIGHT_FORMATS else "none")),
        )
    vector_ops = 0.0
    if groupwise_dequant:
        declaration = replace(
            declaration, dequant_ops_per_weight=Slot.of(float(W4A16_DEQUANT_OPS_PER_WEIGHT)),
            dequant_weight_elements=Slot.of(weight_elements),
        )
        vector_ops = W4A16_DEQUANT_OPS_PER_WEIGHT * weight_elements
    if (fmt in {"int8", "w8a8"} and act == "int8" and group >= k
            and out_dtype in _HIGH_PRECISION_GEMM_FORMATS):
        runtime_meta = quant.execution_int8_weight_metadata()
        metadata_columns = 1 if runtime_meta == "scale_only" else 2
        scale_kind: Literal["scale_only", "scale_offset"] = "scale_only" if metadata_columns == 1 else "scale_offset"
        column_width = metadata_columns * quant.execution_weight_scale_bytes()
        column_metadata = weight_bytes * column_width / (int(weight_cols or k) + column_width)
        operations = (INT8_EPILOGUE_FP32_OPS if out_dtype in {"fp32", "float32"}
                      else INT8_EPILOGUE_CAST_OPS)
        vector_ops = float(operations * m * n)
        declaration = replace(
            declaration, int8_weight_metadata=Slot.of(scale_kind),
            matrix_epilogue=Slot.of(MatrixEpilogueContract(scale_bytes, column_metadata, operations)),
        )
    return declaration, vector_ops


_HIGH_PRECISION_GEMM_FORMATS = frozenset({
    "bf16", "bfloat16", "fp16", "float16", "fp32", "float32",
})


_LINEAR_METHOD_BY_NAME: Mapping[str, LinearMethod] = MappingProxyType({
    name: method
    for method in ("dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos",
                   "fp8", "mx_fp8", "mx_fp4", "none")
    for name in (method,)
})


def precision_abi_for_gemm(
    quant: QuantSpec,
    category: str,
    *,
    activation_dtype: str = "",
    output_dtype: str = "",
    compute_dtype: str = "",
    prequant_dtype: str = "",
    act_group: Slot[int] = EMPTY_SLOT,
    act_scale_format: Slot[str] = EMPTY_SLOT,
    act_scale_bytes: Slot[float] = EMPTY_SLOT,
) -> TensorPrecisionABI:
    """Resolve the authoritative ``TensorPrecisionABI`` for one GEMM role."""
    resolved = quant.for_category(category)
    fmt = packed_weight_format(resolved, category)
    default_compute, default_act = compute_dtype_for(resolved, category)
    act = str(activation_dtype or default_act)
    compute = str(compute_dtype or default_compute)
    out_dt = matrix_output_format(
        resolved, category, activation_dtype=act, output_dtype=output_dtype,
        prequant=prequant_dtype or resolved.native_format or "",
    )
    high_prec = fmt in _HIGH_PRECISION_GEMM_FORMATS
    if high_prec:
        method: LinearMethod = "dense"
        weight_block: tuple[int, int] | tuple[()] = ()
        scale_dtype = ""
        scale_bytes_int = 0
    else:
        raw_method = resolved.linear_method(category)
        if fmt in {"int4", "w4a8"}:
            if act == "int4":
                raw_method = "w4a4_laos"
            elif act == "int8":
                raw_method = "w4a8"
            else:
                raw_method = "w4a16"
        elif fmt == "int8":
            raw_method = "w8a8" if act == "int8" else "w8a16"
        if raw_method not in _LINEAR_METHOD_BY_NAME:
            raise ModelingError(f"linear_method_unsupported:{raw_method}")
        method = _LINEAR_METHOD_BY_NAME[raw_method]
        if fmt in {"mxfp4", "fp4", "fp4_e2m1", "int4", "w4a8"}:
            weight_block = (1, max(1, int(resolved.expert_block)))
        elif (
            len(resolved.weight_block) == 2
            and int(resolved.weight_block[0]) > 0
            and int(resolved.weight_block[1]) > 0
        ):
            weight_block = (int(resolved.weight_block[0]), int(resolved.weight_block[1]))
        else:
            weight_block = ()
        scale_dtype = str(resolved.execution_weight_scale_format())
        scale_bytes_int = max(0, int(round(float(resolved.execution_weight_scale_bytes()))))

    has_act_scale = (act_scale_bytes.present and act_scale_bytes.value > 0.0) or (
        not act_scale_bytes.present and act in _LOW_OUTPUT_ACTIVATIONS
    )
    if has_act_scale:
        eff_act_group = int(act_group.value if act_group.present else (resolved.activation_group_size or 0))
        eff_act_scale = str(
            act_scale_format.value
            if act_scale_format.present
            else (
                resolved.execution_activation_scale_format(act)
                if act in {"int8", "int4"}
                else (resolved.activation_scale_format or resolved.scale_format)
            )
        )
        eff_act_pack = (
            f"pack{int(resolved.activation_scale_pack)}"
            if int(resolved.activation_scale_pack) > 1
            else ("scalar" if eff_act_scale else "")
        )
    else:
        eff_act_group, eff_act_scale, eff_act_pack = 0, "", ""

    return TensorPrecisionABI(
        linear_method=method,
        input_dtype=act,
        weight_dtype=fmt,
        output_dtype=out_dt,
        compute_dtype=compute,
        accum_dtype="int32" if compute in {"int8", "int4"} else "fp32",
        weight_layout=_layout_name(fmt, resolved),
        weight_block=weight_block,
        weight_scale_dtype=scale_dtype,
        weight_scale_bytes=scale_bytes_int,
        weight_quant=WeightQuantContract(storage_scale_format=Slot.of(op_enums.parse_scale_format(resolved.scale_format)) if scale_dtype else EMPTY_SLOT),
        act_group_size=max(0, eff_act_group),
        act_scale_dtype=eff_act_scale,
        act_scale_pack=eff_act_pack,
        activation_quant_mode="dynamic_per_token" if (method == "w4a4_laos" and act == "int4") else "none",
    )


def gemm_op(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], m: int, n: int, k: int, quant: QuantSpec,
    category: str, phase: str, recipe: str = "", family: str = "gemm",
    semantic_family: str = "", weight_count: int = 1,
    weight_rows: int = 0, weight_cols: int = 0,
    weight_bytes_override: Slot[float] = EMPTY_SLOT,
    semantic_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    activation_dtype: str = "", output_dtype: str = "",
    prequant_dtype: str = "",
    notes: tuple[str, ...] = (),
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> OpSpec:
    quant = quant.for_category(category)
    m, n, k = int(m), int(n), int(k)
    if m < 0 or min(n, k) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{op_id}:{m},{n},{k}")
    declared_compute = quant_contract.compute_format.text_or("")
    compute, act = compute_dtype_for(quant, category)
    compute_format_origin = "catalog_default"
    if declared_compute:
        compute = str(declared_compute)
        compute_format_origin = "explicit"
    act = activation_dtype or act
    out_dtype = matrix_output_format(
        quant, category, activation_dtype=act, output_dtype=output_dtype or "",
        prequant=prequant_dtype or quant.native_format or "",
    )
    act_bytes = _safe_bytes(act)
    out_bytes = _safe_bytes(out_dtype)
    weight_bytes = (
        weight_bytes_override.value
        if weight_bytes_override.present
        else packed_weight_bytes(
            quant, int(weight_rows or n), int(weight_cols or k), category,
            count=max(1, int(weight_count)),
        )
    )
    if not m:
        weight_bytes = 0
    input_bytes = float(m * k) * act_bytes
    output_bytes = float(m * n) * out_bytes
    group, scale_format, scale_shape, scale_bytes = activation_scales(quant, act, m, k)
    hbm = input_bytes + weight_bytes + output_bytes + scale_bytes
    flops = 2.0 * m * n * k
    fmt = packed_weight_format(quant, category)
    unit_shape = (int(weight_rows or n), int(weight_cols or k))
    unit_total = float(quant.matrix_bytes(*unit_shape, category))
    bytes_per_weight = (unit_total / float(unit_shape[0] * unit_shape[1])
                        if unit_total > 0 else 0.0)
    weight_elements = (weight_bytes / bytes_per_weight
                       if bytes_per_weight > 0 else 0.0)
    recipe = recipe or semantic_family or family
    abi = precision_abi_for_gemm(
        quant, category,
        activation_dtype=act, output_dtype=out_dtype, compute_dtype=compute,
        prequant_dtype=prequant_dtype or quant.native_format or "",
        act_group=Slot.of(group if scale_bytes > 0 else 0),
        act_scale_format=Slot.of(scale_format if scale_bytes > 0 else ""),
        act_scale_bytes=Slot.of(scale_bytes),
    )
    quant_contract = replace(
        quant_contract, linear_method=Slot.of(abi.linear_method),
        precision_abi_signature=Slot.of(abi.abi_signature),
        weight_format=Slot.of(op_enums.parse_numeric_format(fmt)), weight_dtype=Slot.of(_dtype_code(fmt)),
        activation_format=Slot.of(_dtype_code(act)), input_format=Slot.of(op_enums.parse_numeric_format(act)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype)), compute_format=Slot.of(op_enums.parse_numeric_format(compute)),
        compute_format_origin=Slot.of(op_enums.parse_compute_format_origin(compute_format_origin)),
        packed_weight_bytes=Slot.of(int(weight_bytes)),
        weight_payload_bytes=Slot.of(weight_bytes * quant.matrix_payload_bytes(*unit_shape, category) / unit_total)
        if unit_total > 0 else EMPTY_SLOT,
    )
    if scale_bytes > 0:
        quant_contract = replace(
            quant_contract, activation_group_size=Slot.of(group),
            activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_format)),
            activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes),
        )
    quant_contract, vector_ops = _gemm_quant_work(
        quant=quant, fmt=fmt, act=act, out_dtype=out_dtype, compute=compute,
        m=m, n=n, k=k, group=group, scale_bytes=scale_bytes,
        weight_bytes=weight_bytes, weight_cols=weight_cols, weight_elements=weight_elements,
        declaration=quant_contract,
    )
    matrix = execution.matrix.value_or(MatrixExecutionDeclaration())
    execution = replace(
        execution,
        lowering=replace(
            execution.lowering, semantic_family=Slot.of(OpFamilyId(semantic_family or family)),
            matrix_groups=Slot.of(max(1, weight_count)), program_kind=Slot.of("matmul"),
        ),
        matrix=Slot.of(replace(matrix, quant_category=matrix.quant_category if matrix.quant_category.present else Slot.of(ResourceKey(category)))),
    )
    return OpSpec(
        op_id=op_id, family=family, phase=phase, stage=stage, layer=layer,
        requests=requests,
        semantic_shape=semantic_shape.value_or((m, n, k)) or (m, n, k),
        local_shape=(m, n, k),
        padded_shape=(align_up(m, CUBE_TILE_ALIGN), align_up(n, CUBE_TILE_ALIGN),
                      align_up(k, CUBE_TILE_ALIGN)),
        launch_shape=(m, n, k),
        flops=flops, vector_ops=vector_ops, hbm_bytes=hbm,
        mte2_bytes=input_bytes + weight_bytes + scale_bytes,
        mte3_bytes=output_bytes, deps=deps, recipe=recipe,
        notes=tuple(notes) + ("gemm_formula=2*M*N*K",
                              "weight_bytes_use_declared_packing"),
        dtype=compute,
        ports=ports, quant=quant_contract, sharding=sharding,
        execution=execution, semantics=semantics, capture=capture, provenance=provenance,
        matrix_flops_typed=(DTypeFlops(_dtype_code(compute), flops),) if flops else (),
        layout=_layout_name(fmt, quant),
        precision_abi=Slot.of(abi),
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
        scale_format = quant.activation_scale_format or quant.scale_format
        pack = quant.activation_scale_pack
        shape = (rows, (groups + pack - 1) // pack, pack) if pack > 1 else (rows, groups)
        count = rows * ((groups + pack - 1) // pack) * pack
        return group, scale_format, shape, float(count * dtype_bytes(scale_format))
    return 0, "", (), 0.0


def _layout_name(fmt: str, quant: QuantSpec) -> str:
    if fmt in {"mxfp4", "fp4", "fp4_e2m1"}:
        return f"fp4_group{max(1, quant.expert_block)}_packed"
    if fmt in {"int4", "w4a8"}:
        if int(quant.expert_block) > 1:
            return f"int4_group{int(quant.expert_block)}_packed"
        # W4A8_DYNAMIC: two int4 values per byte, one fp32 scale per output row.
        return "int4_packed_per_channel"
    if fmt in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        if quant.weight_block[0] > 0:
            return f"fp8_block{quant.weight_block[0]}x{quant.weight_block[1]}_{quant.scale_format}"
        return "fp8_rowwise"
    if fmt in {"fp32", "float32"}:
        return "fp32"
    if fmt in {"int8", "w8a8"}:
        return "int8_per_channel"
    if fmt in {"fp16", "float16"}:
        return "fp16"
    return "bf16"


def vector_op(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], elements: int, ops_per_element: float,
    dtype: str, family: str, phase: str, recipe: str,
    semantic_family: str = "", read_write: float = 2.0,
    shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    hbm_bytes_override: Slot[float] = EMPTY_SLOT,
    read_bytes_override: Slot[float] = EMPTY_SLOT,
    write_bytes_override: Slot[float] = EMPTY_SLOT,
    vector_ops_override: Slot[float] = EMPTY_SLOT,
    returns: tuple[str, ...] = (),
    notes: tuple[str, ...] = (),
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> OpSpec:
    elements = max(0, int(elements))
    bytes_per = _safe_bytes(dtype)
    vector_ops = (
        vector_ops_override.value
        if vector_ops_override.present
        else float(elements) * float(ops_per_element)
    )
    default_read = float(elements) * bytes_per
    default_write = float(elements) * bytes_per
    rw = max(0.0, float(read_write))
    if read_bytes_override.present and write_bytes_override.present:
        read_bytes = read_bytes_override.value
        write_bytes = write_bytes_override.value
        hbm = hbm_bytes_override.value if hbm_bytes_override.present else read_bytes + write_bytes
        if hbm_bytes_override.present:
            total_rw = read_bytes + write_bytes
            if total_rw > 0.0 and total_rw != hbm:
                scale = hbm / total_rw
                read_bytes *= scale
                write_bytes = hbm - read_bytes
            elif total_rw == 0.0 and hbm > 0.0:
                read_bytes, write_bytes = hbm, 0.0
    elif read_bytes_override.present:
        read_bytes = read_bytes_override.value
        if hbm_bytes_override.present:
            hbm = max(read_bytes, hbm_bytes_override.value)
            write_bytes = hbm - read_bytes
        else:
            write_bytes = default_write
            hbm = read_bytes + write_bytes
    elif write_bytes_override.present:
        write_bytes = write_bytes_override.value
        if hbm_bytes_override.present:
            hbm = max(write_bytes, hbm_bytes_override.value)
            read_bytes = hbm - write_bytes
        else:
            read_bytes = default_read
            hbm = read_bytes + write_bytes
    else:
        hbm = (
            hbm_bytes_override.value
            if hbm_bytes_override.present
            else float(elements) * rw * bytes_per
        )
        if hbm <= 0.0:
            read_bytes, write_bytes = 0.0, 0.0
        elif rw <= 1.0:
            read_bytes, write_bytes = hbm, 0.0
        elif rw < 2.0:
            read_bytes = hbm / rw
            write_bytes = hbm - read_bytes
        else:
            write_bytes = hbm / rw
            read_bytes = hbm - write_bytes
    resolved_shape = shape.value_or((elements,)) or (elements,)
    input_format = quant_contract.input_format.text_or(dtype)
    output_format = quant_contract.output_format.text_or(dtype)
    return OpSpec(
        op_id=op_id, family=family, phase=phase, stage=stage, layer=layer,
        requests=requests, semantic_shape=resolved_shape, local_shape=resolved_shape,
        padded_shape=(align_up(elements, _VECTOR_ELEMENT_ALIGNMENT),),
        launch_shape=(align_up(elements, _VECTOR_ELEMENT_ALIGNMENT),),
        vector_ops=vector_ops, hbm_bytes=hbm,
        mte2_bytes=read_bytes,
        mte3_bytes=write_bytes,
        deps=deps, recipe=recipe,
        notes=tuple(notes) + ("vector_work=elements*ops_per_element",),
        ports=ports, sharding=sharding, semantics=semantics, capture=capture,
        provenance=provenance,
        quant=replace(quant_contract, input_format=Slot.of(op_enums.parse_numeric_format(input_format)), output_format=Slot.of(op_enums.parse_numeric_format(output_format))),
        execution=replace(execution, lowering=replace(
            execution.lowering, semantic_family=Slot.of(OpFamilyId(semantic_family or family)),
        )),
        dtype=dtype,
        returns=tuple(returns),
    )


def _normalize_comm_sharding(
    family: str, sharding: OpShardingContract,
) -> OpShardingContract:
    if not sharding.comm_axis.present and sharding.group_axis.present:
        axis = sharding.group_axis.value.value
        if axis in {"cp", "dcp_tp", "dcp_dp", "dcp_a2a"}:
            axis = "dcp"
        elif axis == "tp" and sharding.sequence_parallel.present:
            axis = "tp_sp"
        sharding = replace(sharding, comm_axis=Slot.of(AxisName(axis)))
    if not sharding.comm_group_size.present:
        size = next((width for width in (
            sharding.dcp_degree.value_or(0), sharding.local_tp_width.value_or(0),
            len(sharding.group_ranks),
        ) if width > 1), 0)
        steps = sharding.steps.value_or(0)
        if not size and steps > 0:
            size = steps // 2 + 1 if family == "allreduce" and steps >= 2 and steps % 2 == 0 else steps + 1
        if size > 1:
            sharding = replace(sharding, comm_group_size=Slot.of(size))
    return sharding


def comm_op(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], family: str, phase: str, recipe: str,
    link_bytes: float, shape: tuple[int, ...],
    hbm_bytes: float = 0.0, notes: tuple[str, ...] = (), dtype: str = "",
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> OpSpec:
    """Build collective work from the declared sharding contract."""
    return OpSpec(
        op_id=op_id, family=family, phase=phase, stage=stage, layer=layer,
        requests=requests, semantic_shape=shape, local_shape=shape,
        padded_shape=shape, launch_shape=shape, link_bytes=float(max(0.0, link_bytes)),
        hbm_bytes=float(max(0.0, hbm_bytes)), deps=deps, recipe=recipe,
        notes=tuple(notes), dtype=dtype,
        ports=ports, quant=quant_contract, sharding=_normalize_comm_sharding(family, sharding),
        execution=execution, semantics=semantics, capture=capture, provenance=provenance,
    )


def barrier_op(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, recipe: str,
    shape: tuple[int, ...],
    notes: tuple[str, ...] = (),
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> OpSpec:
    return OpSpec(
        op_id=op_id, family="barrier", phase=phase, stage=stage, layer=layer,
        requests=requests, semantic_shape=shape, local_shape=shape,
        padded_shape=shape, launch_shape=shape, deps=deps, recipe=recipe,
        notes=tuple(notes),
        ports=ports, quant=quant_contract, sharding=sharding,
        execution=execution, semantics=semantics, capture=capture, provenance=provenance,
    )


def cache_store_op(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, recipe: str,
    rows: int, row_bytes: float, dtype: str, kind: op_enums.CacheKind,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> OpSpec:
    rows = max(0, int(rows))
    elements = rows * max(1, int(row_bytes))
    shape = (max(1, rows), max(1, int(row_bytes)))
    return OpSpec(
        op_id=op_id, family="cache_store", phase=phase, stage=stage, layer=layer,
        requests=requests, semantic_shape=shape, local_shape=shape,
        padded_shape=(align_up(max(1, rows), 8), max(1, int(row_bytes))),
        launch_shape=shape, vector_ops=float(elements),
        hbm_bytes=2 * float(rows) * float(row_bytes),
        mte2_bytes=float(rows) * float(row_bytes),
        mte3_bytes=float(rows) * float(row_bytes),
        deps=deps, recipe=recipe,
        notes=("cache_store_is_a_real_dependency",),
        ports=ports, quant=quant_contract, sharding=sharding,
        semantics=semantics, capture=capture, provenance=provenance,
        execution=replace(execution, attention=replace(
            execution.attention, cache_kind=Slot.of(kind), cache_visible=Slot.of(True),
        ), memory=replace(execution.memory, memory_accesses=(
            *execution.memory.memory_accesses,
            MemoryAccessDeclaration(kind, "write", rows * row_bytes, residency=Slot.of("cache")),
        ))),
        dtype=dtype,
    )


__all__ = (
    "compute_dtype_for", "packed_weight_bytes", "packed_weight_format",
    "precision_abi_for_gemm", "gemm_op", "vector_op", "comm_op", "barrier_op",
    "cache_store_op",
)


_FLOAT_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_MX_GROUP_SIZE = 32
_MX_SCALE_FORMATS = frozenset({"fp8_e8m0", "ue8m0"})
_MXFP4_WEIGHT_FORMATS = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1", "fp4", "fp4_e2m1"})
_MXFP8_FORMATS = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3", "fp8_e4m3", "fp8_e5m2"})


def effective_linear_method(quant: QuantSpec, category: str) -> str:
    """Resolve the effective linear method after role overrides and exclusions."""
    q = quant.for_category(category)
    wf = str(q.format_for(category) or "").lower().replace("-", "_")
    _, act_raw = compute_dtype_for(q, category)
    af = str(act_raw or "").lower().replace("-", "_")
    if wf in _FLOAT_FORMATS and af in _FLOAT_FORMATS:
        return "none"
    sf = str(q.execution_weight_scale_format() or q.scale_format or "").lower().replace("-", "_")
    block = q.weight_block
    group = int(block[1] if isinstance(block, (tuple, list)) and len(block) > 1 else 0)
    mx_scale = (
        sf in _MX_SCALE_FORMATS
        and group == _MX_GROUP_SIZE
        and int(q.activation_group_size or 0) == _MX_GROUP_SIZE
    )
    if mx_scale and wf in _MXFP4_WEIGHT_FORMATS:
        return "mx_fp4"
    if mx_scale and wf in _MXFP8_FORMATS and af in _MXFP8_FORMATS:
        return "mx_fp8"
    if wf in {"int4", "w4a8", "w4a16", "int4_weight"}:
        return "w4a8" if af == "int8" else "w4a16"
    if wf in {"int8", "w8a8"} or af == "int8":
        return "w8a8" if (wf == "w8a8" or af == "int8") else "w8a16"
    if wf in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        return "fp8"
    return "none"
