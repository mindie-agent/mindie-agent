# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Small graph construction helpers for semantic extensions.

[Role] Build typed operators with one common placement and quantization context.
[Invariants] Helpers preserve work, dependencies and units.
[Timeouts & Locks] Pure, bounded by the generated graph.
[Side-Effect Policy] Appends only to a caller-owned list.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from math import ceil
from types import MappingProxyType
from typing import Literal, TypedDict, Unpack

from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.ops import (
    FP4_FORMATS,
    W4A16_DEQUANT_OPS_PER_WEIGHT,
    W4A16_WEIGHT_FORMATS,
    activation_scales,
    compute_dtype_for,
    matrix_output_format,
    packed_weight_bytes,
    packed_weight_format,
    precision_abi_for_gemm,
    weight_block_slot,
    weight_only_contract,
)
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, ResourceKey, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import int8_dequant_ops_per_output
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    MatrixEpilogueContract,
    MemoryAccessDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.stack_contracts import StackPairs, StackValue
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import RequestView

_MATRIX_FLOP_FACTOR = 2.0
_HIGH_PRECISION_GEMM_FORMATS = frozenset({
    "bf16", "bfloat16", "fp16", "float16", "fp32", "float32",
})
_FAMILY_ALIASES: Mapping[str, str] = {
    "causal_conv1d": "causal_conv",
    "kv_store": "cache_store",
    "gqa_attention": "gqa",
}


def is_raw_eager(runtime: Software | None) -> bool:
    if runtime is None:
        return False
    if runtime.stack_context.raw_eager:
        return True
    policy = runtime.execution_overrides.execution_policy
    if policy.present and policy.value.raw_eager.value_or(False):
        return True
    if runtime.stack_context.stack_track.strip().lower() == "raw_eager":
        return True
    spine = runtime.spine_contract
    return spine.present and spine.value.stack_track.strip().lower() == "raw_eager"


def _int_slot(value: int | None, current: Slot[int]) -> Slot[int]:
    return current if value is None else Slot.of(value)


_SSA_ROLES: Mapping[str, LogicalRole] = MappingProxyType({
    "prefill": "prefill", "decode": "decode", "mixed": "mixed", "denoise": "denoise",
    "text_encode": "text_encode", "vae_decode": "vae_decode", "vision_encode": "vision_encode",
    "draft": "draft", "verify": "verify", "primitive": "decode",
    "draft_prefill": "draft", "denoise_step": "denoise",
})
_DTYPE_ALIASES: Mapping[str, DTypeCode] = MappingProxyType({
    "bfloat16": DTypeCode.BF16, "float16": DTypeCode.FP16, "float32": DTypeCode.FP32,
    "fp4": DTypeCode.FP4_E2M1, "fp8": DTypeCode.FP8_E4M3, "w4a8": DTypeCode.INT4, "w8a8": DTypeCode.INT8,
})
_COMPUTE_PRECISIONS: Mapping[str, ComputePrecision] = MappingProxyType({
    "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16",
    "fp32": "fp32", "float32": "fp32", "hf32": "hf32", "int8": "int8", "w8a8": "int8",
    "int4": "int4", "w4a8": "int4", "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2", "hifloat8": "hifloat8", "hif8": "hifloat8",
    "mxfp8": "mxfp8", "mxfp4": "mxfp4", "fp4": "fp4_e2m1", "fp4_e2m1": "fp4_e2m1",
})


def _safe_kernel_family(raw: str) -> op_enums.KernelFamily:
    return op_enums.parse_kernel_family(_FAMILY_ALIASES.get(raw) or raw)


def _ssa_role(phase: str) -> LogicalRole:
    if (role := _SSA_ROLES.get(phase)) is None:
        raise ModelingError(f"unsupported_ssa_logical_role:{phase}")
    return role


def _safe_dtype(raw: str) -> DTypeCode:
    if not raw:
        return DTypeCode.BF16
    mapped = _DTYPE_ALIASES.get(raw)
    return mapped if mapped is not None else parse_dtype_code(canonical_format(raw))


@dataclass(frozen=True, slots=True)
class GemmQuantResolution:
    """Resolved quantization and precision contracts for one pure SSA GEMM node."""

    quant_contract: OpQuantContract
    act_dtype: str
    out_dtype: str
    compute_dtype: str
    weight_format: str
    weight_bytes: float
    scale_bytes: float
    vector_ops: float


def resolve_gemm_quant_contract(
    quant: QuantSpec,
    category: str,
    m: int,
    n: int,
    k: int,
    *,
    weight_count: int = 1,
    weight_rows: int = 0,
    weight_cols: int = 0,
    weight_bytes_override: Slot[float] = EMPTY_SLOT,
    activation_dtype: str = "",
    output_dtype: str = "",
    prequant_dtype: str = "",
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
) -> GemmQuantResolution:
    """Resolve typed quant/epilogue contracts for a GEMM directly for pure SSA lowering."""
    resolved = quant.for_category(category)
    declared_compute = quant_contract.compute_format.text_or("")
    compute, default_act = compute_dtype_for(resolved, category)
    compute_origin = "explicit" if declared_compute else "catalog_default"
    if declared_compute:
        compute = str(declared_compute)
    act = activation_dtype or default_act
    eff_prequant = prequant_dtype or resolved.native_format or ""
    out_dtype = matrix_output_format(
        resolved, category, activation_dtype=act, output_dtype=output_dtype or "", prequant=eff_prequant,
    )
    eff_rows, eff_cols = int(weight_rows or n), int(weight_cols or k)
    weight_bytes = (
        0.0 if not m else weight_bytes_override.value if weight_bytes_override.present
        else packed_weight_bytes(resolved, eff_rows, eff_cols, category, count=max(1, int(weight_count)))
    )
    group, scale_format, scale_shape, scale_bytes = activation_scales(resolved, act, m, k)
    fmt = packed_weight_format(resolved, category)
    unit_total = float(resolved.matrix_bytes(eff_rows, eff_cols, category))
    bytes_per_weight = unit_total / float(eff_rows * eff_cols) if unit_total > 0 else 0.0
    weight_elements = weight_bytes / bytes_per_weight if bytes_per_weight > 0 else 0.0
    abi = precision_abi_for_gemm(
        resolved, category, activation_dtype=act, output_dtype=out_dtype, compute_dtype=compute,
        prequant_dtype=eff_prequant,
        act_group=Slot.of(group if scale_bytes > 0 else 0),
        act_scale_format=Slot.of(scale_format if scale_bytes > 0 else ""),
        act_scale_bytes=Slot.of(scale_bytes),
    )
    contract = replace(
        quant_contract,
        linear_method=Slot.of(abi.linear_method),
        precision_abi_signature=Slot.of(abi.abi_signature),
        weight_block=quant_contract.weight_block if quant_contract.weight_block.present else weight_block_slot(abi),
        weight_format=Slot.of(op_enums.parse_numeric_format(fmt)),
        weight_dtype=Slot.of(_safe_dtype(fmt)),
        activation_format=Slot.of(_safe_dtype(act)),
        input_format=Slot.of(op_enums.parse_numeric_format(act)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype)),
        compute_format=Slot.of(op_enums.parse_numeric_format(compute)),
        compute_format_origin=Slot.of(op_enums.parse_compute_format_origin(compute_origin)),
        packed_weight_bytes=Slot.of(int(weight_bytes)),
        weight_payload_bytes=(
            Slot.of(weight_bytes * resolved.matrix_payload_bytes(eff_rows, eff_cols, category) / unit_total)
            if unit_total > 0 else EMPTY_SLOT
        ),
    )
    if scale_bytes > 0:
        contract = replace(
            contract,
            activation_group_size=Slot.of(group),
            activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_format)),
            activation_scale_shape=Slot.of(scale_shape),
            activation_scale_bytes=Slot.of(scale_bytes),
        )
    groupwise_dequant = (
        fmt in W4A16_WEIGHT_FORMATS and compute not in {"int8", "int4"} and m > 0 and weight_elements > 0
    )
    if fmt not in _HIGH_PRECISION_GEMM_FORMATS:
        dequant_mode = (
            "groupwise_fused" if groupwise_dequant
            else "fused" if fmt in FP4_FORMATS | W4A16_WEIGHT_FORMATS else "none"
        )
        contract = replace(
            contract,
            weight_scale_format=Slot.of(op_enums.parse_scale_format(
                contract.weight_scale_format.text_or(resolved.execution_weight_scale_format()),
            )),
            weight_scale_bytes=Slot.of(
                contract.weight_scale_bytes.value_or(resolved.execution_weight_scale_bytes()),
            ),
            dequant=Slot.of(op_enums.parse_dequantization(dequant_mode)),
        )
    vector_ops = 0.0
    if groupwise_dequant:
        contract = replace(
            contract,
            dequant_ops_per_weight=Slot.of(float(W4A16_DEQUANT_OPS_PER_WEIGHT)),
            dequant_weight_elements=Slot.of(weight_elements),
        )
        vector_ops = float(W4A16_DEQUANT_OPS_PER_WEIGHT * weight_elements)
    if fmt in {"int8", "w8a8"} and act == "int8" and group >= k and out_dtype in _HIGH_PRECISION_GEMM_FORMATS:
        scale_only = resolved.execution_int8_weight_metadata() == "scale_only"
        metadata_columns = 1 if scale_only else 2
        scale_kind: Literal["scale_only", "scale_offset"] = "scale_only" if scale_only else "scale_offset"
        column_width = metadata_columns * resolved.execution_weight_scale_bytes()
        column_metadata = weight_bytes * column_width / (eff_cols + column_width)
        epilogue_ops = int8_dequant_ops_per_output(out_dtype)
        vector_ops = float(epilogue_ops * m * n)
        contract = replace(
            contract,
            int8_weight_metadata=Slot.of(scale_kind),
            matrix_epilogue=Slot.of(MatrixEpilogueContract(scale_bytes, column_metadata, epilogue_ops)),
        )
    if abi.linear_method in {"w8a16", "w4a16"} and weight_count == 1:
        contract = weight_only_contract(contract, abi, n, k)
        weight_bytes = float(contract.packed_weight_bytes.value)
    return GemmQuantResolution(
        quant_contract=contract,
        act_dtype=act,
        out_dtype=out_dtype,
        compute_dtype=compute,
        weight_format=fmt,
        weight_bytes=weight_bytes,
        scale_bytes=scale_bytes,
        vector_ops=vector_ops,
    )


def build_gemm_logical(
    *,
    op_id: str,
    deps: tuple[str, ...],
    stage: int,
    layer: int,
    requests: tuple[str, ...],
    m: int,
    n: int,
    k: int,
    quant: QuantSpec,
    category: str,
    phase: str,
    family: str = "gemm",
    semantic_family: str = "",
    weight_count: int = 1,
    weight_rows: int = 0,
    weight_cols: int = 0,
    weight_bytes_override: Slot[float] = EMPTY_SLOT,
    activation_dtype: str = "",
    output_dtype: str = "",
    prequant_dtype: str = "",
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
    quant_role: op_enums.QuantRole = "linear",
    include_resource_work: bool = False,
) -> LogicalOpNode:
    """Build one complete strongly-typed pure SSA GEMM ``LogicalOpNode``."""
    m, n, k = int(m), int(n), int(k)
    if m < 0 or min(n, k) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{op_id}:{m},{n},{k}")
    resolved = resolve_gemm_quant_contract(
        quant, category, m, n, k,
        weight_count=weight_count, weight_rows=weight_rows, weight_cols=weight_cols,
        weight_bytes_override=weight_bytes_override, activation_dtype=activation_dtype,
        output_dtype=output_dtype, prequant_dtype=prequant_dtype, quant_contract=quant_contract,
    )
    act_code = _safe_dtype(resolved.act_dtype)
    out_code = _safe_dtype(resolved.out_dtype)
    fmt_code = _safe_dtype(resolved.weight_format)
    matrix = execution.matrix.value_or(MatrixExecutionDeclaration())
    if resolved.quant_contract.linear_method == Slot.of("w8a16"):
        matrix = replace(matrix, b_transposed=Slot.of(False))
    exec_contract = replace(
        execution,
        lowering=replace(
            execution.lowering,
            semantic_family=Slot.of(OpFamilyId(semantic_family or family)),
            matrix_groups=Slot.of(max(1, int(weight_count))),
            program_kind=Slot.of("matmul"),
        ),
        matrix=Slot.of(replace(
            matrix,
            matrix_shape=Slot.of((m, n, k)),
            quant_category=(
                matrix.quant_category if matrix.quant_category.present else Slot.of(ResourceKey(category))
            ),
        )),
    )
    if include_resource_work:
        flops = _MATRIX_FLOP_FACTOR * m * n * k
        aic = ((_compute_precision(resolved.compute_dtype), flops),) if flops > 0.0 else ()
        in_bytes = float(m * k) * dtype_bytes(resolved.act_dtype)
        out_bytes = float(m * n) * dtype_bytes(resolved.out_dtype)
        read_bytes = in_bytes + resolved.weight_bytes + resolved.scale_bytes
        exec_contract = _attach_resource_work(
            exec_contract,
            ResourceWorkTerms(
                aic_flops=aic,
                aiv_ops=resolved.vector_ops,
                mte2_aic_bytes=read_bytes,
                mte3_bytes=out_bytes,
                hbm_read_bytes=read_bytes,
                hbm_write_bytes=out_bytes,
            ),
        )
    ctrl = tuple({e.predecessor.value: None for e in ports.control_edges.value_or(())})
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind=_safe_kernel_family(family),
        layer_idx=layer,
        role=_ssa_role(phase),
        logical_inputs=(TensorSpec("x", (m, k), act_code, _logical_bytes((m, k), act_code)),),
        logical_outputs=(TensorSpec("output", (m, n), out_code, _logical_bytes((m, n), out_code)),),
        data_deps=deps,
        control_deps=ctrl,
        quant_role=quant_role,
        semantics=semantics,
        logical_attrs=LogicalOpAttributes(
            matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k)),
            weight_dtype=Slot.of(fmt_code),
        ),
        ports=ports,
        quant=resolved.quant_contract,
        sharding=sharding,
        execution=exec_contract,
        provenance=provenance,
        stage=stage,
        requests=requests,
    )


def _compute_precision(raw: str) -> ComputePrecision:
    if (prec := _COMPUTE_PRECISIONS.get(raw.strip().lower())) is None:
        raise ModelingError(f"unsupported_compute_precision:{raw}")
    return prec


def _logical_bytes(shape: tuple[int, ...], dtype: DTypeCode) -> int:
    return round(math.prod(shape) * dtype_bytes(dtype.value)) if shape else 0


def _node_outputs(
    shape: tuple[int, ...], dtype: DTypeCode, ports: OpPortContract, returns: tuple[str, ...],
) -> tuple[TensorSpec, ...]:
    specs: list[TensorSpec] = []
    seen: set[str] = set()
    if ports.tensor_outputs:
        for g in ports.tensor_outputs:
            if g.port.value not in seen:
                dt, sh = g.dtype.value_or(dtype), g.shape.value_or(shape)
                specs.append(TensorSpec(g.port.value, sh, dt, g.storage_bytes.value_or(_logical_bytes(sh, dt))))
                seen.add(g.port.value)
    else:
        primary = ports.primary_output.value.value if ports.primary_output.present else "output"
        specs.append(TensorSpec(primary, shape, dtype, _logical_bytes(shape, dtype)))
        seen.add(primary)
    for ret in returns:
        if ret not in seen:
            specs.append(TensorSpec(ret, shape, dtype, _logical_bytes(shape, dtype)))
            seen.add(ret)
    return tuple(specs)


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


def _vector_work_bytes(
    elements: int, ops_per_element: float, dtype: str, read_write: float,
    hbm_ov: Slot[float], read_ov: Slot[float], write_ov: Slot[float], vops_ov: Slot[float],
) -> tuple[float, float, float, float]:
    bytes_per, rw = float(dtype_bytes(dtype)), max(0.0, float(read_write))
    vops = vops_ov.value if vops_ov.present else float(elements) * float(ops_per_element)
    default_rw = float(elements) * bytes_per
    if read_ov.present and write_ov.present:
        rb, wb = read_ov.value, write_ov.value
        hbm = hbm_ov.value if hbm_ov.present else rb + wb
        if hbm_ov.present:
            if (tot := rb + wb) > 0.0 and tot != hbm:
                rb *= hbm / tot
                wb = hbm - rb
            elif tot == 0.0 and hbm > 0.0:
                rb, wb = hbm, 0.0
    elif read_ov.present:
        rb = read_ov.value
        hbm, wb = (max(rb, hbm_ov.value), max(rb, hbm_ov.value) - rb) if hbm_ov.present else (rb + default_rw, default_rw)
    elif write_ov.present:
        wb = write_ov.value
        hbm, rb = (max(wb, hbm_ov.value), max(wb, hbm_ov.value) - wb) if hbm_ov.present else (default_rw + wb, default_rw)
    else:
        hbm = hbm_ov.value if hbm_ov.present else float(elements) * rw * bytes_per
        if hbm <= 0.0:
            rb, wb = 0.0, 0.0
        elif rw <= 1.0:
            rb, wb = hbm, 0.0
        elif rw < 2.0:
            rb, wb = hbm / rw, hbm - hbm / rw
        else:
            wb, rb = hbm / rw, hbm - hbm / rw
    return vops, hbm, rb, wb


_EMPTY_RESOURCE_WORK = ResourceWorkTerms()


def _attach_resource_work(execution: OpExecutionContract, terms: ResourceWorkTerms) -> OpExecutionContract:
    if terms == _EMPTY_RESOURCE_WORK:
        return execution
    if execution.lowering.resource_work.present:
        c = execution.lowering.resource_work.value
        terms = replace(
            c, aic_flops=terms.aic_flops or c.aic_flops, aiv_ops=c.aiv_ops + terms.aiv_ops,
            mte2_aiv_bytes=c.mte2_aiv_bytes + terms.mte2_aiv_bytes, mte3_bytes=c.mte3_bytes + terms.mte3_bytes,
            hbm_read_bytes=c.hbm_read_bytes + terms.hbm_read_bytes, hbm_write_bytes=c.hbm_write_bytes + terms.hbm_write_bytes,
            hccl_bytes=c.hccl_bytes + terms.hccl_bytes,
        )
    return replace(execution, lowering=replace(execution.lowering, resource_work=Slot.of(terms)))


def _declared_execution(
    declarations: Iterable[tuple[str, StackValue]], execution: OpExecutionContract,
) -> OpExecutionContract:
    """Decode the execution options still supplied by recurrent builder callers."""
    fields = dict(declarations)
    if not fields:
        return execution
    lowering, pointwise, recurrent = execution.lowering, execution.pointwise, execution.recurrent
    if isinstance(native_kind := fields.get("native_kind"), str) and native_kind:
        lowering = replace(lowering, native_kind=Slot.of(SymbolName(native_kind)))
    if isinstance(invocation := fields.get("invocation_class"), str):
        lowering = replace(lowering, invocation_class=Slot.of(op_enums.parse_invocation_class(invocation)))
    if isinstance(norm := fields.get("norm_kind"), str):
        pointwise = replace(pointwise, norm_type=Slot.of(op_enums.parse_norm_kind(norm)))
    if type(width := fields.get("norm_group_width")) is int:
        pointwise = replace(pointwise, reduction_width=Slot.of(width))
    norm_weight = fields.get("norm_has_weight")
    norm_bias = fields.get("norm_has_bias")
    gate = fields.get("gate_present")
    pointwise = replace(
        pointwise,
        norm_has_weight=Slot.of(norm_weight) if isinstance(norm_weight, bool) else pointwise.norm_has_weight,
        norm_has_bias=Slot.of(norm_bias) if isinstance(norm_bias, bool) else pointwise.norm_has_bias,
        gate_present=Slot.of(gate) if isinstance(gate, bool) else pointwise.gate_present,
    )
    if isinstance(kind := fields.get("recurrent_attention_kind"), str):
        recurrent = replace(recurrent, recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)))
    if isinstance(interleaved := fields.get("interleaved_qkvzba"), bool):
        kernels = replace(execution.kernels.value_or(KernelExecutionDeclarations()), interleaved_qkvzba=Slot.of(interleaved))
        execution = replace(execution, kernels=Slot.of(kernels))
    return replace(execution, lowering=lowering, pointwise=pointwise, recurrent=recurrent)


class BuilderCoordinates(TypedDict):
    stage: int
    layer: int
    requests: tuple[str, ...]
    phase: str


class _MatrixOptions(TypedDict, total=False):
    family: str
    semantic_family: str
    weight_count: int
    weight_rows: int
    weight_cols: int
    weight_bytes_override: Slot[float]
    semantic_shape: Slot[tuple[int, ...]]
    execution: OpExecutionContract
    ports: OpPortContract
    quant_contract: OpQuantContract
    sharding: OpShardingContract
    provenance: OpaqueProvenance
    activation_dtype: str
    output_dtype: str
    prequant_dtype: str
    notes: tuple[str, ...]


class _VectorOptions(TypedDict, total=False):
    dtype: str
    family: str
    semantic_family: str
    read_write: float
    shape: Slot[tuple[int, ...]]
    execution: OpExecutionContract
    ports: OpPortContract
    quant_contract: OpQuantContract
    sharding: OpShardingContract
    provenance: OpaqueProvenance
    hbm_bytes_override: Slot[float]
    read_bytes_override: Slot[float]
    write_bytes_override: Slot[float]
    vector_ops_override: Slot[float]
    returns: tuple[str, ...]
    notes: tuple[str, ...]


class _CommunicateOptions(TypedDict, total=False):
    dtype: str | None
    shape: Iterable[int] | None
    sharding: OpShardingContract
    execution: OpExecutionContract
    pcp_peer_rows: int | None
    source_stage: int | None
    destination_stage: int | None
    comm_group_size: int | None
    local_tp_width: int | None
    local_tp_stride: int | None
    steps: int | None
    gdn_key_head_replication: int | None
    source: str


class _WorkOptions(TypedDict, total=False):
    flops: float
    matrix_flops: Iterable[tuple[str, float]]
    vector: float
    read: float
    write: float
    hbm_read: float | None
    family: str
    dtype: str | None
    metadata: Iterable[tuple[str, StackValue]]
    ports: OpPortContract
    quant: OpQuantContract
    sharding: OpShardingContract
    execution: OpExecutionContract
    provenance: OpaqueProvenance
    returns: tuple[str, ...]


class LogicalBuilder:
    """Pure SSA ``LogicalOpNode`` builder (satisfies ``LogicalCacheProducer``)."""

    l2_bytes: int

    def __init__(
        self, prefix: str, plan: LayerPlan, stage: int,
        views: Iterable[RequestView], model: ModelSpec, mode: str,
    ) -> None:
        self.prefix, self.plan, self.model = prefix, plan, model
        self.common: BuilderCoordinates = {
            "stage": stage, "layer": plan.index,
            "requests": tuple(v.request_id for v in views), "phase": mode,
        }
        self.nodes: list[LogicalOpNode] = []

    @cached_property
    def quant(self) -> QuantSpec:
        # Vector-only callback builders have no model matrix representation.
        # Resolve per-layer projection precision only when a matrix needs it.
        return projection_quant(require_model_quant(self.model), self.plan)

    def add_logical(self, node: LogicalOpNode, /) -> str:
        self.nodes.append(node)
        return node.op_id

    def extend_logical(self, nodes: Iterable[LogicalOpNode]) -> tuple[str, ...]:
        added = tuple(nodes)
        self.nodes.extend(added)
        return tuple(node.op_id for node in added)

    def _make_node(
        self, name: str, deps: Iterable[str], family: str, shape: tuple[int, ...], dtype: str, *,
        quant_role: op_enums.QuantRole | None = None, ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
        quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT, sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
        provenance: OpaqueProvenance = EMPTY_PROVENANCE, returns: tuple[str, ...] = (),
    ) -> LogicalOpNode:
        dt, kind = _safe_dtype(dtype), _safe_kernel_family(family)
        ctrl = tuple({e.predecessor.value: None for e in ports.control_edges.value_or(())})
        return LogicalOpNode(
            op_id=self.prefix + "." + name, semantic_kind=kind, layer_idx=self.common["layer"],
            role=_ssa_role(self.common["phase"]), logical_inputs=(),
            logical_outputs=_node_outputs(shape, dt, ports, returns), data_deps=tuple(deps), control_deps=ctrl,
            quant_role=kind if quant_role is None else quant_role, ports=ports, quant=quant,
            sharding=sharding, execution=execution, provenance=provenance,
            stage=self.common["stage"], requests=self.common["requests"],
        )

    def matrix_logical(
        self, name: str, deps: Iterable[str], m: int, n: int, k: int,
        category: str = "mla", *, metadata: StackPairs = (),
        family: str = "gemm", semantic_family: str = "", semantic_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
        weight_count: int = 1,
        weight_rows: int = 0, weight_cols: int = 0, weight_bytes_override: Slot[float] = EMPTY_SLOT,
        activation_dtype: str = "", output_dtype: str = "", prequant_dtype: str = "",
        ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
        quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
        provenance: OpaqueProvenance = EMPTY_PROVENANCE,
        notes: tuple[str, ...] = (),
    ) -> LogicalOpNode:
        """Build one pure SSA matrix ``LogicalOpNode`` directly."""
        del semantic_shape, notes
        return build_gemm_logical(
            op_id=self.prefix + "." + name,
            deps=tuple(deps),
            stage=self.common["stage"],
            layer=self.common["layer"],
            requests=self.common["requests"],
            m=m,
            n=n,
            k=k,
            quant=self.quant,
            category=category,
            phase=self.common["phase"],
            family=family,
            semantic_family=semantic_family,
            weight_count=weight_count,
            weight_rows=weight_rows,
            weight_cols=weight_cols,
            weight_bytes_override=weight_bytes_override,
            activation_dtype=activation_dtype,
            output_dtype=output_dtype,
            prequant_dtype=prequant_dtype,
            ports=ports,
            quant_contract=quant_contract,
            sharding=sharding,
            execution=_declared_execution(metadata, execution),
            provenance=provenance,
            quant_role=_safe_kernel_family(family),
            include_resource_work=True,
        )

    def vector_logical(
        self, name: str, deps: Iterable[str], elements: int, operations: float, *,
        metadata: StackPairs = (), dtype: str | None = None, family: str = "elementwise",
        semantic_family: str = "", read_write: float = 2.0, shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
        ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT, provenance: OpaqueProvenance = EMPTY_PROVENANCE,
        hbm_bytes_override: Slot[float] = EMPTY_SLOT, read_bytes_override: Slot[float] = EMPTY_SLOT,
        write_bytes_override: Slot[float] = EMPTY_SLOT, vector_ops_override: Slot[float] = EMPTY_SLOT,
        returns: tuple[str, ...] = (), notes: tuple[str, ...] = (),
    ) -> LogicalOpNode:
        """Build one pure SSA vector ``LogicalOpNode`` directly."""
        del notes
        elems, eff_dtype = max(0, int(elements)), (self.model.activation_dtype if dtype is None else dtype)
        vops, _hbm, rb, wb = _vector_work_bytes(
            elems, operations, eff_dtype, read_write,
            hbm_bytes_override, read_bytes_override, write_bytes_override, vector_ops_override,
        )
        resolved_shape = shape.value_or((elems,)) or (elems,)
        quant = replace(
            quant_contract,
            input_format=Slot.of(op_enums.parse_numeric_format(quant_contract.input_format.text_or(eff_dtype))),
            output_format=Slot.of(op_enums.parse_numeric_format(quant_contract.output_format.text_or(eff_dtype))),
        )
        base_exec = _declared_execution(metadata, execution)
        eff_exec = _attach_resource_work(
            replace(
                base_exec,
                lowering=replace(base_exec.lowering, semantic_family=Slot.of(OpFamilyId(semantic_family or family))),
            ),
            ResourceWorkTerms(aiv_ops=vops, mte2_aiv_bytes=rb, mte3_bytes=wb, hbm_read_bytes=rb, hbm_write_bytes=wb),
        )
        return self._make_node(
            name, deps, family, resolved_shape, eff_dtype, quant_role="vector",
            ports=ports, quant=quant, sharding=sharding, execution=eff_exec,
            provenance=provenance, returns=tuple(returns),
        )

    def parameter_view_logical(self, name: str, shape: tuple[int, ...], dtype: str) -> LogicalOpNode:
        """Reference an already resident parameter as a pure SSA view node."""
        return self.work_logical(name, (), shape, family="view", dtype=dtype, ports=OpPortContract(
            primary_output=Slot.of(PortName(name)), materialization=Slot.of("view"),
            source_input=Slot.of(PortName("model_parameter")),
        ))

    def tensor_view_logical(self, name: str, value: TensorValue) -> LogicalOpNode:
        """Publish the shape and strides of a slice as a pure SSA view node."""
        layout = value.layout
        geometry = TensorGeometry(
            PortName("output"), dtype=Slot.of(value.dtype), shape=Slot.of(layout.shape),
            producer=Slot.of(NodeId(value.producer)),
            producer_port=Slot.of(PortName(str(value.output or "output"))),
            layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(layout.shape), strides=layout.strides,
                offset=layout.offset, storage_shape=Slot.of(layout.storage_shape),
            )),
        )
        return self.work_logical(name, (value.producer,), layout.shape, family="view", dtype=value.dtype.value, ports=OpPortContract(
            tensor_outputs=(geometry,), alias_of=Slot.of(NodeId(value.producer)),
            materialized=Slot.of(False), materialization=Slot.of("view"),
        ))

    def store_logical(
        self, name: str, deps: Iterable[str], rows: int, row_bytes: float, dtype: str, *, cache_kind: op_enums.CacheKind,
    ) -> LogicalOpNode:
        """Build one pure SSA ``cache_store`` ``LogicalOpNode``."""
        eff_rows = max(0, int(rows))
        shape, rw = (max(1, eff_rows), max(1, int(row_bytes))), float(eff_rows) * float(row_bytes)
        execution = _attach_resource_work(
            replace(
                EMPTY_OP_EXECUTION_CONTRACT,
                attention=replace(
                    EMPTY_OP_EXECUTION_CONTRACT.attention, cache_kind=Slot.of(cache_kind), cache_visible=Slot.of(True),
                ),
                memory=replace(
                    EMPTY_OP_EXECUTION_CONTRACT.memory,
                    memory_accesses=(MemoryAccessDeclaration(cache_kind, "write", rw, residency=Slot.of("cache")),),
                ),
            ),
            ResourceWorkTerms(mte2_aiv_bytes=rw, mte3_bytes=rw, hbm_read_bytes=rw, hbm_write_bytes=rw),
        )
        return self._make_node(name, deps, "cache_store", shape, dtype, quant_role="cache_store", execution=execution)

    def communicate_logical(
        self, name: str, deps: Iterable[str], volume: float, family: str,
        axis: str = "tp", *, dtype: str | None = None, shape: Iterable[int] | None = None,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
        pcp_peer_rows: int | None = None, source_stage: int | None = None,
        destination_stage: int | None = None, comm_group_size: int | None = None,
        local_tp_width: int | None = None, local_tp_stride: int | None = None,
        steps: int | None = None, gdn_key_head_replication: int | None = None, source: str = "",
    ) -> LogicalOpNode:
        """Build one pure SSA collective ``LogicalOpNode``."""
        eff_sharding = _normalize_comm_sharding(family, replace(
            sharding, group_axis=Slot.of(AxisName(axis)),
            pcp_peer_rows=_int_slot(pcp_peer_rows, sharding.pcp_peer_rows),
            source_stage=_int_slot(source_stage, sharding.source_stage),
            destination_stage=_int_slot(destination_stage, sharding.destination_stage),
            comm_group_size=_int_slot(comm_group_size, sharding.comm_group_size),
            local_tp_width=_int_slot(
                local_tp_width if local_tp_width is not None else gdn_key_head_replication, sharding.local_tp_width,
            ),
            local_tp_stride=_int_slot(local_tp_stride, sharding.local_tp_stride),
            steps=_int_slot(steps, sharding.steps),
        ))
        eff_exec = (
            replace(execution, lowering=replace(execution.lowering, source=Slot.of(DeclarationSource(name=name, path=source))))
            if source else execution
        )
        eff_exec = _attach_resource_work(eff_exec, ResourceWorkTerms(hccl_bytes=float(max(0.0, volume))))
        eff_shape = tuple(shape) if shape is not None else (ceil(volume),)
        eff_dtype = str(self.model.activation_dtype if dtype is None else dtype)
        return self._make_node(name, deps, family, eff_shape, eff_dtype, sharding=eff_sharding, execution=eff_exec)

    def work_logical(
        self, name: str, deps: Iterable[str], shape: tuple[int, ...], *,
        flops: float = 0.0, matrix_flops: Iterable[tuple[str, float]] = (), vector: float = 0.0,
        read: float = 0.0, write: float = 0.0, hbm_read: float | None = None,
        family: str = "attention", dtype: str | None = None, metadata: Iterable[tuple[str, StackValue]] = (),
        ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
        sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
        provenance: OpaqueProvenance = EMPTY_PROVENANCE, returns: tuple[str, ...] = (),
    ) -> LogicalOpNode:
        """Build one pure SSA ``LogicalOpNode`` carrying typed work terms."""
        hbm = read if hbm_read is None else hbm_read
        eff_dtype = dtype or self.model.compute_dtype
        mflops = tuple((_compute_precision(d), float(a)) for d, a in matrix_flops) or (
            ((_compute_precision(eff_dtype), float(flops)),) if flops > 0 else ()
        )
        decl_exec = _attach_resource_work(
            _declared_execution(metadata, execution),
            ResourceWorkTerms(
                aic_flops=mflops, aiv_ops=float(vector), mte2_aiv_bytes=float(read),
                mte3_bytes=float(write), hbm_read_bytes=float(hbm), hbm_write_bytes=float(write),
            ),
        )
        return self._make_node(
            name, deps, family, shape, eff_dtype, ports=ports, quant=quant,
            sharding=sharding, execution=decl_exec, provenance=provenance, returns=returns,
        )


    def emit_matrix(
        self, name: str, deps: Iterable[str], m: int, n: int, k: int,
        category: str = "mla", *, metadata: StackPairs = (), **kwargs: Unpack[_MatrixOptions],
    ) -> str:
        return self.add_logical(self.matrix_logical(name, deps, m, n, k, category, metadata=metadata, **kwargs))

    def emit_vector(
        self, name: str, deps: Iterable[str], elements: int, operations: float,
        *, metadata: StackPairs = (), **kwargs: Unpack[_VectorOptions],
    ) -> str:
        return self.add_logical(self.vector_logical(name, deps, elements, operations, metadata=metadata, **kwargs))

    def emit_parameter_view(self, name: str, shape: tuple[int, ...], dtype: str) -> str:
        return self.add_logical(self.parameter_view_logical(name, shape, dtype))

    def emit_tensor_view(self, name: str, value: TensorValue) -> str:
        return self.add_logical(self.tensor_view_logical(name, value))

    def emit_store(
        self, name: str, deps: Iterable[str], rows: int, row_bytes: float, dtype: str,
        *, cache_kind: op_enums.CacheKind,
    ) -> str:
        return self.add_logical(self.store_logical(name, deps, rows, row_bytes, dtype, cache_kind=cache_kind))

    def emit_communicate(
        self, name: str, deps: Iterable[str], volume: float, family: str,
        axis: str = "tp", **kwargs: Unpack[_CommunicateOptions],
    ) -> str:
        return self.add_logical(self.communicate_logical(name, deps, volume, family, axis=axis, **kwargs))

    def emit_work(
        self, name: str, deps: Iterable[str], shape: tuple[int, ...], **kwargs: Unpack[_WorkOptions],
    ) -> str:
        return self.add_logical(self.work_logical(name, deps, shape, **kwargs))


Builder = LogicalBuilder
