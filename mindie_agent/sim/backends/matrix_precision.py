# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware-aware execution precision for generic packed matrix work.

[Role] Resolve eligible packed-FP4 matrix ops onto executing dies' native FP4/FP8
  Cube supply (keeping W4A16 on ``bf16``) and validate native compute peaks.
[Invariants] ``policy="declared"`` and explicit declarations keep declared compute
  identity; resolution requires finite positive native peaks on every die; aliases
  are never admitted as native operands.
[Timeouts & Locks] Pure record transformation; no I/O, device contexts or locks.
[Side-Effect Policy] Returns a replacement ``LogicalOpNode``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import LinearSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format, native_compute_peak_items
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Device

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_OPS_NN_REV = "238f76a06d0cfc5ee90071e2c08310e2b517c3a6"
SOURCES: tuple[SourceRef, ...] = (SourceRef(
    "cann/ops-nn", _OPS_NN_REV,
    "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.cpp",
    "36d2ce67bcf638ae37dbebd3c6a08e86a797661aa2b1446a8804e17d0cf0abdb",
),)

PACKED_FP4_FORMATS = frozenset({"mxfp4", "fp4", "fp4_e2m1"})
FP4_ACTIVATION_FORMATS = frozenset({"fp4", "fp4_e2m1", "mxfp4"})
FP8_ACTIVATION_FORMATS = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8"})
NATIVE_LOW_PRECISION_FORMATS = frozenset({"fp4_e2m1", "mxfp4", "hifloat8", "mxfp8"})
MXFP4_SCALE_FORMATS = frozenset({"e8m0", "fp8_e8m0", "ue8m0"})
MXFP4_PACKED_SCALE_TAGS = frozenset({"pack2", "2", "pair", "paired"})
MXFP4_SCALE_GROUP_SIZE = 32
MXFP4_SCALE_PACK_WIDTH = 2
MXFP4_PACKED_SCALE_RANK = 3
E4M3_ACTIVATIONS = frozenset({"fp8", "fp8_e4m3", "mxfp8"})
E5M2_ACTIVATIONS = frozenset({"fp8_e5m2"})
CATALOG_DEFAULT = "catalog_default"
ORIGIN_RESOLVED_FP8 = "resolved_generic_fp8"
ORIGIN_RESOLVED_FP4 = "resolved_native_fp4"
RESOLVED_ORIGINS = frozenset({ORIGIN_RESOLVED_FP8, ORIGIN_RESOLVED_FP4})
EXPLICIT_ORIGINS = frozenset({"explicit", "source", "typed", "calibrated"})
REASON_UNAVAILABLE = "fp8_unavailable"
REASON_FP4_UNAVAILABLE = "fp4_unavailable"
REASON_SOURCE = "explicit_compute_identity"
REASON_GENERIC_FP8 = "generic_fp8_dequant"
REASON_NATIVE_FP4 = "native_fp4_mmad"
_COMPUTE_PRECISIONS: Mapping[str, ComputePrecision] = MappingProxyType({
    "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16",
    "fp32": "fp32", "float32": "fp32", "hf32": "hf32", "int8": "int8", "int4": "int4",
    "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "fp8_e5m2": "fp8_e5m2",
    "hifloat8": "hifloat8", "mxfp8": "mxfp8", "mxfp4": "mxfp4", "fp4": "fp4_e2m1", "fp4_e2m1": "fp4_e2m1",
})


@dataclass(frozen=True, slots=True)
class _PrecisionDeclaration:
    weight_format: str
    activation_format: str
    origin: str
    reason: str
    declared_format: str
    compute_format: str
    execution_format: str
    source_backed: bool
    weight_scale: str
    activation_scale: str

    @classmethod
    def from_node(cls, node: LogicalOpNode) -> _PrecisionDeclaration:
        q, lw = node.quant, node.execution.lowering
        lin = node.semantics.value if node.semantics.present and isinstance(node.semantics.value, LinearSemantics) else None
        src = (lw.native_call.present or lw.native_kind.present or lw.kernel.present
               or lw.native_implementation.present or bool(lw.implementation.value_or("")))
        return cls(
            q.weight_format.text_or("") or (q.weight_dtype.value.value if q.weight_dtype.present else lin.weight_quant.storage_dtype.value if lin is not None else ""),
            q.activation_format.value.value if q.activation_format.present else (q.input_format.text_or("") or (lin.act_quant.storage_dtype.value if lin is not None else "")),
            q.compute_format_origin.text_or(""), q.precision_resolution_reason.text_or(""),
            q.declared_compute_format.text_or(""), q.compute_format.text_or(""), q.execution_compute_format.text_or(""), src,
            q.weight_scale_format.text_or("") or q.scale_format.text_or("") or (lin.weight_quant.scale_dtype.value.value if lin is not None and lin.weight_quant.scale_dtype.present else ""),
            q.activation_scale_format.text_or("") or (lin.act_quant.scale_dtype.value.value if lin is not None and lin.act_quant.scale_dtype.present else ""),
        )


def _node_matrix_work(node: LogicalOpNode) -> tuple[tuple[str, float], ...]:
    rw = node.execution.lowering.resource_work
    return tuple((str(dt), float(fl)) for dt, fl in rw.value.aic_flops) if rw.present else ()


def _node_compute_dtype(node: LogicalOpNode) -> str:
    q = node.quant
    return (q.execution_compute_format.text_or("") or q.compute_format.text_or("")
            or (q.compute_dtype.value.value if q.compute_dtype.present else "")
            or (node.logical_outputs[0].dtype.value if node.logical_outputs else "")
            or (node.logical_inputs[0].dtype.value if node.logical_inputs else ""))


def _validate_native_call_precision(node: LogicalOpNode, devices: Sequence[Device]) -> None:
    if not devices or not node.execution.lowering.native_call.present:
        return
    typed_dtype = node.quant.compute_dtype.value.value if node.quant.compute_dtype.present else ""
    op_dtype, work = _node_compute_dtype(node).strip().lower(), _node_matrix_work(node)
    total_flops = sum(amount for _, amount in work if amount > 0.0)
    explicit = tuple(dt.strip().lower() for dt, amount in work if dt and amount > 0.0)
    candidates = explicit if explicit and (not typed_dtype or typed_dtype == op_dtype) else (typed_dtype,) if typed_dtype else (op_dtype,)
    for declared in candidates:
        if declared and (total_flops or declared in (NATIVE_LOW_PRECISION_FORMATS | PACKED_FP4_FORMATS)) and not _all_dies_support(devices, declared):
            raise ModelingError(f"matrix_native_call_precision_unsupported:{declared}")


def _is_native_mxfp4_eligible(node: LogicalOpNode, decl: _PrecisionDeclaration) -> bool:
    if decl.weight_scale.strip().lower() not in MXFP4_SCALE_FORMATS or decl.activation_scale.strip().lower() not in MXFP4_SCALE_FORMATS:
        return False
    lin = node.semantics.value if node.semantics.present and isinstance(node.semantics.value, LinearSemantics) else None
    w_block = node.quant.weight_block.value_or((lin.weight_quant.group_size.value,) if lin is not None and lin.weight_quant.group_size.present else ())
    act_group = node.quant.activation_group_size.value_or(lin.act_quant.group_size.value if lin is not None and lin.act_quant.group_size.present else 0)
    if (w_block and w_block[-1] != MXFP4_SCALE_GROUP_SIZE) or act_group != MXFP4_SCALE_GROUP_SIZE:
        return False
    mat = node.execution.matrix
    if mat.present and mat.value.activation_scale_pack.present and mat.value.activation_scale_pack.value.strip().lower() in MXFP4_PACKED_SCALE_TAGS:
        return True
    act_shape = node.quant.activation_scale_shape.value_or(())
    return len(act_shape) == MXFP4_PACKED_SCALE_RANK and act_shape[-1] == MXFP4_SCALE_PACK_WIDTH


def _native_peak_checked(device: Device, dtype: str) -> float:
    if dtype in dict(device.compute_peak_aliases):
        raise ModelingError(f"matrix_precision_not_native:{dtype}")
    peak = float(device.peak(dtype))
    if not math.isfinite(peak) or peak <= 0:
        raise ModelingError(f"matrix_precision_peak_unusable:{dtype}")
    return peak


_ACTIVATION_CANDIDATES: tuple[tuple[frozenset[str], tuple[ComputePrecision, ...]], ...] = (
    (FP4_ACTIVATION_FORMATS, ("mxfp4", "fp4_e2m1")), (E4M3_ACTIVATIONS, ("fp8_e4m3",)), (E5M2_ACTIVATIONS, ("fp8_e5m2",)),
)


def _supported_precision(devices: Sequence[Device], activation: str) -> Slot[ComputePrecision]:
    for forms, cands in _ACTIVATION_CANDIDATES:
        if activation in forms:
            return next((Slot.of(dt) for dt in cands if _all_dies_support(devices, dt)), EMPTY_SLOT)
    return EMPTY_SLOT


def _supports_native_peak(device: Device, dtype: str) -> bool:
    name, aliases = canonical_format(dtype), dict(device.compute_peak_aliases)
    if any(canonical_format(a) == name for a in aliases) or (device.compute_arch.has_native_modes() and not device.compute_arch.native_modes_for("matrix", name)):
        return False
    peaks = dict(native_compute_peak_items(device.compute_peaks, aliases))
    peak = peaks.get(name) if name in peaks else (peaks.get("fp8") if name in {"fp8_e4m3", "fp8_e5m2"} else None)
    return peak is not None and math.isfinite(peak) and peak > 0


def _all_dies_support(devices: Sequence[Device], dtype: str) -> bool:
    return bool(devices and dtype) and all(_supports_native_peak(device, dtype) for device in devices)


def _with_node_precision(
    node: LogicalOpNode, *, target: ComputePrecision, declared_format: str,
    origin: str, reason: str, execution_target: Slot[op_enums.NumericFormat],
) -> LogicalOpNode:
    quant = replace(
        node.quant,
        declared_compute_format=Slot.of(op_enums.parse_numeric_format(declared_format)) if declared_format else node.quant.declared_compute_format,
        execution_compute_format=execution_target, compute_format=Slot.of(op_enums.parse_numeric_format(target)),
        compute_dtype=Slot.of(DTypeCode(target)) if node.quant.compute_dtype.present or execution_target.present else node.quant.compute_dtype,
        compute_format_origin=Slot.of(op_enums.parse_compute_format_origin(origin)) if origin else node.quant.compute_format_origin,
        precision_resolution_reason=Slot.of(op_enums.parse_precision_resolution_reason(reason)),
    )
    lw = node.execution.lowering
    if lw.resource_work.present and lw.resource_work.value.total_aic_flops > 0.0:
        rw = replace(lw.resource_work.value, aic_flops=((target, lw.resource_work.value.total_aic_flops),))
        return replace(node, quant=quant, execution=replace(node.execution, lowering=replace(lw, resource_work=Slot.of(rw))))
    return replace(node, quant=quant)


def _fallback_bf16_with_reason(
    node: LogicalOpNode, decl: _PrecisionDeclaration, devices: Sequence[Device], reason: str, *, force: bool = False,
) -> LogicalOpNode:
    origin, cur_dtype = decl.origin, _node_compute_dtype(node)
    if ((origin in ("", CATALOG_DEFAULT) or origin in RESOLVED_ORIGINS)
            and cur_dtype in (PACKED_FP4_FORMATS | FP8_ACTIVATION_FORMATS)
            and (force or not _all_dies_support(devices, cur_dtype)) and _all_dies_support(devices, "bf16")):
        return _with_node_precision(
            node, target="bf16", declared_format="", origin=CATALOG_DEFAULT if origin in RESOLVED_ORIGINS else "",
            reason=reason, execution_target=EMPTY_SLOT,
        )
    return node if decl.reason == reason else replace(
        node, quant=replace(node.quant, precision_resolution_reason=Slot.of(op_enums.parse_precision_resolution_reason(reason))),
    )


def resolve_matrix_precision(
    node: LogicalOpNode, *, devices: Sequence[Device], policy: str, source_bound: bool = False,
) -> LogicalOpNode:
    """Resolve one operator's execution compute identity."""
    if policy == "declared":
        return node
    if policy != "auto":
        raise ModelingError(f"matrix_compute_policy_unsupported:{policy}")
    decl = _PrecisionDeclaration.from_node(node)
    _validate_native_call_precision(node, devices)
    activation = decl.activation_format.strip().lower()
    is_fp4_act, is_fp8_act = activation in FP4_ACTIVATION_FORMATS, activation in FP8_ACTIVATION_FORMATS
    if decl.weight_format.strip().lower() not in PACKED_FP4_FORMATS or not (is_fp4_act or is_fp8_act):
        return node
    work, cur_dtype = _node_matrix_work(node), _node_compute_dtype(node)
    cur_norm = _COMPUTE_PRECISIONS.get(cur_dtype) or cur_dtype
    explicit = bool(node.source_boundary or (work and (len(work) > 1 or work[0][0] != cur_norm))
                    or decl.origin in EXPLICIT_ORIGINS or decl.source_backed or source_bound)
    if decl.origin not in RESOLVED_ORIGINS and explicit:
        return node if decl.reason == REASON_SOURCE else replace(
            node, quant=replace(node.quant, precision_resolution_reason=Slot.of(op_enums.parse_precision_resolution_reason(REASON_SOURCE))),
        )
    if is_fp4_act and not _is_native_mxfp4_eligible(node, decl):
        return _fallback_bf16_with_reason(node, decl, devices, REASON_FP4_UNAVAILABLE, force=True)
    native_precision = _supported_precision(devices, activation)
    if not native_precision.present:
        return _fallback_bf16_with_reason(node, decl, devices, REASON_FP4_UNAVAILABLE if is_fp4_act else REASON_UNAVAILABLE)
    target, total_flops = native_precision.value, sum(amount for _, amount in work if amount > 0.0)
    if cur_dtype == target and decl.execution_format == target and work == (((target, total_flops),) if total_flops > 0.0 else work):
        return node
    return _with_node_precision(
        node, target=target, declared_format=decl.declared_format or decl.compute_format or cur_dtype,
        origin=ORIGIN_RESOLVED_FP4 if is_fp4_act else ORIGIN_RESOLVED_FP8,
        reason=REASON_NATIVE_FP4 if is_fp4_act else REASON_GENERIC_FP8,
        execution_target=Slot.of(op_enums.parse_numeric_format(target)),
    )


def _physical_peak_dtypes(op: PhysicalKernelOp, aliases: Mapping[str, str]) -> list[str]:
    dtypes: list[str] = []
    if isinstance(op.spec, MatrixKernelSpec):
        dtypes.extend(dt for dt in (op.spec.compute_dtype.value, op.spec.dtype_a.value) if dt)
    dtypes.extend(d.value for d in op.fused_expert_compute_dtypes if d and d.value)
    if not dtypes and op.outputs:
        dtypes.append(op.outputs[0].dtype.value)
    if bad := next((dt for dt in dtypes if dt in aliases), ""):
        raise ModelingError(f"matrix_precision_not_native:{bad}")
    return dtypes


def _declared_peak_dtypes(
    op_dtype: str, work: tuple[tuple[str, float], ...], exec_fmt: str, has_flops: bool, aliases: Mapping[str, str], base_peaks: Mapping[str, float],
) -> list[str]:
    if op_dtype and op_dtype in aliases:
        raise ModelingError(f"matrix_precision_not_native:{op_dtype}")
    explicit = [str(dt) for dt, amt in work if dt and float(amt or 0.0) > 0.0]
    dtypes = [op_dtype] if op_dtype and (op_dtype in base_peaks or exec_fmt == op_dtype or (has_flops and not explicit)) else []
    return [*dtypes, *(str(dt) for dt, _ in work if dt)]


def _logical_peak_dtypes(op: LogicalOpNode, aliases: Mapping[str, str], base_peaks: Mapping[str, float]) -> list[str]:
    work = _node_matrix_work(op)
    return _declared_peak_dtypes(_node_compute_dtype(op), work, op.quant.execution_compute_format.text_or(""), bool(work), aliases, base_peaks)


def execution_compute_peaks(
    op: LogicalOpNode | PhysicalKernelOp, *, devices: Sequence[Device], base_peaks: Mapping[str, float],
) -> dict[str, float]:
    """Return every peak the bound context needs, validated on all dies."""
    aliases = {str(k): str(v) for device in devices for k, v in dict(device.compute_peak_aliases).items()}
    match op:
        case PhysicalKernelOp():
            dtypes = _physical_peak_dtypes(op, aliases)
        case LogicalOpNode():
            dtypes = _logical_peak_dtypes(op, aliases, base_peaks)
    if not devices:
        return dict(base_peaks)
    seen, additions = set[str](), dict[str, float]()
    for dtype in dtypes:
        if dtype and dtype not in seen and dtype not in base_peaks:
            seen.add(dtype)
            additions[dtype] = min(_native_peak_checked(device, dtype) for device in devices)
    return {**base_peaks, **additions} if additions else dict(base_peaks)
