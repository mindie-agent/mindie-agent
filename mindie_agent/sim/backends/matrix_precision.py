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

[Role]
  Resolve eligible generic packed-FP4 matrix operators onto the executing dies'
  native FP4 (``mxfp4``/``fp4_e2m1`` for W4A4) or native FP8 (``fp8_e4m3`` /
  ``fp8_e5m2`` for W4A8) Cube supply at hardware binding, keeping W4A16 on
  ``bf16`` and persisting resolved ``dtype`` and ``matrix_flops``.

[Invariants]
  * ``policy="declared"`` and explicit source/recipe/compute declarations keep
    their declared compute identity; a calibration table never selects a
    precision.
  * Resolution requires a native operand mode and a finite positive peak on
    *every* executing die; a heterogeneous stage uses a common legal precision.
  * FP4 activations select native ``mxfp4``/``fp4_e2m1``; E4M3/MXFP8 activations
    select native ``fp8_e4m3``; E5M2 selects native ``fp8_e5m2``; BF16/FP16
    activations stay on ``bf16`` (W4A16).
  * ``execution_compute_peaks`` supplies a peak for ``op.dtype`` and every
    declared ``matrix_flops`` precision, taking the per-device minimum.  A
    supply alias key is never admitted as a native operand.

[Timeouts & Locks]
  Pure record transformation; no I/O, device contexts or locks.

[Side-Effect Policy]
  Returns a replacement ``OpSpec``; the caller owns caches and provenance.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import DTypeFlops
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format, native_compute_peak_items
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.operators import OpSpec, TensorPrecisionABI

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Case

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_OPS_NN_REV = "238f76a06d0cfc5ee90071e2c08310e2b517c3a6"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        "cann/ops-nn", _OPS_NN_REV,
        "matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.cpp",
        "36d2ce67bcf638ae37dbebd3c6a08e86a797661aa2b1446a8804e17d0cf0abdb",
    ),
)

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
    def from_operator(cls, op: OpSpec) -> _PrecisionDeclaration:
        quant = op.quant
        lowering = op.execution.lowering

        source_backed = (
            lowering.native_call.present or lowering.native_kind.present or lowering.kernel.present
            or lowering.native_implementation.present or bool(lowering.implementation.value_or(""))
        )
        return cls(
            weight_format=quant.weight_format.text_or("") or (
                quant.weight_dtype.value.value if quant.weight_dtype.present else ""
            ),
            activation_format=(quant.activation_format.value.value if quant.activation_format.present
                               else quant.input_format.text_or("")),
            origin=quant.compute_format_origin.text_or(""),
            reason=quant.precision_resolution_reason.text_or(""),
            declared_format=quant.declared_compute_format.text_or(""),
            compute_format=quant.compute_format.text_or(""),
            execution_format=quant.execution_compute_format.text_or(""),
            source_backed=source_backed,
            weight_scale=quant.weight_scale_format.text_or("") or quant.scale_format.text_or(""),
            activation_scale=quant.activation_scale_format.text_or(""),
        )


def _matrix_work(op: OpSpec) -> tuple[tuple[str, float], ...]:
    return tuple((work.dtype.value, work.flops) for work in op.matrix_flops_typed) or op.matrix_flops


def _explicit_identity(op: OpSpec, declaration: _PrecisionDeclaration, source_bound: bool) -> bool:
    work = _matrix_work(op)
    return bool(
        op.source_boundary
        or work and (len(work) > 1 or work[0][0] != op.dtype)
        or declaration.origin in EXPLICIT_ORIGINS
        or declaration.source_backed
        or source_bound
    )


def _validate_native_call_precision(op: OpSpec, devices: Sequence[Device]) -> None:
    """Reject explicitly declared native calls whose precision is unsupported on executing dies."""
    if not devices or not op.execution.lowering.native_call.present:
        return
    typed_dtype = op.quant.compute_dtype.value.value if op.quant.compute_dtype.present else ""
    op_dtype = str(op.dtype or "").strip().lower()
    explicit_matrix_dtypes = tuple(
        str(dt).strip().lower()
        for dt, amount in _matrix_work(op)
        if dt and float(amount or 0.0) > 0.0
    )
    if explicit_matrix_dtypes and (not typed_dtype or typed_dtype == op_dtype):
        candidates = explicit_matrix_dtypes
    elif typed_dtype:
        candidates = (typed_dtype,)
    else:
        candidates = (op_dtype,)
    for declared in candidates:
        if not declared:
            continue
        if not op.flops and declared not in (NATIVE_LOW_PRECISION_FORMATS | PACKED_FP4_FORMATS):
            continue
        if not _all_dies_support(devices, declared):
            raise ModelingError(f"matrix_native_call_precision_unsupported:{declared}")


def _is_native_mxfp4_eligible(op: OpSpec, declaration: _PrecisionDeclaration) -> bool:
    """Gate native MXFP4 Cube rate on group=32, fp8_e8m0 scales, and paired layout."""
    abi = op.precision_abi.value if op.precision_abi.present else None
    weight_scale = abi.weight_scale_dtype if abi is not None and abi.weight_scale_dtype else declaration.weight_scale
    activation_scale = abi.act_scale_dtype if abi is not None and abi.act_scale_dtype else declaration.activation_scale
    w_scale = weight_scale.strip().lower()
    a_scale = activation_scale.strip().lower()
    if w_scale not in MXFP4_SCALE_FORMATS or a_scale not in MXFP4_SCALE_FORMATS:
        return False
    w_block = abi.weight_block if abi is not None and abi.weight_block else op.quant.weight_block.value_or(())
    if w_block and w_block[-1] != MXFP4_SCALE_GROUP_SIZE:
        return False
    act_group = op.quant.activation_group_size.value_or(abi.act_group_size if abi is not None else 0)
    if act_group != MXFP4_SCALE_GROUP_SIZE:
        return False
    if abi is not None and abi.act_scale_pack.strip().lower() in MXFP4_PACKED_SCALE_TAGS:
        return True
    act_shape = op.quant.activation_scale_shape.value_or(())
    return len(act_shape) == MXFP4_PACKED_SCALE_RANK and act_shape[-1] == MXFP4_SCALE_PACK_WIDTH


def _sync_precision_abi(op: OpSpec, dtype: str) -> Slot[TensorPrecisionABI]:
    abi = op.precision_abi
    if not abi.present or abi.value.compute_dtype == dtype:
        return abi
    return Slot.of(replace(abi.value, compute_dtype=dtype))


def _native_peak_checked(device: Device, dtype: str) -> float:
    aliases = dict(device.compute_peak_aliases)
    if dtype in aliases:
        raise ModelingError(f"matrix_precision_not_native:{dtype}")
    peak = float(device.peak(dtype))
    if not math.isfinite(peak) or peak <= 0:
        raise ModelingError(f"matrix_precision_peak_unusable:{dtype}")
    return peak


def _supported_precision(devices: Sequence[Device], activation: str) -> Slot[str]:
    """Return the common native FP4 or FP8 dtype when available."""
    candidates = (
        ("mxfp4", "fp4_e2m1") if activation in FP4_ACTIVATION_FORMATS
        else ("fp8_e4m3",) if activation in E4M3_ACTIVATIONS
        else ("fp8_e5m2",) if activation in E5M2_ACTIVATIONS
        else ()
    )
    for dtype in candidates:
        if _all_dies_support(devices, dtype):
            return Slot.of(dtype)
    return EMPTY_SLOT


def _supports_native_peak(device: Device, dtype: str) -> bool:
    name = canonical_format(dtype)
    aliases = dict(device.compute_peak_aliases)
    if any(canonical_format(alias) == name for alias in aliases):
        return False
    arch = device.compute_arch
    if arch.has_native_modes() and not arch.native_modes_for("matrix", name):
        return False
    peaks = dict(native_compute_peak_items(device.compute_peaks, aliases))
    peak = peaks.get(name)
    if peak is None and name in {"fp8_e4m3", "fp8_e5m2"}:
        peak = peaks.get("fp8")
    return peak is not None and math.isfinite(peak) and peak > 0


def _all_dies_support(devices: Sequence[Device], dtype: str) -> bool:
    return bool(devices and dtype) and all(_supports_native_peak(device, dtype) for device in devices)


def _with_reason(op: OpSpec, declaration: _PrecisionDeclaration, reason: str) -> OpSpec:
    if declaration.reason == reason:
        return op
    return op.with_quant(replace(op.quant, precision_resolution_reason=Slot.of(op_enums.parse_precision_resolution_reason(reason))))


def _fallback_bf16_with_reason(
    op: OpSpec, declaration: _PrecisionDeclaration, devices: Sequence[Device], reason: str, *,
    force: bool = False,
) -> OpSpec:
    origin = declaration.origin
    if (
        (origin in ("", CATALOG_DEFAULT) or origin in RESOLVED_ORIGINS)
        and op.dtype in (PACKED_FP4_FORMATS | FP8_ACTIVATION_FORMATS)
        and (force or not _all_dies_support(devices, op.dtype))
        and _all_dies_support(devices, "bf16")
    ):
        abi = _sync_precision_abi(op, "bf16")
        quant = replace(
            op.quant, precision_resolution_reason=Slot.of(op_enums.parse_precision_resolution_reason(reason)), compute_format=Slot.of("bf16"),
            execution_compute_format=EMPTY_SLOT,
            compute_format_origin=Slot.of(op_enums.parse_compute_format_origin(CATALOG_DEFAULT)) if origin in RESOLVED_ORIGINS else op.quant.compute_format_origin,
        )
        if abi.present and abi != op.precision_abi:
            quant = replace(quant, precision_abi_signature=Slot.of(abi.value.abi_signature))
        typed_work = (DTypeFlops(DTypeCode.BF16, op.flops),) if op.flops else ()
        return replace(op, dtype="bf16", matrix_flops_typed=typed_work, precision_abi=abi, quant=quant)
    return _with_reason(op, declaration, reason)


def resolve_matrix_precision(
    op: OpSpec, *, devices: Sequence[Device], policy: str, source_bound: bool = False,
) -> OpSpec:
    """Resolve one operator's execution compute identity."""
    if policy == "declared":
        return op
    if policy != "auto":
        raise ModelingError(f"matrix_compute_policy_unsupported:{policy}")
    declaration = _PrecisionDeclaration.from_operator(op)
    _validate_native_call_precision(op, devices)
    weight = declaration.weight_format.strip().lower()
    if weight not in PACKED_FP4_FORMATS:
        return op
    activation = declaration.activation_format.strip().lower()
    is_fp4_act = activation in FP4_ACTIVATION_FORMATS
    is_fp8_act = activation in FP8_ACTIVATION_FORMATS
    if not (is_fp4_act or is_fp8_act):
        return op
    if declaration.origin not in RESOLVED_ORIGINS and _explicit_identity(op, declaration, source_bound):
        return _with_reason(op, declaration, REASON_SOURCE)
    if is_fp4_act and not _is_native_mxfp4_eligible(op, declaration):
        return _fallback_bf16_with_reason(op, declaration, devices, REASON_FP4_UNAVAILABLE, force=True)
    native_precision = _supported_precision(devices, activation)
    if not native_precision.present:
        reason = REASON_FP4_UNAVAILABLE if is_fp4_act else REASON_UNAVAILABLE
        return _fallback_bf16_with_reason(op, declaration, devices, reason)
    target = native_precision.value
    work = _matrix_work(op)
    expected_mflops = ((target, op.flops),) if op.flops else work
    if (
        op.dtype == target
        and declaration.execution_format == target
        and work == expected_mflops
        and (not op.precision_abi.present or op.precision_abi.value.compute_dtype == target)
    ):
        return op
    declared_format = declaration.declared_format or declaration.compute_format or op.dtype
    origin = ORIGIN_RESOLVED_FP4 if is_fp4_act else ORIGIN_RESOLVED_FP8
    reason = REASON_NATIVE_FP4 if is_fp4_act else REASON_GENERIC_FP8
    abi = _sync_precision_abi(op, target)
    quant = replace(
        op.quant, declared_compute_format=Slot.of(op_enums.parse_numeric_format(declared_format)), execution_compute_format=Slot.of(op_enums.parse_numeric_format(target)),
        compute_format=Slot.of(op_enums.parse_numeric_format(target)), compute_format_origin=Slot.of(op_enums.parse_compute_format_origin(origin)), precision_resolution_reason=Slot.of(op_enums.parse_precision_resolution_reason(reason)),
    )
    if abi.present and abi != op.precision_abi:
        quant = replace(quant, precision_abi_signature=Slot.of(abi.value.abi_signature))
    typed_work = tuple(DTypeFlops(DTypeCode(dtype), amount) for dtype, amount in expected_mflops)
    return replace(op, dtype=target, matrix_flops_typed=typed_work, precision_abi=abi, quant=quant)


def resolve_case_matrix_precision(
    op: OpSpec, case: Case, *, replica: int = 0, source_bound: bool = False,
) -> OpSpec:
    """Resolve the operator against the executing stage's dies."""
    dies = case.machine.dies
    if not dies:
        return op
    parallel = case.runtime.parallel
    width = parallel.tp * parallel.pcp
    start = (replica * parallel.pp + op.stage) * width
    stage_dies = dies[start:start + width] or (dies[0],)
    return resolve_matrix_precision(
        op, devices=stage_dies, policy=case.runtime.matrix_compute_policy or "auto", source_bound=source_bound,
    )


def execution_compute_peaks(
    op: OpSpec, *, devices: Sequence[Device], base_peaks: Mapping[str, float],
) -> dict[str, float]:
    """Return every peak the bound context needs, validated on all dies."""
    aliases = {str(key): str(value) for device in devices
               for key, value in dict(device.compute_peak_aliases).items()}
    if op.dtype and str(op.dtype) in aliases:
        raise ModelingError(f"matrix_precision_not_native:{op.dtype}")
    if not devices:
        return base_peaks if isinstance(base_peaks, dict) else dict(base_peaks)
    dtypes: list[str] = []
    resolved = _PrecisionDeclaration.from_operator(op).execution_format
    explicit_matrix_dtypes = [
        str(dtype) for dtype, amount in _matrix_work(op)
        if dtype and float(amount or 0.0) > 0.0
    ]
    if op.dtype and (
        op.dtype in base_peaks
        or resolved == str(op.dtype)
        or (op.flops and not explicit_matrix_dtypes)
    ):
        dtypes.append(str(op.dtype))
    dtypes.extend(str(dtype) for dtype, _amount in _matrix_work(op) if dtype)
    seen: set[str] = set()
    additions: dict[str, float] = {}
    for dtype in dtypes:
        if dtype in seen or dtype in base_peaks:
            continue
        seen.add(dtype)
        additions[dtype] = min(_native_peak_checked(device, dtype)
                               for device in devices)
    if not additions:
        return base_peaks if isinstance(base_peaks, dict) else dict(base_peaks)
    return {**base_peaks, **additions}
