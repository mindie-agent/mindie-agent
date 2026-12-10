# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind explicit Ascend norm declarations."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, prod
from typing import TYPE_CHECKING, NotRequired, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import mx_quant_terms, vector_cast
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration, PortByteCount
from mindie_agent.sim.ir.op_semantics import (
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec

from .mx_quant_work import group32_lane_ops

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec

_CALLER_REVISION = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
ADD_SOURCE = SourceRef(
    repository="vllm-ascend", revision=_CALLER_REVISION,
    relative_path="csrc/moe/add_rms_norm_bias/op_kernel/add_rms_norm_bias.h",
    source_sha256="5ad66e31f5cdea5c7c61ddf3bde84743deca97965381f049fd197a272a281eed",
).to_declaration("AddRmsNormBias")
ADD_RMS_SOURCE = DeclarationSource(name="AddRmsNorm", repository="cann", symbol=cann_symbols.AddRmsNorm)
QUANT_SOURCE = SourceRef(
    repository="vllm-ascend", revision=_CALLER_REVISION,
    relative_path="vllm_ascend/compilation/passes/norm_quant_fusion_pass.py",
    source_sha256="e17b2cb3afeb45283885bf807022e7608b70400e153983f15f8967bd76cb0748",
).to_declaration("norm_quant_fusion")
GAMMA_SOURCE = SourceRef(
    repository="vllm-ascend", revision=_CALLER_REVISION,
    relative_path="vllm_ascend/ops/layernorm.py",
    source_sha256="3782d77a4d1a5493121ee51c676b455304ccfdcd1abccbe58b45f5d4ad861a1e",
).to_declaration("gamma_shift")
_GEMMA_NORM = cann_symbols.GemmaRmsNorm.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_GEMMA_NORM_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/ops/layernorm.py",
    source_sha256="9e4ec2c9700a269e176439046c32a5234edb2d0324ef0dd31a34a77b3709db65",
).to_declaration("AscendGemmaRMSNorm.forward_oot")


_MX_GROUP = 32


_FP32_BYTES = 4


_QUANT_INPUT_DTYPES = frozenset({"bf16", "fp16"})


_NORM_OPS_PER_ELEMENT = (5, 6, 7)


_GENERIC_QUANT_OPS_PER_ELEMENT = 4


_GENERIC_QUANT_ROW_REDUCE_OPS = 2


def uses_gemma_swigluoai_norm(model: ModelSpec, plan: LayerPlan) -> bool:
    """Recognize the unit-offset Gemma caller paired with SwiGLU-OAI."""
    normalization = declared_field(model.catalog_facts, "normalization").value_or({})
    return (
        plan.ffn_activation == "swigluoai"
        and isinstance(normalization, dict)
        and normalization.get("norm_weight_offset") == 1.0
        and normalization.get("norm_multiply_before_output_cast") is True
    )


def declare_gemma_rmsnorm(op: OpSpec, *, rows: int, width: int, gamma_dtype: str) -> OpSpec:
    """Record the standalone Gemma caller signature for native ABI resolution."""
    if op.dtype != gamma_dtype or op.dtype not in _QUANT_INPUT_DTYPES | {"fp32"}:
        return op
    dtype = Slot.of(DTypeCode(op.dtype))
    shape = Slot.of((rows, width))
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.GemmaRmsNorm), source=Slot.of(_GEMMA_NORM_SOURCE),
        native_kinds=(_GEMMA_NORM,),
        inputs=(
            TensorGeometry(PortName("x"), dtype=dtype, shape=shape),
            TensorGeometry(PortName("gamma"), dtype=dtype, shape=Slot.of((width,))),
        ),
        outputs=(
            TensorGeometry(PortName("y"), dtype=dtype, shape=shape),
            TensorGeometry(PortName("rstd"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((rows, 1))),
        ),
    )
    return op.with_execution(replace(op.execution, lowering=replace(
        op.execution.lowering, native_implementation=Slot.of(call),
        native_kind=Slot.of(SymbolName(_GEMMA_NORM)),
        rms_norm_source_class=Slot.of("GemmaRMSNorm"),
    )))


def _with(returns: tuple[str, ...], name: str) -> tuple[str, ...]:
    return returns if name in returns else (*returns, name)


def rms_terms(
    prefix: str, source: str, gamma: str, shape: tuple[int, ...], eps: float,
) -> tuple[VectorTermBinding, ...]:
    fp32 = DTypeCode.FP32
    width = shape[-1]
    rows = shape[:-1]
    tree = ReductionTreeSpec((-1,), ReductionOrderKind.FIXED_TILE_TREE, width, fp32,
                             RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
    square, summed, mean, adjusted, inverse, scaled = (
        f"{prefix}_{suffix}" for suffix in ("square", "sum", "mean", "eps", "inverse", "scaled")
    )
    inverse_view = f"{prefix}_inverse_view"
    return (
        VectorTermBinding(square, "binary", "mul", (source, source), shape, fp32),
        VectorTermBinding(summed, "reduce", "sum", (square,), shape, fp32, reduction=Slot.of(tree)),
        VectorTermBinding(mean, "binary", "mul", (summed, 1 / width), rows, fp32),
        VectorTermBinding(adjusted, "binary", "add", (mean, eps), rows, fp32),
        VectorTermBinding(inverse, "unary", "rsqrt", (adjusted,), rows, fp32),
        VectorTermBinding(inverse_view, "broadcast", "expand", (inverse,), shape, fp32),
        VectorTermBinding(scaled, "binary", "mul", (source, inverse_view), shape, fp32),
        VectorTermBinding(prefix, "binary", "mul", (scaled, gamma), shape, fp32),
    )


def _rms_mx_semantics(
    input_port: TensorPortContract, gamma: TensorPortContract, payload: TensorPortContract,
    scales: TensorPortContract, eps: float, group_size: int,
) -> VectorSemantics:
    fp32 = DTypeCode.FP32
    shape = payload.logical_shape
    terms = (
        vector_cast("x32", "x", shape, DTypeCode(input_port.dtype), fp32),
        vector_cast("gamma32", "gamma", gamma.logical_shape, DTypeCode(gamma.dtype), fp32),
        *rms_terms("norm", "x32", "gamma32", shape, eps),
        *mx_quant_terms("norm", shape, scales.logical_shape, DTypeCode(payload.dtype), group_size),
    )
    return VectorSemantics(
        ((PortName("x"), input_port), (PortName("gamma"), gamma)), terms,
        ((PortName("mx_payload"), payload), (PortName("mx_scales"), scales)),
        independent_rows=prod(shape[:-1]),
    )


def _mx_layout(width: int, rows: int) -> tuple[int, int, tuple[int, ...]]:
    groups = (int(width) + _MX_GROUP - 1) // _MX_GROUP
    padded = (groups + 1) // 2 * 2
    return groups, padded, (int(rows), padded // 2, 2)


def _norm_vector_part(op: OpSpec, rows: int, width: int, *, quant_component: int) -> int | None:
    """Known semantic norm work around a fused quantizer, or None.

    The norm portion is left exactly as the producer declared; only the
    quantizer phase is replaced by its source ledger. An unknown composition
    is reported rather than silently rewritten.
    """
    elements = int(rows) * int(width)
    for count in _NORM_OPS_PER_ELEMENT:
        expected = count * elements
        if op.vector_ops - quant_component == expected:
            return expected
    return None


class _QuantContract(TypedDict):
    kind: str
    family: str
    quant_groups: int
    padded_scale_groups: NotRequired[int]
    quant_group_size: int
    payload_bytes: int
    scale_bytes: int
    scale_shape: tuple[int, ...]
    scale_layout: str
    source: DeclarationSource


def _quant_contract(
    op: OpSpec, family: str, rows: int, width: int, *, dtype: str, bias: bool,
) -> _QuantContract:
    """Validate the selected quantizer ABI and return its materialization."""
    if dtype not in _QUANT_INPUT_DTYPES:
        raise ModelingError(
            f"ascend_native_norm_quant_input_dtype_unsupported:{family}:{dtype}")
    fields = op.quant
    gamma = fields.norm_parameter_dtype
    gamma_dtype = gamma.value.value.strip().lower() if gamma.present else ""
    if gamma_dtype and gamma_dtype != dtype:
        raise ModelingError(
            f"ascend_native_norm_quant_gamma_dtype_mismatch:{family}:{dtype}:{gamma_dtype}")
    output = fields.output_format.text_or("")
    if family == "add_rmsnorm_quant" and output == "int8":
        if (fields.activation_group_size.value_or(0) != width
                or fields.activation_scale_format.text_or("") != "fp32"
                or fields.activation_scale_shape.value_or(()) != (rows,)
                or fields.activation_scale_bytes.value_or(0.0) != rows * _FP32_BYTES):
            raise ModelingError(
                "ascend_native_norm_int8_quant_requires_complete_row_fp32_scale")
        payload = rows * width
        scale = rows * _FP32_BYTES
        return {
            "kind": "AddRmsNormDynamicQuant",
            "family": "add_rmsnorm_quant",
            "quant_groups": 1,
            "quant_group_size": width,
            "payload_bytes": payload,
            "scale_bytes": scale,
            "scale_shape": (rows,),
            "scale_layout": "ND",
            "source": QUANT_SOURCE,
        }
    if family in {"rmsnorm_quant", "add_rmsnorm_quant"} and output == "fp8_e4m3":
        # Both declared MX ABIs expose only x, residual-or-none and gamma.
        # A beta request is an unmodelled input: reject it instead of dropping
        # the affine term or relabelling the call. Bias belongs to the ordinary
        # AddRmsNormBias/INT8-declared beta paths, not to this MX contract.
        if bias:
            raise ModelingError(
                "ascend_native_norm_mx_quant_beta_not_in_declared_abi")
    elif family == "rmsnorm_quant" and output == "int8":
        raise ModelingError(
            "ascend_native_norm_plain_int8_quant_kernel_not_established")
    else:
        raise ModelingError("ascend_native_norm_quantization_domain_not_supported")
    if (fields.activation_group_size.value_or(0) != _MX_GROUP
            or fields.activation_scale_format.text_or("") != "fp8_e8m0"):
        raise ModelingError("ascend_native_norm_mx_quant_requires_group32_e8m0")
    groups, padded, shape = _mx_layout(width, rows)
    if (fields.activation_scale_shape.value_or(()) != shape
            or fields.activation_scale_bytes.value_or(0.0) != rows * padded):
        raise ModelingError(
            "ascend_native_norm_mx_quant_scale_materialization_mismatch")
    return {
        "kind": ("RmsNormDynamicMxQuant" if family == "rmsnorm_quant"
                 else "AddRmsNormDynamicMxQuant"),
        "family": family,
        "quant_groups": groups,
        "padded_scale_groups": padded,
        "quant_group_size": _MX_GROUP,
        "payload_bytes": rows * width,
        "scale_bytes": rows * padded,
        "scale_shape": shape,
        "scale_layout": "NCL",
        "source": QUANT_SOURCE,
    }


def _generic_norm_quant_work(rows: int, width: int, groups: int) -> int:
    return _GENERIC_QUANT_OPS_PER_ELEMENT * rows * width + _GENERIC_QUANT_ROW_REDUCE_OPS * rows * groups


def _native_vector_work(
    op: OpSpec, quant: _QuantContract | None, rows: int, width: int, extra_work: int,
) -> tuple[float, OperandExecutionDeclaration]:
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    if quant is None:
        return op.vector_ops + extra_work, replace(
            operands,
            native_norm_extra_vector_ops=Slot.of(max(operands.native_norm_extra_vector_ops.value_or(0.0), extra_work)),
        )
    prior_norm = operands.native_norm_vector_ops
    prior_quant = operands.native_norm_quant_vector_ops
    prior_extra = operands.native_norm_extra_vector_ops.value_or(0.0)
    if prior_norm.present and prior_quant.present and op.vector_ops == prior_norm.value + prior_quant.value + prior_extra:
        return op.vector_ops + extra_work, operands
    groups = quant["quant_groups"]
    elements = rows * width
    generic = _generic_norm_quant_work(rows, width, groups)
    is_mx = quant["kind"].endswith("MxQuant")
    component = generic
    norm = _norm_vector_part(op, rows, width, quant_component=component)
    if is_mx and norm is None:
        component = elements
        norm = _norm_vector_part(op, rows, width, quant_component=component)
    if norm is None:
        if is_mx:
            raise ModelingError("ascend_native_norm_mx_quant_work_composition_unknown")
        return op.vector_ops + extra_work, operands
    quant_work = rows * group32_lane_ops(width, op.dtype) if is_mx else component
    return norm + quant_work + extra_work, replace(
        operands, native_norm_vector_ops=Slot.of(float(norm)), native_norm_quant_vector_ops=Slot.of(float(quant_work)),
        native_norm_extra_vector_ops=Slot.of(float(extra_work)),
    )


def lower_op(
    op: OpSpec, *, has_bias: bool | None = None, external_gamma_shift: bool = False,
) -> tuple[OpSpec, ...]:
    pointwise = op.execution.pointwise
    lowering = op.execution.lowering
    if (op.dtype not in {"bf16", "fp16", "fp32"} or len(op.local_shape) != 2
            or not pointwise.norm_has_weight.value_or(False)):
        raise ModelingError("ascend_native_norm_requires_weighted_row_norm")
    rows, width = op.local_shape
    if rows < 1 or width < 1:
        raise ModelingError("ascend_native_norm_requires_positive_row_geometry")
    shift = pointwise.norm_weight_offset.value_or(0.0)
    if shift and (shift != 1.0 or not external_gamma_shift):
        raise ModelingError("ascend_native_norm_requires_explicit_external_gamma_shift")
    if external_gamma_shift and shift != 1.0:
        raise ModelingError("ascend_native_norm_gamma_shift_requires_declared_gemma_weight")
    bias_before = pointwise.norm_has_bias.value_or(False)
    bias = bias_before if has_bias is None else has_bias
    if not isinstance(bias, bool) or (bias_before and not bias):
        raise ModelingError("ascend_native_norm_bias_cannot_remove_declared_affine")
    qmeta = _quant_contract(op, op.family, rows, width, dtype=op.dtype, bias=bias) \
        if op.family in {"rmsnorm_quant", "add_rmsnorm_quant"} else None
    if qmeta is not None and "norm" in op.returns:
        raise ModelingError(
            f"ascend_native_norm_quant_materialized_norm_output_unsupported:{op.family}")
    if qmeta is not None and "rstd" in op.returns:
        raise ModelingError(
            f"ascend_native_norm_quant_materialized_rstd_output_unsupported:{op.family}")
    declared_api = lowering.api.value if lowering.api.present else None
    if op.family == "add_rmsnorm":
        if declared_api is None:
            gemma_caller = lowering.rms_norm_source_class.text_or("") == \
                "AscendGemmaRMSNorm"
            kind = "AddRmsNorm" if (gemma_caller or shift == 1.0) and not bias else "AddRmsNormBias"
        elif declared_api in {"AddRmsNorm", "AddRmsNormBias"}:
            kind = str(declared_api)
        else:
            raise ModelingError("ascend_native_norm_native_api_unknown")
        if kind == "AddRmsNorm" and bias:
            raise ModelingError("ascend_native_add_rms_norm_has_no_beta_slot")
        stats_bytes = rows * _FP32_BYTES
        source = ADD_RMS_SOURCE if kind == "AddRmsNorm" else ADD_SOURCE
    elif qmeta is not None:
        if declared_api is not None:
            raise ModelingError(
                "ascend_native_norm_native_api_only_for_unquantized_add")
        kind = qmeta["kind"]
        stats_bytes = 0
        source = qmeta["source"]
    else:
        raise ModelingError(f"ascend_native_norm_family_unknown:{op.family}")
    extra_read = width * dtype_bytes(op.dtype) if bias and not bias_before else 0
    extra_work = rows * width if bias and not bias_before else 0
    vector_ops, operands = _native_vector_work(op, qmeta, rows, width, extra_work)
    read = op.mte2_bytes + extra_read
    write = op.mte3_bytes + (stats_bytes if "rstd" not in op.returns else 0)
    expected_store: float = (qmeta["payload_bytes"] + qmeta["scale_bytes"]
                      if qmeta is not None else 0)
    add_family = op.family == "add_rmsnorm" or (
        qmeta is not None and qmeta["family"] == "add_rmsnorm_quant")
    if add_family and qmeta is not None:
        expected_store += rows * width * dtype_bytes(op.dtype)
    if qmeta is not None and op.mte3_bytes + stats_bytes < expected_store:
        raise ModelingError("ascend_native_norm_quant_store_below_declared_outputs")
    normalized_bytes = (qmeta["payload_bytes"] if qmeta is not None
                        else rows * width * dtype_bytes(op.dtype))
    declared_residual = (rows * width * dtype_bytes(op.dtype)
                         if add_family else 0)
    # The producer's mte3 is the single store billing.  An empty return list is
    # the ordinary semantic fused norm before its external outputs are named;
    # only add the residual when that mte3 actually covers both stores.  A
    # non-empty list without "residual" is an explicit absence (for example an
    # O0 final norm): do not invent that output or a virtual byte.
    residual_covered = (not add_family) or (
        op.mte3_bytes >= declared_residual + normalized_bytes)
    residual_materialized = add_family and (
        qmeta is not None or "residual" in op.returns
        or (not op.returns and residual_covered))
    residual_bytes = declared_residual if residual_materialized else 0
    returns = op.returns
    if qmeta is None:
        returns = _with(returns, "rstd")
        if residual_materialized:
            returns = _with(returns, "residual")
    else:
        returns = _with(returns, "activation_scales")
        if add_family:
            returns = _with(returns, "residual")

    output = "payload" if qmeta is not None else "norm"
    writes: tuple[PortByteCount, ...] = (PortByteCount(PortName(output), normalized_bytes),)
    if residual_materialized and residual_covered:
        writes += (PortByteCount(PortName("residual"), residual_bytes),)
    if stats_bytes:
        writes += (PortByteCount(PortName("rstd"), stats_bytes),)
    if qmeta is not None:
        writes += (PortByteCount(PortName("activation_scales"), qmeta["scale_bytes"]),)
    execution = replace(
        op.execution,
        pointwise=replace(pointwise, norm_has_bias=Slot.of(bias), norm_weight_offset=Slot.of(0.0)),
        operands=Slot.of(replace(operands, write_bytes=Slot.of(writes))),
        lowering=replace(
            lowering, native_source=Slot.of(source), native_kind=Slot.of(SymbolName(kind)),
            native_implementation=Slot.of(NativeCallDeclaration(
                abi_id=Slot.of(kind), source=Slot.of(source), native_kinds=(kind,),
            )),
        ),
    )
    deps = op.deps
    prefix: list[OpSpec] = []
    if shift:
        gamma = vector_op(
            op_id=op.op_id + ".gamma_shift", deps=(), stage=op.stage, layer=op.layer,
            requests=op.requests, elements=width, ops_per_element=1, dtype=op.dtype,
            family="elementwise", phase=op.phase, recipe="gemma_gamma_shift", shape=Slot.of((width,)),
            read_bytes_override=Slot.of(width * dtype_bytes(op.dtype)),
            write_bytes_override=Slot.of(width * dtype_bytes(op.dtype)),
            quant_contract=replace(op.quant, weight_offset=Slot.of(shift)),
            execution=OpExecutionContract(lowering=replace(
                OpExecutionContract().lowering, native_source=Slot.of(GAMMA_SOURCE),
                structure_block=lowering.structure_block, structure_role=lowering.structure_role,
            )),
        )
        prefix.append(replace(gamma, stream=op.stream))
        deps = (*deps, gamma.op_id)
    selected = replace(
        op, deps=deps, vector_ops=vector_ops,
        mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
        returns=returns, execution=execution,
    )
    if kind == "RmsNormDynamicMxQuant" and qmeta is not None and width % (2 * _MX_GROUP) == 0:
        def port(name: str, layout: tuple[int, ...], code: DTypeCode) -> TensorPortContract:
            size = ceil(prod(layout) * dtype_bytes(code))
            return TensorPortContract(name, "ND", code, layout, layout, size, size)

        gamma_code = op.quant.norm_parameter_dtype.value_or(op.quant.norm_weight_dtype.value_or(DTypeCode(op.dtype)))
        vector = _rms_mx_semantics(
            port("x", (rows, width), DTypeCode(op.dtype)), port("gamma", (width,), gamma_code),
            port("payload", (rows, width), DTypeCode.FP8_E4M3),
            port("activation_scales", qmeta["scale_shape"], DTypeCode.FP8_E8M0),
            pointwise.norm_eps.value_or(1e-6), _MX_GROUP,
        )
        selected = selected.with_semantics(vector)
    return (*prefix, selected)
