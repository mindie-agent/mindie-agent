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
from mindie_agent.sim.catalog.implementation_evidence import GAMMA_SOURCE as GAMMA_SOURCE
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import mx_quant_terms, vector_cast
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration, PortByteCount
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.tensors import TensorLayout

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
_RANK_2D = 2


def uses_gemma_swigluoai_norm(model: ModelSpec, plan: LayerPlan) -> bool:
    """Recognize the unit-offset Gemma caller paired with SwiGLU-OAI."""
    if plan.ffn_activation != "swigluoai":
        return False
    for key, value in reversed(model.catalog_facts):
        if key == "normalization":
            return (
                isinstance(value, dict)
                and "norm_weight_offset" in value
                and value["norm_weight_offset"] == 1.0
                and "norm_multiply_before_output_cast" in value
                and value["norm_multiply_before_output_cast"] is True
            )
    return False


def declare_gemma_rmsnorm_logical(
    node: LogicalOpNode, *, rows: int, width: int, gamma_dtype: str,
) -> LogicalOpNode:
    """Record the standalone Gemma caller signature on a pure SSA ``LogicalOpNode``."""
    dt_str = node_primary_dtype(node).value
    if dt_str != gamma_dtype or dt_str not in _QUANT_INPUT_DTYPES | {"fp32"}:
        return node
    dtype = Slot.of(DTypeCode(dt_str))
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
    return replace(node, execution=replace(node.execution, lowering=replace(
        node.execution.lowering, native_implementation=Slot.of(call),
        native_kind=Slot.of(SymbolName(_GEMMA_NORM)),
        rms_norm_source_class=Slot.of("GemmaRMSNorm"),
    )))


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


def _quant_contract_logical(
    fields: OpQuantContract, family: str, rows: int, width: int, *, dtype: str, bias: bool,
) -> _QuantContract:
    """Validate the selected quantizer ABI and return its materialization."""
    if dtype not in _QUANT_INPUT_DTYPES:
        raise ModelingError(
            f"ascend_native_norm_quant_input_dtype_unsupported:{family}:{dtype}")
    gamma = fields.norm_parameter_dtype
    gamma_dtype = gamma.value.value.strip().lower() if gamma.present else ""
    if gamma_dtype and gamma_dtype != dtype:
        raise ModelingError(
            f"ascend_native_norm_quant_gamma_dtype_mismatch:{family}:{dtype}:{gamma_dtype}")
    output = fields.output_format.text_or("")
    if family in {"add_rmsnorm_quant", "rmsnorm_quant"} and output == "int8":
        if (fields.activation_group_size.value_or(0) != width
                or fields.activation_scale_format.text_or("") != "fp32"
                or fields.activation_scale_shape.value_or(()) != (rows,)
                or fields.activation_scale_bytes.value_or(0.0) != rows * _FP32_BYTES):
            raise ModelingError(
                "ascend_native_norm_int8_quant_requires_complete_row_fp32_scale")
        payload = rows * width
        scale = rows * _FP32_BYTES
        return {
            "kind": ("AddRmsNormDynamicQuant" if family == "add_rmsnorm_quant"
                     else "RmsNormDynamicQuant"),
            "family": family,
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


def _norm_input_dtype(node: LogicalOpNode) -> str:
    if node.quant.input_dtype.present:
        return node.quant.input_dtype.value.value
    if node.quant.input_format.present:
        return node.quant.input_format.value
    if node.logical_inputs:
        return node.logical_inputs[0].dtype.value
    return node_primary_dtype(node).value


def gamma_shift_logical(
    node: LogicalOpNode, width: int, shift: float, dtype: str | None = None, *,
    op_id: str | None = None,
) -> LogicalOpNode:
    """Emit the caller-side ``aclnnAdds(gamma, shift)`` launch as a pure SSA ``LogicalOpNode``."""
    lowering = node.execution.lowering
    code = dtype or _norm_input_dtype(node)
    dt = DTypeCode(code)
    ssa = LogicalGraphBuilder(
        layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
    )
    x_val = ssa.input("x", (width,), dt)
    ssa.native_vector(
        ((PortName("x"), x_val),),
        family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(dt),
        output_layout=Slot.of(TensorLayout.contiguous((width,))),
        name=op_id or (node.op_id + ".gamma_shift"),
        stream=node.stream,
    )
    (gamma_node,) = ssa.emit_logical_nodes(stage=node.stage, requests=node.requests, phase=node.role)
    num_fmt = Slot.of(op_enums.parse_numeric_format(code))
    return replace(
        gamma_node,
        ports=EMPTY_OP_PORT_CONTRACT,
        quant=OpQuantContract(input_format=num_fmt, output_format=num_fmt, weight_offset=Slot.of(shift)),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            semantic_family=Slot.of(OpFamilyId("elementwise")),
            native_source=Slot.of(GAMMA_SOURCE),
            structure_block=lowering.structure_block,
            structure_role=lowering.structure_role,
        )),
    )


def _with_output_spec(
    outputs: tuple[TensorSpec, ...], name: str, shape: tuple[int, ...], dtype: DTypeCode, nbytes: int,
) -> tuple[TensorSpec, ...]:
    if any(spec.name == name for spec in outputs[1:]):
        return outputs
    return (*outputs, TensorSpec(name, shape, dtype, nbytes))


def lower_op_logical(
    node: LogicalOpNode, *, has_bias: bool | None = None, external_gamma_shift: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Bind an Ascend native norm declaration strictly on pure SSA ``LogicalOpNode``s."""
    pointwise = node.execution.pointwise
    lowering = node.execution.lowering
    dtype_str = _norm_input_dtype(node)
    shape = node_primary_shape(node)
    if (dtype_str not in {"bf16", "fp16", "fp32"} or len(shape) != _RANK_2D
            or not pointwise.norm_has_weight.value_or(False)):
        raise ModelingError("ascend_native_norm_requires_weighted_row_norm")
    rows, width = shape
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
    qmeta = _quant_contract_logical(node.quant, node.semantic_kind, rows, width, dtype=dtype_str, bias=bias) \
        if node.semantic_kind in {"rmsnorm_quant", "add_rmsnorm_quant"} else None
    existing_returns = tuple(spec.name for spec in node.logical_outputs[1:])
    if qmeta is not None and "norm" in existing_returns:
        raise ModelingError(
            f"ascend_native_norm_quant_materialized_norm_output_unsupported:{node.semantic_kind}")
    if qmeta is not None and "rstd" in existing_returns:
        raise ModelingError(
            f"ascend_native_norm_quant_materialized_rstd_output_unsupported:{node.semantic_kind}")
    declared_api = lowering.api.value if lowering.api.present else None
    if node.semantic_kind == "add_rmsnorm":
        if declared_api is None:
            gemma_caller = lowering.rms_norm_source_class.text_or("") == "AscendGemmaRMSNorm"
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
            raise ModelingError("ascend_native_norm_native_api_only_for_unquantized_add")
        kind = qmeta["kind"]
        stats_bytes = 0
        source = qmeta["source"]
    else:
        raise ModelingError(f"ascend_native_norm_family_unknown:{node.semantic_kind}")
    add_family = node.semantic_kind == "add_rmsnorm" or (
        qmeta is not None and qmeta["family"] == "add_rmsnorm_quant")
    dt_code = DTypeCode(dtype_str)
    row_bytes = round(rows * width * dtype_bytes(dtype_str))
    normalized_bytes = qmeta["payload_bytes"] if qmeta is not None else row_bytes
    declared_residual = row_bytes if add_family else 0
    residual_materialized = add_family and (
        qmeta is not None or "residual" in existing_returns or not existing_returns
    )
    outputs = node.logical_outputs or (TensorSpec("output", (rows, width), dt_code, normalized_bytes),)
    if qmeta is None:
        outputs = _with_output_spec(outputs, "rstd", (rows, 1), DTypeCode.FP32, stats_bytes)
        if residual_materialized:
            outputs = _with_output_spec(outputs, "residual", (rows, width), dt_code, declared_residual)
    else:
        scale_dt = DTypeCode.FP8_E8M0 if qmeta["scale_layout"] == "NCL" else DTypeCode.FP32
        outputs = _with_output_spec(outputs, "activation_scales", qmeta["scale_shape"], scale_dt, qmeta["scale_bytes"])
        if add_family:
            outputs = _with_output_spec(outputs, "residual", (rows, width), dt_code, declared_residual)
    output_port = "payload" if qmeta is not None else "norm"
    writes: tuple[PortByteCount, ...] = (PortByteCount(PortName(output_port), normalized_bytes),)
    if residual_materialized:
        writes += (PortByteCount(PortName("residual"), declared_residual),)
    if stats_bytes:
        writes += (PortByteCount(PortName("rstd"), stats_bytes),)
    if qmeta is not None:
        writes += (PortByteCount(PortName("activation_scales"), qmeta["scale_bytes"]),)
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    execution = replace(
        node.execution,
        pointwise=replace(pointwise, norm_has_bias=Slot.of(bias), norm_weight_offset=Slot.of(0.0)),
        operands=Slot.of(replace(operands, write_bytes=Slot.of(writes))),
        lowering=replace(
            lowering, native_source=Slot.of(source), native_kind=Slot.of(SymbolName(kind)),
            native_implementation=Slot.of(NativeCallDeclaration(
                abi_id=Slot.of(kind), source=Slot.of(source), native_kinds=(kind,),
            )),
        ),
    )
    deps = node.data_deps
    prefix: list[LogicalOpNode] = []
    if shift:
        gamma = gamma_shift_logical(node, width, shift, dtype=dtype_str)
        prefix.append(gamma)
        deps = (*deps, gamma.op_id)
    selected_quant = (
        replace(node.quant, source_dtype=Slot.of(dt_code))
        if qmeta is not None and not node.quant.source_dtype.present
        else node.quant
    )
    semantics = node.semantics
    if shift and semantics.present and isinstance(semantics.value, NormPointwiseSemantics):
        semantics = Slot.of(replace(semantics.value, gamma_offset=0.0))
    selected = replace(node, data_deps=deps, logical_outputs=outputs, quant=selected_quant, execution=execution,
                       semantics=semantics)
    if kind == "RmsNormDynamicMxQuant" and qmeta is not None and width % (2 * _MX_GROUP) == 0:
        def port(name: str, layout: tuple[int, ...], code: DTypeCode) -> TensorPortContract:
            size = ceil(prod(layout) * dtype_bytes(code))
            return TensorPortContract(name, "ND", code, layout, layout, size, size)

        gamma_code = node.quant.norm_parameter_dtype.value_or(node.quant.norm_weight_dtype.value_or(dt_code))
        vector = _rms_mx_semantics(
            port("x", (rows, width), dt_code), port("gamma", (width,), gamma_code),
            port("payload", (rows, width), DTypeCode.FP8_E4M3),
            port("activation_scales", qmeta["scale_shape"], DTypeCode.FP8_E8M0),
            pointwise.norm_eps.value_or(1e-6), _MX_GROUP,
        )
        selected = replace(selected, semantics=Slot.of(vector))
    return (*prefix, selected)
