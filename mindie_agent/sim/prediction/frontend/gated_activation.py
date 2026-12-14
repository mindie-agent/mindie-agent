# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared gated activations shared by dense, shared, and routed FFNs.

[Role] Preserve SiTU's clipping and FP32 expression separately from SwiGLU.
[Invariants] Parameters come from model configuration, never profiling shapes.
  Scalar expression counts are analytical work, not native instruction counts.
[Timeouts & Locks] Pure constant-time operator construction; no I/O or locks.
[Side-Effect Policy] Returns operator metadata and appends requested groups.
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    mx_quant_terms,
    situ_terms,
    vector_cast,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.operators.vector.leaf import CLAMPED_SWIGLU_KIND, STEP5_SWIGLU_KIND
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    bit_affine_index_map,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model_types import LayerPlan

# Caller citations used when projecting source evidence.
_CALLER_MODEL_EXECUTOR_LAYERS_ACTIVATION_PY = SourceRef('', '', 'vllm/model_executor/layers/activation.py', '')

SITU_SOURCE = MappingProxyType({
    "repository": "vllm", "base_revision": "58d3918e3ea0a544ffedadad2ba84559e9c51d8f",
    "source_state": "clean_at_revision",
    "path": _CALLER_MODEL_EXECUTOR_LAYERS_ACTIVATION_PY.relative_path, "lines": (155, 184),
    "sha256": "157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3",
    "symbol": "SituAndMul.forward_native",
    "scope": "independent_source_semantics; not_capture_binary_identity",
})
_GATED_ACTIVATION_RANK = 2
STEP5_SWIGLU_CLAMP_LIMIT = 7.0
_GELU_TANH_CUBIC_COEFF = 0.044715
_GELU_SIGMOID_SCALE = 2.0 * math.sqrt(2.0 / math.pi)
_GELU_EXACT_INV_SQRT2 = math.sqrt(0.5)
_GELU_EXACT_HALF = 0.5
_GELU_EXACT_ONE = 1.0


_SITU_DECLARATION_SOURCE = DeclarationSource(
    name="SiTU", repository="vllm", revision="58d3918e3ea0a544ffedadad2ba84559e9c51d8f",
    path=_CALLER_MODEL_EXECUTOR_LAYERS_ACTIVATION_PY.relative_path,
    symbol="SituAndMul.forward_native", line=Slot.of(155),
    sha256="157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3",
)
_LOGICAL_ROLE_BY_PHASE: MappingProxyType[str, LogicalRole] = MappingProxyType({
    "prefill": "prefill",
    "decode": "decode",
    "mixed": "mixed",
    "denoise": "denoise",
    "text_encode": "text_encode",
    "vae_decode": "vae_decode",
    "vision_encode": "vision_encode",
    "draft": "draft",
    "draft_prefill": "draft",
    "verify": "verify",
})


def _logical_role(phase: str) -> LogicalRole:
    if phase in _LOGICAL_ROLE_BY_PHASE:
        return _LOGICAL_ROLE_BY_PHASE[phase]
    raise ModelingError(f"unsupported_gated_activation_phase:{phase!r}")


def _situ_execution(native_kind: str = "", symbol: str = "") -> OpExecutionContract:
    return OpExecutionContract(
        pointwise=OpPointwiseContract(
            activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"),
        ),
        lowering=OpLoweringContract(
            aclnn_symbol=Slot.of(SymbolName(symbol)) if symbol else EMPTY_SLOT,
            native_source=Slot.of(_SITU_DECLARATION_SOURCE),
            native_kind=Slot.of(SymbolName(native_kind)) if native_kind else EMPTY_SLOT,
            native_implementation=Slot.of(NativeCallDeclaration(
                abi_id=Slot.of(symbol), source=Slot.of(_SITU_DECLARATION_SOURCE), native_kinds=(native_kind,),
            )) if native_kind else EMPTY_SLOT,
        ),
    )


def _activation_semantics(activation: ActivationScalarSpec) -> NormPointwiseSemantics:
    return NormPointwiseSemantics(
        op_kind="pointwise", eps=EMPTY_SLOT, gamma_offset=0.0,
        has_weight=False, has_norm_bias=False, residual_order="none", gated_norm_order="none",
        variance_reduction=EMPTY_SLOT, activation=activation, cast_spec=EMPTY_SLOT,
    )


def _resolve_clamped_kind(plan: LayerPlan) -> tuple[str, float, float, float]:
    activation = plan.ffn_activation
    alpha, beta, limit = float(plan.swiglu_alpha), float(plan.swiglu_beta), float(plan.swiglu_limit)
    if limit <= 0.0:
        raise ModelingError("clamped_ffn_activation_requires_positive_limit")
    if activation == "swigluoai" and not alpha > 0.0:
        raise ModelingError("swigluoai_requires_positive_alpha")
    if activation == "swigluoai":
        return "swigluoai", alpha, beta, limit
    return (STEP5_SWIGLU_KIND if math.isclose(limit, STEP5_SWIGLU_CLAMP_LIMIT) else CLAMPED_SWIGLU_KIND), alpha, beta, limit


def gated_activation_logical(
    *, plan: LayerPlan, op_id: str, deps: Iterable[str], rows: float, width: int,
    dtype: str, stage: int, requests: tuple[str, ...], phase: str,
) -> LogicalOpNode:
    """Build one gated FFN activation SSA ``LogicalOpNode`` (SwiGLU, Clipped SwiGLU, GeGLU, or SiTU)."""
    activation, dep_tuple = plan.ffn_activation, tuple(deps)
    row_dim = math.ceil(rows)
    shape, packed = (row_dim, width), (row_dim, 2 * width)
    dt_code = parse_dtype_code(dtype)
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    execution = OpExecutionContract()
    if activation == "swigluoai" or (activation == "silu" and plan.swiglu_limit > 0):
        family = "swiglu"
        clamped_kind, alpha, beta, limit = _resolve_clamped_kind(plan)
        semantics = Slot.of(_activation_semantics(ActivationScalarSpec("clipped_swiglu", alpha=alpha, beta=beta, clamp_limit=Slot.of(limit))))
        execution = _swiglu_execution(clamped_kind, "fused_clipped_swiglu")
        if clamped_kind != STEP5_SWIGLU_KIND and len(dep_tuple) == 1 and dtype in {"bf16", "fp16"}:
            call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.ClippedSwiglu), native_kinds=("ClippedSwiglu",),
                inputs=(TensorGeometry(PortName("x"), dtype=Slot.of(dt_code), shape=Slot.of(packed)),),
                outputs=(TensorGeometry(PortName("y"), dtype=Slot.of(dt_code), shape=Slot.of(shape)),),
            )
            execution = replace(
                execution,
                pointwise=replace(execution.pointwise, activation=Slot.of(op_enums.parse_activation_kind(CLAMPED_SWIGLU_KIND))),
                lowering=replace(execution.lowering, native_implementation=Slot.of(call)),
            )
    elif activation == "silu":
        family = "swiglu"
        semantics = Slot.of(_activation_semantics(ActivationScalarSpec("swiglu")))
        execution = _swiglu_execution(activation, "fused_swiglu")
    elif activation in {"gelu", "geglu", "gelu_tanh", "gelu_pytorch_tanh"}:
        family = "geglu"
        semantics = Slot.of(_activation_semantics(ActivationScalarSpec("geglu")))
        execution = OpExecutionContract(pointwise=OpPointwiseContract(activation=Slot.of(op_enums.parse_activation_kind(activation))))
    elif activation == "situ":
        if plan.activation_situ_beta <= 0 or (plan.activation_situ_linear_beta.present and plan.activation_situ_linear_beta.value <= 0):
            raise ModelingError("situ_activation_parameters_must_be_positive")
        family = "situ"
        situ = ActivationScalarSpec("situ", beta=plan.activation_situ_beta, linear_beta=plan.activation_situ_linear_beta)
        item = dtype_bytes(dtype)
        source = TensorPortContract("x", "ND", dt_code, packed, packed, math.ceil(math.prod(packed) * item), math.ceil(math.prod(packed) * item))
        output = TensorPortContract("output", "ND", dt_code, shape, shape, math.ceil(math.prod(shape) * item), math.ceil(math.prod(shape) * item))
        semantics = Slot.of(situ_vector_semantics(source, output, situ))
        execution = _situ_execution()
    else:
        raise ModelingError(f"unsupported_gated_ffn_activation:{activation}")
    builder = LogicalGraphBuilder(layer_idx=plan.index, role=_logical_role(phase), stage=stage, requests=requests)
    packed_val = builder.input("x", packed, dt_code, producer=NodeId(dep_tuple[0]) if dep_tuple else None)
    builder.native_vector(
        ((PortName("x"), packed_val),), family=OpFamilyId(family), output_dtype=Slot.of(dt_code),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(dt_code), Slot.of(shape)),
        ))),
        name=op_id,
    )
    (raw,) = builder.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(dtype))
    return replace(
        raw, data_deps=dep_tuple, ports=EMPTY_OP_PORT_CONTRACT, semantics=semantics,
        quant=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32), input_format=fmt, output_format=fmt),
        execution=replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family)))),
    )


def resolve_unfused_gelu_mode(activation: str) -> Literal["gelu", "gelu_tanh"]:
    """Resolve exact vs tanh-approximated GELU mode for unfused gated activations."""
    normalized = activation.strip().lower()
    if normalized == "gelu":
        return "gelu"
    if normalized in {"gelu_tanh", "gelu_pytorch_tanh"}:
        return "gelu_tanh"
    raise ModelingError(f"unsupported_unfused_gelu_activation:{activation}")


def _unfused_gelu_terms(
    shape: tuple[int, int], dtype_code: DTypeCode, mode: Literal["gelu", "gelu_tanh"],
) -> tuple[VectorTermBinding, ...]:
    if mode == "gelu":
        # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))), 7 ALU + 1 SFU matching gelu_work(n, "gelu").
        return (
            VectorTermBinding("z", "binary", "mul", ("x", _GELU_EXACT_INV_SQRT2), shape, dtype_code),
            VectorTermBinding("z_sq", "binary", "mul", ("z", "z"), shape, dtype_code),
            VectorTermBinding("neg_z_sq", "unary", "neg", ("z_sq",), shape, dtype_code),
            VectorTermBinding("gauss", "unary", "exp", ("neg_z_sq",), shape, dtype_code),
            VectorTermBinding("erf_scaled", "binary", "mul", ("z", "gauss"), shape, dtype_code),
            VectorTermBinding("cdf", "binary", "add", ("erf_scaled", _GELU_EXACT_ONE), shape, dtype_code),
            VectorTermBinding("half_x", "binary", "mul", ("x", _GELU_EXACT_HALF), shape, dtype_code),
            VectorTermBinding("gelu", "binary", "mul", ("half_x", "cdf"), shape, dtype_code),
        )
    # Tanh-approx GELU: x * sigmoid(sqrt(8/pi) * (x + 0.044715 * x^3)), 6 ALU + 1 SFU.
    return (
        VectorTermBinding("x_sq", "binary", "mul", ("x", "x"), shape, dtype_code),
        VectorTermBinding("x_cube", "binary", "mul", ("x_sq", "x"), shape, dtype_code),
        VectorTermBinding("cubic", "binary", "mul", ("x_cube", _GELU_TANH_CUBIC_COEFF), shape, dtype_code),
        VectorTermBinding("inner", "binary", "add", ("x", "cubic"), shape, dtype_code),
        VectorTermBinding("arg", "binary", "mul", ("inner", _GELU_SIGMOID_SCALE), shape, dtype_code),
        VectorTermBinding("gate", "unary", "sigmoid", ("arg",), shape, dtype_code),
        VectorTermBinding("gelu", "binary", "mul", ("x", "gate"), shape, dtype_code),
    )


def uses_unfused_geglu(plan: LayerPlan) -> bool:
    return (
        plan.ffn_activation in {"gelu_pytorch_tanh", "gelu_tanh"}
        or (plan.ffn_activation == "gelu" and (plan.has_sandwich_norm or plan.ffn == "moe"))
    )


def unfused_geglu_logical(
    *, op_id: str, deps: tuple[str, ...], rows: float, width: int, stage: int, layer: int,
    requests: tuple[str, ...], dtype: str, phase: str, split_projection: bool = False,
    activation: str = "gelu_tanh",
) -> tuple[LogicalOpNode, LogicalOpNode]:
    """Apply exact or tanh-approx GELU to the narrowed gate view and multiply by the up view in pure SSA."""
    gelu_mode = resolve_unfused_gelu_mode(activation)
    shape = (math.ceil(rows), width)
    gate_id, up_id = deps[0], deps[-1]
    dtype_code = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(prefix="", layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    if split_projection or len(deps) > 1:
        gate_view = builder.input("gate", shape, dtype_code, producer=NodeId(gate_id))
        up_view = builder.input("up", shape, dtype_code, producer=NodeId(up_id))
    else:
        packed = builder.input("packed", (shape[0], 2 * width), dtype_code, producer=NodeId(gate_id))
        gate_view = builder.narrow(packed, axis=1, start=0, length=width, shared_temporary=f"{op_id}.gate")
        up_view = builder.narrow(packed, axis=1, start=width, length=width, shared_temporary=f"{op_id}.up")
    gelu_terms = _unfused_gelu_terms(shape, dtype_code, gelu_mode)
    gelu_val = builder.vector_ssa(
        gelu_terms, ((PortName("x"), gate_view),),
        output_bindings=((PortName("gelu"), PortName("gelu")),), name=op_id + ".gelu", family=OpFamilyId("gelu"),
    )
    if not split_projection and len(deps) > 1:
        for extra_dep in deps[1:]:
            builder.add_control_dep(gelu_val, NodeId(extra_dep))
    builder.vector_ssa(
        (VectorTermBinding("product", "binary", "mul", ("x1", "x2"), shape, dtype_code),),
        ((PortName("x1"), gelu_val), (PortName("x2"), up_view)), name=op_id, family=OpFamilyId("elementwise"),
    )
    raw_gelu, raw_product = builder.emit_logical_nodes()
    gelu = replace(raw_gelu, execution=OpExecutionContract(
        pointwise=OpPointwiseContract(activation=Slot.of(gelu_mode)),
        lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Gelu"))),
    ))
    product = replace(raw_product, execution=OpExecutionContract(
        lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Mul"))),
    ))
    return gelu, product


def _swiglu_execution(kind: str, mode: op_enums.ActivationFusionMode) -> OpExecutionContract:
    return OpExecutionContract(
        pointwise=OpPointwiseContract(activation=Slot.of(op_enums.parse_activation_kind(kind))),
        fusion=OpFusionContract(activation_fusion_mode=Slot.of(mode)),
        lowering=OpLoweringContract(
            vector_launch_ownership=Slot.of("row_owned"),
            vector_sfu_primitive=Slot.of("P08_vec_sfu"),
        ),
    )


def situ_eager_chain_logical(
    *, plan: LayerPlan, op_id: str, deps: Iterable[str], rows: float, width: int,
    dtype: str, stage: int, requests: tuple[str, ...], phase: str,
    output_dtype: str | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Lower the eager chunk, separate FP32 conversions and exact SiTU arithmetic in pure SSA."""
    if plan.activation_situ_beta <= 0 or (
        plan.activation_situ_linear_beta.present and plan.activation_situ_linear_beta.value <= 0
    ):
        raise ModelingError("situ_activation_parameters_must_be_positive")
    fp32 = DTypeCode.FP32
    source_dtype = DTypeCode(dtype.replace("float", "fp"))
    target_dtype = DTypeCode(output_dtype.replace("float", "fp")) if output_dtype is not None else source_dtype
    shape, packed_shape = (math.ceil(rows), width), (math.ceil(rows), 2 * width)
    activation = ActivationScalarSpec("situ", beta=plan.activation_situ_beta, linear_beta=plan.activation_situ_linear_beta)
    native_symbols = {
        "convert": ("Cast", cann_symbols.Cast), "div": ("RealDiv", cann_symbols.Divs),
        "tanh": ("Tanh", cann_symbols.Tanh), "mul": ("Mul", cann_symbols.Mul), "sigmoid": ("Sigmoid", cann_symbols.Sigmoid),
    }
    source_deps = tuple(deps)
    builder = LogicalGraphBuilder(prefix="", layer_idx=plan.index, role=_logical_role(phase), stage=stage, requests=requests)
    values: dict[str, TensorValue] = {}
    if len(source_deps) > 1:
        gate_src = builder.input("gate_src", shape, source_dtype, producer=NodeId(source_deps[0]))
        up_src = builder.input("up_src", shape, source_dtype, producer=NodeId(source_deps[-1]))
    else:
        packed = builder.input("packed", packed_shape, source_dtype, producer=NodeId(source_deps[0]) if source_deps else None)
        gate_src = builder.narrow(packed, axis=1, start=0, length=width, shared_temporary=f"{op_id}.gate")
        up_src = builder.narrow(packed, axis=1, start=width, length=width, shared_temporary=f"{op_id}.up")
    extra_specs: dict[str, tuple[str, Slot[DTypeCode]]] = {}
    last_val: TensorValue | None = None

    def emit(term: VectorTermBinding, *, terminal: bool = False) -> None:
        nonlocal last_val
        refs = tuple(arg for arg in term.operands if isinstance(arg, str))
        named_inputs = tuple((PortName(ref), values[ref]) for ref in refs)
        name = op_id if terminal else f"{op_id}.{term.result}"
        native, symbol = native_symbols[term.operation]
        if term.operation == "mul" and len(refs) == 1:
            symbol = cann_symbols.Muls
        family = OpFamilyId("cast" if term.operation == "convert" else "elementwise")
        call = NativeCallDeclaration(abi_id=Slot.of(symbol), source=Slot.of(_SITU_DECLARATION_SOURCE), native_kinds=(native,))
        emitted = builder.vector_ssa(
            (term,), named_inputs, name=name, family=family, native_call=Slot.of(call),
            situ=Slot.of(activation), compute_dtype=Slot.of(fp32),
        )
        if last_val is not None and last_val.producer not in {val.producer for _, val in named_inputs}:
            builder.add_control_dep(emitted, last_val)
        semantic_family = term.operation if term.operation in {"sigmoid", "tanh"} else ""
        src_dt = Slot.of(term.conversion.value.src_dtype) if term.conversion.present else EMPTY_SLOT
        extra_specs[name] = (semantic_family, src_dt)
        values[term.result] = emitted
        last_val = emitted

    for branch, branch_src in (("gate", gate_src), ("up", up_src)):
        if source_dtype != fp32:
            values[f"{branch}_in"] = branch_src
            emit(vector_cast(branch, f"{branch}_in", shape, source_dtype, fp32))
        else:
            values[branch] = branch_src
    for term in situ_terms("gate", "up", shape, activation):
        emit(term, terminal=term.result == "situ_product" and target_dtype == fp32)
    if target_dtype != fp32:
        emit(vector_cast("cast_out", "situ_product", shape, fp32, target_dtype), terminal=True)

    pointwise = OpPointwiseContract(
        activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"),
    )
    out_nodes: list[LogicalOpNode] = []
    for node in builder.emit_logical_nodes():
        if node.op_id not in extra_specs:
            out_nodes.append(node)
            continue
        semantic_family, src_dt = extra_specs[node.op_id]
        lowering = node.execution.lowering
        if semantic_family:
            lowering = replace(lowering, semantic_family=Slot.of(OpFamilyId(semantic_family)))
        quant = replace(node.quant, input_dtype=src_dt) if src_dt.present else node.quant
        out_nodes.append(replace(node, execution=replace(node.execution, pointwise=pointwise, lowering=lowering), quant=quant))
    return tuple(out_nodes)


def situ_vector_semantics(
    source: TensorPortContract, payload: TensorPortContract, activation: ActivationScalarSpec, *,
    scales: Slot[TensorPortContract] = EMPTY_SLOT, group_size: int = 0,
) -> VectorSemantics:
    rows, width = payload.logical_shape
    shape = (rows, width)
    packed_shape = (rows, 2 * width)
    packed = TensorLayout.contiguous(packed_shape)
    dtype, fp32 = DTypeCode(source.dtype), DTypeCode.FP32
    terms: list[VectorTermBinding] = []
    for index, branch in enumerate(("gate", "up")):
        name = branch if dtype == fp32 else f"{branch}_narrow"
        terms.append(VectorTermBinding(
            name, "indexed_move", "slice", ("packed",), shape, dtype,
            source_index=Slot.of(bit_affine_index_map(packed.narrow(-1, index * width, width), dtype)) if rows else EMPTY_SLOT,
        ))
        if dtype != fp32:
            terms.append(vector_cast(branch, name, shape, dtype, fp32))
    terms.extend(situ_terms("gate", "up", shape, activation))
    outputs: tuple[tuple[PortName, TensorPortContract], ...]
    if scales.present:
        terms.append(vector_cast("situ_narrow", "situ_product", shape, fp32, dtype))
        terms.extend(mx_quant_terms("situ_narrow", shape, scales.value.logical_shape, DTypeCode(payload.dtype),
                                    group_size, input_dtype=dtype))
        outputs = ((PortName("mx_payload"), payload), (PortName("mx_scales"), scales.value))
    elif payload.dtype != fp32:
        terms.append(vector_cast("situ_output", "situ_product", shape, fp32, DTypeCode(payload.dtype)))
        outputs = ((PortName("situ_output"), payload),)
    else:
        outputs = ((PortName("situ_product"), payload),)
    return VectorSemantics(((PortName("packed"), source),), tuple(terms), outputs, situ=Slot.of(activation))


def declare_situ_quant_logical(
    nodes: Sequence[LogicalOpNode], *, key: str, activation: LogicalOpNode, consumer: LogicalOpNode,
    runtime: Software | None,
) -> tuple[tuple[LogicalOpNode, ...], ActivationScalarSpec | None]:
    """Attach the ``situ_quant`` membership onto the consumer SSA ``LogicalOpNode`` when eligible."""
    quant = consumer.quant
    if (activation.semantic_kind != "situ" or node_primary_dtype(activation) != DTypeCode.BF16 or not runtime
            or quant.activation_format not in (Slot.of(DTypeCode.FP8_E4M3), Slot.of(DTypeCode.FP8_E5M2))
            or quant.activation_scale_format.text_or("") != "fp8_e8m0"
            or not quant.activation_scale_bytes.value_or(0)
            or "activation_quantization" not in runtime.lowering_passes):
        return tuple(nodes), None
    algebra = activation.semantics.value if activation.semantics.present else None
    params = algebra.situ.value if isinstance(algebra, VectorSemantics) and algebra.situ.present else None
    if params is None or params.kind != "situ":
        raise ModelingError("situ_quant_requires_declared_activation_parameters")
    membership = StructureMembership(
        key, role=Slot.of("situ_quant"), block=Slot.of("ffn"), kind=Slot.of("situ"),
        member_ids=(NodeId(activation.op_id),),
    )
    updated = tuple(
        replace(node, execution=replace(node.execution, lowering=replace(
            node.execution.lowering,
            structure_subgraph_memberships=(*node.execution.lowering.structure_subgraph_memberships, membership),
        ))) if node.op_id == consumer.op_id else node
        for node in nodes
    )
    return updated, params


def _clipped_swiglu_launches_logical(
    node: LogicalOpNode, activation: ActivationScalarSpec,
) -> tuple[LogicalOpNode, ...]:
    rows, width = node_primary_shape(node)
    shape, dtype, limit = (rows, width), node_primary_dtype(node), activation.clamp_limit.value
    builder = LogicalGraphBuilder(
        prefix="", layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
    )
    prod_id = NodeId(node.data_deps[0]) if node.data_deps else None
    prod_port = PortName("output")
    if node.ports.input_bindings.present and len(node.ports.input_bindings.value) == 1:
        binding = node.ports.input_bindings.value[0]
        prod_id, prod_port = binding.producer, binding.port
    packed = builder.input("packed", (rows, 2 * width), dtype, producer=prod_id, port=prod_port)
    gate = builder.narrow(packed, axis=1, start=0, length=width, shared_temporary=f"{node.op_id}.gate")
    up = builder.narrow(packed, axis=1, start=width, length=width, shared_temporary=f"{node.op_id}.up")
    values: dict[str, TensorValue] = {"gate": gate, "up": up}
    last_val: TensorValue | None = None

    def emit(symbol: str, kernel: str, *terms: VectorTermBinding, terminal: bool = False) -> None:
        nonlocal last_val
        result = terms[-1].result
        internal = {term.result for term in terms}
        refs = tuple(dict.fromkeys((
            arg for term in terms for arg in term.operands if isinstance(arg, str) and arg not in internal
        ), True))
        named_inputs = tuple((PortName(ref), values[ref]) for ref in refs)
        call = NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(kernel,))
        emitted = builder.vector_ssa(
            terms, named_inputs, name=node.op_id if terminal else f"{node.op_id}.{result}",
            family=OpFamilyId("elementwise"), native_call=Slot.of(call), stream=node.stream, capture=node.capture,
        )
        if last_val is not None and last_val.producer not in {val.producer for _, val in named_inputs}:
            builder.add_control_dep(emitted, last_val)
        if terminal and node.ports.component_exit.value_or(False):
            builder.mark_component_exit(
                emitted,
                published_port=node.ports.published_call_output.value if node.ports.published_call_output.present else None,
            )
        values[result] = emitted
        last_val = emitted

    emit(cann_symbols.Clamp, "ClipByValueV2", VectorTermBinding("gate_clamp", "binary", "min", ("gate", limit), shape, dtype))
    emit(cann_symbols.Clamp, "ClipByValueV2",
         VectorTermBinding("up_clamp_lo", "binary", "max", ("up", -limit), shape, dtype),
         VectorTermBinding("up_clamp", "binary", "min", ("up_clamp_lo", limit), shape, dtype))
    emit(cann_symbols.Muls, "Muls", VectorTermBinding("gate_muls", "binary", "mul", ("gate_clamp", activation.alpha), shape, dtype))
    emit(cann_symbols.Sigmoid, "Sigmoid", VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate_muls",), shape, dtype))
    emit(cann_symbols.Mul, "Mul", VectorTermBinding("gate_mul", "binary", "mul", ("gate_clamp", "gate_sigmoid"), shape, dtype))
    emit(cann_symbols.Adds, "Add", VectorTermBinding("up_add", "binary", "add", ("up_clamp", activation.beta), shape, dtype))
    emit(cann_symbols.Mul, "Mul", VectorTermBinding("prod_mul", "binary", "mul", ("gate_mul", "up_add"), shape, dtype), terminal=True)

    emitted_nodes = builder.emit_logical_nodes()
    launches: list[LogicalOpNode] = []
    for index, step in enumerate(emitted_nodes):
        terminal = index == len(emitted_nodes) - 1
        ports = step.ports
        if index == 0 and node.ports.control_edges.present:
            ports = replace(ports, control_edges=Slot.of((*node.ports.control_edges.value, *ports.control_edges.value_or(()))))
        if terminal and node.ports.published_call_output.present and not ports.published_call_output.present:
            ports = replace(ports, published_call_output=node.ports.published_call_output)
        execution = replace(step.execution, moe=node.execution.moe) if terminal else step.execution
        launches.append(replace(step, ports=ports, execution=execution, sharding=node.sharding))
    return tuple(launches)


def expand_a5_clipped_swiglu_chain_logical(
    nodes: Iterable[LogicalOpNode], *, locked_ids: Collection[str] = (),
) -> tuple[LogicalOpNode, ...]:
    """Expand standalone A5 dense/shared ``clipped_swiglu`` SSA nodes to the 9-kernel chain."""
    locked = frozenset(locked_ids)
    expanded: list[LogicalOpNode] = []
    for node in nodes:
        semantics = node.semantics.value if node.semantics.present else None
        shape = node_primary_shape(node)
        if (node.semantic_kind != "swiglu" or node.op_id in locked or node.source_boundary
                or node.execution.moe.ffn_category.text_or("") not in {"dense", "dense_mlp", "mlp", "ffn", "shared_expert"}
                or node.execution.pointwise.clipped_swiglu_stage.present
                or node.execution.pointwise.activation.text_or("") == STEP5_SWIGLU_KIND
                or any(dep.startswith(f"{node.op_id}.") for dep in node.data_deps)
                or not isinstance(semantics, NormPointwiseSemantics)
                or semantics.activation.kind != "clipped_swiglu"
                or len(shape) != _GATED_ACTIVATION_RANK
                or min(shape) <= 0):
            expanded.append(node)
            continue
        expanded.extend(_clipped_swiglu_launches_logical(node, semantics.activation))
    return tuple(expanded)
