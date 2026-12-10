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
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    clipped_swiglu_gate_passes,
    clipped_swiglu_passes,
    mx_quant_terms,
    situ_terms,
    vector_cast,
)
from mindie_agent.sim.ir.logical_graph import LogicalRole
from mindie_agent.sim.ir.op_contracts import OpQuantContract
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
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.operators.vector.leaf import CLAMPED_SWIGLU_KIND, STEP5_SWIGLU_KIND
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    bit_affine_index_map,
)
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec

# Caller citations used when projecting source evidence.
_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')
_CALLER_MODEL_EXECUTOR_LAYERS_ACTIVATION_PY = SourceRef('', '', 'vllm/model_executor/layers/activation.py', '')

SITU_SOURCE = MappingProxyType({
    "repository": "vllm", "base_revision": "58d3918e3ea0a544ffedadad2ba84559e9c51d8f",
    "source_state": "clean_at_revision",
    "path": _CALLER_MODEL_EXECUTOR_LAYERS_ACTIVATION_PY.relative_path, "lines": (155, 184),
    "sha256": "157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3",
    "symbol": "SituAndMul.forward_native",
    "scope": "independent_source_semantics; not_capture_binary_identity",
})
SWIGLU_BETA_OFFSET_OPS_PER_ELEMENT = 1
_SWIGLU_OPS_PER_ELEMENT = 4
_GEGLU_OPS_PER_ELEMENT = 8
_FP32_BYTES = 4
_FUSED_GATED_HBM_MULTIPLIER = 3.0
_UNFUSED_CLIPPED_SWIGLU_HBM_MULTIPLIER = 9.0
_CLIPPED_GATE_CLAMP_OPS = 1
_CLIPPED_UP_CLAMP_OPS = 2
_CLIPPED_FINAL_MUL_OPS = 1
_GATED_ACTIVATION_RANK = 2
STEP5_SWIGLU_CLAMP_LIMIT = 7.0
_GELU_TANH_CUBIC_COEFF = 0.044715
_GELU_SIGMOID_SCALE = 2.0 * math.sqrt(2.0 / math.pi)


SITU_QUANT_SOURCE = MappingProxyType({
    "repository": _CALLER_ASCEND_CALLER_REPOSITORY.repository,
    "base_revision": "175ef4d49c2072f9233619636f0309f4f88b4e2c",
    "source_state": "added_in_index",
    "path": "csrc/moe/situ_mx_quant/op_host/situ_mx_quant_def.cpp",
    "lines": (20, 64),
    "sha256": "c4c9e30dd13cf759fc036b188360cb022e167ac209eeb5f86a020256e7d07367",
    "symbol": "SituMxQuant",
    "scope": "independent_source_semantics; not_capture_binary_identity",
})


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


def gated_activation(
    *, plan: LayerPlan, op_id: str, deps: Iterable[str], rows: float, width: int,
    dtype: str, stage: int, requests: tuple[str, ...], phase: str, recipe: str,
) -> OpSpec:
    activation = plan.ffn_activation
    deps = tuple(deps)
    # Ascend AIV upcasts BF16/FP16 gated activations to FP32 (4B/elem) in UB.
    semantics: Slot[NormPointwiseSemantics] = EMPTY_SLOT
    execution = OpExecutionContract()
    if activation == "swigluoai" or (activation == "silu" and plan.swiglu_limit > 0):
        # Clamped gate: min(gate, limit), clamp(up, -limit, limit) and the
        # sigmoid gate.  Plain SiLU keeps alpha=1/beta=0; only ``swigluoai``
        # declares the OAI alpha/beta scalars.
        # The physical family stays the gated SwiGLU vector pipeline; the
        # recipe and metadata carry the exact OAI/clamped expression.
        family = "swiglu"
        alpha = float(plan.swiglu_alpha)
        beta = float(plan.swiglu_beta)
        limit = float(plan.swiglu_limit)
        if limit <= 0:
            raise ModelingError("clamped_ffn_activation_requires_positive_limit")
        if activation == "swigluoai" and not alpha > 0.0:
            raise ModelingError("swigluoai_requires_positive_alpha")
        per_element = clipped_swiglu_passes(alpha, beta)
        if activation == "swigluoai":
            clamped_kind = "swigluoai"
        elif math.isclose(limit, STEP5_SWIGLU_CLAMP_LIMIT):
            clamped_kind = STEP5_SWIGLU_KIND
        else:
            clamped_kind = CLAMPED_SWIGLU_KIND
        recipe = recipe.replace("swiglu", clamped_kind)
        semantics = Slot.of(_activation_semantics(ActivationScalarSpec(
            "clipped_swiglu", alpha=alpha, beta=beta, clamp_limit=Slot.of(limit),
        )))
        execution = _swiglu_execution(clamped_kind, "fused_clipped_swiglu", use_sfu=True)
        if clamped_kind != STEP5_SWIGLU_KIND and len(deps) == 1 and dtype in {"bf16", "fp16"}:
            rows_rounded = math.ceil(rows)
            call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.ClippedSwiglu), native_kinds=("ClippedSwiglu",),
                inputs=(TensorGeometry(
                    PortName("x"), dtype=Slot.of(DTypeCode(dtype)), shape=Slot.of((rows_rounded, 2 * width)),
                ),),
                outputs=(TensorGeometry(
                    PortName("y"), dtype=Slot.of(DTypeCode(dtype)), shape=Slot.of((rows_rounded, width)),
                ),),
            )
            execution = replace(
                execution,
                pointwise=replace(
                    execution.pointwise, activation=Slot.of(op_enums.parse_activation_kind(CLAMPED_SWIGLU_KIND)),
                ),
                lowering=replace(execution.lowering, native_implementation=Slot.of(call)),
            )
    elif activation == "silu":
        family, per_element = "swiglu", _SWIGLU_OPS_PER_ELEMENT
        semantics = Slot.of(_activation_semantics(ActivationScalarSpec("swiglu")))
        execution = _swiglu_execution(activation, "fused_swiglu", use_sfu=True)
    elif activation in {"gelu", "geglu", "gelu_tanh", "gelu_pytorch_tanh"}:
        # Tanh-approximated GeGLU includes both the GELU and product work.
        family, per_element = "geglu", _GEGLU_OPS_PER_ELEMENT
        semantics = Slot.of(_activation_semantics(ActivationScalarSpec("geglu")))
        execution = OpExecutionContract(pointwise=OpPointwiseContract(activation=Slot.of(op_enums.parse_activation_kind(activation))))
    elif activation == "situ":
        if plan.activation_situ_beta <= 0 or (
                plan.activation_situ_linear_beta.present
                and plan.activation_situ_linear_beta.value <= 0):
            raise ModelingError("situ_activation_parameters_must_be_positive")
        family = "situ"
        # Two input casts, output cast, divide/tanh/scale/sigmoid/products;
        # the optional up-branch soft clip adds divide, tanh and multiply.
        situ = ActivationScalarSpec("situ", beta=plan.activation_situ_beta, linear_beta=plan.activation_situ_linear_beta)
        per_element = situ.operations_per_element()
        semantics = Slot.of(_activation_semantics(situ))
        execution = _situ_execution()
    else:
        raise ModelingError(f"unsupported_gated_ffn_activation:{activation}")
    count = rows * width
    op = vector_op(
        op_id=op_id, deps=deps, stage=stage, layer=plan.index, requests=requests,
        elements=math.ceil(count), ops_per_element=per_element,
        vector_ops_override=Slot.of(per_element * count), dtype=dtype, family=family,
        phase=phase, recipe=recipe.replace("swiglu", family),
        shape=Slot.of((math.ceil(rows), width)),
        execution=execution,
        quant_contract=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32)),
        read_bytes_override=Slot.of(2 * count * dtype_bytes(dtype)),
        write_bytes_override=Slot.of(count * dtype_bytes(dtype)),
    )
    if semantics.present and (situ_activation := semantics.value.activation).kind == "situ":
        shape = (math.ceil(rows), width)
        packed = (shape[0], 2 * width)
        item = dtype_bytes(dtype)
        dtype_code = parse_dtype_code(dtype)
        source = TensorPortContract("x", "ND", dtype_code, packed, packed, math.ceil(math.prod(packed) * item),
                                    math.ceil(math.prod(packed) * item))
        output = TensorPortContract("output", "ND", dtype_code, shape, shape, math.ceil(math.prod(shape) * item),
                                    math.ceil(math.prod(shape) * item))
        return op.with_semantics(situ_vector_semantics(source, output, situ_activation))
    return op.with_semantics(semantics.value) if semantics.present else op


def uses_unfused_geglu(plan: LayerPlan) -> bool:
    # The sandwich-norm adapter canonicalizes hidden_activation to "gelu".
    return plan.ffn_activation == "gelu_pytorch_tanh" or (
        plan.has_sandwich_norm and plan.ffn_activation == "gelu"
    )


def unfused_geglu(
    *, op_id: str, deps: tuple[str, ...], rows: float, width: int, stage: int, layer: int,
    requests: tuple[str, ...], dtype: str, phase: str, split_projection: bool = False,
) -> list[OpSpec]:
    """Apply GELU to the narrowed gate view and multiply by the up-projection view."""
    shape = (math.ceil(rows), width)
    gate_id, up_id = deps[0], deps[-1]
    dtype_code = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(
        prefix="", layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    if split_projection or len(deps) > 1:
        gate_view = builder.input("gate", shape, dtype_code, producer=NodeId(gate_id))
        up_view = builder.input("up", shape, dtype_code, producer=NodeId(up_id))
    else:
        packed = builder.input(
            "packed", (shape[0], 2 * width), dtype_code, producer=NodeId(gate_id),
        )
        gate_view = builder.narrow(packed, axis=1, start=0, length=width, shared_temporary=f"{op_id}.gate")
        up_view = builder.narrow(packed, axis=1, start=width, length=width, shared_temporary=f"{op_id}.up")
    # gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    #              = x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 * x^3))
    gelu_terms = (
        VectorTermBinding("x_sq", "binary", "mul", ("x", "x"), shape, dtype_code),
        VectorTermBinding("x_cube", "binary", "mul", ("x_sq", "x"), shape, dtype_code),
        VectorTermBinding("cubic", "binary", "mul", ("x_cube", _GELU_TANH_CUBIC_COEFF), shape, dtype_code),
        VectorTermBinding("inner", "binary", "add", ("x", "cubic"), shape, dtype_code),
        VectorTermBinding("arg", "binary", "mul", ("inner", _GELU_SIGMOID_SCALE), shape, dtype_code),
        VectorTermBinding("gate", "unary", "sigmoid", ("arg",), shape, dtype_code),
        VectorTermBinding("gelu", "binary", "mul", ("x", "gate"), shape, dtype_code),
    )
    gelu_val = builder.vector_ssa(
        gelu_terms, ((PortName("x"), gate_view),),
        output_bindings=((PortName("gelu"), PortName("gelu")),),
        name=op_id + ".gelu", recipe="geglu_gelu", family=OpFamilyId("gelu"),
    )
    if not split_projection and len(deps) > 1:
        for extra_dep in deps[1:]:
            builder.add_control_dep(gelu_val, NodeId(extra_dep))
    builder.vector_ssa(
        (VectorTermBinding("product", "binary", "mul", ("x1", "x2"), shape, dtype_code),),
        ((PortName("x1"), gelu_val), (PortName("x2"), up_view)),
        name=op_id, recipe="geglu_product", family=OpFamilyId("elementwise"),
    )
    bridged_gelu, bridged_product = builder.emit_op_spec_bridge()
    gelu = replace(
        bridged_gelu,
        phase=phase,
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(activation=Slot.of("gelu_tanh")),
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Gelu"))),
        ),
    )
    product = replace(
        bridged_product,
        phase=phase,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Mul"))),
        ),
    )
    return [gelu, product]


def _swiglu_execution(
    kind: str, mode: op_enums.ActivationFusionMode, *, stage: Slot[op_enums.ClippedSwigluStage] = EMPTY_SLOT,
    native_kinds: tuple[str, ...] = (),
    row_owned: bool = True, use_sfu: bool = False,
) -> OpExecutionContract:
    return OpExecutionContract(
        pointwise=OpPointwiseContract(
            activation=Slot.of(op_enums.parse_activation_kind(kind)), clipped_swiglu_stage=stage,
        ),
        fusion=OpFusionContract(activation_fusion_mode=Slot.of(mode)),
        lowering=OpLoweringContract(
            native_kinds=tuple(SymbolName(name) for name in native_kinds),
            vector_launch_ownership=Slot.of("row_owned") if row_owned else EMPTY_SLOT,
            vector_sfu_primitive=Slot.of("P08_vec_sfu") if use_sfu else EMPTY_SLOT,
        ),
    )


def clipped_swiglu_eager_chain(
    *, plan: LayerPlan, op_id: str, deps: Iterable[str], rows: float, width: int,
    dtype: str, stage: int, requests: tuple[str, ...], phase: str, recipe: str,
) -> tuple[OpSpec, ...]:
    """Materialized 4-launch, 3-pass HBM eager chain for unfused ``swigluoai``/clamped SwiGLU.

    Keeps unfused eager ``ClipByValue`` + ``Sigmoid``/``Mul`` + ``Add``/``Mul``
    strictly distinct from fused ``aclnnSwiGlu`` / ``aclnnClippedSwiglu``:
    total HBM traffic is ``9 * rows * width * elem_bytes`` (3x fused ``3 * rows * width * elem_bytes``)
    across 4 kernel launches while conserving exact ``clipped_swiglu_passes(alpha, beta)``.
    """
    activation = plan.ffn_activation
    alpha = float(plan.swiglu_alpha)
    beta = float(plan.swiglu_beta)
    limit = float(plan.swiglu_limit)
    if limit <= 0.0:
        raise ModelingError("clamped_ffn_activation_requires_positive_limit")
    if activation == "swigluoai" and not alpha > 0.0:
        raise ModelingError("swigluoai_requires_positive_alpha")
    if activation == "swigluoai":
        clamped_kind = "swigluoai"
    elif math.isclose(limit, STEP5_SWIGLU_CLAMP_LIMIT):
        clamped_kind = STEP5_SWIGLU_KIND
    else:
        clamped_kind = CLAMPED_SWIGLU_KIND
    count = rows * width
    count_elems = math.ceil(count)
    row_dim = math.ceil(rows)
    elem_b = dtype_bytes(dtype)
    tensor_bytes = count * elem_b
    semantics = _activation_semantics(ActivationScalarSpec(
        "clipped_swiglu", alpha=alpha, beta=beta, clamp_limit=Slot.of(limit),
    ))
    fusion_mode: op_enums.ActivationFusionMode = "unfused_clipped_swiglu_eager_chain"
    clamp_gate = vector_op(
        op_id=f"{op_id}.clamp_gate",
        deps=tuple(deps),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=_CLIPPED_GATE_CLAMP_OPS,
        vector_ops_override=Slot.of(_CLIPPED_GATE_CLAMP_OPS * count),
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_clamp_gate",
        shape=Slot.of((row_dim, width)),
        read_bytes_override=Slot.of(tensor_bytes),
        write_bytes_override=Slot.of(tensor_bytes),
        execution=_swiglu_execution(
            clamped_kind, fusion_mode, stage=Slot.of("clamp_gate"),
            native_kinds=("ClipByValue",), row_owned=False, use_sfu=False,
        ),
        quant_contract=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32)),
    )
    up_ops = _CLIPPED_UP_CLAMP_OPS + (SWIGLU_BETA_OFFSET_OPS_PER_ELEMENT if beta else 0)
    up_kinds = ("ClipByValue", "Add") if beta else ("ClipByValue",)
    clamp_up = vector_op(
        op_id=f"{op_id}.clamp_up",
        deps=tuple(deps),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=up_ops,
        vector_ops_override=Slot.of(up_ops * count),
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_clamp_up",
        shape=Slot.of((row_dim, width)),
        read_bytes_override=Slot.of(tensor_bytes),
        write_bytes_override=Slot.of(tensor_bytes),
        execution=_swiglu_execution(
            clamped_kind, fusion_mode, stage=Slot.of("clamp_up"),
            native_kinds=up_kinds, row_owned=False, use_sfu=False,
        ),
        quant_contract=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32)),
    )
    gate_sig_ops = clipped_swiglu_gate_passes(alpha)
    gate_sigmoid = vector_op(
        op_id=f"{op_id}.gate_sigmoid",
        deps=(clamp_gate.op_id,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=gate_sig_ops,
        vector_ops_override=Slot.of(gate_sig_ops * count),
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_sigmoid",
        shape=Slot.of((row_dim, width)),
        read_bytes_override=Slot.of(tensor_bytes),
        write_bytes_override=Slot.of(tensor_bytes),
        execution=_swiglu_execution(
            clamped_kind, fusion_mode, stage=Slot.of("gate_sigmoid"),
            native_kinds=("Mul", "Sigmoid", "Mul") if alpha != 1.0 else ("Sigmoid", "Mul"), row_owned=True, use_sfu=True,
        ),
        quant_contract=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32)),
    )
    prod_mul = vector_op(
        op_id=op_id,
        deps=(gate_sigmoid.op_id, clamp_up.op_id),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=_CLIPPED_FINAL_MUL_OPS,
        vector_ops_override=Slot.of(_CLIPPED_FINAL_MUL_OPS * count),
        dtype=dtype,
        family="swiglu",
        phase=phase,
        recipe=recipe.replace("swiglu", clamped_kind),
        shape=Slot.of((row_dim, width)),
        read_bytes_override=Slot.of(2 * tensor_bytes),
        write_bytes_override=Slot.of(tensor_bytes),
        execution=_swiglu_execution(
            clamped_kind, fusion_mode, stage=Slot.of("prod_mul"),
            native_kinds=("Mul",), row_owned=True, use_sfu=False,
        ),
        quant_contract=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32)),
    )
    return (
        clamp_gate.with_semantics(semantics), clamp_up.with_semantics(semantics),
        gate_sigmoid.with_semantics(semantics), prod_mul.with_semantics(semantics),
    )


def situ_eager_chain(
    *, plan: LayerPlan, op_id: str, deps: Iterable[str], rows: float, width: int,
    dtype: str, stage: int, requests: tuple[str, ...], phase: str,
    output_dtype: str | None = None,
) -> tuple[OpSpec, ...]:
    """Lower the eager chunk, separate FP32 conversions and exact SiTU arithmetic."""
    if plan.activation_situ_beta <= 0 or (
        plan.activation_situ_linear_beta.present and plan.activation_situ_linear_beta.value <= 0
    ):
        raise ModelingError("situ_activation_parameters_must_be_positive")
    fp32 = DTypeCode.FP32
    source_dtype = DTypeCode(dtype.replace("float", "fp"))
    target_dtype = DTypeCode(output_dtype.replace("float", "fp")) if output_dtype is not None else source_dtype
    shape = (math.ceil(rows), width)
    packed_shape = (shape[0], 2 * width)
    activation = ActivationScalarSpec("situ", beta=plan.activation_situ_beta, linear_beta=plan.activation_situ_linear_beta)
    native_symbols = {
        "convert": ("Cast", cann_symbols.Cast),
        "div": ("RealDiv", cann_symbols.Divs), "tanh": ("Tanh", cann_symbols.Tanh),
        "mul": ("Mul", cann_symbols.Mul), "sigmoid": ("Sigmoid", cann_symbols.Sigmoid),
    }
    source_deps = tuple(deps)
    builder = LogicalGraphBuilder(
        prefix="", layer_idx=plan.index, role=_logical_role(phase), stage=stage, requests=requests,
    )
    values: dict[str, TensorValue] = {}
    if len(source_deps) > 1:
        gate_src = builder.input("gate_src", shape, source_dtype, producer=NodeId(source_deps[0]))
        up_src = builder.input("up_src", shape, source_dtype, producer=NodeId(source_deps[-1]))
    else:
        packed = builder.input(
            "packed", packed_shape, source_dtype,
            producer=NodeId(source_deps[0]) if source_deps else None,
        )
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
        call = NativeCallDeclaration(
            abi_id=Slot.of(symbol), source=Slot.of(_SITU_DECLARATION_SOURCE), native_kinds=(native,),
        )
        emitted = builder.vector_ssa(
            (term,), named_inputs, name=name, recipe=f"situ_{term.result}", family=family,
            native_call=Slot.of(call), situ=Slot.of(activation), compute_dtype=Slot.of(fp32),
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
            in_name = f"{branch}_in"
            values[in_name] = branch_src
            emit(vector_cast(branch, in_name, shape, source_dtype, fp32))
        else:
            values[branch] = branch_src
    for term in situ_terms("gate", "up", shape, activation):
        emit(term, terminal=term.result == "situ_product" and target_dtype == fp32)
    if target_dtype != fp32:
        emit(vector_cast("cast_out", "situ_product", shape, fp32, target_dtype), terminal=True)

    pointwise = OpPointwiseContract(
        activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"),
    )
    bridged: list[OpSpec] = []
    for spec in builder.emit_op_spec_bridge():
        if spec.op_id not in extra_specs:
            bridged.append(replace(spec, phase=phase) if spec.phase != phase else spec)
            continue
        semantic_family, src_dt = extra_specs[spec.op_id]
        lowering = spec.execution.lowering
        if semantic_family:
            lowering = replace(lowering, semantic_family=Slot.of(OpFamilyId(semantic_family)))
        execution = replace(spec.execution, pointwise=pointwise, lowering=lowering)
        quant = replace(spec.quant, input_dtype=src_dt) if src_dt.present else spec.quant
        bridged.append(replace(spec, phase=phase, execution=execution, quant=quant))
    return tuple(bridged)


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


def declare_situ_quant(
    ops: list[OpSpec], *, key: str, activation: OpSpec, consumer: OpSpec,
    runtime: Software | None, rows: float, width: int,
) -> None:
    """The ordinary conversion pass supplies the output quantizer membership."""
    quant = consumer.quant
    if (activation.family != "situ" or activation.dtype != "bf16" or not runtime
            or quant.activation_format not in (Slot.of(DTypeCode.FP8_E4M3), Slot.of(DTypeCode.FP8_E5M2))
            or quant.activation_scale_format.text_or("") != "fp8_e8m0"
            or not quant.activation_scale_bytes.value_or(0)
            or "activation_quantization" not in runtime.lowering_passes):
        return
    algebra = activation.semantics.value if activation.semantics.present else None
    params = algebra.situ.value if isinstance(algebra, VectorSemantics) and algebra.situ.present else None
    if params is None or params.kind != "situ":
        raise ModelingError("situ_quant_requires_declared_activation_parameters")
    membership = StructureMembership(
        key, role=Slot.of("situ_quant"), block=Slot.of("ffn"), kind=Slot.of("situ"),
        member_ids=(NodeId(activation.op_id),),
    )
    for index, op in enumerate(ops):
        if op.op_id == consumer.op_id:
            lowering = op.execution.lowering
            ops[index] = op.with_execution(replace(op.execution, lowering=replace(
                lowering, structure_subgraph_memberships=(*lowering.structure_subgraph_memberships, membership),
            )))
    declare_group(
        ops, key=key, role="situ_quant", family="situ",
        members=(activation.op_id,), entries=(activation.op_id,), anchor=activation.op_id,
        block="ffn", scope_role="body",
        view=freeze_json(project_json({"rows": rows, "width": width, "input_dtype": activation.dtype,
              "output_dtype": quant.activation_format.value.value,
              "scale_dtype": quant.activation_scale_format.value,
              "scale_shape": quant.activation_scale_shape.value_or(()),
              "beta": params.beta,
              "linear_beta": params.linear_beta.value if params.linear_beta.present else JsonNull.NULL,
              "activate_left": True, "axis": -1})),
        implementation=freeze_json(project_json({"native_kind": "SituMxQuant", "selection": None,
                        "conditions": {"scalar_activation_and_quantization_modes_not_observed": True}})),
        source=freeze_json(project_json(SITU_QUANT_SOURCE)),
        coverage=freeze_json(project_json({"kind": "complete_subgraph",
                  "limitations": ["native_scalar_parameters_and_quantization_layout_not_observed"]})))


def _clipped_swiglu_launches(op: OpSpec, activation: ActivationScalarSpec) -> tuple[OpSpec, ...]:
    rows, width = op.local_shape
    shape = (rows, width)
    dtype = DTypeCode(op.dtype)
    limit = activation.clamp_limit.value
    builder = LogicalGraphBuilder(
        prefix="", layer_idx=op.layer, role=_logical_role(op.phase), stage=op.stage, requests=op.requests,
    )
    prod_id = NodeId(op.deps[0]) if op.deps else None
    prod_port = PortName("output")
    if op.ports.input_bindings.present and len(op.ports.input_bindings.value) == 1:
        binding = op.ports.input_bindings.value[0]
        prod_id, prod_port = binding.producer, binding.port
    packed = builder.input("packed", (rows, 2 * width), dtype, producer=prod_id, port=prod_port)
    gate = builder.narrow(packed, axis=1, start=0, length=width, shared_temporary=f"{op.op_id}.gate")
    up = builder.narrow(packed, axis=1, start=width, length=width, shared_temporary=f"{op.op_id}.up")
    values: dict[str, TensorValue] = {"gate": gate, "up": up}
    last_val: TensorValue | None = None

    def emit(symbol: str, kernel: str, *terms: VectorTermBinding, terminal: bool = False) -> None:
        nonlocal last_val
        result = terms[-1].result
        internal = {term.result for term in terms}
        refs = tuple(dict.fromkeys(
            arg for term in terms for arg in term.operands if isinstance(arg, str) and arg not in internal
        ))
        named_inputs = tuple((PortName(ref), values[ref]) for ref in refs)
        call = NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(kernel,))
        emitted = builder.vector_ssa(
            terms, named_inputs, name=op.op_id if terminal else f"{op.op_id}.{result}",
            recipe=result, family=OpFamilyId("elementwise"), native_call=Slot.of(call),
            stream=op.stream, capture=op.capture,
        )
        if last_val is not None and last_val.producer not in {val.producer for _, val in named_inputs}:
            builder.add_control_dep(emitted, last_val)
        if terminal and op.ports.component_exit.value_or(False):
            builder.mark_component_exit(
                emitted,
                published_port=op.ports.published_call_output.value if op.ports.published_call_output.present else None,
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

    bridged = builder.emit_op_spec_bridge()
    launches: list[OpSpec] = []
    for index, step in enumerate(bridged):
        terminal = index == len(bridged) - 1
        ports = step.ports
        if index == 0 and op.ports.control_edges.present:
            existing_ctrl = ports.control_edges.value_or(())
            ports = replace(ports, control_edges=Slot.of((*op.ports.control_edges.value, *existing_ctrl)))
        if terminal and op.ports.published_call_output.present and not ports.published_call_output.present:
            ports = replace(ports, published_call_output=op.ports.published_call_output)
        execution = replace(step.execution, moe=op.execution.moe) if terminal else step.execution
        launches.append(replace(
            step, phase=op.phase, ports=ports, execution=execution, sharding=op.sharding,
        ))
    return tuple(launches)


def expand_a5_clipped_swiglu_chain(ops: Iterable[OpSpec]) -> tuple[OpSpec, ...]:
    """Expand standalone A5 dense/shared ``clipped_swiglu`` to the 9-kernel ``device_op.py:1525`` chain."""
    expanded: list[OpSpec] = []
    for op in ops:
        semantics = op.semantics.value if op.semantics.present else None
        if (op.family != "swiglu" or op.plan_required or op.source_boundary
                or op.execution.moe.ffn_category.text_or("") not in {"dense", "dense_mlp", "mlp", "ffn", "shared_expert"}
                or op.execution.pointwise.clipped_swiglu_stage.present
                or any(dep.startswith(f"{op.op_id}.") for dep in op.deps)
                or not isinstance(semantics, NormPointwiseSemantics)
                or semantics.activation.kind != "clipped_swiglu"
                or len(op.local_shape) != _GATED_ACTIVATION_RANK
                or min(op.local_shape) <= 0):
            expanded.append(op)
            continue
        expanded.extend(_clipped_swiglu_launches(op, semantics.activation))
    return tuple(expanded)
