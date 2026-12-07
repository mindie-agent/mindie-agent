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
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    StructureMembership,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_semantics import ActivationScalarSpec, NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.operators.vector.leaf import CLAMPED_SWIGLU_KIND, STEP5_SWIGLU_KIND
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
    from mindie_agent.sim.ir.total_values import JsonObject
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
#: A clamped gated activation adds ``min(gate, limit)`` and the two-sided
#: ``clamp(up, -limit, limit)`` before the gate product.  ``swigluoai`` adds the
#: declared ``alpha * g`` scaling and ``(u + beta)`` offset on top of that.
SWIGLU_CLAMP_OPS_PER_ELEMENT = 3
SWIGLU_ALPHA_SCALE_OPS_PER_ELEMENT = 1
SWIGLU_BETA_OFFSET_OPS_PER_ELEMENT = 1
SWIGLU_GATE_SIGMOID_OPS_PER_ELEMENT = 4
SWIGLU_PRODUCT_OPS_PER_ELEMENT = 2
_SWIGLU_OPS_PER_ELEMENT = 4
_GEGLU_OPS_PER_ELEMENT = 8
_SITU_OPS_PER_ELEMENT = 9
_SITU_UP_CLIP_OPS_PER_ELEMENT = 3
_FP32_BYTES = 4
_FUSED_GATED_HBM_MULTIPLIER = 3.0
_UNFUSED_CLIPPED_SWIGLU_HBM_MULTIPLIER = 9.0
_CLIPPED_GATE_CLAMP_OPS = 1
_CLIPPED_UP_CLAMP_OPS = 2
_CLIPPED_FINAL_MUL_OPS = 1
_SITU_EAGER_CAST_OPS = 1
_SITU_EAGER_SLICE_OPS = 1
_SITU_EAGER_DIV_OPS = 1
_SITU_EAGER_TANH_OPS = 2
_SITU_EAGER_MUL_OPS = 1
_SITU_EAGER_SIGMOID_OPS = 4
_SITU_EAGER_PAIR_TENSORS = 2
STEP5_SWIGLU_CLAMP_LIMIT = 7.0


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


@dataclass(frozen=True, slots=True)
class _SituActivation(ActivationScalarSpec):
    """SiTU parameters used by the frontend and its fused quantizer declaration."""

    linear_beta: Slot[float] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **ActivationScalarSpec.canonical_fields(self, encode),
            "kind": "situ", "linear_beta": encode(self.linear_beta),
        }


def _situ_semantics(plan: LayerPlan) -> NormPointwiseSemantics:
    return _activation_semantics(_SituActivation(
        "none", beta=plan.activation_situ_beta, linear_beta=plan.activation_situ_linear_beta,
    ))


def _situ_execution(native_kind: str = "") -> OpExecutionContract:
    return OpExecutionContract(
        pointwise=OpPointwiseContract(
            activation=Slot.of("situ"), formula=Slot.of("beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"),
        ),
        lowering=OpLoweringContract(
            native_source=Slot.of(_SITU_DECLARATION_SOURCE),
            native_kind=Slot.of(SymbolName(native_kind)) if native_kind else EMPTY_SLOT,
        ),
    )


def _clamped_activation_ops(alpha: float, beta: float) -> int:
    """Exact scalar expression count of the declared clamped gate product."""
    return (SWIGLU_CLAMP_OPS_PER_ELEMENT
            + (SWIGLU_ALPHA_SCALE_OPS_PER_ELEMENT if alpha != 1.0 else 0)
            + SWIGLU_GATE_SIGMOID_OPS_PER_ELEMENT
            + (SWIGLU_BETA_OFFSET_OPS_PER_ELEMENT if beta else 0)
            + SWIGLU_PRODUCT_OPS_PER_ELEMENT)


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
        per_element = _clamped_activation_ops(alpha, beta)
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
        per_element = _SITU_OPS_PER_ELEMENT + (
            _SITU_UP_CLIP_OPS_PER_ELEMENT if plan.activation_situ_linear_beta.present else 0)
        semantics = Slot.of(_situ_semantics(plan))
        execution = _situ_execution()
    else:
        raise ModelingError(f"unsupported_gated_ffn_activation:{activation}")
    count = rows * width
    op = vector_op(
        op_id=op_id, deps=tuple(deps), stage=stage, layer=plan.index, requests=requests,
        elements=math.ceil(count), ops_per_element=per_element,
        vector_ops_override=Slot.of(per_element * count), dtype=dtype, family=family,
        phase=phase, recipe=recipe.replace("swiglu", family),
        shape=Slot.of((math.ceil(rows), width)),
        execution=execution,
        quant_contract=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32)),
        read_bytes_override=Slot.of(2 * count * dtype_bytes(dtype)),
        write_bytes_override=Slot.of(count * dtype_bytes(dtype)),
    )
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
    """Materialize the GELU input and multiply by the up-projection view."""
    shape = (math.ceil(rows), width)
    count = rows * width
    tensor_bytes = count * dtype_bytes(dtype)
    gate_id, up_id = deps[0], deps[-1]
    ops: list[OpSpec] = []
    up_layout = Slot[TensorLayoutDeclaration]()
    if not split_projection:
        packed_shape = (shape[0], 2 * width)
        gate_layout = TensorLayoutDeclaration(
            shape=Slot.of(shape), storage_shape=Slot.of(packed_shape), strides=(packed_shape[-1], 1),
        )
        sliced = vector_op(
            op_id=op_id + ".slice", deps=deps, stage=stage, layer=layer, requests=requests,
            elements=math.ceil(count), ops_per_element=0, dtype=dtype, phase=phase,
            family="tensor_copy", recipe="tensor_slice", shape=Slot.of(shape),
            read_bytes_override=Slot.of(tensor_bytes), write_bytes_override=Slot.of(tensor_bytes),
            ports=OpPortContract(
                source_layout=Slot.of(gate_layout),
                target_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(shape))),
                input_shape=Slot.of(packed_shape), output_shape=Slot.of(shape),
            ),
            execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Slice")))),
        )
        ops.append(sliced)
        gate_id = sliced.op_id
        up_layout = Slot.of(replace(gate_layout, offset=width))
    gelu = vector_op(
        op_id=op_id + ".gelu", deps=(gate_id,), stage=stage, layer=layer, requests=requests,
        elements=math.ceil(count), ops_per_element=_GEGLU_OPS_PER_ELEMENT - 1, dtype=dtype, phase=phase,
        family="gelu", recipe="geglu_gelu", shape=Slot.of(shape),
        read_bytes_override=Slot.of(tensor_bytes), write_bytes_override=Slot.of(tensor_bytes),
        semantics=Slot.of(_activation_semantics(ActivationScalarSpec("gelu_tanh"))),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            native_kind=Slot.of(SymbolName("Gelu")),
        )),
    )
    product = vector_op(
        op_id=op_id, deps=(gelu.op_id, up_id), stage=stage, layer=layer, requests=requests,
        elements=math.ceil(count), ops_per_element=1, dtype=dtype, phase=phase,
        family="elementwise", recipe="geglu_product", shape=Slot.of(shape),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Mul")))),
        read_bytes_override=Slot.of(2 * tensor_bytes), write_bytes_override=Slot.of(tensor_bytes),
        ports=OpPortContract(tensor_inputs=(
            TensorGeometry(PortName("x1"), shape=Slot.of(shape)),
            TensorGeometry(PortName("x2"), shape=Slot.of(shape), layout=up_layout),
        )),
    )
    return [*ops, gelu, product]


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
    across 4 kernel launches while conserving exact ``_clamped_activation_ops(alpha, beta)``.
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
    gate_sig_ops = (
        SWIGLU_GATE_SIGMOID_OPS_PER_ELEMENT
        + (SWIGLU_ALPHA_SCALE_OPS_PER_ELEMENT if alpha != 1.0 else 0)
        + _CLIPPED_FINAL_MUL_OPS
    )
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
    """Unfused PyTorch eager ``SituAndMul.forward_native`` FP32 ``aclnn*`` chain.

    Matches real ``torch_npu`` kernel dispatch (14 kernels with ``linear_beta``
    up-clipping, 11 without for BF16/FP16; 12 / 9 for FP32 where ``.float()``
    and ``.to(x.dtype)`` are no-ops): [Cast(in->f32) ->] Slice(gate) -> RealDiv
    -> Tanh -> Muls -> Slice(gate) -> Sigmoid -> Mul -> Slice(up) -> [RealDiv
    -> Tanh -> Muls] -> Mul [-> Cast(f32->out)].
    """
    if plan.activation_situ_beta <= 0 or (
            plan.activation_situ_linear_beta.present
            and plan.activation_situ_linear_beta.value <= 0):
        raise ModelingError("situ_activation_parameters_must_be_positive")
    out_dtype = dtype if output_dtype is None else output_dtype
    in_is_fp32 = str(dtype).strip().lower() in {"fp32", "float32"}
    out_is_fp32 = str(out_dtype).strip().lower() in {"fp32", "float32"}
    count = rows * width
    count_elems = math.ceil(count)
    pair_elems = math.ceil(_SITU_EAGER_PAIR_TENSORS * count)
    row_dim = math.ceil(rows)
    act_bytes = dtype_bytes(dtype)
    out_bytes = dtype_bytes(out_dtype)
    fp32_half = count * _FP32_BYTES
    fp32_pair = _SITU_EAGER_PAIR_TENSORS * fp32_half
    act_pair = _SITU_EAGER_PAIR_TENSORS * count * act_bytes
    out_half = count * out_bytes
    semantics = _situ_semantics(plan)

    def _emit(
        suffix: str, step_deps: Iterable[str], *, family: str, recipe: str, elems: int,
        work_elems: float, ops_per_elem: float, step_dtype: str,
        read_bytes: float, write_bytes: float, shape: tuple[int, ...], native_kind: str,
    ) -> OpSpec:
        return vector_op(
            op_id=f"{op_id}.{suffix}" if suffix else op_id,
            deps=tuple(step_deps), stage=stage, layer=plan.index, requests=requests,
            elements=elems, ops_per_element=ops_per_elem,
            vector_ops_override=Slot.of(ops_per_elem * work_elems), dtype=step_dtype,
            family=family, phase=phase, recipe=recipe, shape=Slot.of(shape),
            read_bytes_override=Slot.of(read_bytes), write_bytes_override=Slot.of(write_bytes),
            execution=_situ_execution(native_kind), semantics=Slot.of(semantics),
            quant_contract=OpQuantContract(compute_dtype=Slot.of(DTypeCode.FP32)),
        )

    ops = []
    if in_is_fp32:
        slice_deps = deps
    else:
        cast_in = _emit(
            "cast_in", deps, family="cast", recipe="situ_cast_fp32",
            elems=pair_elems, work_elems=_SITU_EAGER_PAIR_TENSORS * count,
            ops_per_elem=_SITU_EAGER_CAST_OPS,
            step_dtype="fp32", read_bytes=act_pair, write_bytes=fp32_pair,
            shape=(row_dim, _SITU_EAGER_PAIR_TENSORS * width), native_kind="Cast")
        ops.append(cast_in)
        slice_deps = (cast_in.op_id,)
    gate_slice = _emit(
        "gate_slice", slice_deps, family="tensor_copy", recipe="situ_gate_slice",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SLICE_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Slice")
    gate_div = _emit(
        "gate_div", (gate_slice.op_id,), family="elementwise", recipe="situ_gate_div",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_DIV_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="RealDiv")
    gate_tanh = _emit(
        "gate_tanh", (gate_div.op_id,), family="elementwise", recipe="situ_gate_tanh",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_TANH_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Tanh")
    gate_scale = _emit(
        "gate_scale", (gate_tanh.op_id,), family="elementwise", recipe="situ_gate_scale",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_MUL_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Mul")
    sig_slice = _emit(
        "sig_slice", slice_deps, family="tensor_copy", recipe="situ_sig_slice",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SLICE_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Slice")
    gate_sig = _emit(
        "gate_sigmoid", (sig_slice.op_id,), family="elementwise", recipe="situ_gate_sigmoid",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SIGMOID_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Sigmoid")
    gate_act = _emit(
        "gate_mul", (gate_scale.op_id, gate_sig.op_id), family="elementwise",
        recipe="situ_gate_mul", elems=count_elems, work_elems=count,
        ops_per_elem=_SITU_EAGER_MUL_OPS,
        step_dtype="fp32", read_bytes=fp32_pair, write_bytes=fp32_half,
        shape=(row_dim, width), native_kind="Mul")
    up_slice = _emit(
        "up_slice", slice_deps, family="tensor_copy", recipe="situ_up_slice",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SLICE_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Slice")
    ops.extend((gate_slice, gate_div, gate_tanh, gate_scale,
                sig_slice, gate_sig, gate_act, up_slice))
    up_ready = up_slice.op_id
    if plan.activation_situ_linear_beta.present:
        up_div = _emit(
            "up_div", (up_ready,), family="elementwise", recipe="situ_up_div",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_DIV_OPS, step_dtype="fp32",
            read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
            native_kind="RealDiv")
        up_tanh = _emit(
            "up_tanh", (up_div.op_id,), family="elementwise", recipe="situ_up_tanh",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_TANH_OPS, step_dtype="fp32",
            read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
            native_kind="Tanh")
        up_scale = _emit(
            "up_scale", (up_tanh.op_id,), family="elementwise", recipe="situ_up_scale",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_MUL_OPS, step_dtype="fp32",
            read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
            native_kind="Mul")
        ops.extend((up_div, up_tanh, up_scale))
        up_ready = up_scale.op_id
    prod = _emit(
        "" if out_is_fp32 else "prod_mul", (gate_act.op_id, up_ready), family="elementwise",
        recipe="situ_prod_mul", elems=count_elems, work_elems=count,
        ops_per_elem=_SITU_EAGER_MUL_OPS,
        step_dtype="fp32", read_bytes=fp32_pair, write_bytes=fp32_half,
        shape=(row_dim, width), native_kind="Mul")
    ops.append(prod)
    if not out_is_fp32:
        cast_out = _emit(
            "", (prod.op_id,), family="cast", recipe="situ_cast_out",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_CAST_OPS,
            step_dtype=out_dtype,
            read_bytes=fp32_half, write_bytes=out_half, shape=(row_dim, width),
            native_kind="Cast")
        ops.append(cast_out)
    return tuple(ops)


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
    params = algebra.activation if isinstance(algebra, NormPointwiseSemantics) else None
    if not isinstance(params, _SituActivation):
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
