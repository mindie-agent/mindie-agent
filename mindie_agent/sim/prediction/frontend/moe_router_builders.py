# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build graph operators for expert routing."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.catalog.ops import gemm_op, vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import MoeRoutingKernelSpec, router_topk_work
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.prediction.values.rewrite import add_input_ports
from mindie_agent.sim.schema.abi import (
    AbiCatalogSnapshot,
    AbiQueryKey,
    AbiSupportVerdict,
    SocArch,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.model_types import QuantSpec

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableSequence, Sequence

    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec

    class _DeclareRouterGroup(Protocol):
        def __call__(
            self, ops: MutableSequence[OpSpec], /, *, key: str, role: str, family: str,
            members: Sequence[str], entries: Sequence[str], anchor: str,
            view: JsonValue | None, implementation: JsonValue,
            source: JsonValue | None = ..., block: str | None = ...,
            scope_role: str | None = ..., coverage: JsonValue | None = ...,
            fusion_status: str | None = ..., fusion_reason: str | None = ...,
            native_fusion_eligible: bool = ...,
        ) -> None: ...


_declare_group: _DeclareRouterGroup = declare_group

NO_PORTS: Mapping[str, str | int | Mapping[str | int, str | int]] = MappingProxyType({})


_ABI_ARCH_SEARCH_ORDER: tuple[SocArch, ...] = ("A5", "A3", "A2")


class _AbiVerifier(Protocol):
    def verify(self, query: AbiQueryKey, /) -> AbiSupportVerdict: ...

    def get_snapshot(self, device_arch: str, /) -> AbiCatalogSnapshot: ...


NOAUX_SIGMOID_OPS_PER_ELEMENT = 4


NOAUX_BIAS_ADD_OPS_PER_ELEMENT = 1


NOAUX_GROUP_TOP2_SCAN_OPS = 3


NOAUX_GROUP_TOPK_OPS_PER_GROUP = 2


NOAUX_GROUP_MASK_OPS_PER_ELEMENT = 1


NOAUX_WEIGHT_GATHER_OPS_PER_SELECTED = 1


NOAUX_ROUTED_SCALE_OPS_PER_SELECTED = 1


ROUTE_NORMALIZE_OPS_PER_SELECTED = 3


MX32_SCALE_GROUP = 32


MX32_SCALE_PAIR = 64


SITU_OVERLAY_ADAPTER_LINES = (148, 184)


NOAUX_BIAS_BYTES = 4


ROUTER_SCORE_AND_TOPK_OPS = 5


HASH_ROW_ID_BYTES = 8


SELECTED_ID_BYTES = 4


ROUTER_SPLITK_MAX_N = 1024


ROUTED_SCALE_RECIPE = "router_routed_scale"


ROUTE_NORMALIZE_RECIPE = "route_normalize"


CONTRACT_HASH = "MoeGatingTopKHash"


CONTRACT_SCORE = "MoeGatingTopK"


HASH_SELECTION_MODE = "hash_table"


SCORE_SELECTION_MODE = "score_topk"


def _abi_id(*, name: str = "", op_type: str = "") -> str:
    signature = lookup_abi_signature(name=name, op_type=op_type)
    if signature is None:
        raise ModelingError(f"moe_router_missing_abi:{name or op_type}")
    return signature.abi_id


_GROUPED_SWIGLU = _abi_id(name=cann_symbols.GroupedMatmulSwigluQuant)


_GROUPED_SWIGLU_V2 = _abi_id(name=cann_symbols.GroupedMatmulSwigluQuantV2)


_SWIGLU_QUANT = _abi_id(op_type="SwiGluQuant")


_DEQUANT_SITU = _abi_id(op_type="DequantSituQuant")


_ROUTER_SOURCE = SourceRef(
    repository="vllm-ascend",
    revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
    relative_path="vllm_ascend/ops/fused_moe/router/fused_topk_router.py",
    source_sha256="4a4e8cb559bda606457022ad627e787228b24bb6e514f1e162b323e3de6898d4",
)


_MOE_MLP_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="",
    relative_path="vllm_ascend/ops/fused_moe/moe_mlp.py",
    source_sha256="",
)


_SITU_ADAPTER_SOURCE = SourceRef(
    repository="vllm-ascend",
    revision="75f52c1d7df8df8548d854a01b64935727a70e88",
    relative_path="csrc/moe/grouped_matmul_situ_quant/grouped_matmul_situ_quant_torch_adpt.h",
    source_sha256="d1bd2db4fedebcdd075cce5a0ce0022d145719bfdad7d5c2729308471a8771d3",
)


ROUTER_TORCH_SOURCE = MappingProxyType({
    **_ROUTER_SOURCE.to_dict(),
    "base_revision": _ROUTER_SOURCE.revision,
    "path": _ROUTER_SOURCE.relative_path,
    "sha256": _ROUTER_SOURCE.source_sha256,
    "source_state": "local_worktree", "symbol": "AscendFusedTopKRouter._compute_routing",
    "scope": "independent_source_semantics; not_capture_binary_identity",
})


def has_parallel_dense_moe(plan: LayerPlan) -> bool:
    return plan.has_sandwich_norm and plan.ffn == "moe" and plan.num_shared_experts > 0


def sandwich_router_input(*, prefix: str, normalized: OpSpec) -> list[OpSpec]:
    shape = normalized.local_shape
    width = shape[-1]
    elements = math.prod(shape)
    act_bytes = dtype_bytes(normalized.dtype)
    scales = []
    ready = normalized.op_id
    for name, parameter_width in (("router_scalar", 1), ("router_dim_scale", width)):
        scaled = vector_op(
            op_id=f"{prefix}.{name}", deps=(ready,), stage=normalized.stage, layer=normalized.layer,
            requests=normalized.requests, elements=elements, ops_per_element=1,
            dtype=normalized.dtype, phase=normalized.phase,
            family="elementwise", recipe=name, shape=Slot.of(shape),
            execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Mul")))),
            read_bytes_override=Slot.of((elements + parameter_width) * act_bytes),
            ports=OpPortContract(tensor_inputs=(
                TensorGeometry(PortName("x1"), shape=Slot.of(shape)),
                TensorGeometry(PortName("x2"), shape=Slot.of((parameter_width,))),
            )),
        )
        scales.append(scaled)
        ready = scaled.op_id
    return [normalized, *scales]


def sandwich_router_selection(
    *, prefix: str, plan: LayerPlan, logits_input: str,
    stage: int, requests: tuple[str, ...], tokens: int, mode: str,
) -> tuple[list[OpSpec], OpSpec, str, str]:
    """Apply the router's top-k mask before normalizing and gathering the weights."""
    experts, selected = plan.num_experts, plan.top_k
    logits_shape = (tokens, experts)
    ids_shape = (tokens, selected)
    row_shape = (tokens, 1)
    onehot_shape = (tokens, selected, experts)
    ops: list[OpSpec] = []

    def emit(
        name: str, family: str, kernel: str, shape: tuple[int, ...], deps: tuple[str, ...],
        *, dtype: str = "fp32", read: float, work: float = 1, reduction_extent: int = 0,
        ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, write: float | None = None,
    ) -> OpSpec:
        symbol = Slot.of(SymbolName(kernel))
        op = vector_op(
            op_id=f"{prefix}.{name}", deps=deps, stage=stage, layer=plan.index, requests=requests,
            elements=math.prod(shape), ops_per_element=work, dtype=dtype, phase=mode,
            family=family, recipe=name, shape=Slot.of(shape), ports=ports,
            read_bytes_override=Slot.of(read), write_bytes_override=(
                Slot.of(write) if write is not None else Slot.of(math.prod(shape) * dtype_bytes(dtype))
            ),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(native_kind=symbol, kernel=symbol),
                pointwise=OpPointwiseContract(
                    reduction_width=Slot.of(reduction_extent) if reduction_extent else EMPTY_SLOT,
                ),
            ),
        )
        ops.append(op)
        return op

    fp32 = dtype_bytes("fp32")
    int64 = dtype_bytes("int64")
    logits_bytes = math.prod(logits_shape) * fp32
    ids_bytes = math.prod(ids_shape) * int64
    weights_bytes = math.prod(ids_shape) * fp32
    row_bytes = tokens * fp32
    ids = emit(
        "select_expert_logits", "topk", "TopKV2", ids_shape, (logits_input,),
        read=logits_bytes, write=weights_bytes + ids_bytes,
        work=router_topk_work(tokens, experts, selected, "expert_topk") / math.prod(ids_shape) if tokens else 0,
        ports=OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("values"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(ids_shape)),
            TensorGeometry(PortName("ids"), dtype=Slot.of(DTypeCode("int64")), shape=Slot.of(ids_shape)),
        )),
    )
    scores = emit(
        "router_softmax", "softmax", "SoftmaxV2", logits_shape, (logits_input,),
        read=logits_bytes, work=ROUTER_SCORE_AND_TOPK_OPS,
    )
    off = emit("router_mask_off", "fill", "Fill", (1,), (), dtype="int64", read=0)
    on = emit("router_mask_on", "fill", "Fill", (1,), (), dtype="int64", read=0)
    onehot = emit(
        "router_onehot", "elementwise", "OneHot", onehot_shape, (ids.op_id, on.op_id, off.op_id),
        dtype="int64", read=ids_bytes + on.mte3_bytes + off.mte3_bytes,
    )
    ops[-1] = add_input_ports(onehot, (
        {"op": ids.op_id, "output": "ids"},
        {"op": on.op_id, "output": "output"},
        {"op": off.op_id, "output": "output"},
    ))
    mask = emit(
        "router_mask_sum", "reduce", "ReduceSum", logits_shape, (onehot.op_id,),
        dtype="int64", read=onehot.mte3_bytes, work=selected - 1, reduction_extent=selected,
    )
    mask_float = emit("router_mask_cast", "cast", "Cast", logits_shape, (mask.op_id,), read=mask.mte3_bytes)
    masked = emit(
        "router_mask_apply", "elementwise", "Mul", logits_shape, (scores.op_id, mask_float.op_id), read=2 * logits_bytes,
    )
    total = emit(
        "router_prob_sum", "reduce", "ReduceSum", row_shape, (masked.op_id,),
        read=logits_bytes, work=experts - 1, reduction_extent=experts,
    )
    positive = emit("router_prob_positive", "elementwise", "Greater", row_shape, (total.op_id,),
                    dtype="bool", read=row_bytes)
    one = emit("router_prob_fallback", "fill", "Fill", (1,), (), read=0)
    divisor = emit("router_prob_divisor", "elementwise", "SelectV2", row_shape,
                   (positive.op_id, total.op_id, one.op_id), read=positive.mte3_bytes + row_bytes + one.mte3_bytes)
    renorm = emit("router_prob_divide", "elementwise", "RealDiv", logits_shape, (masked.op_id, divisor.op_id),
                  read=logits_bytes + row_bytes)
    gathered = emit("router_gather_weights", "elementwise", "GatherElements", ids_shape,
                    (renorm.op_id, ids.op_id), read=weights_bytes + ids_bytes)
    ops[-1] = add_input_ports(gathered, (
        {"op": renorm.op_id, "output": "output"},
        {"op": ids.op_id, "output": "ids"},
    ))
    expert_scale = emit("router_gather_expert_scale", "elementwise", "Index", ids_shape, (ids.op_id,),
                        dtype="bf16", read=ids_bytes + math.prod(ids_shape) * dtype_bytes("bf16"))
    ops[-1] = add_input_ports(expert_scale, ({"op": ids.op_id, "output": "ids"},))
    scale_float = emit("router_expert_scale_cast", "cast", "Cast", ids_shape, (expert_scale.op_id,),
                       read=expert_scale.mte3_bytes)
    weights = emit("router_scale_weights", "elementwise", "Mul", ids_shape, (gathered.op_id, scale_float.op_id),
                   read=2 * weights_bytes)
    cast_ids = emit("router_ids_cast", "cast", "Cast", ids_shape, (ids.op_id,), dtype="int32", read=ids_bytes,
                    ports=OpPortContract(primary_output=Slot.of(PortName("ids"))))
    ops[-1] = add_input_ports(cast_ids, ({"op": ids.op_id, "output": "ids"},))
    ops[-2] = weights.with_ports(replace(weights.ports, primary_output=Slot.of(PortName("weights"))))
    ops[-2] = ops[-2].with_quant(replace(weights.quant, router_weight_dtype=Slot.of(DTypeCode.FP32)))
    return ops, ops[-2], cast_ids.op_id, weights.op_id


def router_gemm(
    *, prefix: str, plan: LayerPlan, deps: str, stage: int, requests: tuple[str, ...],
    tokens: int, model: ModelSpec, hidden: int, mode: str,
) -> tuple[list[OpSpec], OpSpec, str, float]:
    """Emit the ``AscendGateLinear`` router: BF16 Cube operands, FP32 logits.

    The narrow-N Tier-4 form consumes the checkpoint's BF16 gate matrix and
    requests an FP32 accumulator/store, so it keeps BF16 Cube operands even
    when the surrounding projection is MXFP8/FP8.  A narrow expert grid that
    leaves fewer output tiles than AICs declares Split-K.  An explicit FP32
    plan (``router_dtype == "fp32"``) keeps its declared cast unchanged.
    """
    cast = None
    router_input, router_quant, router_category = deps, model.quant.value, "router"
    output_dtype = plan.router_output_dtype or None
    if plan.router_dtype:
        if plan.router_dtype not in {"fp32", "bf16", "fp16"}:
            raise ModelingError(f"unsupported_router_compute_dtype:{plan.router_dtype}")
        router_quant = QuantSpec(
            name="declared_router", weight_format=plan.router_dtype,
            activation_format=plan.router_dtype)
        router_category = "router_runtime"
        width = plan.router_input_size or hidden
        if tokens and plan.router_dtype != model.activation_dtype:
            cast = replace(vector_op(
                op_id=prefix + ".router_cast", deps=(deps,), stage=stage,
                layer=plan.index, requests=requests, elements=tokens * width,
                ops_per_element=1, dtype=plan.router_dtype, family="cast",
                phase=mode, recipe="router_input_cast", shape=Slot.of((tokens, width)),
                read_bytes_override=Slot.of(tokens * width * dtype_bytes(model.activation_dtype)),
                write_bytes_override=Slot.of(tokens * width * dtype_bytes(plan.router_dtype)),
            ),
                       quant=OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(model.activation_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(plan.router_dtype))),
                   )
            router_input = cast.op_id
    elif output_dtype == "fp32":
        router_quant = QuantSpec(name="declared_router_bf16", weight_format="bf16",
                                 activation_format="bf16")
        router_category = "router_runtime"
    router = gemm_op(
        op_id=prefix + ".router", deps=(router_input,), stage=stage,
        layer=plan.index, requests=requests, m=tokens, n=plan.num_experts,
        k=plan.router_input_size or hidden, quant=router_quant,
        category=router_category, phase=mode, family="router", recipe="router",
        output_dtype=output_dtype or "",
    )
    abi = router.precision_abi.value
    weight_dtype = abi.output_dtype
    router = router.with_quant(replace(
        router.quant, input_format=Slot.of(op_enums.parse_numeric_format(abi.input_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)),
        compute_format=Slot.of(op_enums.parse_numeric_format(abi.compute_dtype)), weight_format=Slot.of(op_enums.parse_numeric_format(abi.weight_dtype)),
    ))
    return ([] if cast is None else [cast]), router, weight_dtype, dtype_bytes(weight_dtype)


def _noaux_tc_chain(
    *, prefix: str, logits_input: str, weight_dtype: str, weight_bytes: float,
    stage: int, layer: int, requests: tuple[str, ...], plan: LayerPlan, tokens: int, mode: str,
) -> tuple[OpSpec, ...]:
    """Exact ``noaux_tc`` grouped-topk routing chain (raw eager decomposition).

    Biased scores select experts; the emitted weights are gathered from the
    *unbiased* sigmoid scores.  The FP32 correction bias is one resident
    parameter per MoE layer, loaded once per invocation.
    """
    experts = int(plan.num_experts)
    groups = max(1, int(plan.router_groups))
    group_topk = max(1, int(plan.router_group_topk))
    selected = int(plan.top_k)
    scores = replace(vector_op(
        op_id=prefix + ".router_scores", deps=(logits_input,), stage=stage,
        layer=layer, requests=requests, elements=tokens * experts,
        ops_per_element=NOAUX_SIGMOID_OPS_PER_ELEMENT, dtype="fp32",
        family="sigmoid", phase=mode, recipe="router_sigmoid_scores",
        shape=Slot.of((tokens, experts)),
        read_bytes_override=Slot.of(tokens * experts * weight_bytes),
        write_bytes_override=Slot.of(tokens * experts * NOAUX_BIAS_BYTES),
    ),
                 quant=OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)), output_format=Slot.of('fp32')),
                 execution=OpExecutionContract(moe=OpMoeContract(score_function=Slot.of('sigmoid'))),
             )
    biased = replace(
        vector_op(
            op_id=prefix + ".router_correction_bias",
            deps=(scores.op_id,),
            stage=stage,
            layer=layer,
            requests=requests,
            elements=tokens * experts,
            ops_per_element=NOAUX_BIAS_ADD_OPS_PER_ELEMENT,
            dtype="fp32",
            family="elementwise",
            phase=mode,
            recipe="router_correction_bias",
            shape=Slot.of((tokens, experts)),
            read_bytes_override=Slot.of((tokens + 1) * experts * NOAUX_BIAS_BYTES),
            write_bytes_override=Slot.of(tokens * experts * NOAUX_BIAS_BYTES),
        ),
        quant=OpQuantContract(input_format=Slot.of("fp32"), output_format=Slot.of("fp32")),
        execution=OpExecutionContract(
            moe=OpMoeContract(
                correction_bias_elements=Slot.of(experts),
                correction_bias_bytes=Slot.of(experts * NOAUX_BIAS_BYTES),
            )
        ),
    )
    group_scores = vector_op(
        op_id=prefix + ".router_group_score", deps=(biased.op_id,), stage=stage,
        layer=layer, requests=requests, elements=tokens * experts,
        ops_per_element=NOAUX_GROUP_TOP2_SCAN_OPS, dtype="fp32",
        family="topk", phase=mode, recipe="router_group_score_top2",
        shape=Slot.of((tokens, groups)),
        vector_ops_override=Slot.of(router_topk_work(tokens, experts, groups, "group_score")),
        write_bytes_override=Slot.of(tokens * groups * NOAUX_BIAS_BYTES),
        ports=OpPortContract(input_shape=Slot.of((tokens, groups, experts // groups))),
    )
    group_select = replace(vector_op(
        op_id=prefix + ".router_group_topk", deps=(group_scores.op_id,),
        stage=stage, layer=layer, requests=requests, elements=tokens * groups,
        ops_per_element=NOAUX_GROUP_TOPK_OPS_PER_GROUP, dtype="fp32",
        family="topk", phase=mode, recipe="router_group_topk",
        shape=Slot.of((tokens, group_topk)),
        ports=OpPortContract(input_shape=Slot.of((tokens, groups))),
    ),
                       execution=OpExecutionContract(moe=OpMoeContract(group_topk=Slot.of(group_topk), groups=Slot.of(groups))),
                   )
    mask = vector_op(
        op_id=prefix + ".router_group_mask", deps=(group_select.op_id, biased.op_id),
        stage=stage, layer=layer, requests=requests, elements=tokens * experts,
        ops_per_element=NOAUX_GROUP_MASK_OPS_PER_ELEMENT, dtype="fp32",
        family="elementwise", phase=mode, recipe="router_group_mask",
        shape=Slot.of((tokens, experts)),
    )
    expert_topk = replace(vector_op(
        op_id=prefix + ".router_expert_topk", deps=(mask.op_id,), stage=stage,
        layer=layer, requests=requests, elements=tokens * experts,
        ops_per_element=max(1.0, math.log2(max(1, selected))), dtype="fp32",
        family="topk", phase=mode, recipe="router_expert_topk",
        shape=Slot.of((tokens, selected)),
        ports=OpPortContract(input_shape=Slot.of((tokens, experts))),
        write_bytes_override=Slot.of(tokens * selected * NOAUX_BIAS_BYTES),
    ),
                      quant=OpQuantContract(topk_ids_dtype=Slot.of(DTypeCode('int32'))),
                      execution=OpExecutionContract(moe=OpMoeContract(top_k=Slot.of(selected))),
                  )
    weights = replace(
        vector_op(
            op_id=prefix + ".router_weight_gather",
            deps=(expert_topk.op_id, scores.op_id),
            stage=stage,
            layer=layer,
            requests=requests,
            elements=tokens * selected,
            ops_per_element=NOAUX_WEIGHT_GATHER_OPS_PER_SELECTED,
            dtype="fp32",
            family="routing",
            phase=mode,
            recipe="router_weight_gather",
            shape=Slot.of((tokens, selected)),
            read_bytes_override=Slot.of(tokens * selected * NOAUX_BIAS_BYTES),
            write_bytes_override=Slot.of(tokens * selected * NOAUX_BIAS_BYTES),
            returns=("weights", "ids"),
        ),
        quant=OpQuantContract(
            input_format=Slot.of("fp32"),
            output_format=Slot.of("fp32"),
            router_weight_dtype=Slot.of(DTypeCode(weight_dtype)),
        ),
        ports=OpPortContract(topk_ids_producer=Slot.of(NodeId(expert_topk.op_id))),
    )
    return (scores, biased, group_scores, group_select, mask, expert_topk, weights)


def raw_selection(
    *, prefix: str, plan: LayerPlan, logits_input: str, weight_dtype: str, weight_bytes: float,
    stage: int, requests: tuple[str, ...], tokens: int, mode: str,
) -> tuple[list[OpSpec], OpSpec, str, str]:
    """The declared per-operator selection chain (retained for ``raw_eager``)."""
    hash_table = plan.router_mode == "hash"
    noaux_tc = bool(plan.router_noaux_tc) and not hash_table
    # An idle cohort representative still declares its selection kernels with
    # zero active rows; it never becomes a missing producer.
    if noaux_tc:
        ops = list(_noaux_tc_chain(
            prefix=prefix, logits_input=logits_input, weight_dtype=weight_dtype,
            weight_bytes=weight_bytes, stage=stage, layer=plan.index,
            requests=requests, plan=plan, tokens=tokens, mode=mode))
        select = ops[-1]
        weight_dtype = select.dtype
        weight_bytes = dtype_bytes(weight_dtype)
        ids_producer = ops[-2].op_id
    else:
        score = op_enums.parse_score_function(plan.router_mode)
        routing = MoeRoutingKernelSpec(
            tokens=tokens, hidden_size=plan.num_experts, num_experts=plan.num_experts,
            top_k=plan.top_k, norm_type=score, dtype=DTypeCode.FP32, output_dtype=parse_dtype_code(weight_dtype),
        ) if score == "softmax" or score == "sigmoid" or score == "sqrtsoftplus" else None
        select = replace(
            vector_op(
                op_id=prefix + ".topk",
                deps=(logits_input,),
                stage=stage,
                layer=plan.index,
                requests=requests,
                elements=tokens * plan.num_experts,
                ops_per_element=ROUTER_SCORE_AND_TOPK_OPS
                + (plan.top_k / plan.num_experts if hash_table else math.log2(max(1, plan.top_k))),
                vector_ops_override=Slot.of(float(sum(routing.gating_arithmetic())))
                if routing is not None else EMPTY_SLOT,
                dtype="fp32",
                family="topk",
                phase=mode,
                recipe="hash_routing" if hash_table else "router_topk",
                shape=Slot.of((tokens, plan.num_experts)),
                read_bytes_override=Slot.of(
                    tokens * plan.num_experts * weight_bytes
                    + (
                        tokens * (HASH_ROW_ID_BYTES + plan.top_k * SELECTED_ID_BYTES)
                        if hash_table
                        else 0
                    )
                ),
                write_bytes_override=Slot.of(
                    tokens * plan.top_k * (weight_bytes + NOAUX_BIAS_BYTES)
                ),
                returns=("weights", "ids"),
            ),
            quant=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)),
                output_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)),
                topk_ids_dtype=Slot.of(DTypeCode("int32")),
                router_weight_dtype=Slot.of(DTypeCode(weight_dtype)),
            ),
            execution=OpExecutionContract(
                kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(routing)))
                if routing is not None else EMPTY_SLOT,
                moe=OpMoeContract(
                    score_function=Slot.of(score),
                    num_experts=Slot.of(int(plan.num_experts)),
                    top_k=Slot.of(int(plan.top_k)),
                )
            ),
        )
        ops = [select]
        ids_producer = select.op_id
    if plan.router_groups > 1 and not hash_table and not noaux_tc:
        group_select = vector_op(
            op_id=prefix + ".group_select", deps=(logits_input,), stage=stage,
            layer=plan.index, requests=requests,
            elements=tokens * plan.num_experts, ops_per_element=2,
            dtype="fp32", family="topk", phase=mode, recipe="router_group_topk",
            shape=Slot.of((tokens, plan.router_groups, plan.router_group_topk)))
        select = replace(select, deps=(group_select.op_id,))
        ops = [group_select, select]
        ids_producer = select.op_id
    if plan.router_norm_topk:
        normalized = replace(vector_op(
            op_id=prefix + ".route_normalize", deps=(select.op_id,), stage=stage,
            layer=plan.index, requests=requests, elements=tokens * plan.top_k,
            ops_per_element=ROUTE_NORMALIZE_OPS_PER_SELECTED, dtype="fp32",
            family="elementwise", phase=mode, recipe=ROUTE_NORMALIZE_RECIPE,
            shape=Slot.of((tokens, plan.top_k)),
            read_bytes_override=Slot.of(tokens * plan.top_k * weight_bytes),
            write_bytes_override=Slot.of(tokens * plan.top_k * weight_bytes),
            ),
                         quant=OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(weight_dtype))),
                     )
        ops.append(normalized)
        select = normalized
    if not hash_table and float(plan.routed_scaling_factor) != 1.0:
        # The declared routed scale multiplies the selected weights *after*
        # the optional renorm; biased scores never leave the selection path.
        scaled = replace(
            vector_op(
                op_id=prefix + ".route_scale",
                deps=(select.op_id,),
                stage=stage,
                layer=plan.index,
                requests=requests,
                elements=tokens * plan.top_k,
                ops_per_element=NOAUX_ROUTED_SCALE_OPS_PER_SELECTED,
                dtype="fp32",
                family="elementwise",
                phase=mode,
                recipe=ROUTED_SCALE_RECIPE,
                read_bytes_override=Slot.of(tokens * plan.top_k * weight_bytes),
                write_bytes_override=Slot.of(tokens * plan.top_k * weight_bytes),
            ),
            quant=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(weight_dtype))
            ),
            execution=OpExecutionContract(
                moe=OpMoeContract(routed_scaling_factor=Slot.of(float(plan.routed_scaling_factor)))
            ),
        )
        ops.append(scaled)
        select = scaled
    return ops, select, ids_producer, select.op_id


def declare_router_selection(
    *, ops: list[OpSpec], key: str, plan: LayerPlan, tokens: int, weight_dtype: str,
    contract_kind: str, cann_kind: str | None, fused: bool, members: Sequence[str],
    entries: Sequence[str], anchor: str, selection_mode: str, noaux_tc: bool,
) -> None:
    """Declare the router selection subgraph on its anchor operator."""
    is_norm_type_2 = (
        selection_mode == HASH_SELECTION_MODE
        or str(plan.router_mode or "").strip().lower() == "sqrtsoftplus"
        or str(cann_kind or "") == cann_symbols.MoeGatingTopKHash
    )
    view = {
        "tokens": tokens, "experts": plan.num_experts, "topk": plan.top_k,
        "dtype": weight_dtype, "native_kind": contract_kind,
        "cann_native_kind": cann_kind, "fused": fused,
        "selection_mode": selection_mode,
        "score_function": plan.router_mode,
        # ``norm_type=2`` (hash / sqrtsoftplus) owns sum-normalization without
        # setting ``renorm=True``; fused kernels absorb ``route_normalize``
        # in-kernel, leaving external renormalization whenever unfused.
        "renorm": bool(plan.router_norm_topk
                       and selection_mode == SCORE_SELECTION_MODE
                       and not is_norm_type_2),
        "external_renorm": bool(plan.router_norm_topk
                                and (selection_mode == HASH_SELECTION_MODE or is_norm_type_2)
                                and not fused),
        "noaux_tc": noaux_tc,
        "routed_scaling_factor": float(plan.routed_scaling_factor),
        "groups": plan.router_groups, "group_topk": plan.router_group_topk,
    }
    parameters = {
        "score_function": plan.router_mode,
        "renorm": view["renorm"], "external_renorm": view["external_renorm"],
        "noaux_tc": noaux_tc,
        "routed_scaling_factor": float(plan.routed_scaling_factor),
        "groups": plan.router_groups, "group_topk": plan.router_group_topk,
        "fused_native_kind": cann_kind if fused else None,
    }
    _declare_group(
        ops, key=key, role="router_selection", family="moe",
        members=members, entries=entries, anchor=anchor, block="ffn",
        scope_role="body", view=project_json(view),
        implementation=project_json({"native_kind": cann_kind if fused else contract_kind,
                        "contract_native_kind": contract_kind,
                        "kind": ("declared_fused_cann_gating" if fused else
                                 "declared_native_correspondence"),
                        "fused": fused, "declared_parameters": parameters}),
        source=project_json(ROUTER_TORCH_SOURCE),
    )
