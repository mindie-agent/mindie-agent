# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build graph operators for expert routing on native SSA ``LogicalOpNode``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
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
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, ResourceKey, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    MoeRoutingKernelSpec,
    int8_dequant_ops_per_output,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpQuantContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MatrixEpilogueContract,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure_groups import declare_group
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
    from collections.abc import MutableSequence, Sequence

    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import TensorPrecisionABI
    from mindie_agent.sim.schema.tensors import TensorValue


_HIGH_PRECISION_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})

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
    repository="vllm-ascend", revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
    relative_path="vllm_ascend/ops/fused_moe/router/fused_topk_router.py",
    source_sha256="4a4e8cb559bda606457022ad627e787228b24bb6e514f1e162b323e3de6898d4",
)
_MOE_MLP_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend", revision="",
    relative_path="vllm_ascend/ops/fused_moe/moe_mlp.py", source_sha256="",
)
_SITU_ADAPTER_SOURCE = SourceRef(
    repository="vllm-ascend", revision="75f52c1d7df8df8548d854a01b64935727a70e88",
    relative_path="csrc/moe/grouped_matmul_situ_quant/grouped_matmul_situ_quant_torch_adpt.h",
    source_sha256="d1bd2db4fedebcdd075cce5a0ce0022d145719bfdad7d5c2729308471a8771d3",
)
ROUTER_TORCH_SOURCE = MappingProxyType({
    **_ROUTER_SOURCE.to_dict(), "base_revision": _ROUTER_SOURCE.revision,
    "path": _ROUTER_SOURCE.relative_path, "sha256": _ROUTER_SOURCE.source_sha256,
    "source_state": "local_worktree", "symbol": "AscendFusedTopKRouter._compute_routing",
    "scope": "independent_source_semantics; not_capture_binary_identity",
})


def _router_ssa_role(mode: str) -> LogicalRole:
    match mode:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return mode
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{mode}")


def _quant_dtype_code(raw: str) -> DTypeCode:
    match raw:
        case "fp4":
            return DTypeCode.FP4_E2M1
        case "fp8":
            return DTypeCode.FP8_E4M3
        case "w4a8":
            return DTypeCode.INT4
        case "w8a8":
            return DTypeCode.INT8
        case _:
            return parse_dtype_code(raw)


def _out_call(dt: DTypeCode, shape: tuple[int, ...], port: str = "output") -> Slot[NativeCallDeclaration]:
    return Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName(port), Slot.of(dt), Slot.of(shape)),)))


def has_parallel_dense_moe(plan: LayerPlan) -> bool:
    return plan.has_sandwich_norm and plan.ffn == "moe" and plan.num_shared_experts > 0


def sandwich_router_input_logical(*, prefix: str, normalized: LogicalOpNode) -> tuple[LogicalOpNode, ...]:
    """Emit pure SSA scalar and per-dim scaling nodes after sandwich norm."""
    shape = normalized.logical_outputs[0].shape if normalized.logical_outputs else ()
    width = shape[-1] if shape else 0
    dt = (
        normalized.logical_outputs[0].dtype if normalized.logical_outputs
        else parse_dtype_code(normalized.quant.output_format.text_or("bf16"))
    )
    fmt = Slot.of(op_enums.parse_numeric_format(dt.value))
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=normalized.layer_idx, role=normalized.role,
        stage=normalized.stage, requests=normalized.requests,
    )
    cur = ssa.input("x1", shape, dt, producer=NodeId(normalized.op_id))
    for name in ("router_scalar", "router_dim_scale"):
        (cur,) = ssa.native_vector(((PortName("x1"), cur),), family=OpFamilyId("elementwise"), output_dtype=Slot.of(dt), name=name)
    quant = OpQuantContract(input_format=fmt, output_format=fmt)
    execution = OpExecutionContract(lowering=OpLoweringContract(
        semantic_family=Slot.of(OpFamilyId("elementwise")), native_kind=Slot.of(SymbolName("Mul")),
    ))
    scaled = tuple(
        replace(
            node, quant=quant, execution=execution,
            ports=OpPortContract(tensor_inputs=(
                TensorGeometry(PortName("x1"), shape=Slot.of(shape)),
                TensorGeometry(PortName("x2"), shape=Slot.of((param_width,))),
            )),
        )
        for node, param_width in zip(ssa.emit_logical_nodes(), (1, width), strict=True)
    )
    return (normalized, *scaled)


def sandwich_router_selection_logical(
    *, prefix: str, plan: LayerPlan, logits_input: str,
    stage: int, requests: tuple[str, ...], tokens: int, mode: str,
) -> tuple[tuple[LogicalOpNode, ...], LogicalOpNode, str, str]:
    """Emit pure SSA top-k masked softmax routing chain for sandwich-norm MoE layers."""
    experts, selected = plan.num_experts, plan.top_k
    logits_shape, ids_shape, row_shape = (tokens, experts), (tokens, selected), (tokens, 1)
    onehot_shape = (tokens, selected, experts)
    role = _router_ssa_role(mode)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
    logits_v = ssa.input("x", logits_shape, DTypeCode.FP32, producer=NodeId(logits_input))

    def _nv(
        name: str, fam: str, ins: tuple[tuple[PortName, TensorValue], ...], dt: DTypeCode = DTypeCode.FP32, *,
        shape: tuple[int, ...] | None = None, reduce_axes: tuple[int, ...] = (),
    ) -> TensorValue:
        call = _out_call(dt, shape) if shape is not None else EMPTY_SLOT
        return ssa.native_vector(ins, family=OpFamilyId(fam), output_dtype=Slot.of(dt), reduce_axes=reduce_axes, native_call=call, name=name)[0]

    _, ids_v = ssa.native_vector(
        ((PortName("x"), logits_v),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("values"), Slot.of(DTypeCode.FP32), Slot.of(ids_shape)),
            TensorGeometry(PortName("ids"), Slot.of(DTypeCode.INT64), Slot.of(ids_shape)),
        ))),
        name="select_expert_logits",
    )
    scores_v = _nv("router_softmax", "softmax", ((PortName("x"), logits_v),))
    off_v = _nv("router_mask_off", "fill", (), DTypeCode.INT64, shape=(1,))
    on_v = _nv("router_mask_on", "fill", (), DTypeCode.INT64, shape=(1,))
    onehot_v = _nv("router_onehot", "elementwise", ((PortName("ids"), ids_v), (PortName("on"), on_v), (PortName("off"), off_v)), DTypeCode.INT64, shape=onehot_shape)
    mask_v = _nv("router_mask_sum", "reduce", ((PortName("x"), onehot_v),), DTypeCode.INT64, reduce_axes=(1,))
    mask_f_v = _nv("router_mask_cast", "cast", ((PortName("x"), mask_v),))
    masked_v = _nv("router_mask_apply", "elementwise", ((PortName("x1"), scores_v), (PortName("x2"), mask_f_v)))
    total_v = _nv("router_prob_sum", "reduce", ((PortName("x"), masked_v),), shape=row_shape)
    positive_v = _nv("router_prob_positive", "elementwise", ((PortName("x"), total_v),), DTypeCode.BOOL)
    one_v = _nv("router_prob_fallback", "fill", (), shape=(1,))
    divisor_v = _nv("router_prob_divisor", "elementwise", ((PortName("cond"), positive_v), (PortName("x"), total_v), (PortName("y"), one_v)))
    renorm_v = _nv("router_prob_divide", "elementwise", ((PortName("x"), masked_v), (PortName("y"), divisor_v)))
    gathered_v = _nv("router_gather_weights", "elementwise", ((PortName("x"), renorm_v), (PortName("ids"), ids_v)), shape=ids_shape)
    expert_scale_v = _nv("router_gather_expert_scale", "elementwise", ((PortName("ids"), ids_v),), DTypeCode.BF16)
    scale_f_v = _nv("router_expert_scale_cast", "cast", ((PortName("x"), expert_scale_v),))
    _nv("router_scale_weights", "elementwise", ((PortName("x1"), gathered_v), (PortName("x2"), scale_f_v)))
    _nv("router_ids_cast", "cast", ((PortName("x"), ids_v),), DTypeCode.INT32)
    raw = ssa.emit_logical_nodes()
    ids_op = NodeId(raw[0].op_id)
    specs: tuple[tuple[str, str, int, Slot[op_enums.RouterTopkMode]], ...] = (
        ("topk", "TopKV2", 0, Slot.of("expert_topk")), ("softmax", "SoftmaxV2", 0, EMPTY_SLOT),
        ("fill", "Fill", 0, EMPTY_SLOT), ("fill", "Fill", 0, EMPTY_SLOT),
        ("elementwise", "OneHot", 0, EMPTY_SLOT), ("reduce", "ReduceSum", selected, EMPTY_SLOT),
        ("cast", "Cast", 0, EMPTY_SLOT), ("elementwise", "Mul", 0, EMPTY_SLOT),
        ("reduce", "ReduceSum", experts, EMPTY_SLOT), ("elementwise", "Greater", 0, EMPTY_SLOT),
        ("fill", "Fill", 0, EMPTY_SLOT), ("elementwise", "SelectV2", 0, EMPTY_SLOT),
        ("elementwise", "RealDiv", 0, EMPTY_SLOT), ("elementwise", "GatherElements", 0, EMPTY_SLOT),
        ("elementwise", "Index", 0, EMPTY_SLOT), ("cast", "Cast", 0, EMPTY_SLOT),
        ("elementwise", "Mul", 0, EMPTY_SLOT), ("cast", "Cast", 0, EMPTY_SLOT),
    )
    by_name = {node.op_id.rsplit(".", 1)[-1]: node for node in raw}
    port_overrides: dict[str, OpPortContract] = {
        "select_expert_logits": replace(by_name["select_expert_logits"].ports, input_bindings=EMPTY_SLOT, tensor_outputs=(
            TensorGeometry(PortName("values"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(ids_shape)),
            TensorGeometry(PortName("ids"), dtype=Slot.of(DTypeCode.INT64), shape=Slot.of(ids_shape)),
        )),
        "router_onehot": replace(by_name["router_onehot"].ports, input_bindings=Slot.of((
            PortBindingRecord(ids_op, PortName("ids")),
            PortBindingRecord(NodeId(by_name["router_mask_on"].op_id), PortName("output")),
            PortBindingRecord(NodeId(by_name["router_mask_off"].op_id), PortName("output")),
        ))),
        "router_gather_weights": replace(by_name["router_gather_weights"].ports, input_bindings=Slot.of((
            PortBindingRecord(NodeId(by_name["router_prob_divide"].op_id), PortName("output")),
            PortBindingRecord(ids_op, PortName("ids")),
        ))),
        "router_gather_expert_scale": replace(by_name["router_gather_expert_scale"].ports, input_bindings=Slot.of((PortBindingRecord(ids_op, PortName("ids")),))),
        "router_scale_weights": replace(by_name["router_scale_weights"].ports, primary_output=Slot.of(PortName("weights"))),
        "router_ids_cast": replace(by_name["router_ids_cast"].ports, primary_output=Slot.of(PortName("ids")), input_bindings=Slot.of((PortBindingRecord(ids_op, PortName("ids")),))),
    }
    nodes: list[LogicalOpNode] = []
    for node, (fam, kernel, red_w, topk_m) in zip(raw, specs, strict=True):
        suffix = node.op_id.rsplit(".", 1)[-1]
        fmt = Slot.of(op_enums.parse_numeric_format(node.logical_outputs[0].dtype.value))
        sym = Slot.of(SymbolName(kernel))
        base_ports = lookup_or(port_overrides, suffix, node.ports)
        if suffix != "select_expert_logits":
            base_ports = replace(base_ports, tensor_inputs=(), tensor_outputs=())
        nodes.append(replace(
            node,
            quant=OpQuantContract(input_format=fmt, output_format=fmt, router_weight_dtype=Slot.of(DTypeCode.FP32) if suffix == "router_scale_weights" else EMPTY_SLOT),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId(fam)), native_kind=sym, kernel=sym),
                moe=OpMoeContract(router_topk_mode=topk_m) if topk_m.present else OpMoeContract(),
                pointwise=OpPointwiseContract(reduction_width=Slot.of(red_w) if red_w else EMPTY_SLOT),
            ),
            ports=base_ports,
        ))
    return tuple(nodes), nodes[-2], nodes[-1].op_id, nodes[-2].op_id


def resolve_router_dtypes(plan: LayerPlan, model: ModelSpec) -> tuple[str, str]:
    """Resolve effective ``(router_input_dtype, router_output_dtype)`` from structural traits."""
    if plan.router_dtype and plan.router_dtype not in {"fp32", "bf16", "fp16"}:
        raise ModelingError(f"unsupported_router_compute_dtype:{plan.router_dtype}")
    fp32_gate = False
    for fact_key, fact_val in reversed(model.catalog_facts):
        if fact_key == "need_fp32_gate":
            if fact_val is False:
                return plan.router_dtype, plan.router_output_dtype
            fp32_gate = fact_val is True
            break
    if fp32_gate or (plan.attention == "gqa" and plan.router_noaux_tc):
        return "fp32", "fp32"
    eff_in = plan.router_dtype if plan.router_dtype in {"bf16", "fp16"} else ""
    return (eff_in, plan.router_output_dtype) if plan.router_output_dtype else (eff_in, "fp32")


def _resolve_router_quant_spec(plan: LayerPlan, model: ModelSpec) -> tuple[str, str, QuantSpec, str]:
    eff_router_dtype, eff_out = resolve_router_dtypes(plan, model)
    output_dtype = eff_out or ""
    if eff_router_dtype:
        return eff_router_dtype, output_dtype, QuantSpec(name="declared_router", weight_format=eff_router_dtype, activation_format=eff_router_dtype), "router_runtime"
    if output_dtype == "fp32":
        gate_dtype = model.activation_dtype
        if gate_dtype not in {"bf16", "fp16", "fp32"}:
            raise ModelingError(f"unsupported_router_activation_dtype:{gate_dtype}")
        return "", output_dtype, QuantSpec(name=f"declared_router_{gate_dtype}", weight_format=gate_dtype, activation_format=gate_dtype), "router_runtime"
    return "", output_dtype, model.quant.value, "router"


def _resolve_router_matmul_contracts(
    quant: QuantSpec, category: str, m: int, n: int, k: int, *, output_dtype: str,
) -> tuple[TensorPrecisionABI, OpQuantContract, OpExecutionContract]:
    resolved = quant.for_category(category)
    w_fmt = packed_weight_format(resolved, category)
    compute, act = compute_dtype_for(resolved, category)
    eff_prequant = resolved.native_format or ""
    out_str = matrix_output_format(resolved, category, activation_dtype=act, output_dtype=output_dtype, prequant=eff_prequant)
    group, scale_fmt, scale_shape, scale_bytes = activation_scales(resolved, act, m, k)
    weight_bytes = packed_weight_bytes(resolved, n, k, category) if m else 0.0
    unit_total = float(resolved.matrix_bytes(n, k, category))
    payload_bytes = Slot.of(weight_bytes * resolved.matrix_payload_bytes(n, k, category) / unit_total) if unit_total > 0 else EMPTY_SLOT
    abi = precision_abi_for_gemm(
        resolved, category, activation_dtype=act, output_dtype=out_str, compute_dtype=compute,
        prequant_dtype=eff_prequant, act_group=Slot.of(group if scale_bytes > 0 else 0),
        act_scale_format=Slot.of(scale_fmt if scale_bytes > 0 else ""), act_scale_bytes=Slot.of(scale_bytes),
    )
    q_contract = OpQuantContract(
        linear_method=Slot.of(abi.linear_method), precision_abi_signature=Slot.of(abi.abi_signature),
        weight_block=weight_block_slot(abi),
        weight_format=Slot.of(op_enums.parse_numeric_format(abi.weight_dtype)), weight_dtype=Slot.of(_quant_dtype_code(abi.weight_dtype)),
        activation_format=Slot.of(_quant_dtype_code(abi.input_dtype)),
        input_format=Slot.of(op_enums.parse_numeric_format(abi.input_dtype)),
        output_format=Slot.of(op_enums.parse_numeric_format(abi.output_dtype)),
        compute_format=Slot.of(op_enums.parse_numeric_format(abi.compute_dtype)),
        compute_format_origin=Slot.of("catalog_default"), packed_weight_bytes=Slot.of(int(weight_bytes)),
        weight_payload_bytes=payload_bytes,
    )
    if scale_bytes > 0:
        q_contract = replace(
            q_contract, activation_group_size=Slot.of(group),
            activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_fmt)),
            activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes),
        )
    if w_fmt not in _HIGH_PRECISION_FORMATS:
        gw_deq = w_fmt in W4A16_WEIGHT_FORMATS and compute not in {"int8", "int4"} and m > 0 and unit_total > 0
        q_contract = replace(
            q_contract,
            weight_scale_format=Slot.of(op_enums.parse_scale_format(resolved.execution_weight_scale_format())),
            weight_scale_bytes=Slot.of(resolved.execution_weight_scale_bytes()),
            dequant=Slot.of(op_enums.parse_dequantization("groupwise_fused" if gw_deq else "fused" if w_fmt in FP4_FORMATS | W4A16_WEIGHT_FORMATS else "none")),
        )
        if gw_deq:
            q_contract = replace(q_contract, dequant_ops_per_weight=Slot.of(float(W4A16_DEQUANT_OPS_PER_WEIGHT)), dequant_weight_elements=Slot.of(float(n * k)))
    if w_fmt in {"int8", "w8a8"} and act == "int8" and group >= k and out_str in _HIGH_PRECISION_FORMATS:
        meta_cols = 1 if resolved.execution_int8_weight_metadata() == "scale_only" else 2
        scale_kind: Literal["scale_only", "scale_offset"] = "scale_only" if meta_cols == 1 else "scale_offset"
        col_w = meta_cols * resolved.execution_weight_scale_bytes()
        q_contract = replace(
            q_contract, int8_weight_metadata=Slot.of(scale_kind),
            matrix_epilogue=Slot.of(MatrixEpilogueContract(scale_bytes, weight_bytes * col_w / (k + col_w), int8_dequant_ops_per_output(out_str))),
        )
    execution = OpExecutionContract(
        lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("router")), matrix_groups=Slot.of(1), program_kind=Slot.of("matmul")),
        matrix=Slot.of(MatrixExecutionDeclaration(matrix_shape=Slot.of((m, n, k)), quant_category=Slot.of(ResourceKey(category)))),
    )
    return abi, q_contract, execution


def router_gemm_logical(
    *, prefix: str, plan: LayerPlan, deps: str, stage: int, requests: tuple[str, ...],
    tokens: int, model: ModelSpec, hidden: int, mode: str,
) -> tuple[tuple[LogicalOpNode, ...], LogicalOpNode, str, float]:
    """Emit pure SSA router input cast (optional) + ``AscendGateLinear`` router matmul."""
    m, n, k = int(tokens), int(plan.num_experts), int(plan.router_input_size or hidden)
    if m < 0 or min(n, k) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{prefix}.router:{m},{n},{k}")
    eff_router_dtype, output_dtype, router_quant, router_category = _resolve_router_quant_spec(plan, model)
    abi, q_contract, mm_exec = _resolve_router_matmul_contracts(router_quant, router_category, m, n, k, output_dtype=output_dtype)
    role = _router_ssa_role(mode)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
    needs_cast = bool(eff_router_dtype and m and eff_router_dtype != model.activation_dtype)
    cur = ssa.input("x", (m, k), _quant_dtype_code(model.activation_dtype if needs_cast else abi.input_dtype), producer=NodeId(deps))
    if needs_cast:
        (cur,) = ssa.native_vector(((PortName("x"), cur),), family=OpFamilyId("cast"), output_dtype=Slot.of(_quant_dtype_code(eff_router_dtype)), name="router_cast")
    ssa.matmul(
        cur, weight_shape=(n, k), transpose_b=True, output_dtype=Slot.of(_quant_dtype_code(abi.output_dtype)),
        weight_dtype=Slot.of(_quant_dtype_code(abi.weight_dtype)), compute_dtype=Slot.of(_quant_dtype_code(abi.compute_dtype)), name="router",
    )
    emitted = ssa.emit_logical_nodes()
    cast_nodes: tuple[LogicalOpNode, ...] = ()
    if needs_cast:
        cast_nodes = (replace(
            emitted[0],
            ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(model.activation_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(eff_router_dtype))),
            execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("cast")))),
        ),)
    router_n = replace(emitted[-1], semantic_kind="router", ports=EMPTY_OP_PORT_CONTRACT, quant=q_contract, execution=mm_exec)
    return cast_nodes, router_n, abi.output_dtype, dtype_bytes(abi.output_dtype)


def _noaux_tc_chain_logical(
    *, prefix: str, logits_input: str, weight_dtype: str,
    stage: int, layer: int, requests: tuple[str, ...], plan: LayerPlan, tokens: int, mode: str,
) -> tuple[LogicalOpNode, ...]:
    """Emit pure SSA ``noaux_tc`` grouped-topk routing chain (7 nodes, 0 legacy builders)."""
    experts, groups, group_topk, selected = int(plan.num_experts), max(1, int(plan.router_groups)), max(1, int(plan.router_group_topk)), int(plan.top_k)
    role = _router_ssa_role(mode)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests)
    logits_v = ssa.input("x", (tokens, experts), _quant_dtype_code(weight_dtype), producer=NodeId(logits_input))
    (scores_v,) = ssa.native_vector(((PortName("x"), logits_v),), family=OpFamilyId("sigmoid"), output_dtype=Slot.of(DTypeCode.FP32), name="router_scores")
    (biased_v,) = ssa.native_vector(((PortName("x"), scores_v),), family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.FP32), name="router_correction_bias")
    grouped_v = ssa.reshape(biased_v, (tokens, groups, experts // groups))
    (group_scores_v,) = ssa.native_vector(((PortName("x"), grouped_v),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32), reduce_axes=(-1,), name="router_group_score", accepts_strided=True)
    (group_select_v,) = ssa.moe_routing(group_scores_v, kind="topk", output_dtype=Slot.of(DTypeCode.FP32), output_width=Slot.of(group_topk), name="router_group_topk")
    (mask_v,) = ssa.native_vector(((PortName("mask"), group_select_v), (PortName("x"), biased_v)), family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.FP32), native_call=_out_call(DTypeCode.FP32, (tokens, experts)), name="router_group_mask")
    (expert_topk_v,) = ssa.moe_routing(mask_v, kind="topk", output_dtype=Slot.of(DTypeCode.INT32), output_width=Slot.of(selected), name="router_expert_topk")
    ssa.native_vector(((PortName("ids"), expert_topk_v), (PortName("scores"), scores_v)), family=OpFamilyId("routing"), output_dtype=Slot.of(DTypeCode.FP32), native_call=_out_call(DTypeCode.FP32, (tokens, selected)), name="router_weight_gather")
    scores_n, biased_n, g_scores_n, g_select_n, mask_n, expert_n, weights_n = ssa.emit_logical_nodes()
    fp32_q = OpQuantContract(input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32))
    topk_low = OpLoweringContract(semantic_family=Slot.of(OpFamilyId("topk")))
    return (
        replace(
            scores_n,
            ports=replace(scores_n.ports, tensor_outputs=()),
            quant=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)),
                output_format=Slot.of(DTypeCode.FP32),
            ),
            execution=OpExecutionContract(moe=OpMoeContract(score_function=Slot.of("sigmoid"))),
        ),
        replace(
            biased_n,
            ports=replace(biased_n.ports, tensor_outputs=()),
            quant=fp32_q,
            execution=OpExecutionContract(
                moe=OpMoeContract(
                    correction_bias_elements=Slot.of(experts),
                    correction_bias_bytes=Slot.of(experts * NOAUX_BIAS_BYTES),
                ),
            ),
        ),
        replace(
            g_scores_n,
            ports=replace(g_scores_n.ports, tensor_outputs=()),
            quant=fp32_q,
            execution=OpExecutionContract(
                lowering=topk_low,
                moe=OpMoeContract(router_topk_mode=Slot.of("group_score")),
            ),
        ),
        replace(
            g_select_n,
            ports=replace(g_select_n.ports, tensor_outputs=()),
            quant=fp32_q,
            execution=OpExecutionContract(
                lowering=topk_low,
                moe=OpMoeContract(
                    group_topk=Slot.of(group_topk),
                    groups=Slot.of(groups),
                    router_topk_mode=Slot.of("group_topk"),
                ),
            ),
        ),
        replace(
            mask_n,
            ports=replace(mask_n.ports, tensor_outputs=()),
            quant=fp32_q,
            execution=OpExecutionContract(
                lowering=OpLoweringContract(
                    semantic_family=Slot.of(OpFamilyId("elementwise")),
                    native_kind=Slot.of(SymbolName(cann_symbols.InplaceMaskedFillScalar)),
                ),
            ),
        ),
        replace(
            expert_n,
            ports=replace(expert_n.ports, tensor_outputs=()),
            quant=OpQuantContract(
                input_format=Slot.of(DTypeCode.FP32),
                output_format=Slot.of(DTypeCode.INT32),
                compute_format=Slot.of(DTypeCode.FP32),
                topk_ids_dtype=Slot.of(DTypeCode.INT32),
            ),
            execution=OpExecutionContract(
                lowering=topk_low,
                moe=OpMoeContract(
                    top_k=Slot.of(selected),
                    router_topk_mode=Slot.of("expert_topk"),
                ),
            ),
        ),
        replace(
            weights_n,
            quant=OpQuantContract(
                input_format=Slot.of(DTypeCode.FP32),
                output_format=Slot.of(DTypeCode.FP32),
                router_weight_dtype=Slot.of(DTypeCode(weight_dtype)),
            ),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("GatherElements"))),
            ),
            ports=replace(
                weights_n.ports,
                tensor_outputs=(),
                topk_ids_producer=Slot.of(NodeId(expert_n.op_id)),
            ),
        ),
    )


def raw_selection_logical(
    *, prefix: str, plan: LayerPlan, logits_input: str, weight_dtype: str,
    stage: int, requests: tuple[str, ...], tokens: int, mode: str,
) -> tuple[tuple[LogicalOpNode, ...], LogicalOpNode, str, str]:
    """Emit pure SSA declared per-operator router selection chain."""
    hash_table = plan.router_mode == "hash"
    noaux_tc = bool(plan.router_noaux_tc) and not hash_table
    role = _router_ssa_role(mode)
    nodes: list[LogicalOpNode] = []
    if noaux_tc:
        nodes.extend(_noaux_tc_chain_logical(
            prefix=prefix, logits_input=logits_input, weight_dtype=weight_dtype,
            stage=stage, layer=plan.index, requests=requests, plan=plan, tokens=tokens, mode=mode,
        ))
        select, eff_weight_dtype, ids_producer = nodes[-1], nodes[-1].logical_outputs[0].dtype.value, nodes[-2].op_id
    else:
        score = op_enums.parse_score_function(plan.router_mode)
        routing = (
            MoeRoutingKernelSpec(
                tokens=tokens, hidden_size=plan.num_experts, num_experts=plan.num_experts,
                top_k=plan.top_k, norm_type=score, dtype=DTypeCode.FP32, output_dtype=parse_dtype_code(weight_dtype),
            )
            if score == "softmax" or score == "sigmoid" or score == "sqrtsoftplus" else None
        )
        has_gs = plan.router_groups > 1 and not hash_table
        ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
        logits_v = ssa.input("x", (tokens, plan.num_experts), _quant_dtype_code(weight_dtype), producer=NodeId(logits_input))
        topk_in = logits_v
        if has_gs:
            (gs_v,) = ssa.native_vector(((PortName("x"), logits_v),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32), native_call=_out_call(DTypeCode.FP32, (tokens, plan.router_groups, plan.router_group_topk)), name="group_select")
            topk_in = ssa.reshape(gs_v, (tokens, plan.router_groups * plan.router_group_topk))
        ssa.moe_routing(topk_in, kind="topk", output_dtype=Slot.of(DTypeCode.FP32), output_width=Slot.of(plan.num_experts), routing_spec=Slot.of(routing) if routing is not None else EMPTY_SLOT, name="topk")
        emitted = ssa.emit_logical_nodes()
        if has_gs:
            nodes.append(replace(
                emitted[0],
                ports=EMPTY_OP_PORT_CONTRACT,
                quant=OpQuantContract(input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32)),
                execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("topk"))), moe=OpMoeContract(router_topk_mode=Slot.of("group_topk"))),
            ))
        w_fmt = Slot.of(op_enums.parse_numeric_format(weight_dtype))
        w_dt = _quant_dtype_code(weight_dtype)
        sel_shape = (tokens, int(plan.top_k))
        topk_node = emitted[-1]
        select = replace(
            topk_node,
            logical_outputs=(
                TensorSpec(f"{topk_node.op_id}.weights", sel_shape, w_dt, round(tokens * int(plan.top_k) * dtype_bytes(w_dt.value))),
                TensorSpec(f"{topk_node.op_id}.ids", sel_shape, DTypeCode.INT32, round(tokens * int(plan.top_k) * dtype_bytes("int32"))),
            ),
            ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(input_format=w_fmt, output_format=w_fmt, topk_ids_dtype=Slot.of(DTypeCode.INT32), router_weight_dtype=Slot.of(DTypeCode(weight_dtype))),
            execution=OpExecutionContract(
                kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(routing))) if routing is not None else EMPTY_SLOT,
                moe=OpMoeContract(score_function=Slot.of(score), num_experts=Slot.of(int(plan.num_experts)), top_k=Slot.of(int(plan.top_k))),
            ),
        )
        nodes.append(select)
        eff_weight_dtype, ids_producer = weight_dtype, select.op_id
    eff_fmt = Slot.of(op_enums.parse_numeric_format(eff_weight_dtype))
    sel_out_port = "output" if noaux_tc else "weights"
    if plan.router_norm_topk:
        norm_ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
        norm_ssa.native_vector(
            ((PortName("x"), norm_ssa.input("x", (tokens, plan.top_k), DTypeCode.FP32, producer=NodeId(select.op_id))),),
            family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.FP32), name="route_normalize",
        )
        (norm_n,) = norm_ssa.emit_logical_nodes()
        select = replace(
            norm_n, input_producers=((0, select.op_id, sel_out_port),), ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(input_format=eff_fmt, output_format=eff_fmt),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("elementwise"))),
                moe=OpMoeContract(ffn_role=Slot.of("route_normalize")),
            ),
        )
        nodes.append(select)
        sel_out_port = "output"
    if not hash_table and float(plan.routed_scaling_factor) != 1.0:
        scale_ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
        scale_ssa.native_vector(
            ((PortName("x"), scale_ssa.input("x", (tokens * plan.top_k,), DTypeCode.FP32, producer=NodeId(select.op_id))),),
            family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.FP32), name="route_scale",
        )
        (scale_n,) = scale_ssa.emit_logical_nodes()
        select = replace(
            scale_n, input_producers=((0, select.op_id, sel_out_port),), ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(input_format=eff_fmt, output_format=eff_fmt),
            execution=OpExecutionContract(moe=OpMoeContract(routed_scaling_factor=Slot.of(float(plan.routed_scaling_factor)))),
        )
        nodes.append(select)
    return tuple(nodes), select, ids_producer, select.op_id


def declare_router_selection_logical(
    *, nodes: MutableSequence[LogicalOpNode], key: str, plan: LayerPlan, tokens: int, weight_dtype: str,
    contract_kind: str, cann_kind: str | None, fused: bool, members: Sequence[str],
    entries: Sequence[str], anchor: str, selection_mode: str, noaux_tc: bool,
) -> None:
    """Declare the router selection subgraph on its anchor SSA ``LogicalOpNode``."""
    is_norm_type_2 = (
        selection_mode == HASH_SELECTION_MODE
        or plan.router_mode.strip().lower() == "sqrtsoftplus"
        or cann_kind == cann_symbols.MoeGatingTopKHash
    )
    renorm = bool(plan.router_norm_topk and selection_mode == SCORE_SELECTION_MODE and not is_norm_type_2)
    external_renorm = bool(
        plan.router_norm_topk and (selection_mode == HASH_SELECTION_MODE or is_norm_type_2) and not fused
    )
    view = {
        "tokens": tokens, "experts": plan.num_experts, "topk": plan.top_k,
        "dtype": weight_dtype, "native_kind": contract_kind, "cann_native_kind": cann_kind,
        "fused": fused, "selection_mode": selection_mode, "score_function": plan.router_mode,
        "renorm": renorm, "external_renorm": external_renorm,
        "noaux_tc": noaux_tc, "routed_scaling_factor": float(plan.routed_scaling_factor),
        "groups": plan.router_groups, "group_topk": plan.router_group_topk,
    }
    parameters = {
        "score_function": plan.router_mode, "renorm": renorm, "external_renorm": external_renorm,
        "noaux_tc": noaux_tc, "routed_scaling_factor": float(plan.routed_scaling_factor),
        "groups": plan.router_groups, "group_topk": plan.router_group_topk,
        "fused_native_kind": cann_kind if fused else None,
    }
    declare_group(
        nodes, key=key, role="router_selection", family="moe", members=members, entries=entries, anchor=anchor,
        block="ffn", scope_role="body", view=project_json(view),
        implementation=project_json({
            "native_kind": cann_kind if fused else contract_kind, "contract_native_kind": contract_kind,
            "kind": "declared_fused_cann_gating" if fused else "declared_native_correspondence",
            "fused": fused, "declared_parameters": parameters,
        }),
        source=project_json(ROUTER_TORCH_SOURCE),
    )
