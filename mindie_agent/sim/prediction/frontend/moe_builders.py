# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical MoE router and native communication boundaries on native SSA."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.expert_slots import FUSED_MC2_DISABLED
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import (
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
)
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.graph_rewriter import PortRef, replace_subgraph_nodes
from mindie_agent.sim.ir.leaf_specs import MoeRoutingKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend import moe_caller_plan as _caller_plan
from mindie_agent.sim.prediction.frontend import moe_communication
from mindie_agent.sim.prediction.frontend import moe_router_builders as _router
from mindie_agent.sim.prediction.frontend import moe_transport_config as _transport_cfg
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model_types import LayerPlan


_EXPERT_ID_DTYPE = "int32"
configure_moe_caller = _caller_plan.configure_moe_caller
select_moe_comm = _caller_plan.select_moe_comm
HASH_NATIVE_KIND = cann_symbols.MoeGatingTopKHash
TOPK_NATIVE_KIND = cann_symbols.MoeGatingTopK
INIT_ROUTING_NATIVE_KIND = cann_symbols.MoeInitRoutingV3
NORM_TYPE_SOFTMAX = 0
NORM_TYPE_SIGMOID = 1
NORM_TYPE_SQRTSOFTPLUS = 2
NORM_TYPE_SIGMOID_OPTIONAL_RENORM = 3
INIT_ROUTING_QUANT_MODE_INT8 = 1
INIT_ROUTING_QUANT_MODE_MXFP8_E5M2 = 2
INIT_ROUTING_QUANT_MODE_MXFP8_E4M3 = 3
MX_SCALE_GROUP = 32
_MX_INPUT_DTYPES = frozenset({"bf16", "fp16", "bfloat16", "float16"})
_E8M0_SCALES = frozenset({"fp8_e8m0", "e8m0"})
_PER_ROW_SCALES = frozenset({"fp32", "float32"})
_NON_FUSED_INIT_ROUTING_BACKENDS = frozenset({"alltoall", "alltoallv"})
_ROUTING_RECIPES = frozenset({
    "router_topk", "router_group_topk", "route_normalize", "route_pack", "hash_routing",
    "router_sigmoid_scores", "router_group_score_top2", "router_group_mask", "router_expert_topk",
    "router_weight_gather", "router_routed_scale", "router_correction_bias", "moe_gating_topk", INIT_ROUTING_NATIVE_KIND,
})
_ROUTING_FAMILIES = frozenset({"topk", "routing", "moe_gating"})
GATING_SELECTOR = "moe_gating"
GATING_IMPLEMENTATION = "ascend_cann_gating"
_GATING_FIELDS = frozenset({"implementation", "enabled", "native_kind", "source"})
_GATING_ABI_DTYPE_ALIASES = MappingProxyType({"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"})


def _native_gating_dispatch(plan: LayerPlan, *, hash_table: bool, noaux_tc: bool) -> tuple[str, int]:
    """Select CANN fused gating symbol and norm_type from the declared score mode."""
    mode = plan.router_mode.strip().lower()
    if hash_table or mode in {"hash", "sqrtsoftplus"}:
        return HASH_NATIVE_KIND, NORM_TYPE_SQRTSOFTPLUS
    if mode == "sigmoid" or noaux_tc:
        return TOPK_NATIVE_KIND, NORM_TYPE_SIGMOID
    if not mode or mode == "softmax":
        return TOPK_NATIVE_KIND, NORM_TYPE_SOFTMAX
    raise ModelingError(f"moe_gating_router_mode_unsupported:{mode}")


def with_effective_moe_protocol(
    selected: moe_communication.NativeMoeProtocol | None, *, runtime: Software, fused_level: int | None,
    tokens: int, phase: str,
) -> moe_communication.NativeMoeProtocol | None:
    if selected is None or fused_level is None or moe_communication.select_native_protocol(runtime.kernels) is not None:
        return selected
    config = moe_communication.MoeCommConfig.from_items(selected.get("moe_comm"))
    if config is None:
        return selected
    if fused_level == FUSED_MC2_DISABLED:
        capacity = moe_communication.source_mc2_tokens_capacity(
            max_num_reqs=config.max_num_reqs, uniform_decode_query_len=config.uniform_decode_query_len,
            capture_sizes=config.capture_sizes, tp=config.tp, enable_prefill_mc2=config.enable_prefill_mc2,
            max_num_batched_tokens=config.max_num_batched_tokens,
            enable_fused_mc2=config.mode == moe_communication.ALWAYS_MC2,
            mega_moe_supported=False, is_decode_only_node=False,
        )
        config = replace(config, capacity=capacity, mega_moe_supported=False, enable_fused_mc2=False)
    config = replace(config, fused_mc2_level=fused_level)
    chosen = config.select(tokens, phase=phase)
    if chosen not in {moe_communication.MC2, moe_communication.FUSED_MC2}:
        return None
    return moe_communication.common_native_protocol(chosen, fused_level, config)


@dataclass(frozen=True, slots=True)
class _RouterSelectionLogical:
    """Pure SSA router selection boundary for one MoE layer."""

    nodes: tuple[LogicalOpNode, ...]
    select: LogicalOpNode | None
    ids_producer: str
    weights_producer: str | None
    fused: bool
    contract_kind: str
    cann_kind: str
    raw_nodes: tuple[LogicalOpNode, ...] = ()
    split: int = 0
    promote_logits: bool = False
    norm_in: str = ""
    native_dtype: str = ""


def declared_gating(kernels: Mapping[str, JsonValue] | None) -> JsonObject | None:
    """The declared CANN gating overlay entry, or ``None`` when absent."""
    raw = (kernels or {}).get(GATING_SELECTOR)
    if raw is None or raw is False:
        return None
    if isinstance(raw, str):
        raw = {"implementation": raw}
    if not isinstance(raw, dict):
        raise ModelingError("moe_gating_declaration_requires_mapping_or_name")
    if set(raw) - _GATING_FIELDS:
        raise ModelingError("moe_gating_declaration_fields_unknown")
    name = str(raw.get("implementation") or GATING_IMPLEMENTATION)
    if name != GATING_IMPLEMENTATION:
        raise ModelingError(f"moe_gating_declaration_unsupported:{name}")
    return dict(raw, implementation=name) if bool(raw.get("enabled", True)) else None


def cann_native_active(runtime: Software | None) -> bool:
    """True when the Ascend CANN 9.2.1 MoE gating fusion owns this graph."""
    return _native_gating_arch(runtime) is not None


def _native_gating_arch(runtime: Software | None, *, arch_family: str | None = None) -> str | None:
    """Return the declared architecture of an active native gating policy."""
    if runtime is None or runtime.stack_context.raw_eager:
        return None
    policy = runtime.execution_overrides.execution_policy
    if policy.present and policy.value.raw_eager.value_or(False):
        return None
    stack_track = (
        runtime.stack_context.stack_track
        if runtime.stack_context.stack_track
        else (runtime.spine_contract.value.stack_track if runtime.spine_contract.present else "")
    )
    if stack_track.strip().lower() in {"eager", "raw_eager"}:
        return None
    kernels = runtime.kernels or {}
    if declared_gating(kernels) is None:
        return None
    if ("recipes" in kernels and _caller_plan.declared_names(kernels["recipes"]) & _ROUTING_RECIPES) or (
        "families" in kernels and _caller_plan.declared_names(kernels["families"]) & _ROUTING_FAMILIES
    ):
        return None
    resolved_arch = arch_family if arch_family is not None else runtime.stack_context.target_arch
    return resolved_arch.strip().upper()


def _is_routed_scale_node(node: LogicalOpNode) -> bool:
    return node.execution.moe.routed_scaling_factor.present


def _fused_gating_logical(
    *, prefix: str, plan: LayerPlan, logits_input: str, members: Sequence[LogicalOpNode],
    stage: int, requests: tuple[str, ...], tokens: int, vocab_size: int, mode: str, weight_dtype: str,
    hash_table: bool, noaux_tc: bool, cann_kind: str | None = None,
    norm_type: int | None = None, routed_scale_in_kernel: bool | None = None,
) -> LogicalOpNode:
    """Emit one pure SSA ``moe_gating_topk`` node conserving the fused router subgraph."""
    experts, selected = int(plan.num_experts), int(plan.top_k)
    resolved_kind, resolved_norm_type = _native_gating_dispatch(plan, hash_table=hash_table, noaux_tc=noaux_tc)
    native_kind = cann_kind or resolved_kind
    effective_norm_type = resolved_norm_type if norm_type is None else int(norm_type)
    owns_routed_scale = (
        bool(routed_scale_in_kernel) if routed_scale_in_kernel is not None
        else (bool(noaux_tc) or native_kind == HASH_NATIVE_KIND or any(_is_routed_scale_node(m) for m in members))
    )
    effective_routed_scale = float(plan.routed_scaling_factor) if owns_routed_scale else 1.0
    renorm = bool(plan.router_norm_topk and not hash_table and effective_norm_type != NORM_TYPE_SQRTSOFTPLUS)
    groups, selected_groups = plan.router_groups or 1, plan.router_group_topk or 1
    score: Literal["softmax", "sigmoid", "sqrtsoftplus"] = (
        "sqrtsoftplus" if effective_norm_type == NORM_TYPE_SQRTSOFTPLUS
        else "softmax" if effective_norm_type == NORM_TYPE_SOFTMAX else "sigmoid"
    )
    routing = MoeRoutingKernelSpec(
        variant="moe_gating_topk_hash" if (hash_table or score == "sqrtsoftplus") else "moe_gating_topk",
        tokens=tokens, num_experts=experts, hidden_size=experts, top_k=selected,
        group_count=groups, group_topk=selected_groups, norm_type=score,
        has_correction_bias=noaux_tc, renormalize=renorm, routed_scaling_factor=effective_routed_scale,
        selection_mode="hash" if hash_table else "score", dtype=_b.DTypeCode.FP32, output_dtype=_b.parse_dtype_code(weight_dtype),
    )
    w_dt = _b.parse_dtype_code(weight_dtype)
    native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT
    if native_kind == HASH_NATIVE_KIND:
        operands = [op_domain_contracts.TensorGeometry(_b.PortName("x"), Slot.of(w_dt), Slot.of((tokens, experts)), producer=Slot.of(_b.NodeId(logits_input)))]
        if noaux_tc:
            operands.append(op_domain_contracts.TensorGeometry(_b.PortName("bias"), Slot.of(w_dt), Slot.of((experts,))))
        if hash_table:
            operands.extend((
                op_domain_contracts.TensorGeometry(_b.PortName("input_ids"), Slot.of(_b.DTypeCode.INT32), Slot.of((tokens,))),
                op_domain_contracts.TensorGeometry(_b.PortName("tid2eid"), Slot.of(_b.DTypeCode.INT32), Slot.of((vocab_size, selected))),
            ))
        native_call = Slot.of(op_domain_contracts.NativeCallDeclaration(
            abi_id=Slot.of(HASH_NATIVE_KIND), caller=Slot.of("_C_ascend.moe_gating_top_k_hash"),
            native_kinds=(_router.CONTRACT_HASH,), inputs=tuple(operands),
            outputs=(
                op_domain_contracts.TensorGeometry(_b.PortName("y"), Slot.of(w_dt), Slot.of((tokens, selected))),
                op_domain_contracts.TensorGeometry(_b.PortName("expert_idx"), Slot.of(_b.DTypeCode.INT32), Slot.of((tokens, selected))),
                op_domain_contracts.TensorGeometry(_b.PortName("out"), Slot.of(_b.DTypeCode.FP32), Slot.of((tokens, experts))),
            ),
        ))
    role = _router._router_ssa_role(mode)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
    logits_v = ssa.input("x", (tokens, experts), _b.parse_dtype_code(weight_dtype), producer=_b.NodeId(logits_input))
    ssa.moe_routing(
        logits_v, kind="topk", output_dtype=Slot.of(_b.DTypeCode.FP32), output_width=Slot.of(selected),
        routing_spec=Slot.of(routing), native_call=native_call, name="moe_gating_topk",
    )
    (node,) = ssa.emit_logical_nodes()
    w_fmt = Slot.of(op_enums.parse_numeric_format(weight_dtype))
    sel_shape = (tokens, selected)
    return replace(
        node,
        logical_outputs=(
            TensorSpec(f"{node.op_id}.weights", sel_shape, w_dt, round(tokens * selected * dtype_bytes(w_dt.value))),
            TensorSpec(f"{node.op_id}.ids", sel_shape, _b.DTypeCode.INT32, round(tokens * selected * dtype_bytes("int32"))),
        ),
        ports=replace(node.ports, tensor_inputs=(), tensor_outputs=()),
        execution=op_execution_contracts.OpExecutionContract(
            lowering=op_execution_contracts.OpLoweringContract(native_kind=Slot.of(SymbolName(native_kind)), native_call=native_call),
            kernels=Slot.of(op_extended_contracts.KernelExecutionDeclarations(routing=Slot.of(routing))),
            pointwise=op_execution_contracts.OpPointwiseContract(norm_type=Slot.of(op_enums.parse_norm_kind(str(effective_norm_type)))),
            moe=op_execution_contracts.OpMoeContract(
                score_function=Slot.of(op_enums.parse_score_function(plan.router_mode)),
                selection_mode=Slot.of(op_enums.parse_selection_mode(_router.HASH_SELECTION_MODE if hash_table else _router.SCORE_SELECTION_MODE)),
                renorm=Slot.of(renorm), noaux_tc=Slot.of(noaux_tc), routed_scaling_factor=Slot.of(effective_routed_scale),
                groups=Slot.of(groups), group_topk=Slot.of(selected_groups), top_k=Slot.of(selected), num_experts=Slot.of(experts),
                correction_bias_elements=Slot.of(experts) if noaux_tc else EMPTY_SLOT,
                correction_bias_bytes=Slot.of(experts * _router.NOAUX_BIAS_BYTES) if noaux_tc else EMPTY_SLOT,
            ),
        ),
        quant=op_contracts.OpQuantContract(
            input_format=w_fmt, output_format=w_fmt,
            topk_ids_dtype=Slot.of(_b.DTypeCode.INT32), router_weight_dtype=Slot.of(_b.DTypeCode(weight_dtype)),
        ),
    )


def _router_precision_cast_logical(
    *, op_id: str, producer: str, stage: int, layer: int, requests: tuple[str, ...],
    mode: str, shape: tuple[int, int], input_dtype: str, output_dtype: str, port: str = "output",
) -> LogicalOpNode:
    role = _router._router_ssa_role(mode)
    ssa = LogicalGraphBuilder(layer_idx=layer, role=role, stage=stage, requests=requests)
    src_v = ssa.input("x", shape, _b.parse_dtype_code(input_dtype), producer=_b.NodeId(producer))
    ssa.native_vector(((_b.PortName("x"), src_v),), family=OpFamilyId("cast"), output_dtype=Slot.of(_b.parse_dtype_code(output_dtype)), name=op_id)
    (node,) = ssa.emit_logical_nodes()
    return replace(
        node,
        quant=op_contracts.OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(input_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(output_dtype))),
        ports=op_contracts.OpPortContract(source_output=Slot.of(_b.PortName(port)), primary_output=Slot.of(_b.PortName(port))),
        execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("cast")))),
    )


def build_selection_logical(
    *, prefix: str, plan: LayerPlan, logits_input: str, weight_dtype: str,
    stage: int, requests: tuple[str, ...], tokens: int, vocab_size: int, mode: str, runtime: Software | None,
    arch_family: str | None = None,
) -> _RouterSelectionLogical:
    """Build the pure SSA router selection boundary, fused when Ascend owns the graph."""
    raw_nodes, select, ids_producer, weights_producer = _router.raw_selection_logical(
        prefix=prefix, plan=plan, logits_input=logits_input, weight_dtype=weight_dtype,
        stage=stage, requests=requests, tokens=tokens, mode=mode,
    )
    raw_nodes = tuple(
        replace(n, logical_outputs=tuple(
            replace(s, name=s.name.removeprefix(f"{n.op_id}.")) for s in n.logical_outputs
        ))
        for n in raw_nodes
    )
    if not raw_nodes:
        return _RouterSelectionLogical((), select, "", None, False, _router.CONTRACT_SCORE, "")
    select = raw_nodes[-1]
    hash_table = plan.router_mode == "hash"
    noaux_tc = bool(plan.router_noaux_tc) and not hash_table
    contract = _router.CONTRACT_HASH if hash_table else _router.CONTRACT_SCORE
    cann_kind, norm_type = _native_gating_dispatch(plan, hash_table=hash_table, noaux_tc=noaux_tc)
    resolved_arch = _native_gating_arch(runtime, arch_family=arch_family)
    fused = resolved_arch is not None
    raw_in = str(weight_dtype or "").strip().lower()
    norm_in = fr.lookup_or(_GATING_ABI_DTYPE_ALIASES, raw_in, raw_in)
    if fused and not plan.router_norm_topk:
        if noaux_tc and norm_type == NORM_TYPE_SIGMOID and resolved_arch == "A5":
            norm_type = NORM_TYPE_SIGMOID_OPTIONAL_RENORM
        elif norm_type in {NORM_TYPE_SIGMOID, NORM_TYPE_SQRTSOFTPLUS}:
            fused = False
    nodes, split, promote_logits, native_dtype = raw_nodes, len(raw_nodes), False, weight_dtype
    if fused:
        split = len(raw_nodes) if (hash_table or noaux_tc or cann_kind == HASH_NATIVE_KIND) else (
            len(raw_nodes) - int(bool(raw_nodes) and _is_routed_scale_node(raw_nodes[-1]))
        )
        members = raw_nodes[:split]
        promote_logits = cann_kind == TOPK_NATIVE_KIND and noaux_tc and norm_in != "fp32"
        native_dtype = "fp32" if promote_logits else weight_dtype
        prefix_nodes: list[LogicalOpNode] = []
        gating_in = logits_input
        if promote_logits:
            widened = _router_precision_cast_logical(
                op_id=prefix + ".router_logits_cast", producer=logits_input, stage=stage, layer=plan.index,
                requests=requests, mode=mode, shape=(tokens, plan.num_experts), input_dtype=norm_in, output_dtype=native_dtype,
            )
            prefix_nodes.append(widened)
            gating_in = widened.op_id
        gating = _fused_gating_logical(
            prefix=prefix, plan=plan, logits_input=gating_in, members=members, stage=stage, requests=requests,
            tokens=tokens, vocab_size=vocab_size, mode=mode, weight_dtype=native_dtype, hash_table=hash_table,
            noaux_tc=noaux_tc, cann_kind=cann_kind, norm_type=norm_type,
            routed_scale_in_kernel=bool(noaux_tc) or cann_kind == HASH_NATIVE_KIND or any(_is_routed_scale_node(m) for m in members),
        )
        tail_nodes = raw_nodes[split:]
        if tail_nodes:
            last_member = members[-1]
            last_out = last_member.logical_outputs[0].name if last_member.logical_outputs else "output"
            redirects = (
                (PortRef(_b.NodeId(last_member.op_id), _b.PortName(last_out)), PortRef(_b.NodeId(gating.op_id), _b.PortName("weights"))),
            )
            rewritten, _ = replace_subgraph_nodes(
                raw_nodes, members, (*prefix_nodes, gating), redirects,
                preserve_shape=False, preserve_dtype=False,
            )
        else:
            rewritten = (*prefix_nodes, gating)
        if promote_logits:
            rewritten = (*rewritten, _router_precision_cast_logical(
                op_id=prefix + ".router_weights_cast", producer=gating.op_id, stage=stage, layer=plan.index,
                requests=requests, mode=mode, shape=(tokens, plan.top_k), input_dtype=native_dtype, output_dtype=norm_in, port="weights",
            ))
        nodes = rewritten
        select, ids_producer, weights_producer = nodes[-1], gating.op_id, nodes[-1].op_id
    boundary = (
        next((i for i, n in enumerate(nodes) if n.execution.moe.ffn_role == Slot.of("route_normalize")), len(nodes))
        if hash_table and not fused else len(nodes)
    )
    node_list = list(nodes)
    _router.declare_router_selection_logical(
        nodes=node_list, key=prefix + ".router_selection", plan=plan, tokens=tokens, weight_dtype=weight_dtype,
        contract_kind=contract, cann_kind=cann_kind, fused=fused,
        members=tuple(node.op_id for node in node_list[:boundary]), entries=(node_list[0].op_id,),
        anchor=node_list[boundary - 1].op_id,
        selection_mode=_router.HASH_SELECTION_MODE if hash_table else _router.SCORE_SELECTION_MODE, noaux_tc=noaux_tc,
    )
    nodes, select = tuple(node_list), node_list[-1]
    return _RouterSelectionLogical(
        nodes=nodes, select=select, ids_producer=ids_producer, weights_producer=weights_producer,
        fused=fused, contract_kind=contract, cann_kind=cann_kind, raw_nodes=raw_nodes,
        split=split, promote_logits=promote_logits, norm_in=norm_in, native_dtype=native_dtype,
    )


def dispatch_quantizes_internally(runtime: Software | None) -> bool:
    """True when the selected native dispatch owns its own row quantization."""
    if runtime is None:
        return False
    protocol = moe_communication.select_native_protocol(runtime.kernels)
    return protocol is not None and protocol["kind"] == "arch22_v2_caller" and protocol.get("dispatch_quant", "none") != "none"


def _routing_quant_mode(quant: op_contracts.OpQuantContract, *, row_width: int, input_format: str) -> int | None:
    """Return CANN ``MoeInitRoutingV3`` ``quant_mode`` (3=E4M3, 2=E5M2, 1=INT8) or ``None``."""
    payload, scale = quant.output_format.text_or("").strip().lower(), quant.activation_scale_format.text_or("").strip().lower()
    group, src = quant.activation_group_size.value_or(0), quant.input_format.text_or(input_format).strip().lower()
    if payload in {"fp8_e4m3", "fp8_e5m2"}:
        if (src and src not in _MX_INPUT_DTYPES) or group != MX_SCALE_GROUP or scale not in _E8M0_SCALES:
            return None
        return INIT_ROUTING_QUANT_MODE_MXFP8_E4M3 if payload == "fp8_e4m3" else INIT_ROUTING_QUANT_MODE_MXFP8_E5M2
    if payload == "int8" and scale in _PER_ROW_SCALES:
        scale_shape = quant.activation_scale_shape.value_or(())
        if group > 0:
            per_row_width = row_width > 0 and group == row_width
            per_row_shape = bool(scale_shape) and (len(scale_shape) == 1 or scale_shape[-1] == 1)
            if not (per_row_width or (row_width <= 0 and per_row_shape)):
                return None
        return INIT_ROUTING_QUANT_MODE_INT8
    return None


def _resolve_all2all_backend(runtime: Software | None = None, all2all_backend: str | None = None) -> str:
    if all2all_backend is not None:
        return str(all2all_backend).strip().lower()
    if runtime is None or runtime.moe_recipe != "alltoall" or runtime.ep_alltoall_high_throughput:
        return ""
    return runtime.sharding_overrides.all2all_backend.strip().lower()


def absorb_init_routing_logical(
    *, pack: LogicalOpNode | None, quantizer: LogicalOpNode | None, ep: int,
    dispatch_owns_quant: bool = False, runtime: Software | None = None, all2all_backend: str | None = None,
) -> tuple[LogicalOpNode | None, str | None]:
    """Fold one EP dispatch quantizer SSA node into ``aclnnMoeInitRoutingV3``."""
    if (
        ep <= 1 or quantizer is None or pack is None or dispatch_owns_quant
        or _resolve_all2all_backend(runtime, all2all_backend) in _NON_FUSED_INIT_ROUTING_BACKENDS
        or quantizer.quant.quantization_scope.text_or("") != "moe_dispatch_expert_input"
    ):
        return pack, None
    quant = quantizer.quant
    q_shape = quantizer.logical_outputs[0].shape if quantizer.logical_outputs else ()
    p_shape = pack.logical_outputs[0].shape if pack.logical_outputs else ()
    pack_dtype = pack.logical_outputs[0].dtype.value if pack.logical_outputs else pack.quant.output_format.text_or("")
    row_width = int(q_shape[-1]) if q_shape else 0
    if (quant_mode := _routing_quant_mode(quant, row_width=row_width, input_format=pack_dtype)) is None:
        return pack, None
    inverse_bytes = (math.prod(max(0, int(e)) for e in p_shape) if p_shape else 0) * _router.SELECTED_ID_BYTES
    operands = pack.execution.operands.value_or(op_extended_contracts.OperandExecutionDeclaration())
    return replace(
        pack, semantic_kind="routing",
        quant=replace(quant, quantization_scope=Slot.of("absorbed_dispatch_expert_input"), dispatch_quant_mode=Slot.of(op_enums.parse_comm_quant_mode(str(quant_mode)))),
        execution=replace(
            pack.execution,
            operands=Slot.of(replace(operands, inverse_index_bytes=Slot.of(inverse_bytes), inverse_index_dtype=Slot.of(_b.DTypeCode.INT32))),
            lowering=replace(pack.execution.lowering, native_kind=Slot.of(SymbolName(INIT_ROUTING_NATIVE_KIND))),
            moe=replace(pack.execution.moe, ffn_role=Slot.of("route_pack"), moe_init_routing=Slot.of(op_domain_contracts.MoeTransportGeometry(
                kind=Slot.of("init_routing"), route_dtype=quant.output_format, width=Slot.of(row_width), world_size=Slot.of(ep), physical_rows=Slot.of(q_shape[0]),
            ))),
        ),
    ), quantizer.op_id


def eplb_overhead_ops_logical(
    packing: LogicalOpNode, *, assignments: int, slot_count: int, local_slots: int,
) -> tuple[LogicalOpNode, LogicalOpNode]:
    """Emit pure SSA physical expert-ID lookup and group-list load recording nodes."""
    del slot_count
    if not packing.ports.topk_ids_producer.present:
        raise ModelingError("eplb_local_expert_reduce_missing_topk_ids_producer")
    producer = packing.ports.topk_ids_producer.value.value
    builder = LogicalGraphBuilder(layer_idx=packing.layer_idx, role=packing.role, stage=packing.stage, requests=packing.requests)
    builder.moe_routing(
        builder.input("topk_ids", (assignments,), _b.DTypeCode.INT32, producer=_b.NodeId(producer)),
        kind="routing", output_dtype=Slot.of(_b.DTypeCode.INT32), name=f"{packing.op_id}.physical_ids", stream=packing.stream,
    )
    builder.moe_routing(
        builder.input("expert_tokens", (local_slots,), _b.DTypeCode.INT32, producer=_b.NodeId(packing.op_id)),
        kind="routing", output_dtype=Slot.of(_b.DTypeCode.INT32), name=f"{packing.op_id}.expert_load", stream=packing.stream,
    )
    remap_n, record_n = builder.emit_logical_nodes()
    return (
        replace(remap_n, execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(native_kind=Slot.of(SymbolName("_map_to_physical_kernel"))))),
        replace(record_n, execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(native_kind=Slot.of(SymbolName("_record_expert_tokens_kernel"))))),
    )


class _ExpertCounts(Protocol):
    @property
    def basis(self) -> str: ...

    @property
    def expert_rows(self) -> tuple[int, ...]: ...


def build_transport_histogram_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], rows: float,
    ep: int, deps: str, ids_producer: str | None, realization: _ExpertCounts | None,
    mode: str, transport: _transport_cfg.Transport,
) -> tuple[tuple[LogicalOpNode, ...], str | None]:
    """Emit pure SSA local expert histogram and optional EP count allgather."""
    basis, count_dtype = ("probability_moments" if realization is None else realization.basis), transport.histogram_dtype
    count_dt = _b.parse_dtype_code(count_dtype)
    is_exact = realization is not None and basis in {"declared_integer_counts", "explicit_token_routing_integer"} and ep == 1
    counts = tuple(realization.expert_rows) if (is_exact and realization is not None) else None
    if counts is not None and (len(counts) != plan.num_experts or sum(counts) != rows):
        raise ModelingError(f"moe_transport_explicit_counts_disagree_with_source_rows:{sum(counts)}!={rows}")
    count_rows = sum(counts) if counts is not None else rows
    role = _router._router_ssa_role(mode)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
    ids_v = ssa.input("x", (_transport_cfg.ceil_rows(count_rows),), _b.DTypeCode.INT32, producer=_b.NodeId(ids_producer or deps))
    hist_out = op_domain_contracts.TensorGeometry(_b.PortName("output"), Slot.of(count_dt), Slot.of((plan.num_experts,)))
    (hist_v,) = ssa.native_vector(
        ((_b.PortName("x"), ids_v),), family=OpFamilyId("histogram"), output_dtype=Slot.of(count_dt),
        native_call=Slot.of(op_domain_contracts.NativeCallDeclaration(outputs=(hist_out,))),
        name="moe_histogram",
    )
    if ep > 1:
        ssa.collective(ssa.reshape(hist_v, (1, plan.num_experts)), kind="allgather", axis="ep", group_size=ep, dim=0, name="moe_histogram_gather")
    emitted = ssa.emit_logical_nodes()
    hist_n = replace(
        emitted[0],
        quant=op_contracts.OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(_EXPERT_ID_DTYPE)),
            output_format=Slot.of(op_enums.parse_numeric_format(count_dtype)),
            histogram_dtype=Slot.of(_b.DTypeCode(count_dtype)),
        ),
        ports=op_contracts.OpPortContract(topk_ids_producer=Slot.of(_b.NodeId(ids_producer)) if ids_producer else EMPTY_SLOT),
        execution=op_execution_contracts.OpExecutionContract(
            moe=op_execution_contracts.OpMoeContract(
                num_experts=Slot.of(plan.num_experts), routing_basis=Slot.of(op_enums.parse_moe_routing_basis(basis)),
                includes_zero_count_experts=Slot.of(True),
                source_assignments=(op_domain_contracts.AssignmentCounts(0, counts),) if counts is not None else (),
            ),
            token_work=op_execution_contracts.OpTokenWorkContract(source_rows=Slot.of(float(count_rows))),
        ),
    )
    if ep <= 1:
        return (hist_n,), None
    gather_n = replace(
        emitted[1],
        sharding=op_contracts.OpShardingContract(
            collective=Slot.of("allgather"), comm_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(ep),
            group_axis=Slot.of(AxisName("ep")), steps=Slot.of(ep - 1),
            collective_id=Slot.of(_b.CommunicatorId(prefix + ".moe_histogram_gather")),
            traffic_model=Slot.of("local_expert_count_allgather"),
        ),
        quant=op_contracts.OpQuantContract(histogram_dtype=Slot.of(_b.DTypeCode(count_dtype))),
    )
    return (hist_n, gather_n), gather_n.op_id


def build_transport_quantizer_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], pack: LogicalOpNode,
    transport: _transport_cfg.Transport, rows: float, width: int, partitions: int, mode: str,
) -> LogicalOpNode | None:
    """Emit one pure SSA dynamic payload quantizer node after pack, or ``None``."""
    pack_dtype = pack.logical_outputs[0].dtype.value if pack.logical_outputs else pack.quant.output_format.text_or("bf16")
    quantized = transport.quantized
    if not quantized and _transport_cfg._canonical_dtype(pack_dtype) == _transport_cfg._canonical_dtype(transport.payload_dtype):
        return None
    del partitions
    rows_int = _transport_cfg.ceil_rows(rows)
    if quantized:
        group_size, scale_format = (transport.scale_group or width), transport.scale_dtype
        scale_bytes = rows * transport.scale_bytes(width)
        scale_shape, _ = _transport_cfg.scale_tensor_geometry(rows_int, width, group=group_size, pack=transport.scale_pack)
    else:
        scale_bytes, scale_shape, scale_format, group_size = 0.0, (), "", width
    role = _router._router_ssa_role(mode)
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests)
    x_v = ssa.input("x", (rows_int, width), _b.parse_dtype_code(pack_dtype), producer=_b.NodeId(pack.op_id))
    payload_dt = _b.parse_dtype_code(transport.payload_dtype)
    if quantized and transport.scale_dtype:
        quant_fn = ssa.dynamic_mx_quant if transport.mxfp8 else ssa.dynamic_quant
        quant_fn(
            x_v, dtype=payload_dt, scale_dtype=_b.parse_dtype_code(transport.scale_dtype),
            group=group_size, pack=transport.scale_pack, name="moe_transport_quantize",
        )
    else:
        ssa.native_vector(((_b.PortName("x"), x_v),), family=OpFamilyId("quantize"), output_dtype=Slot.of(payload_dt), name="moe_transport_quantize")
    (node,) = ssa.emit_logical_nodes()
    return replace(
        node,
        quant=op_contracts.OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(pack_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(transport.payload_dtype)),
            activation_group_size=Slot.of(group_size), activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_format)),
            activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes),
            dispatch_dtype=Slot.of(_b.DTypeCode(transport.dispatch_dtype)), payload_dtype=Slot.of(_b.DTypeCode(transport.payload_dtype)),
            scale_dtype=Slot.of(_b.DTypeCode(transport.scale_dtype)) if transport.scale_dtype else EMPTY_SLOT,
            scale_granularity=Slot.of(op_enums.parse_scale_granularity(transport.scale_granularity)),
            scale_group=Slot.of(group_size if quantized else 0), quantization_scope=Slot.of("moe_transport_expert_input"),
        ),
        ports=op_contracts.OpPortContract(payload_producer=Slot.of(_b.NodeId(pack.op_id))),
        execution=op_execution_contracts.OpExecutionContract(
            token_work=op_execution_contracts.OpTokenWorkContract(source_rows=Slot.of(rows), expected_rows=Slot.of(rows)),
            moe=replace(pack.execution.moe, eplb_peak_to_avg=Slot.of(transport.eplb_peak_to_avg)),
            pointwise=op_execution_contracts.OpPointwiseContract(formula=Slot.of("dynamic_block32_e4m3_e8m0" if transport.mxfp8 else "dynamic_per_row_symmetric_int8_fp32")),
        ),
        sharding=replace(node.sharding, peer_traffic=pack.sharding.peer_traffic),
    )
