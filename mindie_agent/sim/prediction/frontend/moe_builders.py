# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical MoE router and native communication boundaries."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.expert_slots import FUSED_MC2_DISABLED
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    CommunicatorId,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_specs import MoeRoutingKernelSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import (
    AssignmentCounts,
    MoeTransportGeometry,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import moe_communication
from mindie_agent.sim.prediction.frontend.local_expert_reduce import _RoutingLedger
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    select as select_local_expert_reduce,
)
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    bind_allgather_expert_inputs as bind_allgather_expert_inputs,
)
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    configure_moe_caller as configure_moe_caller,
)
from mindie_agent.sim.prediction.frontend.moe_caller_plan import declared_names
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    restore_expert_tp_output as restore_expert_tp_output,
)
from mindie_agent.sim.prediction.frontend.moe_caller_plan import select_moe_comm as select_moe_comm
from mindie_agent.sim.prediction.frontend.moe_communication import (
    ALWAYS_MC2,
    FUSED_MC2,
    MC2,
    MoeCommConfig,
    NativeMoeProtocol,
    source_mc2_tokens_capacity,
)
from mindie_agent.sim.prediction.frontend.moe_transport_config import (
    _canonical_dtype,
    ceil_rows,
    scale_tensor_geometry,
)
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.sharding.ffn_rules import (
    CONTRACT_HASH,
    CONTRACT_SCORE,
    HASH_ROW_ID_BYTES,
    HASH_SELECTION_MODE,
    NOAUX_BIAS_BYTES,
    ROUTE_NORMALIZE_RECIPE,
    ROUTED_SCALE_RECIPE,
    SCORE_SELECTION_MODE,
    SELECTED_ID_BYTES,
    declare_router_selection,
    raw_selection,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.prediction.frontend.local_expert_reduce import LocalExpertReduce
    from mindie_agent.sim.prediction.frontend.moe_communication import _MoeFeatures
    from mindie_agent.sim.prediction.frontend.moe_transport_config import Transport
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec


_EXPERT_ID_DTYPE = "int32"
_EXPERT_ID_BYTES = dtype_bytes(_EXPERT_ID_DTYPE)
_ROUTING_INDEX_BYTES = int(dtype_bytes("int32"))
_PHYSICAL_ID_LOOKUP_OPS = 4
_QUANT_OPS_PER_ELEMENT = 4
_QUANT_SCALE_OPS_PER_GROUP = 3

HASH_NATIVE_KIND = cann_symbols.MoeGatingTopKHash
TOPK_NATIVE_KIND = cann_symbols.MoeGatingTopK
SOFTMAX_NATIVE_KIND = cann_symbols.MoeGatingTopKSoftmaxV2
INIT_ROUTING_NATIVE_KIND = cann_symbols.MoeInitRoutingV3
NORM_TYPE_SOFTMAX = 0
NORM_TYPE_SIGMOID = 1
NORM_TYPE_SQRTSOFTPLUS = 2
NORM_TYPE_SIGMOID_OPTIONAL_RENORM = 3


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
#: One FP32 selected weight per routed slot beside its INT32 id.
SELECTED_WEIGHT_BYTES = 4
#: CANN ``aclnnMoeInitRoutingV3`` ``quant_mode``: ``3`` for MXFP8 E4M3,
#: ``2`` for MXFP8 E5M2 (group-32 E8M0), and ``1`` for per-token INT8 (FP32 row scale).
INIT_ROUTING_QUANT_MODE_INT8 = 1
INIT_ROUTING_QUANT_MODE_MXFP8_E5M2 = 2
INIT_ROUTING_QUANT_MODE_MXFP8_E4M3 = 3
MX_SCALE_GROUP = 32
_MX_INPUT_DTYPES = frozenset({"bf16", "fp16", "bfloat16", "float16"})
_E8M0_SCALES = frozenset({"fp8_e8m0", "e8m0"})
_PER_ROW_SCALES = frozenset({"fp32", "float32"})
_NON_FUSED_INIT_ROUTING_BACKENDS = frozenset({"alltoall", "alltoallv"})
_ROUTING_RECIPES = frozenset({
    "router_topk", "router_group_topk", "route_normalize", "route_pack",
    "hash_routing", "router_sigmoid_scores", "router_group_score_top2",
    "router_group_mask", "router_expert_topk", "router_weight_gather",
    "router_routed_scale", "router_correction_bias", "moe_gating_topk",
    INIT_ROUTING_NATIVE_KIND,
})
_ROUTING_FAMILIES = frozenset({"topk", "routing", "moe_gating"})
#: The declared runtime kernel entry that installs the CANN gating overlay.  A
#: documented production profile binds it; an undeclared runtime keeps the
#: per-operator decomposition so an unverified launch reduction is never
#: fabricated.  It is a plain kernel declaration (like ``native_moe_protocol``),
#: not a lowering binding that would need a registered implementation.
GATING_SELECTOR = "moe_gating"
GATING_IMPLEMENTATION = "ascend_cann_gating"
_GATING_FIELDS = frozenset({"implementation", "enabled", "native_kind", "source"})
_GATING_ABI_DTYPE_ALIASES = MappingProxyType({"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"})


def with_effective_moe_protocol(
    selected: NativeMoeProtocol | None, *, runtime: Software, fused_level: int | None,
    tokens: int, phase: str,
) -> NativeMoeProtocol | None:
    if selected is None or fused_level is None or moe_communication.select_native_protocol(runtime.kernels) is not None:
        return selected
    config = MoeCommConfig.from_items(selected.get("moe_comm"))
    if config is None:
        return selected
    if fused_level == FUSED_MC2_DISABLED:
        capacity = source_mc2_tokens_capacity(
            max_num_reqs=config.max_num_reqs, uniform_decode_query_len=config.uniform_decode_query_len,
            capture_sizes=config.capture_sizes, tp=config.tp, enable_prefill_mc2=config.enable_prefill_mc2,
            max_num_batched_tokens=config.max_num_batched_tokens,
            enable_fused_mc2=config.mode == ALWAYS_MC2, mega_moe_supported=False,
            is_decode_only_node=False,
        )
        config = replace(config, capacity=capacity, mega_moe_supported=False, enable_fused_mc2=False)
    config = replace(config, fused_mc2_level=fused_level)
    chosen = config.select(tokens, phase=phase)
    return (moe_communication.common_native_protocol(chosen, fused_level, config)
            if chosen in {MC2, FUSED_MC2} else None)


@dataclass(frozen=True, slots=True)
class _RouterSelection:
    """Declared router selection boundary for one MoE layer."""

    ops: tuple[OpSpec, ...]
    select: OpSpec | None
    ids_producer: str
    weights_producer: str | None
    fused: bool
    contract_kind: str
    cann_kind: str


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
    if not bool(raw.get("enabled", True)):
        return None
    return dict(raw, implementation=name)


def cann_native_active(runtime: Software | None) -> bool:
    """True when the Ascend CANN 9.2.1 MoE gating fusion owns this graph.

    The overlay is a *declared* lowering: the runtime must bind
    ``lowerings["moe_gating"]`` (a documented production profile does) and must
    not be a raw-eager decomposition or an explicit generic router recipe.
    """
    return _native_gating_arch(runtime) is not None


def _native_gating_arch(runtime: Software | None, *, arch_family: str | None = None) -> str | None:
    """Return the declared architecture of an active native gating policy."""
    if runtime is None or is_raw_eager(runtime):
        return None
    fields = runtime.metadata
    single_spine = declared_field(fields, "single_spine").value_or(False)
    spine_track = single_spine["stack_track"] if isinstance(single_spine, dict) and "stack_track" in single_spine else ""
    track = str(declared_field(fields, "stack_track").value_or("") or spine_track or "").strip().lower()
    if track == "eager":
        return None
    raw_policy = declared_field(fields, "execution_policy").value_or(False)
    policy_backend = raw_policy["backend"] if isinstance(raw_policy, dict) and "backend" in raw_policy else ""
    backend = str(policy_backend or declared_field(fields, "backend").value_or("") or "").lower()
    if backend and backend != "ascend":
        return None
    kernels = runtime.kernels or {}
    if declared_gating(kernels) is None:
        return None
    if "recipes" in kernels and declared_names(kernels["recipes"]) & _ROUTING_RECIPES:
        return None
    if "families" in kernels and declared_names(kernels["families"]) & _ROUTING_FAMILIES:
        return None
    resolved_arch = arch_family if arch_family is not None else str(declared_field(fields, "arch_family").value_or("") or "")
    return resolved_arch.strip().upper()


def _fused_gating(
    *, prefix: str, plan: LayerPlan, logits_input: str, members: Sequence[OpSpec],
    stage: int, requests: tuple[str, ...], tokens: int, vocab_size: int, mode: str, weight_dtype: str,
    weight_bytes: float, hash_table: bool, noaux_tc: bool, cann_kind: str | None = None,
    norm_type: int | None = None, routed_scale_in_kernel: bool | None = None,
) -> OpSpec:
    """One ``moe_gating_topk`` call conserving the whole member expression."""
    experts, selected = int(plan.num_experts), int(plan.top_k)
    resolved_kind, resolved_norm_type = _native_gating_dispatch(
        plan, hash_table=hash_table, noaux_tc=noaux_tc)
    native_kind = cann_kind or resolved_kind
    effective_norm_type = resolved_norm_type if norm_type is None else int(norm_type)
    owns_routed_scale = (
        bool(routed_scale_in_kernel)
        if routed_scale_in_kernel is not None
        else (
            bool(noaux_tc)
            or native_kind == HASH_NATIVE_KIND
            or any(m.recipe == ROUTED_SCALE_RECIPE for m in members)
        )
    )
    effective_routed_scale = float(plan.routed_scaling_factor) if owns_routed_scale else 1.0
    renorm = bool(
        plan.router_norm_topk
        and not hash_table
        and effective_norm_type != NORM_TYPE_SQRTSOFTPLUS
    )
    groups = plan.router_groups if plan.router_groups else 1
    selected_groups = plan.router_group_topk if plan.router_group_topk else 1
    score: Literal["softmax", "sigmoid", "sqrtsoftplus"]
    if effective_norm_type == NORM_TYPE_SQRTSOFTPLUS:
        score = "sqrtsoftplus"
    else:
        score = "softmax" if effective_norm_type == NORM_TYPE_SOFTMAX else "sigmoid"
    routing = MoeRoutingKernelSpec(
        variant="moe_gating_topk_hash" if (hash_table or score == "sqrtsoftplus") else "moe_gating_topk",
        tokens=tokens, num_experts=experts, hidden_size=experts, top_k=selected,
        group_count=groups, group_topk=selected_groups, norm_type=score,
        has_correction_bias=noaux_tc, renormalize=renorm, routed_scaling_factor=effective_routed_scale,
        selection_mode="hash" if hash_table else "score",
        dtype=DTypeCode.FP32, output_dtype=parse_dtype_code(weight_dtype),
    )
    read = float(tokens * experts) * float(weight_bytes)
    if noaux_tc:
        read += float(experts * NOAUX_BIAS_BYTES)
    if hash_table:
        read += float(tokens) * float(HASH_ROW_ID_BYTES + plan.top_k * SELECTED_ID_BYTES)
    write = float(tokens * selected) * (float(SELECTED_ID_BYTES) + float(weight_bytes))
    native_call: Slot[NativeCallDeclaration] = EMPTY_SLOT
    if native_kind == HASH_NATIVE_KIND:
        operands = [TensorGeometry(
            PortName("x"), Slot.of(DTypeCode(weight_dtype)), Slot.of((tokens, experts)),
            producer=Slot.of(NodeId(logits_input)),
        )]
        if noaux_tc:
            operands.append(TensorGeometry(PortName("bias"), Slot.of(DTypeCode(weight_dtype)), Slot.of((experts,))))
        if hash_table:
            operands.extend((
                TensorGeometry(PortName("input_ids"), Slot.of(DTypeCode.INT32), Slot.of((tokens,))),
                TensorGeometry(PortName("tid2eid"), Slot.of(DTypeCode.INT32), Slot.of((vocab_size, selected))),
            ))
        native_call = Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(HASH_NATIVE_KIND),
            caller=Slot.of("_C_ascend.moe_gating_top_k_hash"),
            native_kinds=(CONTRACT_HASH,),
            inputs=tuple(operands),
            outputs=(
                TensorGeometry(PortName("y"), Slot.of(DTypeCode(weight_dtype)), Slot.of((tokens, selected))),
                TensorGeometry(PortName("expert_idx"), Slot.of(DTypeCode.INT32), Slot.of((tokens, selected))),
                TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of((tokens, experts))),
            ),
        ))
    return replace(
        vector_op(
            op_id=prefix + ".moe_gating_topk",
            deps=(logits_input,),
            stage=stage,
            layer=plan.index,
            requests=requests,
            elements=tokens * experts,
            ops_per_element=0.0,
            vector_ops_override=Slot.of(float(sum(routing.gating_arithmetic()))),
            dtype="fp32",
            family="topk",
            phase=mode,
            recipe="moe_gating_topk",
            shape=Slot.of((tokens, selected)),
            read_bytes_override=Slot.of(read),
            write_bytes_override=Slot.of(write),
            returns=("weights", "ids"),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(native_kind)), native_call=native_call),
            kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(routing))),
            pointwise=OpPointwiseContract(norm_type=Slot.of(op_enums.parse_norm_kind(str(effective_norm_type)))),
            moe=OpMoeContract(
                score_function=Slot.of(op_enums.parse_score_function(plan.router_mode)),
                selection_mode=Slot.of(op_enums.parse_selection_mode(HASH_SELECTION_MODE if hash_table else SCORE_SELECTION_MODE)),
                renorm=Slot.of(renorm),
                noaux_tc=Slot.of(noaux_tc),
                routed_scaling_factor=Slot.of(effective_routed_scale),
                groups=Slot.of(groups),
                group_topk=Slot.of(selected_groups),
                top_k=Slot.of(selected),
                num_experts=Slot.of(experts),
                correction_bias_elements=Slot.of(experts) if noaux_tc else EMPTY_SLOT,
                correction_bias_bytes=Slot.of(experts * NOAUX_BIAS_BYTES)
                if noaux_tc
                else EMPTY_SLOT,
            ),
            fusion=OpFusionContract(member_recipes=tuple(member.recipe for member in members)),
        ),
        quant=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)),
            output_format=Slot.of(op_enums.parse_numeric_format(weight_dtype)),
            topk_ids_dtype=Slot.of(DTypeCode("int32")),
            router_weight_dtype=Slot.of(DTypeCode(weight_dtype)),
        ),
    )


def _fused_boundary(
    ops: Sequence[OpSpec], *, hash_table: bool, noaux_tc: bool, cann_kind: str | None = None,
) -> int:
    """Index where the one fused gating call ends and external consumers start.

    ``MoeGatingTopKHash`` (hash layers and ``sqrtsoftplus``) owns its
    normalization and routed scale in-kernel (with ``norm_type=2, renorm=False``).
    The ``noaux_tc`` chain owns its normalization *and* routed scale in-kernel;
    other score gating calls keep any declared post-selection scale external.
    """
    if hash_table or noaux_tc or cann_kind == HASH_NATIVE_KIND:
        return len(ops)
    return len(ops) - int(bool(ops) and str(ops[-1].recipe) == ROUTED_SCALE_RECIPE)


def _router_precision_cast(
    *, op_id: str, producer: str, stage: int, layer: int, requests: tuple[str, ...],
    mode: str, shape: tuple[int, int], input_dtype: str, output_dtype: str, port: str = "output",
) -> OpSpec:
    tokens, width = shape
    elements = tokens * width
    return replace(vector_op(
        op_id=op_id, deps=(producer,), stage=stage, layer=layer,
        requests=requests, elements=elements, ops_per_element=1,
        dtype=output_dtype, family="cast", phase=mode, recipe="cast",
        shape=Slot.of(shape),
        read_bytes_override=Slot.of(elements * dtype_bytes(input_dtype)),
        write_bytes_override=Slot.of(elements * dtype_bytes(output_dtype)),
    ),
               quant=OpQuantContract(input_format=Slot.of(op_enums.parse_numeric_format(input_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(output_dtype))),
               ports=OpPortContract(source_output=Slot.of(PortName(port)), primary_output=Slot.of(PortName(port))),
           )


def build_selection(
    *, prefix: str, plan: LayerPlan, logits_input: str, weight_dtype: str, weight_bytes: float,
    stage: int, requests: tuple[str, ...], tokens: int, vocab_size: int, mode: str, runtime: Software | None,
    arch_family: str | None = None,
) -> _RouterSelection:
    """Build the declared selection boundary, fused when Ascend owns the graph."""
    selection: tuple[list[OpSpec], OpSpec | None, str, str | None] = raw_selection(
        prefix=prefix, plan=plan, logits_input=logits_input,
        weight_dtype=weight_dtype, weight_bytes=weight_bytes, stage=stage,
        requests=requests, tokens=tokens, mode=mode)
    ops, select, ids_producer, weights_producer = selection
    if not ops:
        return _RouterSelection((), select, "", None, False, CONTRACT_SCORE, "")
    hash_table = plan.router_mode == "hash"
    noaux_tc = bool(plan.router_noaux_tc) and not hash_table
    contract = CONTRACT_HASH if hash_table else CONTRACT_SCORE
    cann_kind, norm_type = _native_gating_dispatch(
        plan, hash_table=hash_table, noaux_tc=noaux_tc)
    resolved_arch = _native_gating_arch(runtime, arch_family=arch_family)
    fused = resolved_arch is not None
    raw_in = str(weight_dtype or "").strip().lower()
    norm_in = _GATING_ABI_DTYPE_ALIASES.get(raw_in, raw_in)
    if fused and not plan.router_norm_topk:
        if noaux_tc and norm_type == NORM_TYPE_SIGMOID and resolved_arch == "A5":
            # Arch35 mode 3 applies sigmoid with an explicit renorm flag.
            # Modes 1 and 2 always divide the selected scores by their sum.
            norm_type = NORM_TYPE_SIGMOID_OPTIONAL_RENORM
        elif norm_type in {NORM_TYPE_SIGMOID, NORM_TYPE_SQRTSOFTPLUS}:
            fused = False
    if fused:
        split = _fused_boundary(ops, hash_table=hash_table, noaux_tc=noaux_tc, cann_kind=cann_kind)
        members = tuple(ops[:split])
        promote_logits = cann_kind == TOPK_NATIVE_KIND and noaux_tc and norm_in != "fp32"
        native_dtype = "fp32" if promote_logits else weight_dtype
        native_bytes = NOAUX_BIAS_BYTES if promote_logits else weight_bytes
        prefix_ops = []
        if promote_logits:
            # TopK requires x and bias to share a dtype. Widen logits before
            # scoring so the resident FP32 bias retains its selection precision.
            widened = _router_precision_cast(
                op_id=prefix + ".router_logits_cast", producer=logits_input,
                stage=stage, layer=plan.index, requests=requests, mode=mode,
                shape=(tokens, plan.num_experts), input_dtype=norm_in, output_dtype=native_dtype,
            )
            prefix_ops.append(widened)
            logits_input = widened.op_id
        gating = _fused_gating(
            prefix=prefix, plan=plan, logits_input=logits_input,
            members=members, stage=stage, requests=requests,
            tokens=tokens, vocab_size=vocab_size, mode=mode, weight_dtype=native_dtype,
            weight_bytes=native_bytes, hash_table=hash_table, noaux_tc=noaux_tc,
            cann_kind=cann_kind, norm_type=norm_type,
            routed_scale_in_kernel=(
                bool(noaux_tc)
                or cann_kind == HASH_NATIVE_KIND
                or any(m.recipe == ROUTED_SCALE_RECIPE for m in members)
            ))
        replaced = {op.op_id for op in members}
        tail = [replace(op, deps=tuple(
            gating.op_id if dependency in replaced else dependency
            for dependency in op.deps)) for op in ops[split:]]
        if promote_logits:
            tail.append(_router_precision_cast(
                op_id=prefix + ".router_weights_cast", producer=gating.op_id,
                stage=stage, layer=plan.index, requests=requests, mode=mode,
                shape=(tokens, plan.top_k), input_dtype=native_dtype, output_dtype=norm_in,
                port="weights",
            ))
        ops = [*prefix_ops, gating, *tail]
        select = ops[-1]
        ids_producer, weights_producer = gating.op_id, select.op_id
    boundary = len(ops)
    if hash_table and not fused:
        boundary = next((index for index, op in enumerate(ops)
                         if op.recipe == ROUTE_NORMALIZE_RECIPE), len(ops))
    member_ids = tuple(op.op_id for op in ops[:boundary])
    declare_router_selection(
        ops=ops, key=prefix + ".router_selection", plan=plan, tokens=tokens,
        weight_dtype=weight_dtype, contract_kind=contract, cann_kind=cann_kind,
        fused=fused, members=member_ids,
        entries=(ops[0].op_id,), anchor=ops[boundary - 1].op_id,
        selection_mode=HASH_SELECTION_MODE if hash_table else SCORE_SELECTION_MODE,
        noaux_tc=noaux_tc)
    return _RouterSelection(tuple(ops), select, ids_producer, weights_producer, fused,
                     contract, cann_kind)


def dispatch_quantizes_internally(runtime: Software | None) -> bool:
    """True when the selected native dispatch owns its own row quantization."""
    if runtime is None:
        return False
    protocol = moe_communication.select_native_protocol(runtime.kernels)
    return (protocol is not None and protocol["kind"] == "arch22_v2_caller"
            and protocol.get("dispatch_quant", "none") != "none")


def _routing_quant_mode(quant: OpQuantContract, *, row_width: int, input_format: str) -> int | None:
    """Return CANN ``MoeInitRoutingV3`` ``quant_mode`` (3=E4M3, 2=E5M2, 1=INT8) or ``None``."""
    payload = quant.output_format.text_or("").strip().lower()
    scale = quant.activation_scale_format.text_or("").strip().lower()
    group = quant.activation_group_size.value_or(0)
    src = quant.input_format.text_or(input_format).strip().lower()
    if payload in {"fp8_e4m3", "fp8_e5m2"}:
        if src and src not in _MX_INPUT_DTYPES:
            return None
        if group != MX_SCALE_GROUP or scale not in _E8M0_SCALES:
            return None
        return (
            INIT_ROUTING_QUANT_MODE_MXFP8_E4M3
            if payload == "fp8_e4m3" else INIT_ROUTING_QUANT_MODE_MXFP8_E5M2
        )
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
    return str(declared_field(runtime.metadata, "all2all_backend").value_or("") or "").strip().lower()


def absorb_init_routing(
    *, pack: OpSpec | None, quantizer: OpSpec | None, ep: int, dispatch_owns_quant: bool = False,
    runtime: Software | None = None, all2all_backend: str | None = None,
) -> tuple[OpSpec | None, str | None]:
    """Fold one EP dispatch quantizer into ``aclnnMoeInitRoutingV3``.

    The init-routing kernel owns the permutation and the dynamic quantization
    (``quant_mode=3`` for MXFP8 E4M3, ``quant_mode=2`` for MXFP8 E5M2, and
    ``quant_mode=1`` for per-token INT8): that work and the quantized payload
    write are billed once on the pack and the separate node is retired.
    Backends that keep a standalone dynamic quantizer after permutation (e.g.
    ``alltoall`` / ``alltoallv``) or dispatches that quantize received rows
    themselves retain the separate quantizer node.
    """
    if ep <= 1 or quantizer is None or pack is None or dispatch_owns_quant:
        return pack, None
    if _resolve_all2all_backend(runtime, all2all_backend) in _NON_FUSED_INIT_ROUTING_BACKENDS:
        return pack, None
    quant = quantizer.quant
    if quant.quantization_scope.text_or("") != "moe_dispatch_expert_input":
        return pack, None
    row_width = int(quantizer.local_shape[-1]) if quantizer.local_shape else 0
    quant_mode = _routing_quant_mode(
        quant, row_width=row_width, input_format=pack.dtype,
    )
    if quant_mode is None:
        return pack, None
    # ``route_unpack`` still consumes the pack's inverse token-slot map after
    # the BF16 payload is replaced by the quantized payload.  That INT32
    # auxiliary write is four bytes per routed slot and must survive.
    routed_slots = 1 if pack.local_shape else 0
    for extent in pack.local_shape:
        routed_slots *= max(0, int(extent))
    inverse_bytes = routed_slots * SELECTED_ID_BYTES
    read = float(pack.mte2_bytes)
    write = float(quantizer.mte3_bytes) + inverse_bytes
    operands = pack.execution.operands.value_or(OperandExecutionDeclaration())
    lowered = replace(
        pack, recipe="moe_init_routing_v3", family="routing",
        vector_ops=float(pack.vector_ops) + float(quantizer.vector_ops),
        mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
        returns=tuple(dict.fromkeys((*pack.returns, "activation_scales", "inverse_indices"), False)),
    )
    return replace(
        lowered,
        quant=replace(quant, quantization_scope=Slot.of("absorbed_dispatch_expert_input"), dispatch_quant_mode=Slot.of(op_enums.parse_comm_quant_mode(str(quant_mode)))),
        execution=replace(
            pack.execution,
            operands=Slot.of(replace(operands, inverse_index_bytes=Slot.of(inverse_bytes), inverse_index_dtype=Slot.of("int32"))),
            lowering=replace(pack.execution.lowering, native_kind=Slot.of(SymbolName(INIT_ROUTING_NATIVE_KIND))),
            moe=replace(pack.execution.moe, moe_init_routing=Slot.of(MoeTransportGeometry(
                kind=Slot.of("init_routing"), route_dtype=quant.output_format, width=Slot.of(row_width),
                world_size=Slot.of(ep), physical_rows=Slot.of(quantizer.local_shape[0]),
            ))),
        ),
    ), quantizer.op_id


def eplb_overhead_ops(
    packing: OpSpec, *, assignments: int, slot_count: int, local_slots: int,
) -> tuple[OpSpec, OpSpec]:
    """Physical expert-ID lookup and integer group-list load recording."""
    if not packing.ports.topk_ids_producer.present:
        raise ModelingError("eplb_local_expert_reduce_missing_topk_ids_producer")
    producer = packing.ports.topk_ids_producer.value.value
    def op(
        suffix: str, dependency: str, recipe: str, elements: int, vector_ops: float,
        reads: float, writes: float,
    ) -> OpSpec:
        shape = (elements,)
        return OpSpec(
            f"{packing.op_id}.{suffix}", "routing", packing.phase, packing.stage, packing.layer,
            packing.requests, shape, shape, shape, shape, dtype="int32", precision_abi=EMPTY_SLOT,
            vector_ops=vector_ops, hbm_bytes=reads + writes, mte2_bytes=reads, mte3_bytes=writes,
            deps=(dependency,), recipe=recipe, stream=packing.stream,
            execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(recipe)))),
        )

    remap = op(
        "physical_ids", producer, "_map_to_physical_kernel", assignments, _PHYSICAL_ID_LOOKUP_OPS * assignments,
        (assignments + slot_count) * _ROUTING_INDEX_BYTES, assignments * _ROUTING_INDEX_BYTES,
    )
    # A count-form group list supplies one counter per local physical slot.
    # Recording reads both the step count and the running load, then updates it.
    record = op(
        "expert_load", packing.op_id, "_record_expert_tokens_kernel", local_slots, local_slots,
        2 * local_slots * _ROUTING_INDEX_BYTES, local_slots * _ROUTING_INDEX_BYTES,
    )
    return remap, record


class _ExpertCounts(Protocol):
    @property
    def basis(self) -> str: ...

    @property
    def expert_rows(self) -> tuple[int, ...]: ...


class _RoutingPolicy(Protocol):
    def expert_moments(
        self, model: ModelSpec, layer: LayerPlan, tokens: int, /,
    ) -> tuple[tuple[float, ...], tuple[float, ...]]: ...


class _LocalReduceRequired(TypedDict):
    prefix: str
    plan: LayerPlan
    parallel: ParallelSpec
    model: ModelSpec
    tokens: int
    deps: str
    stage: int
    requests: tuple[str, ...]
    mode: str


class _LocalReduceOptions(_LocalReduceRequired, total=False):
    runtime: Software | None
    global_tokens: int | None
    sequence_plan: SequenceParallelPlan | None
    routing_realization: _ExpertCounts | None
    routing: _RoutingPolicy | None
    overlap_shared: bool
    reduce_after_join: bool
    sp_tokens: int | None
    features: _MoeFeatures | None
    source_rows_by_replica: Sequence[float] | None
    destination_rows_by_rank: Sequence[float] | None
    ep_owner: int | None
    price_owner: int | None
    tp_lane: int | None
    chunks: int
    caller: LocalExpertReduce | None


class _AllToAll(Protocol):
    def __call__(self, **kwargs: Unpack[_LocalReduceOptions]) -> tuple[list[OpSpec], str]: ...


def build_local_expert_reduce(
    alltoall: _AllToAll, **kwargs: Unpack[_LocalReduceOptions],
) -> tuple[list[OpSpec], str]:
    """Validate the explicit branch, then compose the ordinary MoE builder."""
    realization = kwargs.get("routing_realization")
    if realization is not None and not isinstance(realization, _RoutingLedger):
        raise ModelingError("local_expert_reduce_requires_declared_integer_ledger")
    policy: LocalExpertReduce = select_local_expert_reduce(
        kwargs.get("runtime"), kwargs["plan"], kwargs["parallel"], kwargs["model"],
        kwargs["tokens"], global_tokens=kwargs.get("global_tokens"),
        sequence_plan=kwargs.get("sequence_plan"),
        routing_realization=realization,
    )
    kwargs.pop("chunks", None)
    kwargs["caller"] = policy
    ops, last = alltoall(**kwargs)
    if policy.slot_plan is None or not policy.allocated_rows:
        return ops, last
    packing_id = kwargs["prefix"] + ".pack"
    for index, packing in enumerate(ops):
        if packing.op_id != packing_id:
            continue
        remap, record = eplb_overhead_ops(
            packing, assignments=policy.allocated_rows, local_slots=policy.local_bank,
            slot_count=sum(map(len, policy.slot_plan.expert_ids_by_rank)),
        )
        dependencies = tuple({dep: None for dep in (*packing.deps, remap.op_id)})
        packing = replace(
            packing, deps=dependencies,
            ports=replace(packing.ports, topk_ids_producer=Slot.of(NodeId(remap.op_id))),
        )
        return [*ops[:index], remap, packing, record, *ops[index + 1:]], last
    raise ModelingError("eplb_local_expert_reduce_missing_pack")


def _count_basis(realization: _ExpertCounts | None) -> str:
    if realization is None:
        return "probability_moments"
    return realization.basis


def build_transport_histogram(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], rows: float,
    ep: int, deps: str, ids_producer: str | None, realization: _ExpertCounts | None,
    mode: str, transport: Transport,
) -> tuple[list[OpSpec], str | None]:
    """Typed local expert histogram, then one count allgather per source."""
    basis = _count_basis(realization)
    count_dtype = transport.histogram_dtype
    count_bytes = dtype_bytes(count_dtype)
    # Global expert totals do not identify any source's histogram. In the
    # supported EP1 explicit realization the source owns the complete count
    # vector; balanced cross-rank destination counts are separate provenance.
    counts = (tuple(realization.expert_rows)
              if realization is not None and basis in {"declared_integer_counts",
                           "explicit_token_routing_integer"} and ep == 1 else None)
    if counts is not None and (len(counts) != plan.num_experts or sum(counts) != rows):
        raise ModelingError(
            "moe_transport_explicit_counts_disagree_with_source_rows:"
            f"{sum(counts)}!={rows}")
    count_rows = sum(counts) if counts is not None else rows
    op = vector_op(
        op_id=prefix + ".moe_histogram", deps=(ids_producer,) if ids_producer else (deps,),
        stage=stage, layer=plan.index, requests=requests,
        elements=ceil_rows(count_rows), ops_per_element=0,
        vector_ops_override=Slot.of(count_rows), dtype=count_dtype, family="histogram",
        phase=mode, recipe="moe_expert_count_histogram", shape=Slot.of((plan.num_experts,)),
        read_bytes_override=Slot.of(count_rows * _EXPERT_ID_BYTES),
        write_bytes_override=Slot.of(plan.num_experts * count_bytes),
        returns=("expert_counts",),

    )
    op = replace(
        op,
        quant=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(_EXPERT_ID_DTYPE)), output_format=Slot.of(op_enums.parse_numeric_format(count_dtype)),
            histogram_dtype=Slot.of(DTypeCode(count_dtype)),
        ),
        ports=OpPortContract(topk_ids_producer=Slot.of(NodeId(ids_producer)) if ids_producer else EMPTY_SLOT),
        execution=OpExecutionContract(
            moe=OpMoeContract(
                num_experts=Slot.of(plan.num_experts), routing_basis=Slot.of(op_enums.parse_moe_routing_basis(basis)),
                includes_zero_count_experts=Slot.of(True),
                source_assignments=(AssignmentCounts(0, counts),) if counts is not None else (),
            ),
            token_work=OpTokenWorkContract(source_rows=Slot.of(float(count_rows))),
        ),
    )
    ops = [op]
    gather = None
    if ep > 1:
        gather = replace(
            comm_op(
                op_id=prefix + ".moe_histogram_gather",
                deps=(op.op_id,),
                stage=stage,
                layer=plan.index,
                requests=requests,
                family="allgather",
                phase=mode,
                recipe="ring_allgather",
                link_bytes=(ep - 1) * plan.num_experts * count_bytes,
                shape=(ep, plan.num_experts),
                dtype=count_dtype,
            ),
            sharding=OpShardingContract(
                group_axis=Slot.of(AxisName("ep")),
                steps=Slot.of(ep - 1),
                collective_id=Slot.of(CommunicatorId(prefix + ".moe_histogram_gather")),
                traffic_model=Slot.of("local_expert_count_allgather"),
            ),
            quant=OpQuantContract(histogram_dtype=Slot.of(DTypeCode(count_dtype))),
        )
        ops.append(gather)
    return ops, gather.op_id if gather else None


def build_transport_quantizer(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], pack: OpSpec,
    transport: Transport, rows: float, width: int, partitions: int, mode: str,
) -> OpSpec | None:
    """One dynamic payload producer after pack, or None for matching unquantized dtype."""
    quantized: bool = transport.quantized
    if (not quantized
            and _canonical_dtype(pack.dtype) == _canonical_dtype(transport.payload_dtype)):
        return None
    del partitions
    rows_int = ceil_rows(rows)
    if quantized:
        group = transport.scale_group or width
        groups = max(1, math.ceil(width / group))
        groups_total = rows * groups
        vector = (_QUANT_OPS_PER_ELEMENT * rows * width - groups_total
                  + _QUANT_SCALE_OPS_PER_GROUP * groups_total)
        scale_bytes_per_row: float = transport.scale_bytes(width)
        scale_bytes = rows * scale_bytes_per_row
        scale_shape, _ = scale_tensor_geometry(
            rows_int, width, group=group, pack=transport.scale_pack)
        scale_format = transport.scale_dtype
        group_size = group
        payload_bytes: float = transport.payload_bytes
        write = rows * width * payload_bytes + scale_bytes
    else:
        vector = rows * width
        scale_bytes = 0.0
        scale_shape = ()
        scale_format = ""
        group_size = width
        groups = 0
        payload_bytes = transport.payload_bytes
        write = rows * width * payload_bytes
    mxfp8: bool = transport.mxfp8
    op = vector_op(
        op_id=prefix + ".moe_transport_quantize", deps=(pack.op_id,), stage=stage,
        layer=plan.index, requests=requests, elements=rows_int * width,
        ops_per_element=0, vector_ops_override=Slot.of(vector), dtype=pack.dtype,
        family="quantize", phase=mode, recipe="dynamic_quantize",
        shape=Slot.of((rows_int, width)),
        read_bytes_override=Slot.of(rows * width * dtype_bytes(pack.dtype)),
        write_bytes_override=Slot.of(write),
        returns=("activation_scales",),

    )
    return replace(
        op,
        quant=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(pack.dtype)), output_format=Slot.of(op_enums.parse_numeric_format(transport.payload_dtype)),
            activation_group_size=Slot.of(group_size), activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_format)),
            activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes),
            dispatch_dtype=Slot.of(DTypeCode(transport.dispatch_dtype)),
            payload_dtype=Slot.of(DTypeCode(transport.payload_dtype)),
            scale_dtype=Slot.of(DTypeCode(transport.scale_dtype)) if transport.scale_dtype else EMPTY_SLOT,
            scale_granularity=Slot.of(op_enums.parse_scale_granularity(transport.scale_granularity)), scale_group=Slot.of(group_size if quantized else 0),
            quantization_scope=Slot.of("moe_transport_expert_input"),
        ),
        ports=OpPortContract(payload_producer=Slot.of(NodeId(pack.op_id))),
        execution=OpExecutionContract(
            token_work=OpTokenWorkContract(source_rows=Slot.of(rows), expected_rows=Slot.of(rows)),
            moe=replace(pack.execution.moe, eplb_peak_to_avg=Slot.of(transport.eplb_peak_to_avg)),
            pointwise=OpPointwiseContract(formula=Slot.of(
                "dynamic_block32_e4m3_e8m0" if mxfp8 else "dynamic_per_row_symmetric_int8_fp32",
            )),
        ),
        sharding=replace(op.sharding, peer_traffic=pack.sharding.peer_traffic),
    )
