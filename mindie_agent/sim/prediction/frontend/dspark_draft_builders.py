# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""DSpark draft head-padding and Markov greedy-sampling pure SSA op builders.

[Role] Emit typed SSA head narrow/pad and NotEqual -> MaskedFill -> ArgMaxV2 LogicalOpNodes for DSpark drafts.
[Invariants] Strictly acyclic below ``draft_builders``; zero vendor string literals outside SourceRef.
[Timeouts & Locks] Pure computation.
[Side-Effect Policy] No I/O.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import prod
from typing import Final, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.ops import compute_dtype_for
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    ModelingError,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.graph_rewriter import rewire_port_contract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_semantics import (
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, LayerPlan
from mindie_agent.sim.schema.tensors import TensorValue

DEFAULT_KV_LORA_RANK = 512
DEFAULT_QK_ROPE_DIM = 64
BITS_PER_BYTE = 8
HEAD_AXIS = 1
MARKOV_REDUCTION_TILE = 256
MARKOV_NE_ABI: Final = cann_symbols.NeTensor
MARKOV_NE_KERNEL: Final = "NotEqual"
MARKOV_MASKED_FILL_ABI: Final = cann_symbols.InplaceMaskedFillScalar
MARKOV_MASKED_FILL_KERNEL: Final = "MaskedFill"
MARKOV_ARGMAX_ABI: Final = cann_symbols.ArgMax
MARKOV_ARGMAX_KERNEL: Final = "ArgMaxV2"
DRAFT_PHASES: Final = frozenset({"draft", "draft_prefill"})
_PAD_NATIVE_KIND: Final = "PadV3"
_MARKOV_FILL_CONSTANT = 0
_MARKOV_LOGIT_RANK = 2
DYNAMIC_QUANT_RECIPE = "dynamic_quant"
MXFP8_QUANT_GROUP_SIZE = 32
_NORM_FAMILIES: Final = frozenset({"rmsnorm", "add_rmsnorm", "layernorm", "normalization"})
_CACHE_STORE_FAMILIES: Final = frozenset({"cache_store", "kv_compress_epilog", "kv_cache_write"})
_ROPE_PREPROCESS_FAMILIES: Final = frozenset({"rotary", "elementwise"})
_SCALE_CACHE_PORT: Final = "scale_cache"
_DEFAULT_NORM_PORT: Final = PortName("norm")
_DEFAULT_OUTPUT_PORT: Final = PortName("output")

_MLA_SOURCE_REF = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/attention/mla_v1.py",
    source_sha256="f7f672e001651a748d2e88ef0f36797ef78db63321ac657f1c7a944c0f561c22",
)
_DSPARK_SPECULATOR_SOURCE: DeclarationSource = SourceRef(
    repository=_MLA_SOURCE_REF.repository,
    revision=_MLA_SOURCE_REF.revision,
    relative_path="vllm_ascend/worker/v2/spec_decode/dspark/speculator.py",
    source_sha256="",
).to_declaration("DSparkSpeculator.propose")
_HEAD_PAD_SOURCE: DeclarationSource = _MLA_SOURCE_REF.to_declaration(
    "AscendMLAImpl._mla_preprocess_prolog_v3",
)


class OpContext(TypedDict):
    stage: int
    layer: int
    requests: tuple[str, ...]
    phase: str


def _logical_role(phase: str) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case _:
            raise ModelingError(f"unsupported_draft_logical_phase:{phase}")


def entry_output_port_logical(node: LogicalOpNode) -> PortName:
    """Resolve the primary output port name of a preprocess entry ``LogicalOpNode``."""
    if node.ports.primary_output.present:
        return node.ports.primary_output.value
    if node.semantic_kind in _NORM_FAMILIES:
        return _DEFAULT_NORM_PORT
    return _DEFAULT_OUTPUT_PORT


def resolve_prolog_dtypes(model: ModelSpec, draft: DraftSpec) -> tuple[str, bool]:
    quant = model.quant.value
    qa_fmt, kva_fmt, qb_fmt = quant.format_for("mla.q_a"), quant.format_for("mla.kv_a"), quant.format_for("mla.q_b")
    mla_format = qa_fmt if qa_fmt == kva_fmt == qb_fmt else quant.format_for("mla")
    is_mxfp8 = mla_format == "fp8_e4m3"
    qa_dt, kva_dt, qb_dt = compute_dtype_for(quant, "mla.q_a")[0], compute_dtype_for(quant, "mla.kv_a")[0], compute_dtype_for(quant, "mla.q_b")[0]
    prolog_dtype = (qa_dt if qa_dt == kva_dt == qb_dt else compute_dtype_for(quant, "mla")[0]) or draft.activation_dtype
    return prolog_dtype, is_mxfp8


def build_prolog_quant_logical(
    *, name: str, norm_id: str, draft: DraftSpec, rows: int, prolog_dtype: str,
    layer_common: OpContext, source_port: PortName = _DEFAULT_NORM_PORT,
) -> LogicalOpNode | None:
    """Emit pure SSA dynamic activation quantizer before quantized PrologV3."""
    hidden = int(draft.hidden_size)
    if rows <= 0 or prolog_dtype not in {"fp8_e4m3", "int8"}:
        return None
    builder = LogicalGraphBuilder(
        prefix=name, layer_idx=layer_common["layer"], role=_logical_role(layer_common["phase"]),
        stage=layer_common["stage"], requests=layer_common["requests"],
    )
    act_code = parse_dtype_code(draft.activation_dtype)
    norm_val = builder.input("x", (rows, hidden), act_code, producer=NodeId(norm_id), port=source_port)
    if prolog_dtype == "fp8_e4m3":
        builder.dynamic_mx_quant(
            norm_val, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP8_E8M0,
            group=MXFP8_QUANT_GROUP_SIZE, pack=1, name="mla_prolog_v3.quantize",
        )
    else:
        builder.dynamic_quant(
            norm_val, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32,
            group=0, pack=1, name="mla_prolog_v3.quantize",
        )
    (quant_node,) = builder.emit_logical_nodes()
    return quant_node


def _emit_head_pad(
    builder: LogicalGraphBuilder, src: TensorValue, *, name: str, prepared_heads: int,
) -> TensorValue:
    src_shape = src.layout.shape
    rows, _, head_width = src_shape
    dst_shape, code = (rows, prepared_heads, head_width), src.dtype
    extra = prod(dst_shape) - prod(src_shape)
    item_bits = round(BITS_PER_BYTE * dtype_bytes(code))
    placement = (
        Slot.of(BitAffineIndexMap(src_shape, 0, BitAffineIndexMap.dense_strides(dst_shape, item_bits), item_bits))
        if rows > 0 else EMPTY_SLOT
    )
    terms = (
        VectorTermBinding("padding", "fill", "constant", (_MARKOV_FILL_CONSTANT,), (extra,), code),
        VectorTermBinding("result", "indexed_move", "pad", ("src", "padding"), src_shape, code, result_shape=Slot.of(dst_shape), destination_index=placement),
    )
    native_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.ConstantPadNd), source=Slot.of(_HEAD_PAD_SOURCE), native_kinds=(_PAD_NATIVE_KIND,),
    )
    return builder.vector_ssa(
        terms, ((PortName("src"), src),), output_bindings=((PortName("result"), PortName("out")),),
        name=name, family=OpFamilyId("tensor_materialization"), native_call=Slot.of(native_call),
    )


def build_prolog_head_adjustment_logical(
    *, layer_prefix: str, prolog_id: str, rows: int, prepared_heads: int, local_heads: int,
    kv_lora_rank: int, qk_rope_head_dim: int, dtype: str, staging_scatter: bool, layer_common: OpContext,
) -> tuple[tuple[LogicalOpNode, ...], str, str]:
    """Emit pure SSA head-narrow affine realizations and optional power-of-2 head padding nodes."""
    code = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(
        prefix=layer_prefix, layer_idx=layer_common["layer"], role=_logical_role(layer_common["phase"]),
        stage=layer_common["stage"], requests=layer_common["requests"],
    )
    prolog_node = NodeId(prolog_id)
    q_nope_full = builder.input("query_out", (rows, prepared_heads, kv_lora_rank), code, producer=prolog_node, port=PortName("query_out"))
    q_rope_full = builder.input("query_rope_out", (rows, prepared_heads, qk_rope_head_dim), code, producer=prolog_node, port=PortName("query_rope_out"))
    q_nope = builder.materialize_view(builder.narrow(q_nope_full, axis=HEAD_AXIS, start=0, length=local_heads), name="q_nope_slice")
    q_rope = builder.materialize_view(builder.narrow(q_rope_full, axis=HEAD_AXIS, start=0, length=local_heads), name="q_rope_slice")
    if not staging_scatter:
        q_rope = _emit_head_pad(builder, q_rope, name="q_rope_pad", prepared_heads=prepared_heads)
        q_nope = _emit_head_pad(builder, q_nope, name="q_nope_pad", prepared_heads=prepared_heads)
    emitted = tuple(
        replace(
            node,
            execution=replace(
                node.execution,
                lowering=replace(
                    node.execution.lowering,
                    native_call=node.execution.lowering.native_implementation,
                    native_implementation=EMPTY_SLOT,
                ),
            ),
        )
        if node.semantic_kind == "tensor_materialization" and node.execution.lowering.native_implementation.present
        else node
        for node in builder.emit_logical_nodes()
    )
    return emitted, q_nope.producer, q_rope.producer


def layer_draft_spec(model: ModelSpec, plan: LayerPlan) -> DraftSpec:
    return DraftSpec(
        kind="dspark", layers=model.layers, hidden_size=model.hidden_size,
        intermediate_size=plan.intermediate_size, num_heads=plan.num_heads, num_kv_heads=plan.num_kv_heads,
        head_dim=plan.head_dim, q_width=plan.num_heads * plan.head_dim,
        kv_width=plan.kv_lora_rank + plan.qk_rope_head_dim, q_lora_rank=plan.q_lora_rank,
        kv_lora_rank=plan.kv_lora_rank, qk_nope_head_dim=plan.qk_nope_head_dim,
        qk_rope_head_dim=plan.qk_rope_head_dim, v_head_dim=plan.v_head_dim, attention_kind="mla",
        mla_variant=plan.mla_variant, activation_dtype=model.activation_dtype, kv_dtype=model.kv_dtype,
        independent_context=True, context_projection_mode="mla_prolog",
    )


def is_prolog_eligible_mla_draft_layer(plan: LayerPlan) -> bool:
    return (
        plan.attention == "mla" and plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
        and plan.q_lora_rank > 0 and plan.kv_lora_rank == DEFAULT_KV_LORA_RANK
        and plan.qk_rope_head_dim == DEFAULT_QK_ROPE_DIM and not plan.mla_output_gate
        and not plan.mla_use_nope and not plan.mla_qkv_a_gate_fused and not plan.indexer
    )


def _is_layer_preprocess_entry_logical(node: LogicalOpNode, nodes_by_id: Mapping[str, LogicalOpNode], layer: int) -> bool:
    if node.semantic_kind == "allgather":
        return True
    if node.semantic_kind in {"rmsnorm", "add_rmsnorm"}:
        return all(nodes_by_id[dep].layer_idx != layer for dep in node.data_deps if dep in nodes_by_id)
    return False


def collect_layer_preprocess_chain_logical(
    nodes_by_id: Mapping[str, LogicalOpNode], layer: int, attn_node: LogicalOpNode,
) -> tuple[LogicalOpNode | None, set[str]]:
    """Collect the pure SSA preprocess chain feeding ``attn_node`` inside ``layer``."""
    visited: set[str] = set()
    entries: list[LogicalOpNode] = []
    stack = list(attn_node.data_deps)
    while stack:
        dep_id = stack.pop()
        if dep_id in visited or dep_id not in nodes_by_id:
            continue
        dep = nodes_by_id[dep_id]
        if dep.layer_idx != layer:
            continue
        if _is_layer_preprocess_entry_logical(dep, nodes_by_id, layer):
            entries.append(dep)
            continue
        if dep.semantic_kind == "mla":
            return None, set()
        visited.add(dep_id)
        stack.extend(dep.data_deps)
    if not visited or len({entry.op_id for entry in entries}) != 1:
        return None, set()
    return entries[0], visited


def map_preprocess_redirects_logical(
    *, nodes_by_id: Mapping[str, LogicalOpNode], preprocess_ids: set[str], attn_node: LogicalOpNode,
    prolog_id: str, q_nope_ready: str, q_rope_ready: str, kv_ready: str,
) -> dict[NodeId, NodeId]:
    """Map every removed preprocess SSA node onto its replacement producer NodeId."""
    attn_deps = frozenset(attn_node.data_deps)
    redirects: dict[NodeId, NodeId] = {}
    for old_id in preprocess_ids:
        old_node = nodes_by_id[old_id]
        if old_node.semantic_kind in _CACHE_STORE_FAMILIES or old_node.execution.attention.cache_visible.value_or(False):
            target = kv_ready
        elif old_node.semantic_kind in _ROPE_PREPROCESS_FAMILIES and old_id in attn_deps:
            target = q_rope_ready
        elif old_id in attn_deps:
            target = q_nope_ready
        else:
            target = prolog_id
        redirects[NodeId(old_id)] = NodeId(target)
    return redirects


def preserve_preprocess_contracts_logical(
    *, nodes_by_id: Mapping[str, LogicalOpNode], preprocess_ids: set[str], entry_id: str,
    emitted: Sequence[LogicalOpNode], redirects: Mapping[NodeId, NodeId],
) -> tuple[LogicalOpNode, ...]:
    """Transfer external control edges, scale_cache outputs, and boundary markers onto emitted SSA nodes."""
    updated = list(emitted)
    emitted_index = {node.op_id: idx for idx, node in enumerate(updated)}
    external_controls: list[ControlEdgeRecord] = []
    for old_id in sorted(preprocess_ids):
        old_node = nodes_by_id[old_id]
        if old_node.ports.control_edges.present:
            for edge in old_node.ports.control_edges.value:
                if edge.predecessor.value not in preprocess_ids and edge.predecessor.value != entry_id:
                    external_controls.append(edge)
        for dep_id in old_node.control_deps:
            if dep_id not in preprocess_ids and dep_id != entry_id:
                rec = ControlEdgeRecord(NodeId(dep_id))
                if rec not in external_controls:
                    external_controls.append(rec)
        target_id = redirects[NodeId(old_id)].value
        if target_id not in emitted_index:
            continue
        idx = emitted_index[target_id]
        target = updated[idx]
        target_ports, target_outs = target.ports, target.logical_outputs
        pub_port, is_exit = target.published_call_output_port, target.is_component_exit
        if old_node.ports.published_call_output.present:
            pub = old_node.ports.published_call_output.value
            if target_ports.published_call_output.present and target_ports.published_call_output.value != pub:
                raise ModelingError(f"conflicting_published_call_output:{target_id}:{pub.value}")
            target_ports = replace(target_ports, published_call_output=Slot.of(pub))
            pub_port = Slot.of(pub.value)
        elif old_node.published_call_output_port.present:
            pub_name = old_node.published_call_output_port.value
            if pub_port.present and pub_port.value != pub_name:
                raise ModelingError(f"conflicting_published_call_output:{target_id}:{pub_name}")
            pub_port = Slot.of(pub_name)
            target_ports = replace(target_ports, published_call_output=Slot.of(PortName(pub_name)))
        if old_node.ports.component_exit.present and not target_ports.component_exit.present:
            target_ports = replace(target_ports, component_exit=old_node.ports.component_exit)
            is_exit = is_exit or old_node.ports.component_exit.value
        elif old_node.is_component_exit and not is_exit:
            is_exit = True
            target_ports = replace(target_ports, component_exit=Slot.of(True))
        scale_geoms = tuple(g for g in old_node.ports.tensor_outputs if g.port.value == _SCALE_CACHE_PORT)
        if scale_geoms and not any(g.port.value == _SCALE_CACHE_PORT for g in target_ports.tensor_outputs):
            target_ports = replace(target_ports, tensor_outputs=(*target_ports.tensor_outputs, *scale_geoms))
        scale_specs = tuple(s for s in old_node.logical_outputs if s.name == _SCALE_CACHE_PORT)
        if not scale_specs and scale_geoms:
            g = scale_geoms[0]
            dt, sh = g.dtype.value_or(DTypeCode.FP16), g.shape.value_or(())
            scale_specs = (TensorSpec(_SCALE_CACHE_PORT, sh, dt, g.storage_bytes.value_or(round(prod(sh) * dtype_bytes(dt.value)) if sh else 0)),)
        if scale_specs and not any(s.name == _SCALE_CACHE_PORT for s in target_outs):
            target_outs = (*target_outs, *scale_specs)
        if (target_ports != target.ports or target_outs != target.logical_outputs
                or pub_port != target.published_call_output_port or is_exit != target.is_component_exit):
            updated[idx] = replace(
                target, logical_outputs=target_outs, ports=target_ports,
                published_call_output_port=pub_port, is_component_exit=is_exit,
            )
    if external_controls and updated:
        first = updated[0]
        merged = tuple(dict.fromkeys((*first.ports.control_edges.value_or(()), *external_controls), True))
        merged_ctrl = tuple(dict.fromkeys((*first.control_deps, *(e.predecessor.value for e in merged)), True))
        updated[0] = replace(first, control_deps=merged_ctrl, ports=replace(first.ports, control_edges=Slot.of(merged)))
    return tuple(updated)


def apply_prolog_subgraph_rewrite_logical(
    nodes_list: Sequence[LogicalOpNode], *, removed_ids: set[str],
    replacements: Mapping[str, tuple[LogicalOpNode, ...]], redirects: Mapping[NodeId, NodeId],
    attn_ready_deps: Mapping[str, tuple[str, ...]],
) -> tuple[LogicalOpNode, ...]:
    """Splice replacement SSA subgraphs and rewire all surviving consumers via ``rewire_port_contract``."""
    str_redirects = {k.value: v.value for k, v in redirects.items()}
    result: list[LogicalOpNode] = []
    for node in nodes_list:
        if node.op_id in removed_ids:
            continue
        if node.op_id in replacements:
            result.extend(replacements[node.op_id])
        rewired_ports = rewire_port_contract(node.ports, redirects)
        rewired_deps = tuple(dict.fromkeys((str_redirects.get(dep) or dep for dep in node.data_deps), True))
        rewired_ctrls = tuple(dict.fromkeys((str_redirects.get(dep) or dep for dep in node.control_deps), True))
        rewired_prods = tuple((idx, str_redirects.get(prod_id) or prod_id, port) for idx, prod_id, port in node.input_producers)
        if node.op_id in attn_ready_deps:
            rewired_deps = tuple(dict.fromkeys((*rewired_deps, *attn_ready_deps[node.op_id]), True))
        if (rewired_deps != node.data_deps or rewired_ctrls != node.control_deps
                or rewired_prods != node.input_producers or rewired_ports != node.ports):
            node = replace(
                node, data_deps=rewired_deps, control_deps=rewired_ctrls,
                input_producers=rewired_prods, ports=rewired_ports,
            )
        result.append(node)
    return tuple(result)


def build_markov_sampling_logical(
    *, logits_node: LogicalOpNode, step_index: int, prefix: str,
    rows: int, vocab_size: int, dtype: str,
    stage: int, requests: tuple[str, ...], phase: str,
) -> tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]:
    """Emit pure SSA Markov greedy sampling chain: NotEqual -> MaskedFill -> ArgMaxV2."""
    shape, token_shape = (rows, vocab_size), (rows,)
    logit_code, bool_code, token_code = parse_dtype_code(dtype), DTypeCode.BOOL, DTypeCode.INT64
    builder_prefix = prefix[:-1] if prefix.endswith(".") else ""
    stem_prefix = "" if prefix.endswith(".") else prefix
    builder = LogicalGraphBuilder(
        prefix=builder_prefix, layer_idx=-1, role=_logical_role(phase), stage=stage, requests=requests,
    )
    logits = builder.input(
        "logits", shape, logit_code, producer=NodeId(logits_node.op_id), port=entry_output_port_logical(logits_node),
    )
    ne_inputs = (
        TensorGeometry(PortName("x1"), Slot.of(logit_code), Slot.of(shape), producer=Slot.of(NodeId(logits_node.op_id))),
        TensorGeometry(PortName("x2"), Slot.of(logit_code), Slot.of(shape), producer=Slot.of(NodeId(logits_node.op_id))),
    )
    ne_val = builder.vector_ssa(
        (VectorTermBinding("nan_mask", "compare", "ne", ("x1", "x2"), shape, logit_code, result_dtype=Slot.of(bool_code)),),
        ((PortName("x1"), logits), (PortName("x2"), logits)),
        output_bindings=((PortName("nan_mask"), PortName("out")),),
        name=f"{stem_prefix}markov_nan_mask_{step_index}", family=OpFamilyId("elementwise"),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(MARKOV_NE_ABI), caller=Slot.of(_DSPARK_SPECULATOR_SOURCE.symbol),
            recipe=Slot.of("markov_nan_check"), source=Slot.of(_DSPARK_SPECULATOR_SOURCE),
            inputs=ne_inputs, outputs=(TensorGeometry(PortName("out"), Slot.of(bool_code), Slot.of(shape)),),
            native_kinds=(MARKOV_NE_KERNEL,),
        )),
    )
    fill_terms = (
        VectorTermBinding("predicate", "broadcast", "expand", ("mask",), shape, bool_code),
        VectorTermBinding("masked_logits", "select", "where", ("predicate", _MARKOV_FILL_CONSTANT, "self"), shape, logit_code),
    )
    fill_inputs = (
        TensorGeometry(PortName("self"), Slot.of(logit_code), Slot.of(shape), producer=Slot.of(NodeId(logits_node.op_id))),
        TensorGeometry(PortName("mask"), Slot.of(bool_code), Slot.of(shape), producer=Slot.of(NodeId(ne_val.producer))),
    )
    fill_val = builder.vector_ssa(
        fill_terms, ((PortName("self"), logits), (PortName("mask"), ne_val)),
        output_bindings=((PortName("masked_logits"), PortName("self")),),
        name=f"{stem_prefix}markov_nan_fill_{step_index}", family=OpFamilyId("elementwise"),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(MARKOV_MASKED_FILL_ABI), caller=Slot.of(_DSPARK_SPECULATOR_SOURCE.symbol),
            recipe=Slot.of("markov_nan_mask_fill"), source=Slot.of(_DSPARK_SPECULATOR_SOURCE),
            inputs=fill_inputs, outputs=(TensorGeometry(PortName("self"), Slot.of(logit_code), Slot.of(shape)),),
            native_kinds=(MARKOV_MASKED_FILL_KERNEL,),
        )),
    )
    argmax_term = VectorTermBinding(
        "token_id", "reduce", "max", ("self",), shape, logit_code,
        result_dtype=Slot.of(token_code), result_shape=Slot.of(token_shape),
        reduction=Slot.of(ReductionTreeSpec(
            axes=(-1,), order_kind=ReductionOrderKind.FIXED_TILE_TREE, tile_extent=MARKOV_REDUCTION_TILE,
            accum_dtype=DTypeCode.FP32, rounding_mode=RoundingMode.RNE, saturation_mode=SaturationMode.IEEE_OVERFLOW,
        )),
    )
    builder.vector_ssa(
        (argmax_term,), ((PortName("self"), fill_val),),
        output_bindings=((PortName("token_id"), PortName("out")),),
        name=f"{stem_prefix}markov_argmax_{step_index}", family=OpFamilyId("sampling"),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(MARKOV_ARGMAX_ABI), caller=Slot.of(_DSPARK_SPECULATOR_SOURCE.symbol),
            recipe=Slot.of("markov_argmax"), source=Slot.of(_DSPARK_SPECULATOR_SOURCE),
            inputs=(TensorGeometry(PortName("self"), Slot.of(logit_code), Slot.of(shape), producer=Slot.of(NodeId(fill_val.producer))),),
            outputs=(TensorGeometry(PortName("out"), Slot.of(token_code), Slot.of(token_shape)),),
            native_kinds=(MARKOV_ARGMAX_KERNEL,),
        )),
    )
    ne_node, fill_node, argmax_node = builder.emit_logical_nodes()
    return ne_node, fill_node, argmax_node


def markov_sampling_abis_sealed(arch: str) -> bool:
    """Return True once Merge Gate 2 seals aclnnNeTensor and aclnnArgMax for ``arch``."""
    norm_arch = arch.strip().upper()
    if not norm_arch:
        return False
    registry = default_abi_registry()
    return bool(registry.lookup(MARKOV_NE_ABI, norm_arch) and registry.lookup(MARKOV_ARGMAX_ABI, norm_arch))


def _resolve_arch_for_markov(machine: Hardware | None) -> str:
    if machine is not None:
        if machine.arch_family:
            return machine.arch_family.strip().upper()
        if machine.dies:
            return machine.dies[0].arch_family.strip().upper()
    return ""


def expand_markov_sampling_op_groups_logical(
    region_nodes: Sequence[tuple[LogicalOpNode, ...]], *, machine: Hardware | None, runtime: Software | None,
) -> tuple[tuple[LogicalOpNode, ...], ...]:
    """Expand greedy Markov draft sampling SSA nodes into NotEqual -> MaskedFill -> ArgMaxV2 when ABI-sealed."""
    del runtime
    if not markov_sampling_abis_sealed(_resolve_arch_for_markov(machine)):
        return tuple(region_nodes)
    redirects: dict[NodeId, NodeId] = {}
    str_redirects: dict[str, str] = {}
    expanded_groups: list[tuple[LogicalOpNode, ...]] = []
    for nodes in region_nodes:
        by_id = {node.op_id: node for node in nodes}
        new_nodes: list[LogicalOpNode] = []
        step_counter = 0
        for node in nodes:
            if redirects:
                deps = tuple(dict.fromkeys((str_redirects.get(dep) or dep for dep in node.data_deps), True))
                ctrls = tuple(dict.fromkeys((str_redirects.get(dep) or dep for dep in node.control_deps), True))
                prods = tuple((idx, str_redirects.get(pid) or pid, port) for idx, pid, port in node.input_producers)
                ports = rewire_port_contract(node.ports, redirects)
                if deps != node.data_deps or ctrls != node.control_deps or prods != node.input_producers or ports != node.ports:
                    node = replace(node, data_deps=deps, control_deps=ctrls, input_producers=prods, ports=ports)
            if (
                node.semantic_kind == "sampling" and node.role in DRAFT_PHASES
                and not node.execution.speculation.consumes_rng.value_or(False)
                and len(node.data_deps) == 1 and node.data_deps[0] in by_id
            ):
                producer = by_id[node.data_deps[0]]
                prod_shape = node_primary_shape(producer)
                if producer.semantic_kind == "elementwise" and len(prod_shape) == _MARKOV_LOGIT_RANK:
                    rows, vocab = prod_shape
                    prefix = node.op_id.split(".", 1)[0] + "." if "." in node.op_id else ""
                    ne_n, fill_n, argmax_n = build_markov_sampling_logical(
                        logits_node=producer, step_index=step_counter, prefix=prefix,
                        rows=rows, vocab_size=vocab, dtype=node_primary_dtype(producer).value,
                        stage=node.stage, requests=node.requests, phase=node.role,
                    )
                    if node.ports.control_edges.present or node.control_deps:
                        ne_n = replace(ne_n, control_deps=node.control_deps, ports=replace(ne_n.ports, control_edges=node.ports.control_edges))
                    if (node.ports.published_call_output.present or node.ports.component_exit.present
                            or node.published_call_output_port.present or node.is_component_exit):
                        argmax_n = replace(
                            argmax_n,
                            is_component_exit=node.is_component_exit or node.ports.component_exit.value_or(False),
                            published_call_output_port=node.published_call_output_port,
                            ports=replace(
                                argmax_n.ports,
                                published_call_output=node.ports.published_call_output,
                                component_exit=node.ports.component_exit,
                            ),
                        )
                    new_nodes.extend((ne_n, fill_n, argmax_n))
                    redirects[NodeId(node.op_id)] = NodeId(argmax_n.op_id)
                    str_redirects[node.op_id] = argmax_n.op_id
                    step_counter += 1
                    continue
            new_nodes.append(node)
        expanded_groups.append(tuple(new_nodes))
    return tuple(expanded_groups)
