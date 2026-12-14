# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Describe the semantic MLA indexer region."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.structure_groups import declare_group

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

_WEIGHT_PRODUCER_FAMILIES = frozenset({
    "gemm", "matmul", "linear", "projection", "cast", "elementwise", "view", "custom",
})
_WEIGHT_INPUT_PORTS = frozenset({"weights", "w"})
_RANK_2D = 2


class _IndexerSequencePartition(TypedDict):
    query: int
    context: int
    kv_length: int


class _IndexerViewDeclaration(TypedDict):
    tokens: int
    physical_tokens: int
    sequence_partition: list[_IndexerSequencePartition]
    compression_ratio: int
    heads: int
    width: int
    topk: int
    query_dtype: str
    weight_dtype: str
    cache_dtype: str
    selection_output_dtype: str
    scale_dtype: str


class _IndexerImplementationConditions(TypedDict):
    cp: int
    pcp: int
    candidate_filter: bool
    source_selection: str
    timing_boundary: str


class _IndexerImplementationDeclaration(TypedDict):
    native_kind: str
    conditions: _IndexerImplementationConditions


class _IndexerSourceDeclaration(TypedDict):
    kind: str
    module: str


@dataclass(frozen=True, slots=True)
class IndexerGroupDeclaration:
    """Typed SSA declaration metadata for a DSA indexer region."""

    key: str
    role: str
    family: str
    members: tuple[str, ...]
    entries: tuple[str, ...]
    anchor: str
    view: _IndexerViewDeclaration
    implementation: _IndexerImplementationDeclaration
    source: _IndexerSourceDeclaration
    fusion_status: str
    fusion_reason: str
    native_fusion_eligible: bool


def _resolve_indexer_weight_dtype_logical(
    nodes: Sequence[LogicalOpNode], scores_node: LogicalOpNode | None, selection: LogicalOpNode,
    plan: LayerPlan, quant: QuantSpec, model: ModelSpec,
) -> str:
    kernels = selection.execution.kernels
    if kernels.present and kernels.value.sparse_indexer.present:
        declared = kernels.value.sparse_indexer.value.head_weight_dtype
        if declared:
            return declared.strip().lower()
    if selection.quant.weight_dtype.present:
        return selection.quant.weight_dtype.value.value
    if scores_node is not None:
        for port in scores_node.ports.tensor_inputs:
            if port.port.value in _WEIGHT_INPUT_PORTS and port.dtype.present:
                return port.dtype.value.value
        if len(scores_node.data_deps) > 1:
            by_id = {node.op_id: node for node in nodes}
            w_node = by_id.get(scores_node.data_deps[1])
            if (
                w_node is not None
                and w_node.semantic_kind in _WEIGHT_PRODUCER_FAMILIES
                and not w_node.execution.attention.cache_kind.present
            ):
                w_shape = node_primary_shape(w_node)
                if len(w_shape) == _RANK_2D and w_shape[-1] == plan.index_heads:
                    resolved = (
                        w_node.quant.output_format.text_or("") or node_primary_dtype(w_node).value
                    ).strip().lower()
                    if resolved:
                        return resolved
    if quant.index_dtype == "int8":
        return "fp16"
    return model.activation_dtype


def resolve_indexer_declaration_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, plan: LayerPlan, parallel: ParallelSpec,
    model: ModelSpec, quant: QuantSpec, views: Sequence[RequestView],
    padded_tokens: int, scores: str, topk: str,
) -> IndexerGroupDeclaration:
    """Resolve the DSA indexer subgraph declaration purely from SSA ``LogicalOpNode`` records."""
    selection = next(node for node in nodes if node.op_id == topk)
    scores_node = selection if scores == topk else next((node for node in nodes if node.op_id == scores), selection)
    weight_dtype = _resolve_indexer_weight_dtype_logical(nodes, scores_node, selection, plan, quant, model)
    quantized = quant.index_dtype not in {"bf16", "fp16"}
    role = "quant_lightning_indexer" if quantized else "lightning_indexer"
    fused = scores == topk
    members = (topk,) if fused else (scores, topk)
    entries = (topk,) if fused else (scores,)
    is_kernel = selection.source_boundary == "kernel"
    lowering = selection.execution.lowering
    sel_impl = lowering.native_implementation
    native_kinds = sel_impl.value.native_kinds if sel_impl.present else ()
    sel_native_kind = (
        lowering.native_kind.value.value if lowering.native_kind.present
        else native_kinds[0] if native_kinds else ""
    )
    default_kind = ("VllmAscendQuantLightningIndexerV2" if quantized
                    else "LightningIndexer")
    fusion_status = "fused_existing" if fused else "unfused_decomposed"
    if is_kernel:
        fusion_reason = "selected_native_indexer_kernel"
    elif fused:
        fusion_reason = "fused_quantized_indexer_operator"
    elif int(parallel.cp) != 1 or bool(plan.candidate_filter):
        fusion_reason = "dcp_or_candidate_filter_decomposed_indexer"
    else:
        fusion_reason = "separate_score_and_topk_operators"
    native_fusion_eligible = bool(
        int(parallel.cp) == 1 and not plan.candidate_filter and not is_kernel)
    return IndexerGroupDeclaration(
        key=prefix + "." + role,
        role=role,
        family="dsa",
        members=members,
        entries=entries,
        anchor=topk,
        view={
            "tokens": sum(view.q_len for view in views), "physical_tokens": padded_tokens,
            "sequence_partition": [
                {"query": view.q_len, "context": view.context, "kv_length": view.kv_len}
                for view in views
            ], "compression_ratio": max(1, plan.compress_ratio),
            "heads": plan.index_heads, "width": plan.index_dim,
            "topk": plan.index_topk, "query_dtype": quant.index_dtype,
            "weight_dtype": weight_dtype,
            "cache_dtype": quant.index_dtype,
            "selection_output_dtype": selection.quant.selection_output_dtype.value.value
            if selection.quant.selection_output_dtype.present else "int32",
            "scale_dtype": quant.index_scale_dtype,
        },
        implementation={
            "native_kind": sel_native_kind or default_kind,
            "conditions": {
                "cp": int(parallel.cp), "pcp": int(parallel.pcp),
                "candidate_filter": bool(plan.candidate_filter),
                "source_selection": "semantic_score_and_topk_projection",
                "timing_boundary": ("single_fused_quantized_indexer" if fused
                                    else "separate_declared_operators"),
            },
        },
        source={"kind": "semantic_builder", "module": __name__},
        fusion_status=fusion_status,
        fusion_reason=fusion_reason,
        native_fusion_eligible=native_fusion_eligible,
    )


def _indexer_view_json(view: _IndexerViewDeclaration) -> JsonObject:
    partitions: list[JsonValue] = [
        {"query": item["query"], "context": item["context"], "kv_length": item["kv_length"]}
        for item in view["sequence_partition"]
    ]
    return {
        "tokens": view["tokens"],
        "physical_tokens": view["physical_tokens"],
        "sequence_partition": partitions,
        "compression_ratio": view["compression_ratio"],
        "heads": view["heads"],
        "width": view["width"],
        "topk": view["topk"],
        "query_dtype": view["query_dtype"],
        "weight_dtype": view["weight_dtype"],
        "cache_dtype": view["cache_dtype"],
        "selection_output_dtype": view["selection_output_dtype"],
        "scale_dtype": view["scale_dtype"],
    }


def _indexer_implementation_json(impl: _IndexerImplementationDeclaration) -> JsonObject:
    cond = impl["conditions"]
    return {
        "native_kind": impl["native_kind"],
        "conditions": {
            "cp": cond["cp"],
            "pcp": cond["pcp"],
            "candidate_filter": cond["candidate_filter"],
            "source_selection": cond["source_selection"],
            "timing_boundary": cond["timing_boundary"],
        },
    }


def declare_indexer_logical(
    nodes: list[LogicalOpNode], *, prefix: str, plan: LayerPlan, parallel: ParallelSpec,
    model: ModelSpec, quant: QuantSpec, views: Sequence[RequestView],
    padded_tokens: int, scores: str, topk: str,
) -> None:
    """Attach the DSA indexer semantic subgraph declaration directly onto pure SSA nodes."""
    decl = resolve_indexer_declaration_logical(
        nodes, prefix=prefix, plan=plan, parallel=parallel,
        model=model, quant=quant, views=views, padded_tokens=padded_tokens,
        scores=scores, topk=topk,
    )
    source: JsonObject = {"kind": decl.source["kind"], "module": decl.source["module"]}
    declare_group(
        nodes, key=decl.key, role=decl.role, family=decl.family,
        members=decl.members, entries=decl.entries, anchor=decl.anchor,
        view=_indexer_view_json(decl.view),
        implementation=_indexer_implementation_json(decl.implementation),
        source=source,
        fusion_status=decl.fusion_status, fusion_reason=decl.fusion_reason,
        native_fusion_eligible=decl.native_fusion_eligible,
    )
