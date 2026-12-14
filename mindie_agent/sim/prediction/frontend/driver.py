# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility facade for structural model and iteration lowering.

[Role] Assemble body, iteration, and homogeneous layer lowering methods.
[Invariants] The original module remains the lookup point for existing exports and overrides.
[Timeouts & Locks] Imports and construction require no devices or locks.
[Side-Effect Policy] Declares the frontend and initializes per-instance state.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import Field, replace
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    TypeAlias,
    TypeGuard,
    TypeVar,
    Unpack,
    runtime_checkable,
)

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.hub_contracts import TypedAttentionGraphBuilder
from mindie_agent.sim.ir.logical_graph import (
    CANONICAL_ATTENTION_KINDS,
    LogicalModelGraph,
    LogicalOpNode,
)
from mindie_agent.sim.ir.total_values import JsonNull, JsonValue
from mindie_agent.sim.prediction import implementation_selection as impl_sel
from mindie_agent.sim.prediction.feedforward import RoutingPolicy, dense_logical, moe_logical
from mindie_agent.sim.prediction.frontend.attention_builders import (
    ATTENTION_LOGICAL_BUILDERS,
    LogicalAttentionResult,
    build_mla_logical,
)
from mindie_agent.sim.prediction.frontend.body_spec import (
    RESIDUAL_BUILDERS,
    _LogicalResidualBase,
)
from mindie_agent.sim.prediction.frontend.iteration import (
    LogicalIterationWork as LogicalIterationWork,
)
from mindie_agent.sim.prediction.frontend.iteration import (
    LogicalModelProgram as LogicalModelProgram,
)
from mindie_agent.sim.prediction.frontend.iteration import (
    _DraftOptions,
    _FrontendIteration,
)
from mindie_agent.sim.prediction.frontend.repeat import _FrontendRepeat
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindie_agent.sim.prediction.frontend.attention_builders import (
        _LogicalAttentionBuilder,
        _MlaOptions,
    )
    from mindie_agent.sim.prediction.frontend.body import (
        _CacheIds,
        _FfnBuilder,
        _FfnCall,
        _GbsaCache,
        _LayerIds,
        _Views,
    )
    from mindie_agent.sim.prediction.frontend.features import FeatureConfig
    from mindie_agent.sim.prediction.frontend.local_expert_reduce import LocalExpertReduce
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    _LogicalDraftResult: TypeAlias = tuple[
        list[impl_sel.LogicalLoweringRegion],
        str | Sequence[str],
        tuple[int, str] | None,
    ]

    class _MlaCall(_MlaOptions):
        prefix: str
        plan: LayerPlan
        views: _Views
        stage: int
        deps: str
        model: ModelSpec
        parallel: ParallelSpec
        quant: QuantSpec | None
        mode: str
        padded_tokens: int
        cache_ids: _CacheIds
        topk_ids: _LayerIds
        index_cache_ids: _LayerIds
        candidate_ids: _LayerIds
        stage_of: Callable[[int], int]
        gbsa_metadata_cache: NotRequired[_GbsaCache | None]


@runtime_checkable
class _ResidualMethods(Protocol):
    def before_logical(self) -> tuple[Sequence[LogicalOpNode], str, str | tuple[str, str]]: ...
    def after_logical(self) -> tuple[Sequence[LogicalOpNode], str]: ...


_RegistryItem = TypeVar("_RegistryItem")


def _attention_registry(builders: Mapping[str, _RegistryItem]) -> TypeGuard[Mapping[str, _LogicalAttentionBuilder]]:
    return all(callable(builder) for builder in builders.values())


def _residual_registry(builders: Mapping[str, _RegistryItem]) -> TypeGuard[Mapping[str, _LogicalResidualBase]]:
    return all(isinstance(builder, _ResidualMethods) for builder in builders.values())


_SourceGraph = TypeVar("_SourceGraph", bound=LogicalModelGraph)


class SourceAttentionGraphBuilder(TypedAttentionGraphBuilder):
    """Project the frontend's materialized attention calls into the logical graph."""

    @staticmethod
    def _expand(graph: LogicalModelGraph, rank: int, node: LogicalOpNode, kind: op_enums.KernelFamily) -> tuple[LogicalOpNode, ...]:
        if kind == "dcp" and graph.parallel.dcp <= 1:
            raise ModelingError(f"dcp_attention_requires_parallel_group:{rank}:{node.op_id}")
        prefix, separator, _ = node.op_id.rpartition("/")
        rank_nodes = {rank_id: candidates for rank_id, candidates in graph.nodes_by_rank}
        nodes = rank_nodes.get(rank, ())
        siblings = tuple(candidate for candidate in nodes if candidate.role == node.role
                         and candidate.layer_idx == node.layer_idx
                         and (candidate.op_id == node.op_id or separator and (
                             candidate.op_id == prefix or candidate.op_id.startswith(f"{prefix}/"))))
        if not any(candidate.op_id == node.op_id for candidate in siblings):
            raise ModelingError(f"attention_graph_source_missing:{rank}:{node.op_id}")
        return tuple(replace(candidate, semantic_kind=kind) if candidate.op_id == node.op_id else candidate
                     for candidate in siblings)

    def gqa(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]:
        return self._expand(graph, rank, node, "gqa")

    def mla(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]:
        return self._expand(graph, rank, node, "mla")

    def kda(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]:
        return self._expand(graph, rank, node, "kda")

    def gdn(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]:
        return self._expand(graph, rank, node, "gdn")

    def dcp(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode, /) -> tuple[LogicalOpNode, ...]:
        return self._expand(graph, rank, node, "dcp")

    def assemble(self, graph: _SourceGraph) -> _SourceGraph:
        builders = {
            "gqa": self.gqa, "mla": self.mla, "kda": self.kda,
            "gdn": self.gdn, "dcp": self.dcp,
            "linear_attention": self._linear_attention, "mqsmla": self._mqsmla,
        }
        ranks = []
        for rank, nodes in graph.nodes_by_rank:
            expanded: dict[str, LogicalOpNode] = {}
            for node in nodes:
                if node.semantic_kind in CANONICAL_ATTENTION_KINDS and node.op_id not in expanded:
                    children = builders[node.semantic_kind](graph, rank, node)
                    expanded.update((child.op_id, child) for child in children)
            ranks.append((rank, tuple(expanded.get(node.op_id, node) for node in nodes)))
        return replace(graph, nodes_by_rank=tuple(ranks))

    def _linear_attention(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode) -> tuple[LogicalOpNode, ...]:
        return self._expand(graph, rank, node, "linear_attention")

    def _mqsmla(self, graph: LogicalModelGraph, rank: int, node: LogicalOpNode) -> tuple[LogicalOpNode, ...]:
        return self._expand(graph, rank, node, "mqsmla")


def _build_mla_with_abi(**kwargs: Unpack[_MlaCall]) -> LogicalAttentionResult:
    from mindie_agent.sim.hub.abi_resolver import (
        is_shipping_abi_available,
        resolve_abi_registry,
    )

    return build_mla_logical(
        **kwargs, abi_registry=resolve_abi_registry(),
        shipping_available=is_shipping_abi_available,
    )


def _build_dense_ffn(
    *, caller: LocalExpertReduce | None = None, **options: Unpack[_FfnCall],
) -> tuple[tuple[LogicalOpNode, ...], str]:
    # The common frontend signature carries an optional MoE caller.
    del caller
    return dense_logical(**options)


def attention_policy_from_fields(fields: Mapping[str, JsonValue]) -> AttentionPolicy:
    defaults = AttentionPolicy()
    policy_fields: Mapping[str, Field[JsonValue]] = defaults.__dataclass_fields__
    unknown = fields.keys() - policy_fields.keys()
    if unknown:
        raise ModelingError("attention_policy_unknown_field:" + ",".join(sorted(unknown)))
    def value(key: str, default: JsonValue) -> JsonValue:
        raw = fields.get(key)
        return default if raw is None or raw is JsonNull.NULL else raw

    def integer(key: str, default: int) -> int:
        raw = value(key, default)
        if isinstance(raw, int):
            return raw
        if isinstance(raw, float) and raw.is_integer():
            return int(raw)
        raise ModelingError(f"operator_integer_expected:{key}")

    query_tile = integer("query_tile", defaults.query_tile)
    reuse_kv = bool(value("reuse_kv_across_query_heads", defaults.reuse_kv_across_query_heads))
    fused_batch = bool(value("fused_batch", defaults.fused_batch))
    recurrent_chunk = integer("recurrent_chunk", defaults.recurrent_chunk)
    storage = value("kv_storage", defaults.kv_storage)
    if not isinstance(storage, str):
        raise ModelingError("operator_text_expected:kv_storage")
    return AttentionPolicy(
        query_tile=query_tile,
        reuse_kv_across_query_heads=reuse_kv,
        fused_batch=fused_batch,
        recurrent_chunk=recurrent_chunk,
        kv_storage=storage,
    )


class Frontend(_FrontendIteration, _FrontendRepeat):
    """Unified Stage-2 structural frontend exposing native SSA ``*_logical`` entrypoints.

    Primary SSA surfaces for ``hub/spine.py``:
    - ``lower_iteration_logical(...) -> LogicalIterationWork``
    - ``program_logical(...) -> LogicalModelProgram``
    - ``body_logical(...) -> tuple[tuple[LogicalOpNode, ...], str]``
    - ``logits_logical(...)`` / ``final_mixer_logical(...)`` / ``select_hidden_logical(...)``
    - ``assemble_attention_graph_logical(graph: LogicalModelGraph) -> LogicalModelGraph``
    """

    @staticmethod
    def assemble_attention_graph_logical(graph: _SourceGraph) -> _SourceGraph:
        """Expand frontend attention declarations directly on a pure SSA ``LogicalModelGraph``."""
        return SourceAttentionGraphBuilder().assemble(graph)

    def _lower_draft_regions_logical(
        self, model: ModelSpec, runtime: Software, views: Sequence[RequestView],
        ready: str | Sequence[str], **options: Unpack[_DraftOptions],
    ) -> _LogicalDraftResult:
        from .speculation import lower_draft_regions_logical

        draft_regions, prev, last = lower_draft_regions_logical(
            self, model, runtime, views, ready, **options,
        )
        return (
            [
                impl_sel.LogicalLoweringRegion(
                    r.nodes, r.runtime, r.source_dtype, r.local_tokens,
                    r.selection_fields, r.replay_scope,
                )
                for r in draft_regions
            ],
            prev,
            last,
        )

    def __init__(
        self, *, attention: Mapping[str, _LogicalAttentionBuilder] | None = None,
        ffn: Mapping[str, _FfnBuilder] | None = None,
        residuals: Mapping[str, _LogicalResidualBase] | None = None,
        graph: GraphPolicy | None = None, attention_policy: AttentionPolicy | None = None,
        routing: RoutingPolicy | None = None, features: FeatureConfig | None = None,
        resource_fusion: bool = True,
    ) -> None:
        self.features = features
        self.resource_fusion = bool(resource_fusion)
        attention_builders: dict[str, _LogicalAttentionBuilder] = {
            **ATTENTION_LOGICAL_BUILDERS, "mla": _build_mla_with_abi, **(attention or {}),
        }
        moe_builder: _FfnBuilder = moe_logical
        ffn_builders: dict[str, _FfnBuilder] = {"dense": _build_dense_ffn, "moe": moe_builder}
        residual_builders = RESIDUAL_BUILDERS
        if not _attention_registry(attention_builders) or not _residual_registry(residual_builders):
            raise ModelingError("invalid_frontend_builder_registry")
        self.attention = attention_builders
        self.ffn = {**ffn_builders, **(ffn or {})}
        self.residuals = {**residual_builders, **(residuals or {})}
        self.graph = graph or GraphPolicy()
        self.attention_policy = attention_policy or AttentionPolicy()
        self.routing = routing or RoutingPolicy()
        self._prev_work_nodes = None
        self._prev_arch_state = None
        self._prev_call_env = None
        self._prev_homo_env = None
