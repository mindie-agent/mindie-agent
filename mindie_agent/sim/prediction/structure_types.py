# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Neutral backend structure types for SSA target graphs, iterations, and diffusion costs.

[Role] Own backend-consumed structural container types (``LogicalTargetGraphSet``,
  ``LogicalTargetOperators``, ``BodySelection``, ``LogicalIterationWork``,
  ``LogicalModelProgram``, ``DenoiserCostSummary``) and target declaration
  consumption without legacy frontend graph builders.
[Invariants] Zero imports from deprecated frontend or composition packages.
[Timeouts & Locks] Pure in-memory containers and helpers; no locks or I/O.
[Side-Effect Policy] Immutable records and functional case transforms.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    Self,
    SupportsIndex,
    TypeAlias,
    TypedDict,
    TypeVar,
    overload,
    runtime_checkable,
)

from mindie_agent.sim.ir import op_domain_contracts as odc
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.stack_contracts import RuntimeQuantPlan
from mindie_agent.sim.schema.subgraphs import PortSet, SemanticRegion
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

if TYPE_CHECKING:
    from mindie_agent.sim.prediction import implementation_selection as impl_sel
    from mindie_agent.sim.prediction.evaluation import ReportValue
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec

DEFAULT_SCOPE = "body"
BodySelection: TypeAlias = dict[str, "ReportValue"]
_ProgramOp: TypeAlias = LogicalOpNode


def _section(kernels: JsonObject, name: str, *, install: bool = False) -> JsonObject:
    if install:
        raw = kernels.setdefault(name, {})
    elif name in kernels:
        raw = kernels[name]
    else:
        return {}
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"kernel section {name!r} requires a mapping")


def _record(value: JsonValue | None) -> JsonObject:
    return value if isinstance(value, dict) else {}



class _LogicalGraphSet(dict[int, tuple[LogicalOpNode, ...]]):
    """Pure-SSA graph mapping plus one shared effective software declaration."""

    def __init__(
        self, values: Mapping[int, tuple[LogicalOpNode, ...]], *, kernels: JsonObject,
        selection: Mapping[str, ReportValue], scope: str = DEFAULT_SCOPE,
    ) -> None:
        self.request_views: Mapping[int, tuple[RequestView, ...]] = {}
        self.padded_tokens: int | Mapping[int, int] = {}
        self.sequence_layout: str = ""
        self.scope = str(scope)
        self.effective_kernels = deepcopy(kernels)
        self.default_selection = deepcopy(dict(selection))
        super().__init__(
            (rank, _LogicalOperators._with_declaration(ops, self.effective_kernels, self.default_selection, self.scope))
            for rank, ops in values.items()
        )


_OperatorSlice: TypeAlias = "slice[SupportsIndex | None, SupportsIndex | None, SupportsIndex | None]"


class _LogicalOperators(tuple[LogicalOpNode, ...]):
    """Pure-SSA tuple-compatible operator sequence with the shared declaration carrier."""

    scope: str
    effective_kernels: JsonObject
    default_selection: BodySelection

    def __new__(cls, values: Iterable[LogicalOpNode], *, kernels: JsonObject,
                selection: Mapping[str, ReportValue], scope: str = DEFAULT_SCOPE) -> Self:
        return cls._with_declaration(values, deepcopy(kernels), deepcopy(dict(selection)), scope)

    @classmethod
    def _with_declaration(cls, values: Iterable[LogicalOpNode], kernels: JsonObject,
                          selection: BodySelection, scope: str = DEFAULT_SCOPE) -> Self:
        result = super().__new__(cls, values)
        result.scope, result.effective_kernels, result.default_selection = str(scope), kernels, selection
        return result

    @overload
    def __getitem__(self, key: SupportsIndex, /) -> LogicalOpNode: ...
    @overload
    def __getitem__(self, key: _OperatorSlice, /) -> Self: ...

    def __getitem__(self, key: SupportsIndex | _OperatorSlice, /) -> LogicalOpNode | Self:
        if not isinstance(key, SupportsIndex):
            return self._with_declaration(
                super().__getitem__(key), self.effective_kernels, self.default_selection, self.scope,
            )
        return super().__getitem__(key)

    def __getnewargs_ex__(self) -> tuple[tuple[tuple[LogicalOpNode, ...]], _TargetOperatorArguments]:
        return (tuple(self),), {
            "kernels": self.effective_kernels, "selection": self.default_selection, "scope": self.scope,
        }


LogicalTargetGraphSet = _LogicalGraphSet
LogicalTargetOperators = _LogicalOperators


class _TargetOperatorArguments(TypedDict):
    kernels: JsonObject
    selection: BodySelection
    scope: str


@runtime_checkable
class _KernelDeclarationCarrier(Protocol):
    @property
    def effective_kernels(self) -> JsonObject | None: ...


_Declared = TypeVar("_Declared")


def consume_target_declaration(
    case: Case, declared: _Declared,
) -> Case:
    """Apply the target graph's effective runtime declaration to a case."""
    if not isinstance(declared, _KernelDeclarationCarrier) or declared.effective_kernels is None:
        return case
    eff = declared.effective_kernels
    kernels = _record(case.runtime.kernels)
    lowerings = _section(kernels, "lowerings")
    for selector, value in _section(eff, "lowerings").items():
        if selector not in lowerings:
            lowerings[selector] = deepcopy(value)
    if lowerings:
        kernels["lowerings"] = lowerings
    for key, value in eff.items():
        if key != "lowerings" and key not in kernels:
            kernels[key] = deepcopy(value)
    return replace(case, runtime=replace(case.runtime, kernels=kernels))


_Views = tuple[RequestView, ...]
_CohortViews = Mapping[int, Sequence[RequestView]]
_Selections: TypeAlias = "tuple[impl_sel.SelectionRecord, ...]"
_DraftProducer = tuple[Sequence[RequestView], bool, tuple[int, str]]
_CommitRequests = tuple[tuple[str, int], ...]
_CommitGroupKey = tuple[int, str, str, int, int, int, str, str, int, int, bool | None, int, _CommitRequests]
_LogicalLoweringRegion: TypeAlias = "impl_sel.LogicalLoweringRegion"


@dataclass(frozen=True, slots=True)
class LogicalIterationWork:
    """Pure SSA iteration lowering result with typed nodes and zero dynamic JSON bags."""

    nodes: tuple[LogicalOpNode, ...]
    plan: IterationPlan
    stage_count: int
    valid_tokens: int
    padded_tokens: int
    graph_bucket: Slot[int]
    mode: str
    replay_scope: str
    selections: tuple[odc.NativeSelection, ...] = ()


@dataclass(frozen=True, slots=True)
class LogicalModelProgram:
    """Pure SSA model program carrying typed ports, triggers, and semantic regions."""

    work: LogicalIterationWork
    ports: PortSet
    triggers: tuple[tuple[str, int, str], ...]
    assembly: str
    layer_scope: str
    semantic_regions: tuple[SemanticRegion, ...] = ()


class _DispatchBinding(Protocol):
    @property
    def replica(self) -> int: ...
    @property
    def microbatch(self) -> int: ...
    @property
    def microbatches(self) -> int: ...
    def slot_of(self, request_id: str) -> int | None: ...
    def version_of(self, request_id: str) -> int | None: ...


class _IterationOptions(TypedDict, total=False):
    global_tokens: int | None
    global_views: _Views | None
    resource_fusion: bool | None
    replica: int
    source_rows_by_replica: Sequence[int] | None
    routing_global_tokens: int | None
    routing_views: _Views | None
    cohort_views_by_replica: _CohortViews | None
    physical_rank: int | None
    explicit_physical_rank: bool | None
    query_position: int | None
    dispatch_binding: _DispatchBinding | None
    dispatch_fast_step: bool


class _ProgramOptions(_IterationOptions, total=False):
    quant_plan: RuntimeQuantPlan | None
    stack_id: str | None


def _resolve_semantic_context(
    model: ModelSpec, runtime: Software | None, *,
    quant_plan: RuntimeQuantPlan | None = None, stack_id: str = "",
) -> tuple[str, Literal["diffusion", "target"]]:
    spine = runtime.spine_contract.value if (runtime is not None and runtime.spine_contract.present) else None
    eff_stack = (
        stack_id
        or (quant_plan.stack_id.strip() if quant_plan is not None else "")
        or (runtime.stack_context.stack_id.strip() if runtime is not None else "")
        or (spine.stack_id.strip() if spine is not None else "")
    )
    domain = spine.workload_domain.strip().lower() if spine is not None else ""
    is_dit = (
        eff_stack == "diffusion-native" or domain == "diffusion"
        or (runtime is not None and runtime.engine_feature_essence.present and runtime.engine_feature_essence.value.diffusion.enabled)
        or model.domain == "diffusion"
        or model.lowering_hints.dit_config.present
        or model.source_model_type.strip().lower().startswith("dit")
    )
    if is_dit:
        return eff_stack or "diffusion-native", "diffusion"
    return eff_stack, "target"


class _DenoisingStageSummary(TypedDict):
    weight_set: str
    start_step: int
    stop_step: int
    computed_steps: tuple[int, ...]


class _DenoisingCost(TypedDict):
    infer_steps: int
    computed_steps: tuple[int, ...]
    denoise_stages: tuple[_DenoisingStageSummary, ...]
    cfg_branches: int
    cfg_parallel: int
    dit_forward_ms: float
    kv_bytes: JsonValue
    matrix_weight_bytes_per_rank: dict[int, int | float]


@dataclass(frozen=True, slots=True)
class _DenoiserStage:
    weight_set: str
    start_step: int
    stop_step: int
    computed_steps: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DenoiserPlan:
    infer_steps: int
    computed_steps: tuple[int, ...]
    image_tokens: int
    text_tokens: int
    dual_layers: int
    rope_axes: tuple[int, ...]
    latent_width: int
    cfg_branches: int
    cfg_degree: int
    ulysses: int
    ring: int
    sparse_block_size: int | None
    sparse_keep_blocks: int | None
    stages: tuple[_DenoiserStage, ...] = ()


@runtime_checkable
class DenoiserCostSummary(Protocol):
    def cost_summary(
        self, case: Case, graphs: Mapping[int, tuple[LogicalOpNode, ...]], duration_ms: float,
    ) -> _DenoisingCost: ...


def physical_global_ranks(
    runtime: Software, replicas: Iterable[int], *, machine: Hardware | None = None, stages: Iterable[int] | None = None,
) -> dict[int, tuple[int, ...]]:
    """Global rank scope for DP replicas across declared stages via ``Topology.ranks``."""
    p = runtime.parallel
    tp, dp, pp, pcp = max(1, int(p.tp)), max(1, int(p.dp)), max(1, int(p.pp)), max(1, int(p.pcp))
    stage_list = tuple(range(pp)) if stages is None else tuple(int(s) for s in stages)
    for stage in stage_list:
        if stage < 0 or stage >= pp:
            raise ModelingError(f"body_stage_outside_declared_pp:{stage}:{pp}")
    topo = None
    if machine is not None:
        from mindie_agent.sim.prediction.topology import Topology
        topo = Topology(machine, p)
    width = tp * pcp
    out: dict[int, tuple[int, ...]] = {}
    for replica in replicas:
        r = int(replica)
        if r < 0 or r >= dp:
            raise ModelingError(f"body_replica_outside_declared_dp:{r}:{dp}")
        out[r] = (
            tuple(rank for stage in stage_list for rank in topo.ranks(r, stage))
            if topo is not None else tuple((r * pp + stage) * width + offset for stage in stage_list for offset in range(width))
        )
    return out


def describe_included_components(case: Case | Mapping[str, JsonValue], *, scope: str = "body") -> dict[str, str | int | None]:
    """Return explicit component provenance so callers see body vs model/draft coverage."""
    if not isinstance(case, Case):
        raise ModelingError("describe_included_components_requires_typed_case")
    parsed = case
    is_model_scope, aux = str(scope) == "model", parsed.model.auxiliary
    draft_kind: str | None = None
    if parsed.runtime.engine_feature_essence.present:
        spec = parsed.runtime.engine_feature_essence.value.speculative
        if is_model_scope and aux.present and spec.method != "none" and spec.draft_mode != "none" and spec.num_speculative_tokens > 0:
            raw_mode = spec.draft_mode if spec.draft_mode else spec.method
            draft_kind = "mtp" if str(raw_mode).strip().lower() == "mtp" else "dspark"
    else:
        spec_in = parsed.runtime.speculative_input
        if is_model_scope and spec_in.draft_proposal_count > 0 and aux.present:
            draft_kind = "mtp" if spec_in.draft_mode.strip().lower() == "mtp" else "dspark"
    return {"scope": str(scope), "target_layers": int(parsed.model.layers), "draft_layers": 0, "draft_kind": draft_kind, "embedding_lm_head": is_model_scope}


def _verify_query_len(view: RequestView) -> int:
    return view.verify_query_len
