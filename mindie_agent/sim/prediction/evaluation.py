# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical per-evaluation context for one prediction run.

[Role]
  Freeze the declared hardware representation once per evaluation, build the
  immutable execution bindings (topology, recipes, structural resource
  signature), and own the bounded evaluation-local caches used by physical
  grouping and isolated programs.  This module contains infrastructure only: it
  never prices an operator, lowers a program or executes device work.

[Invariants]
  * ``Device.to_dict()`` runs at most once per declared device during setup.
  * One evaluation constructs exactly one ``CostModel`` and one
    ``ExecutionBindings``; every isolated execution receives a fresh
    ``CostLedger`` from the caller so row ``basis`` records stay isolated.
  * Caches are evaluation-local and bounded.  There is no process-global
    ``id(object)`` prediction cache and no cross-case result cache.
  * A changed hardware counterfactual (rates, pools, topology, instruction
    services, quantization, runtime policy or recipe selection) produces a new
    evaluation context; the structural signature is explicit and hashable.

  * Default primitive evidence is admitted by the canonical hardware resolver.

[Timeouts & Locks]
  Pure construction from already-parsed declarations.  The only read is the
  shipped read-only primitive table, loaded once per SKU (``lru_cache``).  No
  locks and no device context initialization.

[Side-Effect Policy]
  Reads the parsed Case; never mutates it, the catalog, the filesystem or any
  global state.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Generic,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    overload,
    runtime_checkable,
)

from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_arch import ComputeArchSpec
from mindie_agent.sim.schema.datapath import (
    DatapathCapabilitySpec,
    datapath_for_die,
    ub_peer_edges_for_rank,
)
from mindie_agent.sim.schema.hardware import FrozenHardwareView
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import _SequenceContext
from mindie_agent.sim.schema.workload import RequestView

from .mechanism import Geometry, OperatorPlan
from .ownership import _bounded_lru_cache
from .program.binding import Recipe, RecipeContext, _MetadataValue
from .program.primitives import PrimitiveStore
from .results import _OperatorCostRow, _PreparedMetaDiff
from .runtime.engine import ACTIVE_DEADLINE_MONO as ACTIVE_DEADLINE_MONO
from .runtime.engine import check_active_deadline as check_active_deadline

if TYPE_CHECKING:
    from .collectives.peer_program import DirectPeerCollective
    from .collectives.topology import Topology
    from .execution.context import StageProfile, _ProgramCacheEntry
    from .network.cost import CostModel
    from .program.recipes import RecipeBinding
    from .runtime.engine import Resource

BOUNDED_CACHE_LIMIT = 4096
SIGNATURE_JSON_FLAGS = MappingProxyType({"sort_keys": True, "separators": (",", ":"), "default": str})


class ExecutionProgramSelection(Protocol):
    """Program bindings for the request scheduler and declared-graph engine."""

    @property
    def recipes(self) -> dict[str, RecipeBinding]: ...

    @property
    def families(self) -> dict[str, RecipeBinding]: ...

    @property
    def default(self) -> RecipeBinding | None: ...

    def select(self, op: OpSpec, /) -> RecipeBinding: ...
    def prepare(self, op: OpSpec, geometry: Geometry, /) -> tuple[OpSpec, Recipe]: ...
    def expand(self, ops: tuple[OpSpec, ...], /) -> tuple[OpSpec, ...]: ...


class _ReplaySequenceSource(Protocol):
    @property
    def request_views(self) -> Mapping[int, tuple[RequestView, ...]]: ...

    def sequence_context(self, replica: int, op: OpSpec) -> _SequenceContext: ...


@dataclass(frozen=True, slots=True)
class _ReplayPrograms:
    """Bind sequence geometry at preparation time for each replay occurrence."""

    programs: ExecutionProgramSelection
    graph: _ReplaySequenceSource

    @property
    def recipes(self) -> dict[str, RecipeBinding]:
        return self.programs.recipes

    @property
    def families(self) -> dict[str, RecipeBinding]:
        return self.programs.families

    @property
    def default(self) -> RecipeBinding | None:
        return self.programs.default

    def select(self, op: OpSpec, /) -> RecipeBinding:
        return self.programs.select(op)

    def prepare(self, op: OpSpec, geometry: Geometry, /) -> tuple[OpSpec, Recipe]:
        if geometry.replica not in self.graph.request_views and not op.ports.request_shapes:
            return self.programs.prepare(op, geometry)
        sequence = self.graph.sequence_context(geometry.replica, op)
        prepared, recipe = self.programs.prepare(op, replace(geometry, **sequence))
        if isinstance(recipe, OperatorPlan):
            def bind(context: RecipeContext) -> RecipeContext:
                return recipe.bind_context(replace(context, **sequence))

            return prepared, replace(recipe, context_binder=bind)
        return prepared, recipe

    def expand(self, ops: tuple[OpSpec, ...], /) -> tuple[OpSpec, ...]:
        return self.programs.expand(ops)


class _PeerFactory(Protocol):
    def __call__(
        self, *, rail_id: int | str | None, **options: JsonValue,
    ) -> DirectPeerCollective: ...


def select_execution_programs(
    kernels: Mapping[str, JsonValue],
    *,
    replay_graph: _ReplaySequenceSource | None = None,
) -> ExecutionProgramSelection:
    """Bind explicit callback and scheduler programs for shared-engine replay."""
    from .collectives.peer_program import direct_peer_collective
    from .execution.streams import COLLECTIVE
    from .frontend.matrix_replay import MatrixReplayRecipe
    from .program.binding import TransferRecipe
    from .program.recipes import (
        COLLECTIVE_FAMILIES,
        CONTROL,
        CONTROL_FAMILIES,
        TRANSFER_FAMILIES,
        ExecutionPrograms,
    )

    def matrix_program(**options: JsonValue) -> MatrixReplayRecipe:
        return MatrixReplayRecipe()

    matrix_factories = dict.fromkeys((
        "tiled_matmul", "hierarchical_matmul", "mapped_matmul", "phase_matmul", "steady_matmul",
        "ascend_mxa8w4_nznk", "ascend_bf16_grouped", "ascend_mxfp8_grouped_nz",
    ), matrix_program)
    matrix = MatrixReplayRecipe()
    projections = (
        "gemm", "qkv_projection", "output_projection", "gate_up_projection",
        "down_projection", "projection", "router", "index_projection", "latent_projection",
        "lm_head", "ple_projection", "grouped_gemm", "dense_gemm",
    )
    defaults: dict[str, RecipeBinding] = {
        **dict.fromkeys(projections, matrix),
        **dict.fromkeys(COLLECTIVE_FAMILIES, COLLECTIVE),
        **dict.fromkeys(CONTROL_FAMILIES, CONTROL),
        **dict.fromkeys(TRANSFER_FAMILIES, TransferRecipe()),
    }
    # Forward wire keywords to the constructor, as for the other recipe factories.
    peer_factory: _PeerFactory = partial(direct_peer_collective)

    def peer_program(**options: JsonValue) -> DirectPeerCollective:
        rail = options.pop("rail_id", None)
        if rail is not None and not isinstance(rail, (int, str)):
            raise ModelingError("direct_peer_rail_id_invalid")
        return peer_factory(rail_id=rail, **options)

    recipes, families, programs = ExecutionPrograms.declared_entries(
        kernels, extra_factories={**matrix_factories, "direct_peer_collective": peer_program},
    )
    book = ExecutionPrograms(
        recipes, families=families, programs=programs,
        default_families=defaults, default_programs={"matmul": matrix},
    )
    return book if replay_graph is None else _ReplayPrograms(book, replay_graph)


def select_callback_programs(overrides: Mapping[str, Recipe]) -> ExecutionProgramSelection:
    """Bind standalone callback overrides."""
    from .program.recipes import CONTROL, CONTROL_FAMILIES, ExecutionPrograms

    return ExecutionPrograms(overrides, default_families=dict.fromkeys(CONTROL_FAMILIES, CONTROL))


# Historical Python reports include tuples alongside standard JSON containers.
ReportValue: TypeAlias = "None | JsonValue | Sequence[ReportValue] | Mapping[str, ReportValue]"
Report = dict[str, ReportValue]


def _canonical(value: ReportValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: ReportValue) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


_CacheValue = TypeVar("_CacheValue")
_Default = TypeVar("_Default")


class BoundedCache(Generic[_CacheValue]):
    """Small insertion-ordered cache with a hard size bound.

    Evaluation-local by construction: one instance is created by
    ``EvaluationContext`` and is never shared between cases.
    """

    __slots__ = ("_data", "limit", "hits", "misses", "evictions")

    def __init__(self, limit: int = BOUNDED_CACHE_LIMIT) -> None:
        self.limit = max(1, int(limit))
        self._data: OrderedDict[Hashable, _CacheValue] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @overload
    def get(self, key: Hashable) -> _CacheValue | None: ...

    @overload
    def get(self, key: Hashable, default: _Default) -> _CacheValue | _Default: ...

    def get(self, key: Hashable, default: _Default | None = None) -> _CacheValue | _Default | None:
        try:
            value = self._data.pop(key)
        except KeyError:
            self.misses += 1
            return default
        self._data[key] = value
        self.hits += 1
        return value

    def put(self, key: Hashable, value: _CacheValue) -> _CacheValue:
        if key in self._data:
            self._data.pop(key)
        self._data[key] = value
        while len(self._data) > self.limit:
            self._data.popitem(last=False)
            self.evictions += 1
        return value

    __setitem__ = put

    def __contains__(self, key: Hashable) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        self._data.clear()

    def stats(self) -> dict[str, int]:
        return {"entries": len(self._data), "limit": self.limit,
                "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions}


def _stage_geometry(case: CaseSpec,
                    hardware: FrozenHardwareView) -> tuple[tuple[int, int, tuple[int, ...], tuple[str, ...]], ...]:
    """Per (replica, stage) declared die geometry, from the frozen payloads."""
    parallel = case.runtime.parallel
    width = parallel.tp * parallel.pcp
    geometry = []
    for replica in range(int(parallel.dp)):
        for stage in range(int(parallel.pp)):
            start = (replica * parallel.pp + stage) * width
            if start + width > len(hardware.die_signatures):
                raise ModelingError("placement_exceeds_physical_devices")
            indexes = tuple(range(start, start + width))
            geometry.append((
                replica, stage, indexes,
                tuple(hardware.die_signatures[index] for index in indexes),
            ))
    return tuple(geometry)


@runtime_checkable
class _RuntimeQuantization(Protocol):
    @property
    def quantization(self) -> ReportValue: ...


def _runtime_signature(case: CaseSpec) -> tuple[Hashable, ...]:
    runtime = case.runtime
    quantization = runtime.quantization if isinstance(runtime, _RuntimeQuantization) else None
    return (
        str(runtime.stack_impl), str(runtime.stack_version),
        str(runtime.kernel_format), str(runtime.graph_capture_mode),
        str(runtime.collective_startup_mode), bool(runtime.async_scheduling),
        _canonical(quantization if isinstance(quantization, Mapping) else {}),
        _canonical({str(key): value for key, value in dict(runtime.kernels).items()
                    if key != "recipes"}),
    )


@dataclass(frozen=True, slots=True)
class PoolCapacity:
    name: str
    units: float


@dataclass(frozen=True, slots=True)
class ExecutionBindings:
    """Immutable bindings shared by graph, operator, cohort and efficiency runs."""

    hardware: FrozenHardwareView
    resource_signature: tuple[Hashable, ...]
    stage_geometry: tuple[tuple[int, int, tuple[int, ...], tuple[str, ...]], ...]
    resources: tuple[Resource, ...] = ()
    pools: tuple[PoolCapacity, ...] = ()
    topology: Topology | None = None
    recipes: ExecutionProgramSelection | None = None
    stage_profiles: tuple[StageProfile, ...] = ()
    datapaths: tuple[tuple[int, DatapathCapabilitySpec], ...] = ()
    compute_arch: ComputeArchSpec | None = None
    primitive_table: PrimitiveTable | None = None
    primitive_coverage_gaps: tuple[str, ...] = ()

    @classmethod
    def create(cls, case: CaseSpec, recipes: ExecutionProgramSelection | None = None, *,
               primitive_table: PrimitiveTable | None = None) -> ExecutionBindings:
        from .topology import Topology
        hardware = FrozenHardwareView.from_machine(case.machine)
        geometry = _stage_geometry(case, hardware)
        topology = Topology(
            case.machine, case.runtime.parallel, "",
            collective_startup_mode=case.runtime.collective_startup_mode,
            primitive_table=primitive_table)
        datapaths = tuple(
            (
                int(die.rank),
                datapath_for_die(
                    die,
                    ub_peer_edges=ub_peer_edges_for_rank(
                        die.rank, case.machine.links, case.machine.transfer_channels
                    ),
                ),
            )
            for die in case.machine.dies
        )
        from mindie_agent.sim.prediction.execution.context import build_stage_profiles
        profiles = build_stage_profiles(case, "", primitive_table=primitive_table)
        prim_sig = tuple(p.primitive_identity for p in profiles)
        coverage_gaps = tuple(sorted({
            gap for p in profiles for gap in p.primitive_coverage_gaps
        }))
        topology_resources: Callable[[], Sequence[Resource]] = topology.resources
        signature = (
            hardware.digest(), geometry, _runtime_signature(case),
            tuple(item.name for item in topology_resources()),
            prim_sig,
        )
        compute_arch = (
            case.machine.dies[0].compute_arch
            if case.machine.dies and case.machine.homogeneous
            else None
        )
        return cls(hardware=hardware, resource_signature=signature,
                   stage_geometry=geometry, topology=topology, recipes=recipes,
                   stage_profiles=profiles, datapaths=datapaths,
                   compute_arch=compute_arch, primitive_table=primitive_table,
                   primitive_coverage_gaps=coverage_gaps)

    def datapath_for_rank(self, rank: int, /) -> DatapathCapabilitySpec:
        """Return the precomputed immutable datapath spec for one physical rank."""
        target = int(rank)
        for die_rank, spec in self.datapaths:
            if die_rank == target:
                return spec
        raise ModelingError(f"datapath_rank_unknown:{target}")

    def datapath_for_stage(self, replica: int, stage: int, /) -> DatapathCapabilitySpec | None:
        """Return the homogeneity-checked datapath spec for ``(replica, stage)``."""
        target_replica, target_stage = int(replica), int(stage)
        for profile in self.stage_profiles:
            if profile.replica == target_replica and profile.stage == target_stage:
                return profile.datapath
        raise ModelingError(f"datapath_stage_unknown:{target_replica}:{target_stage}")

    def signature_for(self, stage: int, replica: int) -> tuple[Hashable, ...]:
        return (self.resource_signature, int(stage), int(replica))

    def profile_key(self, replica: int, stage: int) -> tuple[Hashable, ...]:
        for profile in self.stage_profiles:
            if profile.replica == int(replica) and profile.stage == int(stage):
                return profile.profile_key
        return (self.resource_signature, int(replica), int(stage))

    def with_recipes(self, recipes: ExecutionProgramSelection) -> ExecutionBindings:
        if recipes is self.recipes:
            return self
        return ExecutionBindings(
            hardware=self.hardware, resource_signature=self.resource_signature,
            stage_geometry=self.stage_geometry, resources=self.resources,
            pools=self.pools, topology=self.topology, recipes=recipes,
            stage_profiles=self.stage_profiles, datapaths=self.datapaths,
            compute_arch=self.compute_arch,
            primitive_table=self.primitive_table,
            primitive_coverage_gaps=self.primitive_coverage_gaps)


PRIMITIVE_TABLE_CACHE_MAXSIZE = 32


@_bounded_lru_cache(maxsize=PRIMITIVE_TABLE_CACHE_MAXSIZE)
def _bundled_calibrated_primitive_table(sku: str) -> PrimitiveTable | None:
    """Load and cache the shipped calibrated L0 primitive table for ``sku``."""
    if not sku:
        return None
    from mindie_agent.sim.primitives.loader import load_primitives

    try:
        return load_primitives(sku, require_calibrated=True)
    except ModelingError as exc:
        reason = str(exc.reason)
        if (
            reason.startswith("primitive_table_sku_unknown_or_ambiguous:")
            or reason == "primitive_table_uncalibrated"
        ):
            return None
        raise


#: Relative tolerance under which a declared die rate equals the registered
def _resolve_default_primitive_table(case: CaseSpec) -> PrimitiveTable | None:
    """Select the verified bundled table for the active hardware placement."""
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env

    machine = case.machine
    if not machine.dies or machine.arch_family not in {"A2", "A3", "A5"}:
        return None
    placement = machine.validate_placement(case.runtime.parallel)
    dies = tuple(die for die in machine.dies if die.rank in placement.active_ranks)
    sku = dies[0].sku or machine.sku
    if not sku or len({die.resource_signature for die in dies}) != 1:
        return None
    table = _bundled_calibrated_primitive_table(sku)
    if table is None:
        return None
    try:
        binding = resolve_hardware_env(replace(machine, dies=dies, sku=sku)).primitive_binding
    except ModelingError as exc:
        if str(exc) != "primitive_table_arch_mismatch":
            raise
        # An altered geometry keeps its own declared resource rates.
        return None
    return table if binding.mode == "bundled" else None


def _construction_counts() -> dict[str, int]:
    return {"cost_models": 1, "bindings": 1, "contexts": 1}


@dataclass(slots=True)
class _EvaluationInputs:
    """Inputs shared by an evaluation and its derived replay bindings."""

    case: CaseSpec
    bindings: ExecutionBindings
    cost: CostModel
    physical_keys: BoundedCache[Hashable] = field(default_factory=BoundedCache)
    prepared_programs: BoundedCache[_ProgramCacheEntry] = field(default_factory=BoundedCache)
    isolated_results: BoundedCache[
        _OperatorCostRow | tuple[_OperatorCostRow, _PreparedMetaDiff | None]
    ] = field(default_factory=BoundedCache)
    #: Only case-declared programs may be reused across evaluations of the same declaration.
    recipe_origin: str = "caller"
    construction_counts: dict[str, int] = field(
        default_factory=_construction_counts)


class EvaluationContext(_EvaluationInputs):
    """Own the mutable caches for a single evaluation session."""

    __slots__ = ("prepared_ops", "_cohort_pkey_dur_cache", "_cohort_diff_serviced_cache", "_cohort_diff_metrics_cache")
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __init__(
        self, case: CaseSpec, bindings: ExecutionBindings, cost: CostModel,
        physical_keys: BoundedCache[Hashable] | None = None,
        prepared_programs: BoundedCache[_ProgramCacheEntry] | None = None,
        isolated_results: BoundedCache[_OperatorCostRow | tuple[_OperatorCostRow, _PreparedMetaDiff | None]] | None = None,
        recipe_origin: str = "caller", construction_counts: dict[str, int] | None = None,
        _cohort_pkey_dur_cache: dict[tuple[int, tuple[Hashable, ...]], float] | None = None,
        _cohort_diff_serviced_cache: dict[tuple[int, str, str, str], dict[str, float]] | None = None,
        _cohort_diff_metrics_cache: dict[tuple[int, str, str, str], tuple[dict[str, float], dict[str, float]]] | None = None,
    ) -> None:
        super().__init__(
            case, bindings, cost,
            BoundedCache() if physical_keys is None else physical_keys,
            BoundedCache() if prepared_programs is None else prepared_programs,
            BoundedCache() if isolated_results is None else isolated_results,
            recipe_origin, _construction_counts() if construction_counts is None else construction_counts,
        )
        self.prepared_ops: dict[tuple[int, str], OpSpec] | None = None
        self._cohort_pkey_dur_cache = {} if _cohort_pkey_dur_cache is None else _cohort_pkey_dur_cache
        self._cohort_diff_serviced_cache = {} if _cohort_diff_serviced_cache is None else _cohort_diff_serviced_cache
        self._cohort_diff_metrics_cache = {} if _cohort_diff_metrics_cache is None else _cohort_diff_metrics_cache

    @classmethod
    def create(
        cls, case: CaseSpec, recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
        primitives: PrimitiveStore | None = None, *, primitive_table: PrimitiveTable | Literal[False] | None = None,
    ) -> EvaluationContext:
        return context_for(case, None, recipes, primitives, primitive_table=primitive_table)

    def programs_for(self, case: CaseSpec) -> ExecutionProgramSelection:
        programs = self.bindings.recipes
        if programs is not None and self.case.runtime.kernels == case.runtime.kernels:
            return programs
        return select_execution_programs(case.runtime.kernels)

    def cost_summary(self) -> dict[str, _MetadataValue]:
        return self.cost.summary()

    def hardware_payload(self) -> JsonObject:
        return self.bindings.hardware.payload()


def context_for(case: CaseSpec, context: EvaluationContext | None,
                recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
                primitives: PrimitiveStore | None = None,
                *, primitive_table: PrimitiveTable | Literal[False] | None = None) -> EvaluationContext:
    """Reuse an explicit evaluation context or create one for a standalone call.

    A caller that has consumed target declarations passes its own ``recipes``
    to execution while retaining the explicit context's frozen bindings.
    """
    if context is not None:
        return context
    from .network.cost import CostModel

    if isinstance(recipes, Mapping):
        programs = select_callback_programs(recipes)
    elif recipes is None:
        programs = select_execution_programs(case.runtime.kernels)
    else:
        programs = recipes
    if primitive_table is None:
        primitive_table = ACTIVE_PRIMITIVE_TABLE.get()
    if primitive_table is False:
        eff_table = None
    elif primitive_table is not None:
        eff_table = primitive_table
    else:
        eff_table = _resolve_default_primitive_table(case)
    bindings = ExecutionBindings.create(case, programs, primitive_table=eff_table)
    cost = CostModel(
        case, primitives, hardware=bindings.hardware,
        primitive_table=bindings.primitive_table,
    )
    return EvaluationContext(case=case, bindings=bindings, cost=cost,
               recipe_origin="case" if recipes is None else "caller")

ACTIVE_PRIMITIVE_TABLE: ContextVar[PrimitiveTable | None] = ContextVar("sim_primitive_table", default=None)
