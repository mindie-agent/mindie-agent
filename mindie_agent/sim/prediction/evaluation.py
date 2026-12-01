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
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import (
    DatapathCapabilitySpec,
    datapath_for_die,
    ub_peer_edges_for_rank,
)
from mindie_agent.sim.schema.hardware import FrozenHardwareView

from .runtime.engine import ACTIVE_DEADLINE_MONO as ACTIVE_DEADLINE_MONO
from .runtime.engine import check_active_deadline as check_active_deadline

BOUNDED_CACHE_LIMIT = 4096
SIGNATURE_JSON_FLAGS = {"sort_keys": True, "separators": (",", ":"), "default": str}


def _canonical(value: Any) -> str:
    return json.dumps(value, **SIGNATURE_JSON_FLAGS)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


class BoundedCache:
    """Small insertion-ordered cache with a hard size bound.

    Evaluation-local by construction: one instance is created by
    ``EvaluationContext`` and is never shared between cases.
    """

    __slots__ = ("_data", "limit", "hits", "misses", "evictions")

    def __init__(self, limit: int = BOUNDED_CACHE_LIMIT) -> None:
        self.limit = max(1, int(limit))
        self._data: OrderedDict[Any, Any] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            value = self._data.pop(key)
        except KeyError:
            self.misses += 1
            return default
        self._data[key] = value
        self.hits += 1
        return value

    def put(self, key: Any, value: Any) -> Any:
        if key in self._data:
            self._data.pop(key)
        self._data[key] = value
        while len(self._data) > self.limit:
            self._data.popitem(last=False)
            self.evictions += 1
        return value

    __setitem__ = put

    def __contains__(self, key: Any) -> bool:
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
                    hardware: FrozenHardwareView) -> tuple:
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


def _runtime_signature(case: CaseSpec) -> tuple:
    runtime = case.runtime
    quantization = getattr(runtime, "quantization", None)
    return (
        str(runtime.vllm_impl), str(runtime.vllm_version),
        str(runtime.kernel_format), str(runtime.graph_capture_mode),
        str(runtime.collective_startup_mode), bool(runtime.async_scheduling),
        _canonical(quantization if isinstance(quantization, Mapping) else {}),
        _canonical({str(key): value for key, value in dict(runtime.kernels).items()
                    if key != "recipes"}),
    )


@dataclass(frozen=True)
class ExecutionBindings:
    """Immutable bindings shared by graph, operator, cohort and efficiency runs."""

    hardware: FrozenHardwareView
    resource_signature: tuple
    stage_geometry: tuple
    resources: tuple = ()
    pools: tuple = ()
    topology: Any = None
    recipes: Any = None
    stage_profiles: tuple = ()
    datapaths: tuple[tuple[int, DatapathCapabilitySpec], ...] = ()
    compute_arch: Any = None
    primitive_table: Any = None
    primitive_coverage_gaps: tuple[str, ...] = ()

    @classmethod
    def create(cls, case: CaseSpec, recipes: Any = None, *,
               primitive_table: Any = None) -> ExecutionBindings:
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
        prim_sig = tuple(getattr(p, "primitive_identity", ()) for p in profiles)
        coverage_gaps = tuple(sorted({
            gap for p in profiles for gap in getattr(p, "primitive_coverage_gaps", ())
        }))
        signature = (
            hardware.digest(), geometry, _runtime_signature(case),
            tuple(getattr(item, "name", str(item)) for item in topology.resources()),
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

    def datapath_for_stage(self, replica: int, stage: int, /) -> DatapathCapabilitySpec:
        """Return the homogeneity-checked datapath spec for ``(replica, stage)``."""
        target_replica, target_stage = int(replica), int(stage)
        for profile in self.stage_profiles:
            if profile.replica == target_replica and profile.stage == target_stage:
                return profile.datapath
        raise ModelingError(f"datapath_stage_unknown:{target_replica}:{target_stage}")

    def signature_for(self, stage: int, replica: int) -> tuple:
        return (self.resource_signature, int(stage), int(replica))

    def profile_key(self, replica: int, stage: int) -> tuple:
        for profile in self.stage_profiles:
            if profile.replica == int(replica) and profile.stage == int(stage):
                return profile.profile_key
        return (self.resource_signature, int(replica), int(stage))

    def with_recipes(self, recipes: Any) -> ExecutionBindings:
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


@lru_cache(maxsize=PRIMITIVE_TABLE_CACHE_MAXSIZE)
def _bundled_calibrated_primitive_table(sku: str) -> PrimitiveTable | None:
    """Load and cache the shipped calibrated L0 primitive table for ``sku``."""
    if not sku:
        return None
    from mindie_agent.sim.primitives.loader import load_primitives

    try:
        return load_primitives(sku, require_calibrated=True)
    except ModelingError as exc:
        reason = str(getattr(exc, "reason", exc))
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


@dataclass
class EvaluationContext:
    """One evaluation's frozen hardware, bindings, cost model and caches."""

    case: CaseSpec
    bindings: ExecutionBindings
    cost: Any
    physical_keys: BoundedCache = field(default_factory=BoundedCache)
    prepared_programs: BoundedCache = field(default_factory=BoundedCache)
    isolated_results: BoundedCache = field(default_factory=BoundedCache)
    #: ``case`` when the recipe book is the one the case declares, ``caller``
    #: when a caller supplied an override.  Only a case-declared book may be
    #: reused across evaluations of the same declaration.
    recipe_origin: str = "caller"
    construction_counts: dict[str, int] = field(
        default_factory=lambda: {"cost_models": 1, "bindings": 1,
                                 "contexts": 1})

    @classmethod
    def create(cls, case: CaseSpec, recipes: Any = None,
               primitives: Any = None, *, primitive_table: Any = None) -> EvaluationContext:
        from .network.cost import CostModel
        from .operators.recipe_book import recipe_book_from_mapping
        book = recipes or recipe_book_from_mapping(case.runtime.kernels)
        if primitive_table is None:
            primitive_table = ACTIVE_PRIMITIVE_TABLE.get()
        if primitive_table is False:
            eff_table = None
        elif primitive_table is not None:
            eff_table = primitive_table
        else:
            eff_table = _resolve_default_primitive_table(case)
        bindings = ExecutionBindings.create(case, book, primitive_table=eff_table)
        cost = CostModel(
            case, primitives, hardware=bindings.hardware,
            primitive_table=bindings.primitive_table,
        )
        return cls(case=case, bindings=bindings, cost=cost,
                   recipe_origin="case" if recipes is None else "caller")

    def cost_summary(self) -> dict[str, Any]:
        return self.cost.summary()

    def hardware_payload(self) -> dict[str, Any]:
        return self.bindings.hardware.payload()


def context_for(case: CaseSpec, context: EvaluationContext | None,
                recipes: Any = None) -> EvaluationContext:
    """Reuse an explicit evaluation context or create one for a standalone call.

    The recipe book of an explicit context describes the case it was created
    from.  A caller that has consumed target declarations passes its own
    ``recipes`` to execution; it does not silently rebuild the frozen bindings.
    """
    if context is None:
        return EvaluationContext.create(case, recipes)
    return context


ACTIVE_PRIMITIVE_TABLE: ContextVar[PrimitiveTable | None] = ContextVar("sim_primitive_table", default=None)
