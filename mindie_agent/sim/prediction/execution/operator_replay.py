# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Isolated device-program replay for operators and transport cohorts.

[Role] Price one operator or one complete replica->operator cohort on a fresh
  execution engine, before any serving policy is applied.
[Invariants] An isolated span is not a concurrent graph span; operator names,
  layers and request identities never change physical cost.  Collective wire is
  attributed to its physical source ranks and must conserve the engine service
  totals exactly.  A homogeneously priced cached row restores the current
  declaration identity without repricing physical work.
[Timeouts & Locks] Bounded by the declared operators in one active graph; no
  I/O, locks, device contexts or measurements.
[Side-Effect Policy] Pure in-memory evaluation of immutable inputs; returns new
  rows and never mutates the caller's operators, recipes or case.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from hashlib import sha256
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    NotRequired,
    Protocol,
    TypedDict,
    TypeGuard,
    TypeVar,
    overload,
    runtime_checkable,
)

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    PeerTrafficRow,
)
from mindie_agent.sim.ir.op_contracts import PeerTraffic as PeerTrafficDeclaration
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.ir.op_extended_contracts import CollectiveExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.execution.cohort_traffic import (
    bind_cohort_traffic_logical,
    collective_participant_replicas_logical,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_types import (
    LogicalTargetGraphSet,
    consume_target_declaration,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_value, project_json
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.runtime_contracts import Case

from ..collectives.topology import Topology
from ..fusion_regions import (
    lookup_or,
    node_payload_shape,
    node_primary_dtype,
)
from ..mechanism import Geometry
from ..network.cost import CostLedger
from ..program.invocation import InvocationPolicy
from ..results import (
    _OperatorCostRow,
    _OperatorPayload,
    _PreparedMetaDiff,
    _TransportReceiptFields,
    _TransportRecord,
    _TransportValue,
)
from ..runtime.engine import Engine, Resource
from ..runtime.l2_residency import (
    AdmissionMemoryView,
    _engine_primary_pool_namespace,
    _normalize_pool_namespace,
    primitive_working_set_sweep,
)
from ..streams import StreamOwners
from ..values.iteration_work import iteration_wire_bytes as _node_wire_bytes
from .cohort import CollectiveParticipant, _CohortMixin
from .context import StageProfile, _ContextMixin, build_stage_profiles
from .streams import (
    META_CACHE_LIMIT,
    ResourceRates,
    _CollectivePlanBinding,
    _LedgerBoundCost,
    _MetadataValue,
    _node_physical_key_logical,
    _node_primary_dtype,
)


class _OperatorCostReport(TypedDict):
    schema: str
    boundary: str
    operator_occurrences: int
    operator_sum_ms: float
    operators: list[_OperatorCostRow]
    replicas: NotRequired[list[int]]
    transport_obligations: NotRequired[dict[str, _TransportRecord]]
    model_coverage: JsonValue | Sequence[JsonValue]
    unmodeled_features: list[JsonValue]
    degraded_submodules: list[JsonValue]
    prediction_scope: str
    cross_dp_transport_isolation: NotRequired[str]
    transport_isolation_signature: NotRequired[str]
    collective_cohorts: NotRequired[list[_CohortCostSummary]]
    sum_interpretation: NotRequired[str]
    exposed_breakdown_ms: NotRequired[PlainJsonValue]
    exposed_breakdown_pct: NotRequired[PlainJsonValue]
    exposed_breakdown_basis: NotRequired[PlainJsonValue]


class _CohortCostSummary(_TransportReceiptFields):
    boundary: str
    duration_ms: float
    replicas: list[int]
    id: NotRequired[str]
    occurrences: NotRequired[int]
    rank_completion_ms: dict[str, float]
    serviced: dict[str, float]


class _CohortCostReport(_CohortCostSummary):
    operators: list[_OperatorCostRow]


if TYPE_CHECKING:
    from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
    from mindie_agent.sim.prediction.collectives.direct_peer import DirectMeshPlan
    from mindie_agent.sim.prediction.communication import CommunicationWork
    from mindie_agent.sim.prediction.evaluation import (
        EvaluationContext,
        ExecutionBindings,
        ExecutionProgramSelection,
    )
    from mindie_agent.sim.prediction.network.cost import CostModel
    from mindie_agent.sim.prediction.program.binding import Recipe, RecipeContext
    from mindie_agent.sim.prediction.program.primitives import PrimitiveStore
    from mindie_agent.sim.prediction.program.stages import NativeProgram
    from mindie_agent.sim.prediction.runtime.contracts import Event
    from mindie_agent.sim.prediction.runtime.engine_submit import (
        _DeliveryObserver,
        _WritebackObserver,
    )
    from mindie_agent.sim.prediction.runtime.memory_physics import (
        BoundAccess,
        MemoryAccessPattern,
        ReuseKey,
    )
    from mindie_agent.sim.prediction.runtime.stage import Program
    from mindie_agent.sim.prediction.runtime.state import _AccessState
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
    from mindie_agent.sim.schema.device_input import TransferChannels
    from mindie_agent.sim.schema.hardware import Device, Hardware
    from mindie_agent.sim.schema.hardware_links import Link, TransportOptions
    from mindie_agent.sim.schema.workload import RequestView

_CaseValue = TypeVar("_CaseValue")

_WARM_DURATION_EPS_MS = 1e-12
_COLLECTIVE_FAMILY_ALIASES = MappingProxyType({
    "all_reduce": "allreduce",
    "tp_allreduce": "allreduce",
    "tp_all_reduce": "allreduce",
    "all_gather": "allgather",
    "tp_reduce_scatter": "reduce_scatter",
    "all_to_all": "alltoall",
    "all_to_all_v": "alltoallv",
    "hcclalltoallv": "alltoallv",
    "hcom_alltoallv": "alltoallv",
    "hccl_alltoallv": "alltoallv",
    "hcclalltoall": "alltoall",
    "hcom_alltoall": "alltoall",
})
_ALLTOALLV_ABI_NAMES = frozenset({"hcclalltoallv", "hcom_alltoallv", "hccl_alltoallv"})
_ALLTOALLV_RECIPE_ALIASES = frozenset({"all_to_all_v", "alltoallv"})
_COLLECTIVE_FAMILIES = frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv"})
_RECEIPT_REBIND_DROP_KEYS = frozenset({"op_id", "replica", "stage", "invocation_id"})


def _node_family_label(node: LogicalOpNode) -> str:
    if node.semantic_kind == "custom" and node.execution.lowering.semantic_family.present:
        return node.execution.lowering.semantic_family.value.value
    return node.semantic_kind


def _operator_payload_dict(node: LogicalOpNode) -> _OperatorPayload:
    shape = node_payload_shape(node)
    shape_list: list[JsonValue] = [int(dim) for dim in shape]
    read_b = float(sum(spec.logical_bytes for spec in node.logical_inputs))
    write_b = float(sum(spec.logical_bytes for spec in node.logical_outputs))
    wire = _node_wire_bytes(node)
    payload: dict[str, JsonValue] = {
        "op_id": node.op_id,
        "family": node.semantic_kind,
        "phase": node.role,
        "stage": node.stage,
        "layer": node.layer_idx,
        "requests": [],
        "semantic_shape": shape_list,
        "local_shape": list(shape_list),
        "padded_shape": list(shape_list),
        "launch_shape": list(shape_list),
        "recipe": "",
        "deps": [],
        "dtype": node_primary_dtype(node).value,
        "layout": "contiguous",
        "coverage": "decomposed",
        "notes": [],
        "flops": 0.0,
        "hbm_bytes": read_b + write_b,
        "mte2_bytes": read_b,
        "mte3_bytes": write_b,
        "vector_ops": 0.0,
        "link_bytes": wire,
        "link_scope": "d2d",
    }
    if node.contraction_members:
        payload["contraction_members"] = [
            project_json(_operator_payload_dict(member)) for member in node.contraction_members
        ]
    if node.semantics.present:
        payload["semantics"] = project_json(node.semantics)
    if node.capture.present:
        payload["capture"] = project_json(node.capture)
    if node.ports != EMPTY_OP_PORT_CONTRACT:
        payload["ports"] = project_json(node.ports)
    if node.quant != EMPTY_OP_QUANT_CONTRACT:
        payload["quant"] = project_json(node.quant)
    if node.sharding != EMPTY_OP_SHARDING_CONTRACT:
        payload["sharding"] = project_json(node.sharding)
    if node.execution != EMPTY_OP_EXECUTION_CONTRACT:
        payload["execution"] = project_json(node.execution)
    if len(node.logical_outputs) > 1:
        payload["returns"] = [spec.name for spec in node.logical_outputs[1:]]
    if node.source_boundary:
        payload["source_boundary"] = node.source_boundary
    if node.stream:
        payload["stream"] = node.stream
    if node.kv_pointwise_kind.present:
        payload["kv_pointwise_kind"] = node.kv_pointwise_kind.value
    if node.speculative_role.present:
        payload["speculative_role"] = node.speculative_role.value
    return payload


# Local signatures for the legacy replay dependencies used by this module.
class _StageProfileBuilder(Protocol):
    def __call__(
        self, case: Case, namespace: str, *, primitive_table: PrimitiveTable | None,
        replicas: tuple[int, ...] | None,
    ) -> tuple[StageProfile, ...]: ...


class _GeometryFactory(Protocol):
    def from_devices(
        self, devices: tuple[Device, ...], *, links: tuple[Link, ...],
        transfer_channels: TransferChannels,
    ) -> Geometry: ...


class _StreamQuotaBuilder(Protocol):
    def __call__(
        self, owners: Mapping[str, StreamOwners], datapath: DatapathCapabilitySpec, /, *,
        resource_names: Mapping[str, str], rates: Mapping[str, float],
        work_units: Mapping[str, str], replica: int, stage: int, namespace: str,
    ) -> tuple[tuple[Resource, ...], dict[tuple[str, str], str]]: ...


class _ReplayTopology(Protocol):
    def resources(self) -> Iterable[Resource]: ...
    def resources_for_ranks(self, ranks: set[int]) -> Iterable[Resource]: ...
    def band_collective_plan(
        self, op: LogicalOpNode, participants: Mapping[int, float], *, algorithm: str,
    ) -> BandCollectivePlan | None: ...
    def accounting(
        self, op: LogicalOpNode, replica: int, *, volume: float,
        transport: TransportOptions | None, recipe: Recipe, band_plan: BandCollectivePlan | None = None,
    ) -> CommunicationWork: ...


class _WarmBoundSubmit(Protocol):
    def __call__(
        self, name: str, bound: BoundAccess, *, after: Sequence[Event] = (),
        release: float | None = None, owner: str = "", priority: int = 0,
        memory_state: AdmissionMemoryView | _AccessState | None = None,
        pattern: MemoryAccessPattern | Callable[[], MemoryAccessPattern] | None = None,
        on_delivery: _DeliveryObserver | None = None, on_writeback_service: _WritebackObserver | None = None,
    ) -> Event: ...


class _WarmProbeClock(Protocol):
    submit_bound_access: _WarmBoundSubmit


def _owns_warm_probe_clock(engine: Engine) -> TypeGuard[_WarmProbeClock]:
    # The warm probe replaces this one bound method and passes explicit null
    # observers, as supported by the engine's option handling.
    return isinstance(engine, Engine)


@runtime_checkable
class _Closable(Protocol):
    def close(self) -> None: ...


@runtime_checkable
class _RecipeAlgorithm(Protocol):
    @property
    def algorithm(self) -> str | None: ...


@runtime_checkable
class _NativeRecipe(Protocol):
    native: bool


@runtime_checkable
class _SourceBoundRecipe(Protocol):
    source_bound: bool


@runtime_checkable
class _CommunicationDescription(Protocol):
    def accounting_description(self, accounting: CommunicationWork) -> _MetadataValue: ...


def _algorithm(recipe: Recipe) -> str | None:
    return recipe.algorithm if isinstance(recipe, _RecipeAlgorithm) else None


def _is_native_recipe(recipe: Recipe) -> bool:
    return isinstance(recipe, _NativeRecipe) and recipe.native


def _is_source_bound_recipe(recipe: Recipe) -> bool:
    return isinstance(recipe, _SourceBoundRecipe) and recipe.source_bound


def _stream_plan_sequence(
    plans: Mapping[int, StreamPlan] | Sequence[StreamPlan],
) -> tuple[StreamPlan, ...]:
    return tuple(plans.values()) if isinstance(plans, Mapping) else tuple(plans)


def bind_stream_plans(
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None,
    stage_profiles: Mapping[tuple[int, int], StageProfile],
    namespace: str,
) -> tuple[dict[tuple[int, int, str], StreamOwners], dict[tuple[str, str], str], list[Resource]]:
    """Resolve N-stream owner partitions and quota resources for every stage."""
    stream_owners: dict[tuple[int, int, str], StreamOwners] = {}
    stream_quota_by_res: dict[tuple[str, str], str] = {}
    extra_resources: list[Resource] = []
    if not stream_plans:
        return stream_owners, stream_quota_by_res, extra_resources
    from ..streams import bind_stream_owners, stream_quota_resources
    quota_resources: _StreamQuotaBuilder = stream_quota_resources
    for plan in _stream_plan_sequence(stream_plans):
        matched = False
        for (rep, stg), profile in stage_profiles.items():
            if rep != int(plan.rank):
                continue
            matched = True
            if profile.datapath is None:
                raise ModelingError("operator_replay_stream_datapath_required")
            bound = bind_stream_owners(plan, profile.datapath)
            for stream_id, owners in bound.items():
                stream_owners[(rep, stg, stream_id)] = owners
            stage_rates = {res.name: float(res.rate) for res in profile.resources}
            qres, qmap = quota_resources(
                bound, profile.datapath, resource_names=profile.names, rates=stage_rates,
                work_units=profile.work_units, replica=rep, stage=stg, namespace=namespace,
            )
            extra_resources.extend(qres)
            for (sid, phys), qname in qmap.items():
                stream_quota_by_res[(phys, sid)] = qname
        if not matched:
            raise ModelingError(f"stream_plan_unmatched_rank:{plan.rank}")
    return stream_owners, stream_quota_by_res, extra_resources


class _CohortBindingState(Protocol):
    _collectives: dict[str, list[CollectiveParticipant]] | None
    _cohort_views: dict[int, tuple[RequestView, ...]] | None


def _owns_cohort_bindings(replay: _CohortMixin) -> TypeGuard[_CohortBindingState]:
    # The legacy mixin uses None outside cohort submission, including before
    # the first submission. Its untyped submit methods infer dictionary fields.
    return isinstance(replay, _CohortMixin)


def clear_cohort_bindings(replay: OperatorProgramReplay) -> None:
    """Release the occurrence and request bindings after a cohort submission."""
    if _owns_cohort_bindings(replay):
        replay._collectives = None
        replay._cohort_views = None


def _is_invocation_rules(value: JsonValue | tuple[()]) -> TypeGuard[Iterable[Mapping[str, JsonValue]]]:
    return isinstance(value, (list, tuple)) and all(isinstance(rule, dict) for rule in value)


@runtime_checkable
class _PreparedNodesOwner(Protocol):
    prepared_nodes: dict[tuple[int, str], LogicalOpNode] | None


def _initialize_evaluation_nodes(evaluation: EvaluationContext) -> dict[tuple[int, str], LogicalOpNode]:
    if isinstance(evaluation, _PreparedNodesOwner) and evaluation.prepared_nodes is not None:
        return evaluation.prepared_nodes
    prepared_nodes: dict[tuple[int, str], LogicalOpNode] = {}
    if _can_initialize_prepared_nodes(evaluation):
        evaluation.prepared_nodes = prepared_nodes
    return prepared_nodes


def _can_initialize_prepared_nodes(evaluation: EvaluationContext) -> TypeGuard[_PreparedNodesOwner]:
    from ..evaluation import EvaluationContext

    evaluation_type: type[EvaluationContext] = EvaluationContext
    return isinstance(evaluation, evaluation_type)


class OperatorProgramReplay(_ContextMixin, _CohortMixin):
    """Bind declared recipes to stage resources and price them on an Engine.

    Each isolated price owns a cold clock and a fresh diagnostic ledger.
    Graph admission can supply an existing clock to share resources across steps.
    """

    schedule_replay = False
    recipes: ExecutionProgramSelection
    readiness_report: JsonValue | None

    def _shared_prepared_nodes(self) -> dict[tuple[int, str], LogicalOpNode] | None:
        evaluation = self.evaluation
        return _initialize_evaluation_nodes(evaluation) if evaluation is not None else None

    def __init__(
        self, case: Case, cost: CostModel, *, bindings: ExecutionBindings,
        recipes: ExecutionProgramSelection | None = None, ledger: CostLedger | None = None,
        evaluation: EvaluationContext | None = None, isolated_replica: int | None = None,
        stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
        engine: Engine | None = None, namespace: str = "", trace_limit: int = 0,
        accel_eager_attach: bool = False,
    ) -> None:
        self.case, self.bindings = case, bindings
        program_selection = bindings.recipes if recipes is None else recipes
        if program_selection is None:
            raise ModelingError("operator_replay_requires_program_selection")
        self.recipes = program_selection
        rules = case.runtime.kernels.get("invocations", ())
        if not _is_invocation_rules(rules):
            raise ModelingError("operator_replay_invalid_invocation_rules")
        self.invocations, self.namespace, self.evaluation = InvocationPolicy(rules), namespace, evaluation
        build_profiles: _StageProfileBuilder = build_stage_profiles
        profiles = bindings.stage_profiles if not namespace else ()
        if not profiles:
            profiles = build_profiles(
                case, namespace, primitive_table=bindings.primitive_table,
                replicas=None if isolated_replica is None else (isolated_replica,),
            )
        self.stage_profiles = {
            (p.replica, p.stage): p for p in profiles if isolated_replica is None or p.replica == isolated_replica
        }
        if isolated_replica is not None and not self.stage_profiles:
            profiles = build_profiles(case, namespace, replicas=(isolated_replica,), primitive_table=bindings.primitive_table)
            self.stage_profiles = {(p.replica, p.stage): p for p in profiles}
        typed_profiles = self.stage_profiles
        self.stage_dies = {k: p.dies for k, p in typed_profiles.items()}
        self.stage_names = {k: p.names for k, p in typed_profiles.items()}
        self.stage_pools = {k: p.stage_pools for k, p in typed_profiles.items()}
        geometry: _GeometryFactory = Geometry
        self.stage_geometry = {
            k: replace(geometry.from_devices(
                p.dies, links=case.machine.links, transfer_channels=case.machine.transfer_channels,
            ), datapath=p.datapath)
            for k, p in typed_profiles.items()
        }
        self._stage_geom_keys = {}
        self.topology = bindings.topology if not namespace and bindings.topology is not None else Topology(
            case.machine, case.runtime.parallel, namespace,
            collective_startup_mode=case.runtime.collective_startup_mode, primitive_table=bindings.primitive_table,
        )
        active_ranks = {int(die.rank) for dies in self.stage_dies.values() for die in dies}
        topology: _ReplayTopology = self.topology
        links = topology.resources() if isolated_replica is None else topology.resources_for_ranks(active_ranks)
        self.stream_owners, self.stream_quota_by_res, quotas = bind_stream_plans(stream_plans, self.stage_profiles, namespace)
        resources: list[Resource] = []
        root_complex_names: set[str] = set()
        for profile in typed_profiles.values():
            resources.extend(profile.resources)
            for resource in profile.host_rc_resources:
                if resource.name not in root_complex_names:
                    root_complex_names.add(resource.name)
                    resources.append(resource)
        resources.extend(quotas)
        resources.extend(links)
        pools = {n: s for p in typed_profiles.values() for n, s in p.pools.items()}
        units = {n: c for p in typed_profiles.values() for n, c in p.pool_units.items()}
        clock_resources = tuple(resources)
        self._new_engine = partial(
            Engine, clock_resources, pools=pools, pool_units=units,
            trace_limit=trace_limit, accel_eager_attach=accel_eager_attach,
        )
        self.cost_model = cost
        self._op_key_cache: dict[int, tuple[LogicalOpNode, tuple[Hashable, ...]]] = {}
        if engine is not None:
            engine.extend(resources, pools=pools, pool_units=units)
        self._attach_clock(engine if engine is not None else self._new_engine(), ledger)
        self._compact_step = False

    def _attach_clock(self, engine: Engine, ledger: CostLedger | None = None) -> None:
        self.engine, self.ledger = engine, (CostLedger() if ledger is None else ledger)
        self.cost = _LedgerBoundCost(self.cost_model, self.ledger)
        self.resource_rates, self.allocation_versions = ResourceRates(engine.resources), engine._allocation_versions
        attached = engine.admission_memory_view
        if attached.present:
            view = attached.value
            namespace = _normalize_pool_namespace(self.namespace)
            owner = view.pool_namespace or _engine_primary_pool_namespace(engine).value_or("")
            covers_dies = all(view.has_die(int(die.rank)) for die in self.case.machine.dies)
            self.admission_memory_view = (
                view if (not namespace or not owner or owner == namespace) and covers_dies
                else self._build_admission_view()
            )
        else:
            self.admission_memory_view = self._build_admission_view()
            engine.attach_admission_memory_view(self.admission_memory_view)
        stage_context: Callable[[tuple[int, int], tuple[Device, ...]], RecipeContext] = self._stage_context
        self.stage_contexts = {key: stage_context(key, dies) for key, dies in self.stage_dies.items()}
        self._shared_eval_cache = None if self.evaluation is None else self.evaluation.prepared_programs
        self._prepare_cache, self._program_cache, self._service_identity_cache = {}, {}, {}
        self._transport_options: dict[tuple[str, str, int], TransportOptions] = {}
        clear_cohort_bindings(self)
        self.native_group_joins, self.native_group_launches = {}, {}
        self.readiness_report, self._joint_collective_trace = None, None

    def reset_engine(self) -> None:
        self.engine.close()
        self._attach_clock(self._new_engine())
        self._shared_eval_cache = None

    def _live_admission_memory_view(self) -> AdmissionMemoryView:
        """Return the admission view for this stage binding's namespace."""
        return self._admission_view_for(self.engine.admission_memory_view)

    def _admission_view_for(self, attached: Slot[AdmissionMemoryView]) -> AdmissionMemoryView:
        own = self.admission_memory_view
        if own is None:
            raise ModelingError("operator_replay_admission_view_missing")
        if not attached.present:
            return own
        live = attached.value
        namespace = _normalize_pool_namespace(self.namespace)
        owner = live.pool_namespace or _engine_primary_pool_namespace(self.engine).value_or("")
        if (namespace and owner and owner != namespace) or (
            live is not own and any(not live.has_die(int(die.rank)) for die in self.case.machine.dies)
        ):
            return own
        return live

    def _build_admission_view(self) -> AdmissionMemoryView:
        from mindie_agent.sim.primitives.loader import is_sku_compatible_with_table

        dies = self.case.machine.dies
        capacities = {
            int(die.rank): next((size for name, size in reversed(die.buffers) if name == "l2"), 0)
            for die in dies
        }
        access = {int(die.rank): die.memory_access for die in dies}
        sweeps: dict[int, Mapping[int | str, float]] = {}
        profiles = self.stage_profiles.values()
        for profile in profiles:
            table = profile.primitive_table
            sweep = primitive_working_set_sweep(Slot.of(table) if table is not None else EMPTY_SLOT)
            if sweep and table is not None:
                sweeps.update((int(die.rank), sweep) for die in profile.dies
                              if is_sku_compatible_with_table(table, die.sku))
        if dies:
            first_rank = int(dies[0].rank)
            capacities.setdefault(0, capacities[first_rank])
            access.setdefault(0, access[first_rank])
            sweeps.setdefault(0, sweeps.get(first_rank, {}))
        return AdmissionMemoryView(
            capacities, memory_access_by_die=access, ws_sweep_by_die=sweeps, pool_namespace=self.namespace,
        )

    def _op_key(self, op: LogicalOpNode) -> tuple[Hashable, ...]:
        key = self._op_key_cache.get(id(op))
        if key is not None and key[0] is op:
            return key[1]
        from .streams import _op_meta_key
        value = _op_meta_key(op)
        if len(self._op_key_cache) >= META_CACHE_LIMIT:
            self._op_key_cache.clear()
        self._op_key_cache[id(op)] = (op, value)
        return value


def _make_warm_entry_view(src: AdmissionMemoryView) -> AdmissionMemoryView:
    """Clone ``src`` into a first-touch-warm ``AdmissionMemoryView`` for lower bounds."""
    from mindie_agent.sim.prediction.runtime.l2_residency import (
        AdmissionMemoryView,
        _ResidentL2Entry,
    )
    from mindie_agent.sim.prediction.runtime.memory_physics import (
        SectorCoverage,
        _subtract_byte_intervals,
    )

    class _WarmEntryAdmissionView(AdmissionMemoryView):
        _seen_by_key: dict[tuple[ReuseKey, int], SectorCoverage]

        def _unseen_coverage(
            self, pattern: MemoryAccessPattern, key: ReuseKey, coverage: SectorCoverage, working_set: int, eff: int,
        ) -> SectorCoverage:
            if pattern.direction != "read" or eff <= 0 or coverage.empty or not self._hit_fraction(working_set, eff, die=pattern.die):
                return SectorCoverage()
            seen = self._seen_by_key.get((key, pattern.version))
            if seen is None:
                return coverage
            if not coverage.periodic and not seen.periodic:
                u_ivs = _subtract_byte_intervals(coverage.intervals, seen.intervals) if seen.intervals else coverage.intervals
                u_scale = _subtract_byte_intervals(coverage.scale_intervals, seen.scale_intervals) if seen.scale_intervals else coverage.scale_intervals
                return SectorCoverage(intervals=u_ivs, scale_intervals=u_scale)
            return SectorCoverage() if seen == coverage else coverage

        def resident_coverage_for(
            self, pattern: MemoryAccessPattern, aligned: Slot[int] = EMPTY_SLOT, *, write_allocate: Slot[bool] = EMPTY_SLOT,
        ) -> SectorCoverage:
            base = super().resident_coverage_for(pattern, aligned, write_allocate=write_allocate)
            eff_aligned = aligned.value if aligned.present else pattern.runs.aligned_copy_bytes()
            reuse = self._key(pattern, eff_aligned)
            if reuse.present and pattern.direction == "read":
                key = reuse.value
                coverage, working_set = self._geometry(pattern, eff_aligned)
                unseen = self._unseen_coverage(pattern, key, coverage, working_set, self._preview_effective_l2(key))
                if not unseen.empty:
                    return unseen if base.empty else base.union(unseen)
            return base

        def _classify_access_with_overlap(
            self, pattern: MemoryAccessPattern, aligned_bytes: int, eff: int,
            coverage: SectorCoverage, working_set: int, entry: Slot[_ResidentL2Entry], *, write_allocate: bool = True,
        ) -> tuple[int, int, Slot[int]]:
            if pattern.direction == "read" and eff > 0 and (reuse := self._key(pattern, aligned_bytes)).present:
                key = reuse.value
                unseen = self._unseen_coverage(pattern, key, coverage, working_set, eff)
                if not unseen.empty:
                    if not entry.present and unseen == coverage:
                        frac = self._hit_fraction(working_set, eff, die=pattern.die)
                        hit = aligned_bytes if frac == 1.0 else round(aligned_bytes * frac)
                        return hit, aligned_bytes - hit, EMPTY_SLOT
                    merged = entry.value.coverage_snapshot().union(unseen) if entry.present else unseen
                    synth = _ResidentL2Entry(
                        key=key, working_set_bytes=working_set, version=pattern.version, dirty=False,
                        private_workspace=False, resident_coverage=merged, resident_bytes=merged.measure_bytes(),
                        cache_policy=pattern.cache_policy, resident_scale_intervals=merged.scale_intervals,
                    )
                    return super()._classify_access_with_overlap(
                        pattern, aligned_bytes, eff, coverage, working_set, Slot.of(synth), write_allocate=write_allocate,
                    )
            return super()._classify_access_with_overlap(
                pattern, aligned_bytes, eff, coverage, working_set, entry, write_allocate=write_allocate,
            )

        def _admit_access_with_prior(
            self, pattern: MemoryAccessPattern, aligned_bytes: int, *, footprint_only: bool = False,
        ) -> tuple[int, int, SectorCoverage]:
            reuse, coverage = self._key(pattern, aligned_bytes), SectorCoverage()
            if reuse.present and pattern.direction == "read":
                key = reuse.value
                coverage, working_set = self._geometry(pattern, aligned_bytes)
                eff = self.effective_l2_bytes(key.die)
                resident = self._existing(pattern, key, eff, preview=False)
                unseen = self._unseen_coverage(pattern, key, coverage, working_set, eff)
                if resident.present and not unseen.empty:
                    existing = resident.value
                    merged = existing.coverage_snapshot().union(unseen)
                    existing.resident_intervals_mut, existing.resident_coverage = EMPTY_SLOT, merged
                    existing.resident_bytes, existing.resident_scale_intervals = merged.measure_bytes(), merged.scale_intervals
                    existing.working_set_bytes = max(existing.working_set_bytes, working_set)
                    self._evict_over_capacity(key.die, protect_key=Slot.of(key))
            res = super()._admit_access_with_prior(pattern, aligned_bytes, footprint_only=footprint_only)
            if reuse.present and not coverage.empty:
                key = reuse.value
                prev = self._seen_by_key.get((key, pattern.version))
                self._seen_by_key[(key, pattern.version)] = coverage if prev is None else prev.union(coverage)
            return res

    view = _WarmEntryAdmissionView(
        dict(src._l2_capacity), memory_access=src._memory_access_default,
        memory_access_by_die=dict(src._memory_access_by_die), granule_bytes=Slot.of(src.granule_bytes), arch_id=src.arch_id,
    )
    view._knee_curves_by_die, view._granule_by_die = dict(src._knee_curves_by_die), dict(src._granule_by_die)
    view._knee_curve, view._seen_by_key = src._knee_curve, {}
    return view


def _is_local_program(program: Program | NativeProgram) -> TypeGuard[Program]:
    from mindie_agent.sim.prediction.program.stages import NativeProgram

    native_type: type[NativeProgram] = NativeProgram
    return not isinstance(program, native_type)


def _probe_warm_entry_duration(execution: OperatorProgramReplay, program: Program, input_ready_ms: float) -> float:
    """Measure first-touch-warm lower-bound duration on a fresh silent probe Engine."""
    cold_view = execution.engine.admission_memory_view.value
    if not isinstance(cold_view, AdmissionMemoryView):
        raise ModelingError("operator_warm_entry_requires_admission_view")
    warm_engine = execution._new_engine()
    try:
        warm_view = _make_warm_entry_view(cold_view)
        warm_engine.attach_admission_memory_view(warm_view)
        probe_clock = warm_engine
        if not _owns_warm_probe_clock(probe_clock):
            raise ModelingError("operator_warm_entry_requires_engine")
        orig_submit_bound = probe_clock.submit_bound_access

        def _silent_warm_bound_access(
            name: str, bound: BoundAccess, *, after: Sequence[Event] = (), release: float | None = None,
            owner: str = "", priority: int = 0, memory_state: AdmissionMemoryView | _AccessState | None = None,
            pattern: MemoryAccessPattern | Callable[[], MemoryAccessPattern] | None = None,
            on_delivery: _DeliveryObserver | None = None, on_writeback_service: _WritebackObserver | None = None,
        ) -> Event:
            del on_delivery, on_writeback_service
            return orig_submit_bound(
                name, bound, after=after, release=release, owner=owner, priority=priority,
                memory_state=(warm_view if memory_state is cold_view else memory_state),
                pattern=pattern, on_delivery=None, on_writeback_service=None,
            )

        probe_clock.submit_bound_access = _silent_warm_bound_access
        warm_ready = warm_engine.submit("operator_warm:input_ready", release=input_ready_ms)
        warm_complete = program.start(warm_engine, "operator_warm", warm_ready)
        warm_engine.advance(until=(warm_complete,))
        if warm_complete.time is None:
            raise TypeError("float() argument must be a string or a real number, not 'NoneType'")
        return float(warm_complete.time) - float(input_ready_ms)
    finally:
        if isinstance(warm_engine, _Closable):
            warm_engine.close()


def physical_signature_logical(node: LogicalOpNode) -> str:
    """Deterministic serialization of the canonical SSA physical key."""
    from mindie_agent.sim.prediction.program.physical_key import canonical_json
    return canonical_json(_node_physical_key_logical(node))


physical_signature = physical_signature_logical


def _transport_source_stage_logical(node: LogicalOpNode) -> int:
    return node.sharding.source_stage.value_or(node.stage)


def physical_id_logical(node: LogicalOpNode) -> str:
    return sha256(physical_signature_logical(node).encode("utf-8")).hexdigest()


physical_id = physical_id_logical


def _has_reverse_collective_logical(node: LogicalOpNode) -> bool:
    return node.sharding.reverse_of_collective.present


def _startup_waves_recipe_logical(node: LogicalOpNode, recipe: Recipe, runtime_mode: str) -> Recipe:
    from mindie_agent.sim.prediction.collectives.waves import (
        ALLTOALL_FAMILIES,
        NONLEGACY_STARTUP_MODES,
        RECIPE,
    )

    lowering = node.execution.lowering
    if (_is_source_bound_recipe(recipe) or _is_native_recipe(recipe) or _algorithm(recipe)
            or node.source_boundary or lowering.implementation.value_or("") or lowering.selection.present
            or _resolve_collective_family_logical(node) not in ALLTOALL_FAMILIES):
        return recipe
    mode = runtime_mode.strip().lower()
    return RECIPE if ("concurrent" if mode == "direct" else mode) in NONLEGACY_STARTUP_MODES else recipe


def requires_collective_cohort_logical(
    case: Case, node: LogicalOpNode, recipe: Recipe, *,
    topology: Topology | None = None, replica: int | None = None,
) -> bool:
    recipe = _startup_waves_recipe_logical(node, recipe, case.runtime.collective_startup_mode)
    if not _algorithm(recipe):
        return False
    topo = topology if topology is not None else Topology(case.machine, case.runtime.parallel)
    occurrence = node.execution.lowering.occurrence
    rep = replica if replica is not None else (occurrence.value.replica.value_or(0) if occurrence.present else 0)
    return len(collective_participant_replicas_logical(topo, node, rep)) > 1


requires_collective_cohort = requires_collective_cohort_logical


def _service_regime_row(context: RecipeContext, duration: float) -> dict[str, _MetadataValue]:
    """Selected response evidence, with response and executed duration distinct."""
    regime: Mapping[str, _MetadataValue] | None = context.service_regime
    joint: Mapping[str, _MetadataValue] | None = context.joint_native_service
    selected = regime or joint
    if not selected:
        return {}
    fields = ("rule_id", "continuity_group", "execution_mode", "response_basis",
              "coordinate_values", "response_duration_ms", "exterior_policy",
              "reference_program", "reference_primitive_ms")
    row: dict[str, _MetadataValue] = {key: selected[key] for key in fields if key in selected}
    row["executed_duration_ms"] = duration
    return row


def _cost_row_logical(
    execution: OperatorProgramReplay, node: LogicalOpNode, recipe: Recipe, context: RecipeContext, *,
    identity: str, count: int, duration: float, input_ready_ms: float,
    serviced: Mapping[str, float], early_service: dict[str, float],
) -> _OperatorCostRow:
    engine = execution.engine
    scope = lookup_or(context.service_identity, "replay_scope", "none")
    if not isinstance(scope, str):
        raise ModelingError("operator_replay_invalid_scope")
    diagnostic = execution.cost.lookup_diagnostic(node, scope)
    joint: Mapping[str, _MetadataValue] | None = context.joint_native_service
    live_tasks = engine.summary()["live_tasks"]
    if not isinstance(live_tasks, int):
        raise ModelingError("operator_replay_live_task_count_invalid")
    row: _OperatorCostRow = {
        "physical_id": identity,
        "operator": _operator_payload_dict(node),
        "occurrences": count,
        "program": ("JointNativeService" if joint is not None else type(recipe).__name__),
        "declared_service": dict(context.work),
        "service_delta": {
            k: lookup_or(serviced, k, 0.0) - lookup_or(context.work, k, 0.0)
            for k in serviced.keys() | context.work.keys()
            if lookup_or(serviced, k, 0.0) != lookup_or(context.work, k, 0.0)
        },
        "duration_ms": duration, "total_ms": duration * count,
        "input_ready_ms": input_ready_ms, "service_before_input": early_service,
        "serviced": {k: v for k, v in serviced.items() if v},
        "peak_buffers": engine.peak_allocated,
        "peak_buffers_per_unit": {f"{p}:unit{u}": v for (p, u), v in engine.peak_unit_allocated.items()},
        "remaining_buffers": dict(engine.allocated),
        "live_tasks": live_tasks, "basis": execution.cost.summary(),
    }
    if joint is not None:
        row["joint_native_service"] = dict(joint)
        row["analytical_reference_work"] = dict(context.native_work)
        row["work_basis"] = "native_joint_service; operator_work_is_unexecuted_analytical_reference"
    if service_regime := _service_regime_row(context, duration):
        row["service_regime"] = service_regime
    if diagnostic is not None and diagnostic["timing"] is not None:
        row["diagnostic_primitive"] = diagnostic["timing"].to_dict()
    return row



def _is_replay_list(value: _MetadataValue) -> TypeGuard[list[_MetadataValue]]:
    return isinstance(value, list)


@overload
def _remap_replica_refs(value: str, source: int, target: int) -> str: ...


@overload
def _remap_replica_refs(value: _MetadataValue, source: int, target: int) -> _MetadataValue: ...


def _remap_replica_refs(value: _MetadataValue, source: int, target: int) -> _MetadataValue:
    """Rename one replica's resource scope, recursively, without touching work."""
    if source == target:
        return value
    old, new = f"@r{source}:", f"@r{target}:"
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, Mapping):
        return {_remap_replica_refs(k, source, target): _remap_replica_refs(v, source, target) for k, v in value.items()}
    if _is_replay_list(value):
        return [_remap_replica_refs(item, source, target) for item in value]
    if isinstance(value, tuple):
        return tuple(_remap_replica_refs(item, source, target) for item in value)
    return value


_REPLICA_SCOPED_FIELDS: tuple[Literal[
    "declared_service", "serviced", "service_before_input", "service_delta",
    "peak_buffers", "remaining_buffers", "peak_buffers_per_unit",
], ...] = (
    "declared_service", "serviced", "service_before_input", "service_delta",
    "peak_buffers", "remaining_buffers", "peak_buffers_per_unit",
)


def _remap_replica_scopes(row: _OperatorCostRow, source: int, target: int) -> _OperatorCostRow:
    """Rename only resource-keyed row fields; operator metadata is current."""
    if source == target:
        return row
    old, new = f"@r{source}:", f"@r{target}:"
    for key in _REPLICA_SCOPED_FIELDS:
        if isinstance((value := row.get(key)), Mapping):
            row[key] = {str(name).replace(old, new): item for name, item in value.items()}
    if "communication" in row:
        row["communication"] = _remap_replica_refs(row["communication"], int(source), int(target))
    return row


def _cached_operator_row_logical(
    cached: _OperatorCostRow, node: LogicalOpNode, identity: str, replica: int, count: int,
) -> _OperatorCostRow:
    """Restore current declaration identity while preserving prepared work fields."""
    row = cached.copy()
    cached_op: _OperatorPayload | None = cached.get("operator")
    if isinstance(cached_op, Mapping):
        prepared_op = dict(cached_op)
        prepared_op.update({
            "op_id": node.op_id, "stage": node.stage, "layer": node.layer_idx,
            "stream": node.stream, "notes": [],
            "deps": [], "requests": [],
        })
        row["operator"] = prepared_op
    else:
        row["operator"] = _operator_payload_dict(node)
    row["physical_id"] = identity
    row = _remap_replica_scopes(row, 0, int(replica))
    basis: dict[str, _MetadataValue] | None = row.get("basis")
    old_id = str((cached_op or {}).get("op_id") or "")
    if (isinstance(basis, Mapping) and old_id and old_id != node.op_id
            and isinstance((occurrences := basis.get("operator_occurrences")), Mapping) and old_id in occurrences):
        occurrence_map: Mapping[str, _MetadataValue] = occurrences
        rebound_occurrences = dict(occurrence_map)
        rebound_occurrences[node.op_id] = rebound_occurrences.pop(old_id)
        basis = dict(basis)
        basis["operator_occurrences"] = rebound_occurrences
        row["basis"] = basis
    row["occurrences"], row["total_ms"] = int(count), float(cached["duration_ms"]) * int(count)
    if isinstance((cached_receipt := row.get("transport_obligations")), Mapping):
        old_rep, old_stage = _wire_int(cached_receipt.get("replica") or 0), _wire_int(cached_receipt.get("stage") or 0)
        src_stage = _transport_source_stage_logical(node)
        if old_id != node.op_id or old_rep != int(replica) or old_stage != src_stage:
            from mindie_agent.sim.prediction.collectives.protocol import (
                publish_evaluated_transport_receipt,
            )

            from ..collectives.directed_obligations import _transport_record

            rebound_src = {
                k: v for k, v in cached_receipt.items()
                if k not in _RECEIPT_REBIND_DROP_KEYS and not (k == "communicator_id" and str(v) == old_id)
            }
            family = _node_family_label(node)
            refreshed = _transport_record(publish_evaluated_transport_receipt(
                rebound_src, op_id=str(node.op_id), replica=int(replica), stage=src_stage, family=family,
            ))
            row["transport_obligations"], row["transport_bound_ms"] = refreshed, _receipt_bound_ms(refreshed["bound_ms"])
    return row


def _communication_description(accounting: CommunicationWork, recipe: Recipe) -> _MetadataValue:
    describe = recipe.accounting_description if isinstance(recipe, _CommunicationDescription) else None
    serialize: Callable[[], _MetadataValue] = accounting.to_dict
    return describe(accounting) if describe else serialize()


def _completion_time(event: Event) -> float:
    if event.time is None:
        raise ModelingError(f"operator_replay_completion_required:{event.name}")
    return event.time


def _wire_int(value: _TransportValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(
        f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'"
    )


def _receipt_bound_ms(bound: _TransportValue) -> float:
    if isinstance(bound, (int, float, str)):
        return float(bound)
    raise ModelingError("operator_replay_transport_bound_invalid")


def _build_operator_cost_report(
    case: Case, rows: list[_OperatorCostRow], *, transport_obs: dict[str, _TransportRecord],
) -> _OperatorCostReport:
    coverage = model_coverage(case.model)
    report: _OperatorCostReport = {
        "schema": "mindie-sim.operators/1",
        "model_coverage": coverage["model_coverage"],
        "unmodeled_features": coverage["unmodeled_features"],
        "degraded_submodules": coverage["degraded_submodules"],
        "prediction_scope": coverage["prediction_scope"],
        "boundary": "sum_of_isolated_device_programs",
        "operator_occurrences": sum(row["occurrences"] for row in rows),
        "operator_sum_ms": sum(row["total_ms"] for row in rows),
        "operators": rows,
    }
    if transport_obs:
        report["transport_obligations"] = transport_obs
    return report


def cohort_operator_costs_logical(
    case: Case, nodes: Mapping[int, LogicalOpNode], *, recipes: ExecutionProgramSelection,
    primitives: PrimitiveStore | None = None, replay_scope: str | Mapping[int, str] = "none",
    input_ready_ms: float = 0, evaluation: EvaluationContext | None = None,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
) -> _CohortCostReport:
    """Isolate one complete SSA transport cohort, attributing wire to source ranks.

    [Cohesive-Pipeline] Replay the cohort and reconcile each rank's attributed
    traffic with the shared engine's service before returning the receipts.
    """
    from mindie_agent.sim.prediction.evaluation import context_for
    ctx = context_for(case, evaluation, recipes, primitives)
    if stream_plans:
        from mindie_agent.sim.prediction.streams import validate_stream_plan_ranks
        stream_plans = validate_stream_plan_ranks(_stream_plan_sequence(stream_plans), {int(r) for r in nodes})
    cost: CostModel = ctx.cost
    execution = OperatorProgramReplay(
        case, cost, recipes=recipes, bindings=ctx.bindings, ledger=CostLedger(), evaluation=ctx,
        stream_plans=stream_plans,
    )
    try:
        execution._compact_step = execution.engine._compact_step = True
        replay, topology, engine = execution, execution.topology, execution.engine
        topo_iface: _ReplayTopology = topology
        participants: list[CollectiveParticipant] = []
        participant_bindings: list[tuple[LogicalOpNode, Recipe]] = []
        identities: dict[int, str] = {}
        replica_scopes: dict[int, str] = {}
        for replica, original in nodes.items():
            identities[replica] = physical_id_logical(original)
            prep_node, recipe = replay.prepare_logical(original, replica)
            scope = replay_scope[replica] if isinstance(replay_scope, Mapping) else replay_scope
            replica_scopes[replica] = scope
            context = replay._context_logical(prep_node, replica, scope, recipe=recipe)
            ready = engine.submit(f"r{replica}:input", release=input_ready_ms)
            participants.append(CollectiveParticipant(
                replica, ready, context, recipe, f"r{replica}:isolated", engine.future(f"r{replica}:complete"),
            ))
            participant_bindings.append((prep_node, recipe))
        rank_events = replay._start_joint_collective("isolated", participants)
        engine.advance(horizon=input_ready_ms)
        early_service = {k: v for k, v in engine.serviced.items() if v and "stream_quota@" not in k}
        engine.advance(until=tuple(item.completion for item in participants), first=False)
        from ..collectives.directed_obligations import _transport_record

        rows, attributed = list[_OperatorCostRow](), dict[str, float]()
        duration = max(_completion_time(item.completion) for item in participants) - input_ready_ms
        cohort_band_plan = None
        if participants:
            from mindie_agent.sim.prediction.collectives.ring_pairwise import (
                plan_options as collective_options,
            )

            first_node, first_recipe = participant_bindings[0]
            first_algo = _algorithm(first_recipe)
            if first_algo in {"ring", "pairwise"} and not collective_options(first_recipe, first_node):
                participants_vol = {item.replica: lookup_or(item.context.native_work, "link", 0.0) for item in participants}
                cohort_band_plan = topo_iface.band_collective_plan(first_node, participants_vol, algorithm=first_algo)
        cohort_ordered_groups = [list(group.ranks) for group in cohort_band_plan.groups] if cohort_band_plan is not None else None
        for item, (prep_node, item_recipe) in zip(participants, participant_bindings, strict=True):
            context = item.context
            transport = replay.transport_options_for_logical(prep_node, item.replica, lookup_or(replica_scopes, item.replica, "none"))
            accounting = topo_iface.accounting(
                prep_node, item.replica, volume=lookup_or(context.native_work, "link", 0.0),
                transport=transport, recipe=item_recipe, band_plan=cohort_band_plan,
            )
            joint_service: Mapping[str, _MetadataValue] | None = context.joint_native_service
            for resource, amount in accounting.wire_by_resource.items():
                attributed[resource] = lookup_or(attributed, resource, 0.0) + amount
            row_context = (
                replace(context, work=dict(accounting.wire_by_resource))
                if ((_algorithm(item_recipe) == "oneshot" or cohort_band_plan is not None) and joint_service is None)
                else context
            )
            row = _cost_row_logical(
                execution, prep_node, item_recipe, row_context, identity=identities[item.replica], count=1,
                duration=_completion_time(item.completion) - input_ready_ms, input_ready_ms=input_ready_ms,
                serviced=accounting.wire_by_resource, early_service=early_service,
            )
            row_receipt_fields: _TransportReceiptFields = {}
            if cohort_band_plan is not None:
                src_stage = _transport_source_stage_logical(prep_node)
                item_receipt = _transport_record(cohort_band_plan.evaluated_transport_receipt(
                    op_id=prep_node.op_id, replica=int(item.replica), stage=src_stage, family=_node_family_label(prep_node),
                    source_ranks=frozenset(int(rk) for rk in topology.ranks(item.replica, src_stage)),
                ))
                row_receipt_fields = {
                    "transport_obligations": item_receipt,
                    "transport_bound_ms": _receipt_bound_ms(item_receipt["bound_ms"]),
                    "evaluated_group_ranks": cohort_ordered_groups,
                }
            rows.append({
                "replica": item.replica, **row, "communication": _communication_description(accounting, item_recipe),
                "isolation_boundary": "complete_collective_cohort", "cohort_replicas": list(nodes),
                "cohort_duration_ms": duration, "service_attribution": "physical_source_ranks", **row_receipt_fields,
            })
        actual = {k: v for k, v in engine.serviced.items() if v and "stream_quota@" not in k}
        expected_service = dict(attributed)
        if cohort_band_plan is not None:
            for key, amount in _band_plan_aux_service(cohort_band_plan).items():
                expected_service[key] = lookup_or(expected_service, key, 0.0) + amount
        if any(not math.isclose(lookup_or(expected_service, k, 0.0), lookup_or(actual, k, 0.0), rel_tol=1e-12, abs_tol=1e-9)
               for k in expected_service.keys() | actual.keys()):
            raise ValueError("collective_cohort_source_wire_accounting_mismatch")
        result: _CohortCostReport = {
            "boundary": "complete_collective_cohort", "duration_ms": duration, "replicas": list(nodes),
            "rank_completion_ms": {str(rank): _completion_time(event) for rank, event in rank_events.items()},
            "serviced": actual, "operators": rows,
        }
        if cohort_band_plan is not None and participants:
            first_node, _ = participant_bindings[0]
            cohort_receipt = _transport_record(cohort_band_plan.evaluated_transport_receipt(
                op_id=str(first_node.op_id), replica=int(participants[0].replica),
                stage=_transport_source_stage_logical(first_node), family=_node_family_label(first_node),
            ))
            result["transport_obligations"], result["transport_bound_ms"] = cohort_receipt, _receipt_bound_ms(cohort_receipt["bound_ms"])
            result["evaluated_group_ranks"] = cohort_ordered_groups
        return result
    finally:
        if isinstance(execution.engine, _Closable):
            execution.engine.close()


cohort_operator_costs = cohort_operator_costs_logical


def _cohort_costs_logical(
    case: Case, graphs: Mapping[int, tuple[LogicalOpNode, ...]], recipes: ExecutionProgramSelection,
    primitives: PrimitiveStore | None, replay_scope: str | None, input_ready_ms: float,
    evaluation: EvaluationContext | None = None,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
    target_replicas: Sequence[int] | None = None,
) -> _OperatorCostReport:
    """Isolate joint SSA transports once, retaining each replica's local programs."""
    from mindie_agent.sim.prediction.execution.dispatch import cohorts

    target_set = frozenset(int(r) for r in target_replicas) if target_replicas is not None else None
    plans: tuple[StreamPlan, ...] = ()
    if stream_plans:
        from mindie_agent.sim.prediction.streams import validate_stream_plan_ranks
        plans = validate_stream_plan_ranks(_stream_plan_sequence(stream_plans), {int(r) for r in graphs})
    group_for = {rank: group for group in cohorts(case.runtime.parallel, case.machine) for rank in group}
    topology = Topology(case.machine, case.runtime.parallel)
    expanded = {rank: tuple(recipes.expand(items)) for rank, items in graphs.items()}
    expanded = bind_cohort_traffic_logical(case, expanded)
    scopes: dict[int, str] = {}
    joint_nodes: set[tuple[int, str]] = set()
    isolation: list[tuple[int, int, str, str]] = []
    joins: dict[tuple[tuple[int, ...], str], dict[int, LogicalOpNode]] = {}
    for rank, items in expanded.items():
        if rank not in group_for:
            raise ValueError("operator_replica_outside_declared_placement")
        scopes[rank] = _replay_scope_logical(items, replay_scope)
        for node in items:
            recipe = recipes.select(node)
            joint = requires_collective_cohort_logical(case, node, recipe, topology=topology, replica=rank)
            if ((joint or case.runtime.parallel.ep_spans_dp)
                    and node.sharding.group_axis.present and node.sharding.group_axis.value.value == "ep"):
                isolation.append((rank, node.stage, node.op_id, "complete_cohort" if joint else "per_replica"))
            if not joint:
                continue
            group = collective_participant_replicas_logical(topology, node, rank)
            if len(group) <= 1:
                group = group_for[rank]
            if set(group) - expanded.keys():
                raise ValueError("operator_collective_requires_complete_cohort")
            members = joins.setdefault((group, node.op_id), {})
            if rank in members:
                raise ValueError(f"operator_duplicate_collective:{node.op_id}")
            members[rank] = node
            joint_nodes.add((rank, node.op_id))

    rows: list[_OperatorCostRow] = []
    cache: dict[tuple[tuple[int, int, str], ...], _CohortCostReport] = {}
    for (group, identifier), members in joins.items():
        if set(members) != set(group):
            raise ValueError(f"operator_collective_participants_mismatch:{identifier}")
        if target_set is not None and not any(int(r) in target_set for r in group):
            continue
        key = tuple((rank, node.stage, physical_id_logical(node)) for rank, node in sorted(members.items()))
        if key not in cache:
            result = cohort_operator_costs_logical(
                case, dict(sorted(members.items())), recipes=recipes, primitives=primitives,
                replay_scope={rank: scopes[rank] for rank in members},
                input_ready_ms=input_ready_ms, evaluation=evaluation, stream_plans=plans,
            )
            result["id"], result["occurrences"] = f"cohort{len(cache)}", 0
            for row in result["operators"]:
                row["cohort_id"], row["occurrences"], row["total_ms"] = result["id"], 0, 0
                if target_set is None or ("replica" in row and int(row["replica"]) in target_set):
                    rows.append(row)
            cache[key] = result
        result = cache[key]
        result["occurrences"] += 1
        for row in result["operators"]:
            row["occurrences"] += 1
            row["total_ms"] += row["duration_ms"]

    for rank, items in expanded.items():
        if target_set is not None and int(rank) not in target_set:
            continue
        local = tuple(node for node in items if (rank, node.op_id) not in joint_nodes)
        rank_plans = tuple(p for p in plans if int(p.rank) == int(rank))
        local_result = operator_costs_logical(
            case, local, recipes=recipes, primitives=primitives, replay_scope=scopes[rank], input_ready_ms=input_ready_ms,
            replica=rank, evaluation=evaluation, stream_plans=rank_plans or None,
        )
        rows.extend({"replica": rank, **row} for row in local_result["operators"])
    isolation_modes = {item[-1] for item in isolation}
    cohort_transport_obs = {
        f"r{row['replica']}:{row['operator']['op_id']}": row["transport_obligations"]
        for row in rows if "transport_obligations" in row
    }
    report = _build_operator_cost_report(case, rows, transport_obs=cohort_transport_obs)
    report["replicas"] = list(graphs)
    report["cross_dp_transport_isolation"] = "mixed" if len(isolation_modes) > 1 else next(iter(isolation_modes), "per_replica")
    # Dispatch and combine can select different scopes. A summary label alone
    # cannot establish comparable isolation when only one call is replaced.
    isolation_order = sorted(isolation)
    report["transport_isolation_signature"] = sha256(json.dumps(isolation_order, separators=(",", ":")).encode()).hexdigest()
    if cache:
        summaries: list[_CohortCostSummary] = []
        for r in cache.values():
            summary: _CohortCostSummary = {
                "boundary": r["boundary"], "duration_ms": r["duration_ms"], "replicas": r["replicas"],
                "rank_completion_ms": r["rank_completion_ms"], "serviced": r["serviced"],
                "id": r["id"], "occurrences": r["occurrences"],
            }
            if "transport_obligations" in r:
                summary["transport_obligations"], summary["transport_bound_ms"] = r["transport_obligations"], r["transport_bound_ms"]
                summary["evaluated_group_ranks"] = r["evaluated_group_ranks"]
            summaries.append(summary)
        report["collective_cohorts"] = summaries
        report["sum_interpretation"] = "sum_of_replica_representative_completion_spans"
    return report


def _band_plan_aux_service(plan: BandCollectivePlan) -> dict[str, float]:
    """Derive SDMA-flow engine ms-service for a ``BandCollectivePlan``."""
    from ..collectives.ports import sdma_flow_resource_name
    from ..collectives.protocol import _effective_hop_flow_cap

    aux: dict[str, float] = {}
    for group in plan.groups:
        ns = str(group.lowered.namespace or "")
        for phase in group.lowered.phases:
            for transfer in phase.transfers:
                has_caps = any(hop.flow_cap_bytes_per_ms is not None for hop in transfer.hops)
                for hop in transfer.hops:
                    if (hop_cap := _effective_hop_flow_cap(transfer, hop, has_caps)) is not None:
                        sdma_ms = transfer.wire_bytes / hop_cap
                        stx = sdma_flow_resource_name(hop.source, "tx", namespace=ns)
                        srx = sdma_flow_resource_name(hop.destination, "rx", namespace=ns)
                        aux[stx], aux[srx] = lookup_or(aux, stx, 0.0) + sdma_ms, lookup_or(aux, srx, 0.0) + sdma_ms
    return aux


def _replay_scope_logical(nodes: Iterable[LogicalOpNode], declared: str | None) -> str:
    if declared is not None:
        return declared
    scopes = {
        scope.value
        for node in nodes
        if node.capture.present and (scope := node.capture.value.graph_replay_scope).present
    }
    if len(scopes) > 1:
        raise ValueError("operator_replay_scopes_differ")
    return next(iter(scopes), "none")


_replay_scope = _replay_scope_logical


def _collective_declaration_logical(node: LogicalOpNode) -> CollectiveExecutionDeclaration:
    transport = node.execution.transport
    return transport.value.collective.value_or(CollectiveExecutionDeclaration()) if transport.present else CollectiveExecutionDeclaration()


def _resolve_collective_family_logical(node: LogicalOpNode) -> str:
    """Resolve the SSA operator family and its native collective ABI."""
    collective = node.sharding.collective
    raw_family = (collective.value if collective.present else _node_family_label(node)).strip().lower()
    family = lookup_or(_COLLECTIVE_FAMILY_ALIASES, raw_family, raw_family)
    if node.execution.lowering.implementation.value_or("").strip().lower() in _ALLTOALLV_ABI_NAMES:
        return "alltoallv"
    protocol = _collective_declaration_logical(node).protocol
    return protocol.value.collective if protocol.present else family


def _explicit_communicator_ranks_logical(node: LogicalOpNode) -> tuple[int, ...] | None:
    """Extract the ordered group and reject conflicting typed declarations."""
    group = node.sharding.group_ranks
    explicit = _collective_declaration_logical(node).explicit_group_ranks.value_or(())
    if group and explicit and group != explicit:
        raise ModelingError(f"explicit_communicator_ranks_conflict:{group}!={explicit}")
    return group or explicit or None


def _has_collective_splits(declaration: CollectiveExecutionDeclaration) -> bool:
    protocol = declaration.protocol
    return declaration.send_split_sizes.present or (
        protocol.present and bool(protocol.value.payload_matrix_bytes)
    )


def _decode_alltoallv_splits_logical(
    node: LogicalOpNode, comm_size: int,
) -> tuple[PeerTrafficDeclaration, tuple[int, ...]]:
    """Separate local copies from the off-diagonal payload for one communicator."""
    if comm_size < 1:
        raise ModelingError(f"alltoallv_group_size_invalid:{comm_size}")
    decl = _collective_declaration_logical(node)
    protocol = decl.protocol
    if protocol.present and protocol.value.payload_matrix_bytes:
        matrix = protocol.value.payload_matrix_bytes
    else:
        splits = decl.send_split_sizes.value_or(())
        if not splits:
            raise ModelingError("alltoallv_split_sizes_required")
        if len(splits) != comm_size or any(type(count) is not int or count < 0 for count in splits):
            raise ModelingError(f"alltoallv_split_sizes_shape_invalid:{comm_size}")
        elem_bytes = decl.split_dtype_bytes.value_or(0)
        if not elem_bytes:
            precision = node.quant.payload_dtype if node.quant.payload_dtype.present else node.quant.input_dtype
            dtype = precision.value.value if precision.present else _node_primary_dtype(node)
            if not dtype:
                raise ModelingError("alltoallv_dtype_required")
            elem_bytes = int(dtype_bytes(dtype))
        if elem_bytes <= 0:
            raise ModelingError("alltoallv_split_dtype_bytes_invalid")
        matrix = (tuple(count * elem_bytes for count in splits),) * comm_size
    if len(matrix) != comm_size or any(len(row) != comm_size for row in matrix):
        raise ModelingError(f"alltoallv_split_sizes_shape_invalid:{comm_size}")
    if any(not math.isfinite(value) or value < 0 or value != int(value) for row in matrix for value in row):
        raise ModelingError("alltoallv_split_size_invalid")
    copies = tuple(int(row[index]) for index, row in enumerate(matrix))
    traffic = PeerTrafficDeclaration(
        rows=tuple(PeerTrafficRow(source, tuple(
            0.0 if source == destination else value for destination, value in enumerate(row)
        )) for source, row in enumerate(matrix)),
        model=Slot.of("matrix"),
    )
    return traffic, copies


_decode_alltoallv_splits = _decode_alltoallv_splits_logical


def _resolve_alltoallv_comm_size_logical(
    case: Case, node: LogicalOpNode, explicit_ranks: tuple[int, ...] | None,
) -> int:
    if explicit_ranks is not None:
        return len(explicit_ranks)
    sharding = node.sharding
    raw_size = sharding.comm_group_size.value_or(0)
    if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 1:
        return int(raw_size)
    axis_slot = sharding.group_axis if sharding.group_axis.present else sharding.comm_axis
    axis = (axis_slot.value.value if axis_slot.present else "").strip().lower()
    par = case.runtime.parallel
    return max(1, int(lookup_or({"ep": par.ep, "dp": par.dp, "cp": par.cp}, axis, par.tp)))


def _prepare_node_for_replay_logical(
    node: LogicalOpNode, *, case: Case, explicit_override: tuple[int, ...] | None = None,
    decode_alltoallv: bool = True,
) -> LogicalOpNode:
    """Canonicalize explicit communicator ranks and ``alltoallv`` split-decoded peer traffic."""
    sharding, memory = node.sharding, node.execution.memory
    family = _resolve_collective_family_logical(node)
    explicit_ranks = _explicit_communicator_ranks_logical(node)
    is_collective = (
        family in _COLLECTIVE_FAMILIES
        or sharding.group_axis.present or sharding.collective.present
        or _node_wire_bytes(node) > 0.0 or explicit_ranks is not None
    )
    if explicit_override is not None and is_collective:
        if explicit_ranks is not None and explicit_ranks != explicit_override:
            raise ModelingError(f"explicit_communicator_ranks_conflict:{explicit_ranks}!={explicit_override}")
        explicit_ranks = explicit_override
        sharding = replace(sharding, group_ranks=explicit_ranks, comm_group_size=Slot.of(len(explicit_ranks)))
    if family != "alltoallv":
        return node if sharding == node.sharding else replace(node, sharding=sharding)

    sharding = replace(sharding, collective=Slot.of("alltoallv"))
    if decode_alltoallv and not sharding.peer_traffic.present:
        comm_size = _resolve_alltoallv_comm_size_logical(case, node, explicit_ranks)
        peer, _ = _decode_alltoallv_splits_logical(node, comm_size)
        totals = tuple(sum(row.payload_bytes) for row in peer.rows)
        sharding = replace(sharding, peer_traffic=Slot.of(peer), wire_bytes=Slot.of(sum(totals) / comm_size))
        if memory.api_bytes_per_rank.present:
            memory = replace(memory, api_bytes_per_rank=Slot.of(max(totals)))
    return replace(node, semantic_kind="alltoallv", sharding=sharding, execution=replace(node.execution, memory=memory))


def _validate_explicit_communicator_ranks(ranks: tuple[int, ...], machine: Hardware) -> None:
    if len(set(ranks)) != len(ranks):
        raise ModelingError(f"explicit_communicator_duplicate_rank:{ranks}")
    valid_ranks = {int(die.rank) for die in machine.dies}
    if missing := tuple(rk for rk in ranks if rk not in valid_ranks):
        raise ModelingError(f"explicit_communicator_rank_out_of_range:{missing}:available={len(valid_ranks)}")


def _band_plan_ranks(plan: BandCollectivePlan) -> set[int]:
    ranks: set[int] = set()
    for group in plan.groups:
        ranks.update(int(rk) for rk in group.ranks)
        for phase in group.lowered.phases:
            for transfer in phase.transfers:
                ranks.update((int(transfer.source), int(transfer.destination)))
                for hop in transfer.hops:
                    ranks.update((int(hop.source), int(hop.destination)))
    return ranks


def _extend_engine_for_band_plan(execution: OperatorProgramReplay, plan: BandCollectivePlan) -> None:
    """Register any missing physical link and die-injection resources for ``plan``."""
    topology: _ReplayTopology = execution.topology
    if extra := tuple(r for r in topology.resources_for_ranks(_band_plan_ranks(plan)) if r.name not in execution.engine.resources):
        execution.engine.extend(extra)
    plan.register_die_injection_resources(execution.engine)


def _is_link_resource_key(name: str) -> bool:
    return any(name.startswith(p) or f":{p}" in name for p in ("link:", "ub_inj:", "sdma_flow:"))


def _build_explicit_band_plan_logical(
    execution: OperatorProgramReplay, node: LogicalOpNode, *, explicit_ranks: tuple[int, ...], link_volume: float,
) -> BandCollectivePlan | None:
    """Build a ``BandCollectivePlan`` on the exact requested ordered physical communicator."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        build_band_collective_plan,
        build_band_collective_plan_from_reshard,
    )
    from mindie_agent.sim.prediction.collectives.plans import bind_peer_traffic
    from mindie_agent.sim.prediction.collectives.protocol import (
        _candidate_bands,
        _infer_group_scope,
    )
    from mindie_agent.sim.schema.hardware_links import api_bytes_from_link_volume
    from mindie_agent.sim.schema.parallel import ReshardAction

    from ..sharding.ports_projection import _is_mesh_axis_name

    match _resolve_collective_family_logical(node):
        case "allreduce" | "reduce_scatter" | "allgather" | "alltoall" | "alltoallv" as norm_family:
            pass
        case _:
            return None
    sharding, declaration = node.sharding, _collective_declaration_logical(node)
    req_algo = declaration.protocol.value.algorithm if declaration.protocol.present else None
    exp_mode = next(iter(declaration.hccl_expansion_mode.entries), None)
    stack_id, local_copy = execution.case.runtime.stack_impl, node.execution.memory.local_copy_bytes
    local_copies: Slot[tuple[int, ...]] = EMPTY_SLOT
    if sharding.peer_traffic.present:
        peer = bind_peer_traffic(sharding.peer_traffic.value, len(explicit_ranks))
    elif norm_family == "alltoallv":
        matrix, copied = _decode_alltoallv_splits_logical(node, len(explicit_ranks))
        peer, local_copies = bind_peer_traffic(matrix, len(explicit_ranks)), Slot.of(copied)
    else:
        peer = None
    if norm_family == "alltoallv" and _has_collective_splits(declaration):
        _, copied = _decode_alltoallv_splits_logical(node, len(explicit_ranks))
        local_copies = Slot.of(copied)
    volume_by_rank = (
        {rk: float(sum(peer.payload(src_i, dst_i) for dst_i in range(len(explicit_ranks)))) for src_i, rk in enumerate(explicit_ranks)}
        if (norm_family == "alltoallv" and peer is not None) else {rk: float(link_volume) for rk in explicit_ranks}
    )
    topology = execution.topology
    has_bands = bool(_candidate_bands(explicit_ranks, topology, _infer_group_scope(explicit_ranks, topology), rail_id=None))
    axis_field = sharding.group_axis if sharding.group_axis.present else sharding.comm_axis
    axis = axis_field.value.value if axis_field.present else "tp"
    api_slot, node_dtype = node.execution.memory.api_bytes_per_rank, (_node_primary_dtype(node) or None)
    if has_bands or exp_mode:
        comm = sharding.collective_id
        return build_band_collective_plan(
            topology, norm_family, (explicit_ranks,), volume_by_rank, peer=peer, stack=stack_id,
            expansion_mode=exp_mode, dtype=node_dtype, rail_id=None, collective_algorithm=req_algo,
            group_axis=axis, communicator_id=comm.value.value if comm.present else "",
            api_override=api_slot, local_copy_bytes=local_copy, local_copy_by_rank=local_copies,
        )
    api_bytes = api_bytes_from_link_volume(norm_family, len(explicit_ranks), link_volume, api_slot)
    peer_matrix: tuple[tuple[int, ...], ...] = (
        tuple(tuple(int(round(peer.payload(r_i, c_i))) for c_i in range(len(explicit_ranks))) for r_i in range(len(explicit_ranks)))
        if peer is not None else ()
    )
    action_axis: MeshAxisName = axis if _is_mesh_axis_name(axis) else "custom_subgroup"
    action = ReshardAction(
        norm_family, action_axis, len(explicit_ranks), int(round(link_volume)),
        link_volume > 0.0 or bool(peer_matrix), reason="explicit_communicator", op_id=node.op_id,
        group_ranks=explicit_ranks, packed_bytes=Slot.of(int(round(api_bytes))) if api_bytes > 0.0 else EMPTY_SLOT,
        peer_matrix_bytes=peer_matrix, transport_rail_id=EMPTY_SLOT,
    )
    return build_band_collective_plan_from_reshard(
        topology, action, replica=0, stage=_transport_source_stage_logical(node),
        stack=stack_id, dtype=node_dtype, collective_algorithm=req_algo,
    )


def _rebind_explicit_communicator_logical(
    execution: OperatorProgramReplay, node: LogicalOpNode, recipe: Recipe, context: RecipeContext,
    *, explicit_ranks: tuple[int, ...] | None,
) -> tuple[RecipeContext, BandCollectivePlan | DirectMeshPlan | None]:
    """Bind ``context`` and ``execution.engine`` to the exact requested physical communicator."""
    from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan

    cp_binding = context.collective_plan
    cp_plan = cp_binding.plan if isinstance(cp_binding, _CollectivePlanBinding) else None
    joint_service: Mapping[str, _MetadataValue] | None = context.joint_native_service
    norm_family = _resolve_collective_family_logical(node)
    if (
        explicit_ranks is None or len(explicit_ranks) < 2
        or (not context.native_work.get("link") and norm_family != "alltoallv")
        or joint_service is not None or _algorithm(recipe) is not None
    ):
        return context, cp_plan
    protocol = _collective_declaration_logical(node).protocol
    req_algo = protocol.value.algorithm if protocol.present else ""
    if isinstance(cp_plan, BandCollectivePlan):
        plan_groups = tuple(group.ranks for group in cp_plan.groups)
        plan_algo = str(cp_plan.groups[0].lowered.band.algorithm).strip().lower() if cp_plan.groups else ""
        account_plan: Callable[[], CommunicationWork] = cp_plan.accounting
        if (
            plan_groups == (explicit_ranks,) and cp_plan.family == norm_family
            and (not req_algo or plan_algo == req_algo)
            and set(account_plan().wire_by_resource).issubset(execution.engine.resources)
        ):
            return context, cp_plan
    explicit_plan = _build_explicit_band_plan_logical(
        execution, node, explicit_ranks=explicit_ranks, link_volume=float(lookup_or(context.native_work, "link", 0.0)),
    )
    if explicit_plan is None:
        return context, cp_plan
    _extend_engine_for_band_plan(execution, explicit_plan)
    old_link_keys = set(cp_plan.accounting().wire_by_resource) if cp_plan is not None else set()
    old_link_keys.update(k for k in context.work if _is_link_resource_key(str(k)))
    explicit_acc = explicit_plan.accounting()
    new_work = {**{k: v for k, v in context.work.items() if k not in old_link_keys}, **explicit_acc.wire_by_resource}
    new_frames = {**{k: v for k, v in dict(context.transaction_frames).items() if k not in old_link_keys}, **explicit_acc.transaction_frames}
    return replace(
        context, work=new_work, setup_ms=float(explicit_acc.setup_ms),
        transaction_frames=new_frames, collective_plan=_CollectivePlanBinding("ring", plan=explicit_plan),
    ), explicit_plan


def _publish_row_transport_receipt_logical(
    execution: OperatorProgramReplay, node: LogicalOpNode, *, replica: int,
    cp_plan: BandCollectivePlan | DirectMeshPlan | None,
) -> tuple[_TransportRecord | None, list[list[int]] | None]:
    """Publish the single canonical evaluated transport receipt for one isolated SSA row."""
    from ..collectives.band_plan import BandCollectivePlan
    from ..collectives.directed_obligations import resolve_directed_transport_obligation_logical

    entry = resolve_directed_transport_obligation_logical(
        node, topology=execution.topology, replica=replica,
        bound_plan=cp_plan if isinstance(cp_plan, BandCollectivePlan) else None,
    )
    if entry is None:
        return None, None
    receipt, plan = entry["receipt"], entry["plan"]
    if receipt is None or plan is None:
        raise ModelingError("operator_replay_transport_receipt_incomplete")
    return dict(receipt), [list(group.ranks) for group in plan.groups]


def _evaluate_isolated_group_logical(
    execution: OperatorProgramReplay, node: LogicalOpNode, *, replica: int, replay_scope: str,
    input_ready_ms: float, identity: str, count: int, compute_warm: bool = False,
) -> _OperatorCostRow:
    from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
    from mindie_agent.sim.prediction.program.stages import NativeProgram

    native_type: type[NativeProgram] = NativeProgram
    replay, topology = execution, execution.topology
    topo_iface: _ReplayTopology = topology
    prep_node, recipe = replay.prepare_logical(node, replica)
    if requires_collective_cohort_logical(execution.case, prep_node, recipe, topology=topology, replica=replica):
        raise ValueError("operator_collective_requires_complete_cohort:use_graph_costs")
    explicit_ranks = _explicit_communicator_ranks_logical(prep_node)
    if explicit_ranks is not None:
        _validate_explicit_communicator_ranks(explicit_ranks, execution.case.machine)
    eval_node = (
        replace(prep_node, sharding=replace(prep_node.sharding, group_ranks=explicit_ranks))
        if explicit_ranks is not None and not prep_node.sharding.group_ranks else prep_node
    )
    if (
        explicit_ranks is not None and _resolve_collective_family_logical(prep_node) == "alltoallv"
        and prep_node.sharding.peer_traffic.present
    ):
        from mindie_agent.sim.prediction.collectives.plans import bind_peer_traffic

        peer = bind_peer_traffic(prep_node.sharding.peer_traffic.value, len(explicit_ranks))
        all_vols = [
            float(sum(peer.payload(src_i, dst_i) for dst_i in range(len(explicit_ranks))))
            for src_i in range(len(explicit_ranks))
        ]
        if len(set(all_vols)) == 1:
            eval_node = replace(eval_node, sharding=replace(eval_node.sharding, wire_bytes=Slot.of(all_vols[0])))
        elif len(set(all_vols)) > 1:
            eval_node = replace(
                eval_node, semantic_kind="alltoall",
                sharding=replace(eval_node.sharding, collective=Slot.of("alltoall"), wire_bytes=Slot.of(max(all_vols)), peer_traffic=EMPTY_SLOT),
            )
    context = replay._context_logical(eval_node, replica, replay_scope, recipe=recipe)
    context, cp_plan = _rebind_explicit_communicator_logical(
        execution, prep_node, recipe, context, explicit_ranks=explicit_ranks,
    )
    engine = execution.engine
    l2_view = engine.admission_memory_view.value if engine.admission_memory_view.present else None
    l2_fp_fn = l2_view.residency_fingerprint if l2_view is not None else None
    l2_before = str(l2_fp_fn()) if callable(l2_fp_fn) else ""
    ready = engine.submit("input_ready", release=input_ready_ms)
    program = replay.lower_program(context, recipe)
    cp_binding = context.collective_plan
    joint_service: Mapping[str, _MetadataValue] | None = context.joint_native_service
    band_plan = cp_plan if isinstance(cp_plan, BandCollectivePlan) else None
    if (band_plan is not None and _algorithm(recipe) is None
            and (not isinstance(cp_binding, _CollectivePlanBinding) or cp_binding.algorithm != "direct_mesh")
            and joint_service is None and _is_local_program(program)):
        program = band_plan.lower_with_local_work(context, program)
    program = replay._apply_stream_owners_program(context, program)
    if isinstance(program, native_type):
        rank_index = replay.participant_rank_index(replica, prep_node.stage)
        complete = replay.start_native_participant_with_handles(
            program, "operator", ready, rank_index=rank_index,
            resource_names=replay.native_resource_names(context, program, rank=rank_index, replica=replica),
            transport=replay.native_transport_logical(prep_node, replica),
        )[0]
    else:
        complete = program.start(engine, "operator", ready)
    engine.advance(horizon=input_ready_ms)
    early_service = {k: v for k, v in engine.serviced.items() if v and "stream_quota@" not in k}
    engine.advance(until=(complete,))
    complete_time = complete.time
    if complete_time is None:
        raise TypeError(f"unsupported operand type(s) for -: 'NoneType' and '{type(input_ready_ms).__name__}'")
    duration = complete_time - input_ready_ms
    hw_serviced = {k: v for k, v in engine.serviced.items() if "stream_quota@" not in k}
    l2_after = str(l2_fp_fn()) if callable(l2_fp_fn) else ""
    has_band_plan = (
        band_plan is not None and joint_service is None and not isinstance(program, native_type)
        and (bool(context.native_work.get("link")) or band_plan.family == "alltoallv")
    )
    if has_band_plan and band_plan is not None:
        comm_accounting: CommunicationWork | None = band_plan.accounting()
    elif context.native_work.get("link"):
        comm_accounting = topo_iface.accounting(
            prep_node, replica, volume=context.native_work["link"],
            transport=replay.transport_options_for_logical(prep_node, replica, replay_scope), recipe=recipe,
        )
    else:
        comm_accounting = None
    row_context = (
        replace(context, work=dict(comm_accounting.wire_by_resource))
        if (comm_accounting is not None and _algorithm(recipe) == "oneshot" and joint_service is None)
        else context
    )
    receipt, ordered_groups = _publish_row_transport_receipt_logical(
        execution, prep_node, replica=replica, cp_plan=cp_plan if has_band_plan else None,
    )
    row = _cost_row_logical(
        execution, prep_node, recipe, row_context, identity=identity, count=count, duration=duration,
        input_ready_ms=input_ready_ms, serviced=hw_serviced, early_service=early_service,
    )
    if comm_accounting is not None:
        row["communication"] = _communication_description(comm_accounting, recipe)
    if receipt is not None:
        row["transport_obligations"] = receipt
        row["transport_bound_ms"] = _receipt_bound_ms(receipt["bound_ms"])
        if ordered_groups:
            row["evaluated_group_ranks"] = ordered_groups
    declaration = _collective_declaration_logical(prep_node)
    if _resolve_collective_family_logical(prep_node) == "alltoallv" and _has_collective_splits(declaration):
        size = _resolve_alltoallv_comm_size_logical(execution.case, prep_node, explicit_ranks)
        _, copies = _decode_alltoallv_splits_logical(prep_node, size)
        row["local_copy_bytes"] = list(copies)
    if compute_warm and l2_after != l2_before and _is_local_program(program) and isinstance(l2_view, AdmissionMemoryView):
        warm_duration = _probe_warm_entry_duration(execution, program, input_ready_ms)
        if warm_duration + _WARM_DURATION_EPS_MS < duration:
            row["warm_duration_ms"] = warm_duration
    return row


def _prepare_replay_batch_logical(
    nodes: Sequence[LogicalOpNode], *, case: Case, recipes: ExecutionProgramSelection,
    explicit_override: tuple[int, ...] | None,
) -> tuple[LogicalOpNode, ...]:
    from mindie_agent.sim.prediction.network.unmodeled_gate import assert_timing_supported

    def _lift_step(items: Sequence[LogicalOpNode], *, decode_a2av: Callable[[LogicalOpNode], bool]) -> tuple[LogicalOpNode, ...]:
        return tuple(
            _prepare_node_for_replay_logical(item, case=case, explicit_override=explicit_override, decode_alltoallv=decode_a2av(item))
            for item in items
        )

    pre = _lift_step(nodes, decode_a2av=lambda n: not _has_reverse_collective_logical(n))
    prepared = _lift_step(recipes.expand(pre), decode_a2av=lambda n: not _has_reverse_collective_logical(n))
    # Refuse to fabricate an isolated operator duration for a core hole.
    assert_timing_supported(case, prepared, entry="operator_costs")
    return prepared


def operator_costs_logical(
    case: Case | Mapping[str, _CaseValue],
    nodes: Sequence[LogicalOpNode] | Mapping[int, Sequence[LogicalOpNode]], *,
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
    primitives: PrimitiveStore | None = None, replay_scope: str | None = None,
    input_ready_ms: float = 0, replica: int = 0, evaluation: EvaluationContext | None = None,
    stream_plans: Mapping[int, StreamPlan] | Sequence[StreamPlan] | None = None,
    _compute_warm: bool = False, target_replicas: Sequence[int] | None = None,
    explicit_group_ranks: Sequence[int] | None = None,
) -> _OperatorCostReport:
    """[Cohesive-Pipeline] Price local SSA operators or complete replica->operators cohort mappings."""
    if input_ready_ms < 0 or not math.isfinite(input_ready_ms):
        raise ValueError("operator_input_ready_time_must_be_finite_and_nonnegative")
    from mindie_agent.sim.prediction.evaluation import context_for

    parsed_case = parse_case(case)
    if isinstance(nodes, LogicalTargetGraphSet):
        parsed_case = consume_target_declaration(parsed_case, nodes)
    explicit_override = tuple(explicit_group_ranks) if explicit_group_ranks else None
    if explicit_override is not None and any(type(rank) is not int for rank in explicit_override):
        raise ModelingError("explicit_group_ranks_rank_invalid")
    if explicit_override is not None:
        _validate_explicit_communicator_ranks(explicit_override, parsed_case.machine)
    ctx = context_for(parsed_case, evaluation, recipes, primitives)
    selection = ctx.bindings.recipes
    if selection is None:
        raise ModelingError("operator_replay_requires_program_selection")
    if isinstance(nodes, Mapping):
        norm_nodes = {
            rep_id: _prepare_replay_batch_logical(
                tuple(items), case=parsed_case, recipes=selection, explicit_override=explicit_override,
            )
            for rep_id, items in nodes.items()
        }
        result = _cohort_costs_logical(
            parsed_case, norm_nodes, selection, primitives, replay_scope, input_ready_ms,
            evaluation=ctx, stream_plans=stream_plans, target_replicas=target_replicas,
        )
        _add_unavailable_breakdown(result)
        return result

    prepared_nodes = _prepare_replay_batch_logical(
        tuple(nodes), case=parsed_case, recipes=selection, explicit_override=explicit_override,
    )
    unbound_inverse = any(_has_reverse_collective_logical(n) and not n.sharding.peer_traffic.present for n in prepared_nodes)
    if unbound_inverse and parsed_case.runtime.parallel.ep_spans_dp:
        raise ValueError("inverse_traffic_requires_complete_dispatch_cohort:pass_replica_mapping")
    if unbound_inverse:
        bound_nodes = bind_cohort_traffic_logical(parsed_case, {replica: prepared_nodes})[replica]
        prepared_nodes = tuple(
            _prepare_node_for_replay_logical(item, case=parsed_case, explicit_override=explicit_override, decode_alltoallv=True)
            for item in bound_nodes
        )
    eff_scope = _replay_scope_logical(prepared_nodes, replay_scope)
    groups: dict[tuple[int, str, str], tuple[LogicalOpNode, int]] = {}
    for node in prepared_nodes:
        if _node_family_label(node) == "barrier":
            continue
        stream_key = (node.stream or "main") if stream_plans else ""
        key = node.stage, physical_signature_logical(node), stream_key
        first, count = lookup_or(groups, key, (node, 0))
        groups[key] = (first, count + 1)
    rows: list[_OperatorCostRow] = []
    isolated_cache = ctx.isolated_results
    cost: CostModel = ctx.cost
    execution: OperatorProgramReplay | None = None
    stream_owners_lookup: dict[tuple[int, int, str], StreamOwners] = {}
    if stream_plans:
        from mindie_agent.sim.prediction.streams import (
            bind_stream_owners,
            validate_stream_plan_ranks,
        )
        stream_plans = validate_stream_plan_ranks(_stream_plan_sequence(stream_plans), {int(replica)})
        for plan in stream_plans:
            for profile in ctx.bindings.stage_profiles:
                if profile.replica == int(replica):
                    if profile.datapath is None:
                        raise ModelingError("operator_replay_stream_datapath_required")
                    for sid, owners in bind_stream_owners(plan, profile.datapath).items():
                        stream_owners_lookup[(int(replica), profile.stage, sid)] = owners
    try:
        for node, count in groups.values():
            signature, identity = physical_signature_logical(node), physical_id_logical(node)
            profile_key: tuple[Hashable, ...] = ctx.bindings.profile_key(replica, node.stage)
            op_owners = stream_owners_lookup.get((int(replica), int(node.stage), node.stream or "main"))
            explicit_ranks = _explicit_communicator_ranks_logical(node)
            link_scope = (
                (int(replica), explicit_ranks)
                if (_node_wire_bytes(node) > 0.0 or node.sharding.group_axis.present or explicit_ranks is not None) else ()
            )
            cache_key = (
                profile_key, int(node.stage), signature, eff_scope,
                float(input_ready_ms), op_owners, link_scope, bool(_compute_warm),
            )
            if isolated_cache is not None:
                get_result: Callable[
                    [Hashable], _OperatorCostRow | tuple[_OperatorCostRow, _PreparedMetaDiff | None] | None
                ] = isolated_cache.get
                if (entry := get_result(cache_key)) is not None:
                    cached_row = entry[0] if isinstance(entry, tuple) else entry
                    rows.append(_cached_operator_row_logical(cached_row, node, identity, replica, count))
                    continue
            if execution is None:
                execution = OperatorProgramReplay(
                    parsed_case, cost, recipes=selection, bindings=ctx.bindings, ledger=CostLedger(),
                    isolated_replica=int(replica), evaluation=ctx, stream_plans=stream_plans,
                )
                execution._compact_step = True
            else:
                execution.reset_engine()
            execution.engine._compact_step = True
            row = _evaluate_isolated_group_logical(
                execution, node, replica=replica, replay_scope=eff_scope, input_ready_ms=input_ready_ms,
                identity=identity, count=count, compute_warm=bool(_compute_warm),
            )
            rows.append(row)
            if isolated_cache is not None:
                put_result: Callable[[Hashable, _OperatorCostRow], _MetadataValue] = isolated_cache.put
                put_result(cache_key, _remap_replica_scopes(row.copy(), int(replica), 0))
    finally:
        if execution is not None and isinstance(execution.engine, _Closable):
            execution.engine.close()
    transport_obs = {str(row["operator"]["op_id"]): row["transport_obligations"] for row in rows if "transport_obligations" in row}
    report = _build_operator_cost_report(parsed_case, rows, transport_obs=transport_obs)
    _add_unavailable_breakdown(report)
    return report


operator_costs = operator_costs_logical


def _add_unavailable_breakdown(report: _OperatorCostReport) -> None:
    from mindie_agent.sim.prediction.runtime.exposed_clocks import unavailable_breakdown

    values = unavailable_breakdown("operator_only", boundary="operator_sum")
    report["exposed_breakdown_ms"] = plain_json_value(values["exposed_breakdown_ms"])
    report["exposed_breakdown_pct"] = plain_json_value(values["exposed_breakdown_pct"])
    report["exposed_breakdown_basis"] = plain_json_value(values["exposed_breakdown_basis"])
