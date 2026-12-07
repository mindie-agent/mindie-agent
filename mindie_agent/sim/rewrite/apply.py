# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Transactional interpretation of declarative graph edits.

[Role] Bind a rewrite plan to its frozen scenario and transform rank-local DAGs.
[Invariants] Edits run in stable dependency order. Failed edits publish no graph.
  Rewrite annotations are flat and graph handles are kept outside operator metadata.
[Timeouts & Locks] Per-call scratch state, with no shared mutation or locks.
[Side-Effect Policy] Read-only lowering and immutable replacement records.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from copy import copy
from dataclasses import asdict, dataclass, replace
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush
from math import isfinite
from types import EllipsisType, SimpleNamespace
from typing import Literal, Protocol, TypeVar

from mindie_agent.core.memo_scope import ScopedMemo, memoized_operation
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, domain_id_text
from mindie_agent.sim.ir.domain_types import DTypeFlops, KernelId, dtype_flop_entries
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    RewriteExecutionDeclaration,
    TilePipelineDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.runtime.tile_solver import (
    AIC_POOLS,
    AIV_POOLS,
    ALGORITHM_LADDER_RANK,
    DEFAULT_INST_BLOCK_DIM,
    DEFAULT_POOL_GRANULE_BYTES,
    AlgorithmKind,
    LiveBufferSpec,
    OwnerPoolPeak,
    TileCandidate,
    TileInfeasibleError,
    TilePipelineSpec,
    TileShape,
    TileSolution,
    _pool_peak_bytes,
    solve,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import (
    DatapathCapabilitySpec,
    datapath_for_die,
    ub_peer_edges_for_rank,
)
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import (
    OpSpec,
    control_dependency_names,
    declared_control_order,
    full_operand_ports,
    input_port_entries,
    replace_input_ports,
)
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM, StreamLane, StreamPlan
from mindie_agent.sim.schema.scenario import ScenarioContract
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.step import LoweringRequest, PrimitiveTableLike, RankOps, StepRequest
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.templates.contracts import BilinearContractionSpec

from .raw_eager import raw_eager_case
from .schema import (
    CollectiveTransform,
    Edit,
    FuseRegion,
    FusionTier,
    HoistOrDeduplicate,
    OpRef,
    PipelineTiles,
    PortRef,
    QuantizeContract,
    RewritePlan,
    SelectTemplate,
    StreamSchedule,
    TemplateParameter,
    TemplateTier,
    VariantRef,
    WeightPrefetch,
    _edit_dependencies,
    _edit_transactions,
    _json_digest,
    _validate_port_ref,
    plan_sha256,
)
from .schema import (
    _digest_default as _schema_digest_default,
)
from .schema import (
    _references as _schema_references,
)
from .step_compiler import PreparedStep, StepCompiler, _PrimitiveTrainingStore
from .step_compiler import compile_step as _compile_step

_Collected = TypeVar("_Collected")
_Key = TypeVar("_Key")
_PortKey = tuple[str, str, int]
_PortNames = dict[_PortKey, str]
_EditOutcome = tuple[tuple[str, ...], tuple[str, ...]]
_Deps = dict[str, frozenset[str]]
_Users = dict[str, tuple[str, ...]]
_Positions = dict[str, int]
_SiblingKey = tuple[
    tuple[tuple[str, str, int], ...], int, int, str, int | None, str, str,
    tuple[str, str], tuple[str, str, str, str], str,
]


class _CanonicalPrimitiveTable(PrimitiveTableLike, Protocol):
    @property
    def canonical_envelope_sha256(self) -> Callable[[], str] | str | None: ...


_PrimitiveTableInput = _CanonicalPrimitiveTable | Literal[False] | None


class _StepCompile(Protocol):
    def __call__(
        self, case: Case, request: LoweringRequest, *, spine: StepCompiler | None = None,
    ) -> PreparedStep: ...


compile_step: _StepCompile = _compile_step
_step_request_dict: Callable[[StepRequest], dict[str, JsonValue]] = asdict


def _unique_keys(values: Iterable[_Key]) -> dict[_Key, None]:
    return {key: None for key in values}


apply_incoming_controls = CanonicalOriginSpine.apply_incoming_controls
rewritten_control_metadata = CanonicalOriginSpine.rewritten_control_metadata
bind_stream_owners = CanonicalOriginSpine.bind_stream_owners
lower_stream_edges = CanonicalOriginSpine.lower_stream_edges

_LOGGER = logging.getLogger(__name__)

DEFAULT_STACK_ID = ""
DISABLED_PRIMITIVE_TABLE_TOKEN = "__primitive_table_disabled__"
_EMPTY_BACKING = MatrixBackingDeclaration()
_EMPTY_MATRIX = MatrixExecutionDeclaration()
_EMPTY_OPERANDS = OperandExecutionDeclaration()
_EMPTY_REWRITE = RewriteExecutionDeclaration()
_EMPTY_TRANSPORT = TransportExecutionDeclaration()
_EMPTY_COLLECTIVE = CollectiveExecutionDeclaration()
_SIMT_BACKENDS = frozenset({"tilelang_simt", "tla_simt"})
_FP32_UPCAST_BYTES = 4
_POINTWISE_TILE_ELEMS = 128
_BLOCK_QUANT_TILE_ELEMS = 256
_L1_TILE_K_ELEMS = 64
_L0C_TILE_ELEMS = 128
_GEMM_SHAPE_RANK = 3
_ROW_REDUCTION_FAMILIES = frozenset({
    "rmsnorm", "layernorm", "add_rmsnorm", "add_rmsnorm_quant", "rmsnorm_quant",
    "softmax", "quantize", "dequant_swiglu_quant", "swiglu_quantize", "situ_quantize",
    "norm_gate", "reducemean", "attention_residual", "mhc", "l2norm",
})
_DBO_FAMILIES = frozenset({
    "grouped_moe", "grouped_gemm", "moe_gemm", "routed_moe",
    "mc2", "mc2_protocol", "moe", "alltoall", "dispatch", "combine",
})
_COLLECTIVE_FAMILIES = _DBO_FAMILIES | {
    "collective", "allreduce", "all_reduce", "allgather", "all_gather",
    "reduce_scatter", "alltoallv", "p2p", "send", "recv",
}
_HOST_SYNC_FAMILIES = frozenset({"eager_split_barrier", "d2h_sync", "host_d2h_sync"})
_NON_DATA_PRODUCER_FAMILIES = _HOST_SYNC_FAMILIES | frozenset({
    "barrier", "event", "sync", "control", "acceptance",
})
_NON_ACTIVATION_ROLES = frozenset({"weight", "control", "barrier", "event"})
_GROUPED_MATMUL_FAMILIES = frozenset({"grouped_gemm", "grouped_matmul", "grouped_moe", "moe_gemm", "routed_moe"})

@dataclass(frozen=True, slots=True)
class ResolvedScenario:
    case: Case
    step: StepRequest
    stack_id: str
    base_graph_sha256: str
    framing_sha256: str
    scenario_sha256: str
    atomic_step: PreparedStep
    mainline_step: PreparedStep
    atomic_ops: tuple[RankOps, ...]
    datapath: DatapathCapabilitySpec
    scenario_contract: ScenarioContract
    runtime_quant_plan: RuntimeQuantPlan
    stream_plans: tuple[StreamPlan, ...] = ()
    die_placements: tuple[tuple[int, tuple[int, int]], ...] = ()
    bilinear_contractions: tuple[BilinearContractionSpec, ...] = ()
    primitive_table: _PrimitiveTableInput = None
    semantic_regions: tuple[SemanticRegion, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_contract, ScenarioContract):
            raise ModelingError("resolved_scenario_missing_scenario_contract")
        if not isinstance(self.runtime_quant_plan, RuntimeQuantPlan):
            raise ModelingError("resolved_scenario_missing_runtime_quant_plan")
@dataclass(frozen=True, slots=True)
class EditReceipt:
    edit_id: str
    opcode: str
    status: Literal["applied", "noop", "rejected"]
    affected_ops: tuple[str, ...]
    detail: str = ""
@dataclass(frozen=True, slots=True)
class PrefetchLease:
    edit_id: str
    target_op: str
    port_name: str
    window_anchor_op: str
    pool: Literal["l1"]
    max_bytes: int
    replica: int = 0
    physical_units: int = 0
    physical_unit_ids: tuple[int, ...] = ()
@dataclass(frozen=True, slots=True)
class TemplateBinding:
    edit_id: str
    target_op: str
    tier: TemplateTier
    template_id: str
    params: tuple[TemplateParameter, ...]
    replica: int = 0
@dataclass(frozen=True, slots=True)
class TileBinding:
    edit_id: str
    target_op: str
    cohort_split: Literal["none", "dbo_2cohort"]
    tile_spec: TilePipelineSpec | VariantRef | None
    replica: int = 0
@dataclass(frozen=True, slots=True)
class CollectiveRewriteRecord:
    edit_id: str
    target_op: str
    mode: str
    topology_route: str
    replica: int = 0


@dataclass(frozen=True, slots=True)
class EditHandle:
    edit_id: str
    op_ids: tuple[str, ...]

    def __iter__(self) -> Iterator[str | tuple[str, ...]]:
        # The ladder also unpacks these when linking stream proposals to edit results.
        return iter((self.edit_id, self.op_ids))


@dataclass(frozen=True, slots=True)
class AbsorbedRegion:
    region_id: str
    atom_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RegionTier:
    region_id: str
    tier: FusionTier


@dataclass(frozen=True, slots=True)
class InPlaceAlias:
    source_id: str
    writer_id: str


@dataclass(frozen=True, slots=True)
class AppliedPlan:
    plan: RewritePlan
    plan_sha256: str
    scenario_sha256: str
    executable: tuple[RankOps, ...]
    streams: tuple[StreamPlan, ...]
    handles: tuple[EditHandle, ...]
    edit_receipts: tuple[EditReceipt, ...]
    absorbed_atoms: tuple[AbsorbedRegion, ...]
    prefetch_leases: tuple[PrefetchLease, ...]
    template_bindings: tuple[TemplateBinding, ...]
    tile_bindings: tuple[TileBinding, ...]
    hoisted_load_time: tuple[str, ...]
    elided_d2h_ops: tuple[str, ...]
    quant_contracts: tuple[QuantizeContract, ...]
    collective_rewrites: tuple[CollectiveRewriteRecord, ...]
    region_tiers: tuple[RegionTier, ...] = ()
    in_place_aliases: tuple[InPlaceAlias, ...] = ()
    credit_edges: tuple[tuple[str, str, int], ...] = ()
    hoisted_load_time_sites: tuple[tuple[int, str], ...] = ()
    elided_d2h_sites: tuple[tuple[int, str], ...] = ()

    def absorbed_by_region(self) -> dict[str, tuple[str, ...]]:
        return {entry.region_id: entry.atom_ids for entry in self.absorbed_atoms}
def die_placements_for_case(case: Case) -> tuple[tuple[int, tuple[int, int]], ...]:
    """Return canonical ``(die_rank, (replica, pp_stage))`` tuples for a case."""
    parallel = case.runtime.parallel
    width = int(parallel.tp) * int(parallel.pcp)
    pp = int(parallel.pp)
    limit = int(parallel.dp) * pp * width
    return tuple(
        (int(die.rank), (idx // (pp * width), (idx // width) % pp))
        for idx, die in enumerate(case.machine.dies)
        if idx < limit
    )


def primitive_table_digest_token(primitive_table: _PrimitiveTableInput) -> str | None:
    """Return a deterministic content digest token for canonical ``PrimitiveTable``."""
    if primitive_table is False:
        return DISABLED_PRIMITIVE_TABLE_TOKEN
    if primitive_table is None:
        return None
    canonical: Callable[[], str] | str | None = None
    with suppress(AttributeError):
        canonical = primitive_table.canonical_envelope_sha256
    if callable(canonical):
        return canonical()
    with suppress(AttributeError):
        return primitive_table.envelope_sha256
    return None


def resolve_scenario(case: Case | Mapping[str, JsonValue], request: StepRequest, *,
                     spine: StepCompiler | None = None, stack_id: str | None = DEFAULT_STACK_ID,
                     primitives: _PrimitiveTrainingStore | None = None, primitive_table: _PrimitiveTableInput = None) -> ResolvedScenario:
    """Lower atomic and shipping graphs against a shared declared scenario."""
    parse_case = CanonicalOriginSpine.parse_case
    case = parse_case(case)
    stored = declared_field(case.runtime.metadata, "single_spine")
    stored_stack = stored.value.get("stack_id") if stored.present and isinstance(stored.value, Mapping) else None
    runtime_stack = declared_field(case.runtime.metadata, "stack_id")
    selected_stack = stack_id or stored_stack
    if not selected_stack:
        selected_stack = runtime_stack.value_or("")
    requested_stack = str(selected_stack).strip() if selected_stack else None
    requested_stack = requested_stack or None
    if requested_stack == "raw-eager":
        case = raw_eager_case(case)
    mainline = compile_step(case, LoweringRequest(step=EMPTY_SLOT if request is None else Slot.of(request), stack=EMPTY_SLOT if requested_stack is None else Slot.of(requested_stack)), spine=spine)
    if mainline.scenario_contract is None:
        raise ModelingError("resolved_scenario_missing_contracts")
    resolved_stack_id = mainline.scenario_contract.stack_id
    if resolved_stack_id == "raw-eager" and requested_stack != resolved_stack_id:
        case = raw_eager_case(case)
        mainline = compile_step(case, LoweringRequest(step=EMPTY_SLOT if request is None else Slot.of(request), stack=EMPTY_SLOT if resolved_stack_id is None else Slot.of(resolved_stack_id)), spine=spine)
    atomic = compile_step(
        case, LoweringRequest(step=EMPTY_SLOT if request is None else Slot.of(request), tier="unmerge", apply_body_defaults=False, stack=EMPTY_SLOT if resolved_stack_id is None else Slot.of(resolved_stack_id)),
        spine=spine,
    )
    graph = atomic.graph
    base = _json_digest(graph.executable, default=_schema_digest_default)
    framing = _json_digest(
        (case.to_dict(), atomic.case.runtime.to_dict(), _step_request_dict(request), resolved_stack_id,
         graph.base.sources, graph.streams, primitives),
        default=_schema_digest_default,
    )
    digest = _json_digest((atomic.graph_id, framing, mainline.graph_id, primitive_table_digest_token(primitive_table)),
                          default=_schema_digest_default)
    datapath = _die_path(atomic.case.machine, atomic.case.machine.dies[0])
    if atomic.scenario_contract is None or atomic.runtime_quant_plan is None:
        raise ModelingError("resolved_scenario_missing_contracts")
    return ResolvedScenario(
        case, request, resolved_stack_id, base, framing, digest, atomic, mainline,
        graph.executable, datapath, atomic.scenario_contract, atomic.runtime_quant_plan,
        graph.streams, die_placements_for_case(atomic.case), (), primitive_table,
        semantic_regions=atomic.semantic_regions,
    )
def _die(scenario: ResolvedScenario, replica: int, stage: int) -> Device:
    parallel = scenario.case.runtime.parallel
    return scenario.case.machine.dies[(replica * parallel.pp + stage) * parallel.tp * parallel.pcp]
def _die_path(machine: Hardware, die: Device) -> DatapathCapabilitySpec:
    return datapath_for_die(die, ub_peer_edges=ub_peer_edges_for_rank(
        die.rank, machine.links, machine.transfer_channels))
def _path(scenario: ResolvedScenario, replica: int, stage: int) -> DatapathCapabilitySpec:
    return _die_path(scenario.case.machine, _die(scenario, replica, stage))
def _tile_algorithm_rank(candidate: TileCandidate) -> int:
    return ALGORITHM_LADDER_RANK[candidate.algorithm]


def _tile_pipeline(declaration: TilePipelineDeclaration) -> TilePipelineSpec:
    candidates: list[TileCandidate] = []
    algorithms: tuple[AlgorithmKind, ...] = ("resident_1pass", "online_reduce", "chunk_recurrence", "row_split_2pass")
    for item in declaration.candidates:
        algorithm = next((value for value in algorithms if value == item.algorithm), None)
        if algorithm is None:
            raise ModelingError(f"tile_candidate_algorithm_invalid:{item.algorithm}")
        block = item.instruction_block.value_or((DEFAULT_INST_BLOCK_DIM,) * 3)
        if len(block) != 3:
            raise ModelingError("tile_candidate_instruction_block_invalid")
        candidates.append(TileCandidate(
            algorithm, TileShape(*item.shape), item.depth.value_or(1), (0, 0),
            item.work_items.value_or(1), item.tiles_per_owner.value_or(1), (),
            instruction_block=(block[0], block[1], block[2]), uses_simt=item.uses_simt.value_or(False),
            fused=declaration.fused.value_or(False), kernel_abi=domain_id_text(item.kernel_abi, domain_id_text(declaration.kernel_abi)),
            problem_shape=TileShape(*item.problem_shape.value) if item.problem_shape.present else False,
            problem_groups=item.problem_groups.value_or(()), problem_group_axis=domain_id_text(item.problem_group_axis, "m"),
        ))
    return TilePipelineSpec(
        declaration.family, tuple(candidates),
        simt_ub_carveout_bytes=declaration.simt_ub_carveout_bytes.value_or(0),
        pool_granules={item.resource: item.units for item in declaration.pool_granules},
        active_l2_streams=declaration.active_l2_streams.value_or(1),
        l2_reserved_bytes=declaration.l2_reserved_bytes.value_or(0),
        l2_granule_bytes=declaration.l2_granule_bytes.value if declaration.l2_granule_bytes.present else False,
        fused=declaration.fused.value_or(False), kernel_abi=domain_id_text(declaration.kernel_abi),
    )


def _solve_tiles(
    scenario: ResolvedScenario, replica: int, op: OpSpec, spec: TilePipelineSpec, stream: StreamPlan | None = None,
) -> tuple[TileSolution, TileCandidate]:
    die = _die(scenario, replica, op.stage)
    path = _die_path(scenario.case.machine, die)
    pool_owners: dict[str, set[str]] = {**dict.fromkeys(AIC_POOLS, {"aic"}),
                   **dict.fromkeys(AIV_POOLS, {"aiv"}),
                   "hbm": {"die"}, "l2": {"aic", "aiv", "die"}}
    owners = None
    if stream is not None:
        owner_bindings = bind_stream_owners(stream, path)
        assignments = dict(stream.assignments)
        owners = owner_bindings[assignments.get(op.op_id, MAIN_STREAM)]
    hw = SimpleNamespace(datapath=path, buffers=die.buffers, buffer_units=die.buffer_units,
                         stream_owners=owners)
    carveout = max(spec.simt_ub_carveout_bytes, path.simt_ub_carveout_bytes)
    rejected = []
    for candidate in sorted(spec.candidates, key=_tile_algorithm_rank):
        invalid = next((buf.pool for buf in candidate.buffers if buf.owner_kind not in pool_owners.get(buf.pool, ())),
                       None)
        if invalid is not None:
            rejected.append(f"{invalid}:owner")
            continue
        granule = spec.pool_granules.get("hbm", DEFAULT_POOL_GRANULE_BYTES)
        peak = _pool_peak_bytes(candidate.buffers, "die", "hbm", granule)
        if peak > die.memory_bytes:
            rejected.append(f"hbm:bytes:{peak}>{die.memory_bytes}")
            continue
        try:
            solved = solve(replace(spec, candidates=(candidate,), simt_ub_carveout_bytes=carveout),
                                       Slot.of(op), hw)
        except TileInfeasibleError as error:
            rejected.append(str(error))
            continue
        hbm = (OwnerPoolPeak("die", "hbm", peak, die.memory_bytes),) if peak else ()
        return replace(solved, pool_peaks=(*solved.pool_peaks, *hbm)), candidate
    raise ModelingError(f"MULTI_POOL_CAPACITY:{op.op_id}:{','.join(rejected) or 'no_candidate'}")
def _tensor_source_key(tensor: TensorGeometry) -> _PortKey:
    producer = tensor.producer.value.value
    name = tensor.producer_port.value_or(tensor.port).value
    version = tensor.data_version.value_or(0)
    return producer, "output" if name == "out" else name, version if isinstance(version, int) else 0


def _positional_name(dep: str, port: str) -> str:
    name = port.removeprefix(dep + ":")
    return "output" if name == "out" else name
def _named_inputs(op: OpSpec) -> dict[str, str]:
    ports, execution = op.ports, op.execution
    fields: tuple[tuple[str, Slot[NodeId]], ...] = (
        ("activation_producer", ports.activation_producer),
        ("payload_producer", ports.payload_producer),
        ("topk_ids_producer", ports.topk_ids_producer),
        ("mc2_active_mask_producer", execution.moe.mc2_active_mask_producer),
    )
    if execution.operands.present:
        operands = execution.operands.value
        fields += (
            ("activation_scale_producer", operands.activation_scale_producer),
            ("group_list_producer", operands.group_list_producer),
            ("inverse_index_producer", operands.inverse_index_producer),
        )
    if execution.matrix.present and execution.matrix.value.backing.present:
        fields += (("weight_scale_producer", execution.matrix.value.backing.value.weight_scale_producer),)
    return {name: entry.value.value for name, entry in fields if entry.present}


_GRAPH_INDEX_CACHE_MAX = 16
_MIDPOINT_FACTOR = 0.5
_GRAPH_INDEX_CACHE: ScopedMemo[tuple[int, int], tuple[tuple[OpSpec, ...], StreamPlan | None, _Deps, _Users, _Positions]] = ScopedMemo()


def _op_candidate_refs(op: OpSpec) -> set[str]:
    """Collect scheduling and typed data predecessors for the graph index."""
    return {
        *op.deps, *declared_control_order(op),
        *(producer for producer, _ in input_port_entries(op)),
        *(port.producer.value.value for port in op.ports.tensor_inputs if port.producer.present),
        *_named_inputs(op).values(),
    }


def _compute_topo_pos(deps_map: Mapping[str, Iterable[str]]) -> dict[str, int]:
    try:
        return {node: idx for idx, node in enumerate(TopologicalSorter(deps_map).static_order())}
    except CycleError as error:
        raise ModelingError("rewrite_execution_dag_cycle") from error


def _build_graph_index(
    ops: Sequence[OpSpec], stream: StreamPlan | None = None,
) -> tuple[dict[str, frozenset[str]], dict[str, tuple[str, ...]], dict[str, int]]:
    known = {op.op_id for op in ops}
    deps: dict[str, set[str]] = {
        op.op_id: {name for name in _op_candidate_refs(op) if name in known and name != op.op_id}
        for op in ops
    }
    if stream is not None:
        for event in stream.events:
            for target in event.wait_before:
                if target in deps and event.record_after in deps:
                    deps[target].add(event.record_after)
    users_lists: dict[str, list[str]] = {op.op_id: [] for op in ops}
    for key, predecessors in deps.items():
        for dep in predecessors:
            users_lists[dep].append(key)
    deps_frozen = {key: frozenset(predecessors) for key, predecessors in deps.items()}
    users_tuple = {key: tuple(children) for key, children in users_lists.items()}
    return deps_frozen, users_tuple, _compute_topo_pos(deps_frozen)


def _graph_index(
    ops: Sequence[OpSpec], stream: StreamPlan | None = None,
) -> tuple[dict[str, frozenset[str]], dict[str, tuple[str, ...]], dict[str, int]]:
    graph_indices = _GRAPH_INDEX_CACHE.table()
    if not isinstance(ops, tuple):
        return _build_graph_index(ops, stream)
    cache_key = (id(ops), id(stream))
    cached = graph_indices.get(cache_key)
    if cached is not None and cached[0] is ops and cached[1] is stream:
        return cached[2], cached[3], cached[4]
    deps_frozen, users_tuple, topo_pos = _build_graph_index(ops, stream)
    graph_indices[cache_key] = (ops, stream, deps_frozen, users_tuple, topo_pos)
    while len(graph_indices) > _GRAPH_INDEX_CACHE_MAX:
        graph_indices.pop(next(iter(graph_indices)))
    return deps_frozen, users_tuple, topo_pos


def _dependencies(ops: Sequence[OpSpec], stream: StreamPlan | None = None) -> dict[str, set[str]]:
    deps_frozen, _, _ = _graph_index(ops, stream)
    return {key: set(predecessors) for key, predecessors in deps_frozen.items()}


def _successors(ops: Sequence[OpSpec], stream: StreamPlan | None = None) -> dict[str, list[str]]:
    _, users_tuple, _ = _graph_index(ops, stream)
    return {key: list(children) for key, children in users_tuple.items()}


def _convex_from_index(
    users: Mapping[str, Iterable[str]],
    members: set[str],
    topo_pos: Mapping[str, float | int] | None = None,
) -> bool:
    if not members:
        return True
    max_pos = max(topo_pos[m] for m in members) if topo_pos is not None else None
    pending: list[str] = []
    for member in members:
        for user in users[member]:
            if user not in members and (topo_pos is None or max_pos is None or topo_pos[user] < max_pos):
                pending.append(user)
    visited: set[str] = set()
    while pending:
        node = pending.pop()
        if node in members:
            return False
        if node not in visited:
            visited.add(node)
            for nxt in users[node]:
                if nxt in members:
                    return False
                if topo_pos is None or max_pos is None or topo_pos[nxt] < max_pos:
                    pending.append(nxt)
    return True


def _convex(ops: Sequence[OpSpec], members: set[str], stream: StreamPlan | None = None) -> bool:
    _, users, topo_pos = _graph_index(ops, stream)
    return _convex_from_index(users, members, topo_pos)


def _topological(
    ops: Mapping[str, OpSpec], *, dependencies: Mapping[str, Iterable[str]] | None = None,
) -> tuple[OpSpec, ...]:
    positions = {key: i for i, key in enumerate(ops)}
    if dependencies is None:
        dependencies, _, _ = _graph_index(tuple(ops.values()))
    if any(key in op.deps for key, op in ops.items()):
        raise ModelingError("rewrite_execution_dag_cycle")
    if all(positions[dep] < positions[key] for key, deps in dependencies.items() for dep in deps):
        return tuple(ops.values())
    sorter = TopologicalSorter(dependencies)
    try:
        sorter.prepare()
    except CycleError as error:
        raise ModelingError("rewrite_execution_dag_cycle") from error
    pending: list[tuple[int, str]] = []
    ordered: list[OpSpec] = []
    while sorter.is_active():
        for key in sorter.get_ready():
            heappush(pending, (positions[key], key))
        _, key = heappop(pending)
        ordered.append(ops[key])
        sorter.done(key)
    return tuple(ordered)
def _check_stream(ops: tuple[OpSpec, ...], plan: StreamPlan) -> tuple[OpSpec, ...]:
    try:
        return lower_stream_edges(ops, plan)
    except ModelingError as error:
        message = str(error)
        for prefix, code in (("stream_cross_dependency_missing_event", "STREAM_EVENT_UNCOVERED"),
                             ("stream_event_cycle", "STREAM_DAG_CYCLE")):
            if message.startswith(prefix):
                raise ModelingError(f"{code}:{message}") from error
        raise
def _static_weight_value(op: OpSpec) -> Slot[float]:
    if op.quant.packed_weight_bytes.present:
        return Slot.of(float(op.quant.packed_weight_bytes.value))
    return op.execution.operands.value_or(_EMPTY_OPERANDS).weight_bytes


def _has_dynamic_weight(op: OpSpec) -> bool:
    matrix = op.execution.matrix.value_or(_EMPTY_MATRIX)
    return matrix.backing.value_or(_EMPTY_BACKING).weight_is_dynamic.value_or(False)


def _with_device_group_list(op: OpSpec, *, elide_d2h: bool = False) -> OpSpec:
    transport = op.execution.transport.value_or(_EMPTY_TRANSPORT)
    transport = replace(
        transport, device_group_list=Slot.of(True),
        device_group_list_elide_d2h=Slot.of(True) if elide_d2h else transport.device_group_list_elide_d2h,
    )
    return op.with_execution(replace(op.execution, transport=Slot.of(transport)))


def _materialize_control_deps(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    """Materialize in-graph control prerequisites into ``op.deps`` while keeping tensor ports separate."""
    if not ops:
        return ()
    by_id = {op.op_id: op for op in ops}
    out: list[OpSpec] = []
    for op in ops:
        ctrl = control_dependency_names(op, by_id) & (set(by_id) - {op.op_id})
        missing = [dep for dep in declared_control_order(op) if dep in ctrl and dep not in op.deps]
        for dep in sorted(ctrl):
            if dep not in op.deps and dep not in missing:
                missing.append(dep)
        if not missing:
            out.append(op)
            continue
        bindings = full_operand_ports(op, by_id)
        if bindings:
            op = replace_input_ports(op, bindings)
        out.append(replace(op, deps=(*op.deps, *missing)))
    return tuple(out)


def _geometry_port(identity: OpRef, tensor: TensorGeometry) -> PortRef:
    version = tensor.data_version.value_or(0)
    layout = tensor.layout
    return PortRef(
        identity, tensor.port.value, version if isinstance(version, int) else 0,
        strides=layout.value.strides if layout.present else (),
        slice_extent=tensor.shape.value_or(()),
    )


def _ports(op: OpSpec, *, include_inputs: bool = False) -> tuple[PortRef, ...]:
    names = {"op", "output", *op.returns}
    if include_inputs and _static_weight_value(op).present:
        names.add("weight")
    if op.ports.primary_output.present:
        names.add(op.ports.primary_output.value.value)
    identity = OpRef("atom", op.op_id)
    tensors = (*op.ports.tensor_outputs, *op.ports.tensor_inputs) if include_inputs else op.ports.tensor_outputs
    declared = [_geometry_port(identity, tensor) for tensor in tensors]
    names.difference_update(port.name for port in declared)
    return (*declared, *(PortRef(identity, name) for name in sorted(names)))


def _handoff_row_width(source: OpSpec, target: OpSpec, *, is_row: bool) -> int:
    """Return physical intermediate row width (output ``N`` for rank-3 GEMM ``(M, N, K)``)."""
    src_is_mat = bool(source.flops or source.matrix_flops)
    tgt_is_mat = bool(target.flops or target.matrix_flops)
    if src_is_mat and len(source.local_shape) == _GEMM_SHAPE_RANK:
        src_shape: tuple[int, ...] = (int(source.local_shape[0]), int(source.local_shape[1]))
    else:
        src_shape = tuple(int(d) for d in (source.local_shape or ()))
    if tgt_is_mat and len(target.local_shape) == _GEMM_SHAPE_RANK:
        tgt_shape: tuple[int, ...] = (int(target.local_shape[0]), int(target.local_shape[2]))
    else:
        tgt_shape = tuple(int(d) for d in (target.local_shape or ()))
    shape = src_shape or tgt_shape
    inner = max(1, int(shape[-1])) if shape else _POINTWISE_TILE_ELEMS
    if is_row and tgt_shape and not tgt_is_mat:
        inner = max(inner, int(tgt_shape[-1]))
    return inner


def _tile_fits_resident_pool(
    source: OpSpec, target: OpSpec, pool: str, path: DatapathCapabilitySpec,
) -> bool:
    """Verify per-tile SRAM fit via TileSolver (Ascend FP32 4B/elem UB upcast)."""
    sfam, tfam = str(source.family or "").lower(), str(target.family or "").lower()
    is_row = sfam in _ROW_REDUCTION_FAMILIES or tfam in _ROW_REDUCTION_FAMILIES
    inner = _handoff_row_width(source, target, is_row=is_row)
    group_sz = target.quant.activation_group_size.value_or(target.quant.group_size.value_or(0))
    is_block_quant = tfam == "quantize" and group_sz > 0 and group_sz < inner and sfam not in _ROW_REDUCTION_FAMILIES
    if is_block_quant:
        tile_elems = min(inner, max(group_sz, _BLOCK_QUANT_TILE_ELEMS))
    elif is_row:
        tile_elems = inner
    else:
        tile_elems = min(inner, _POINTWISE_TILE_ELEMS)

    src_dtype = (source.quant.output_format.text_or("") or source.dtype).strip().lower()
    dst_dtype = (target.quant.output_format.text_or("") or target.dtype).strip().lower()
    if not src_dtype or not dst_dtype:
        raise ModelingError(f"rewrite_tile_missing_dtype:{source.op_id}:{target.op_id}")
    uses_simt = any(
        rewrite.uses_simt.value_or(False) or rewrite.tile_uses_simt.value_or(False)
        or rewrite.template_param_uses_simt.value_or(False)
        or rewrite.backend_target.text_or("").strip().lower() in _SIMT_BACKENDS
        for op in (source, target)
        for rewrite in (op.execution.rewrite.value_or(_EMPTY_REWRITE),)
    )
    carveout = int(path.simt_ub_carveout_bytes)
    candidates: list[TileCandidate] = []
    if pool == "ub":
        in_b = tile_elems * max(1, int(round(float(dtype_bytes(src_dtype)))))
        out_b = tile_elems * max(1, int(round(float(dtype_bytes(dst_dtype)))))
        fp32_b = tile_elems * _FP32_UPCAST_BYTES
        native_fp32 = src_dtype in {"fp32", "float32"}
        for depth in (2, 1):
            live_bufs = [
                LiveBufferSpec("tile_in", "ub", in_b, 0, 1, owner_kind="aiv", slots=depth),
                LiveBufferSpec("tile_fp32_a", "ub", fp32_b, 0, 2, owner_kind="aiv", slots=1),
            ]
            if not native_fp32:
                live_bufs.append(
                    LiveBufferSpec("tile_fp32_b", "ub", fp32_b, 1, 2, owner_kind="aiv", slots=1),
                )
            live_bufs.append(
                LiveBufferSpec("tile_out", "ub", out_b, 1, 2, owner_kind="aiv", slots=depth),
            )
            candidates.append(TileCandidate(
                "resident_1pass", TileShape(1, tile_elems, 1),
                depth, (1, 1), 1, 1, tuple(live_bufs), uses_simt=uses_simt, owner_axis="aiv",
            ))
    elif pool == "l1":
        tw = min(inner, _POINTWISE_TILE_ELEMS)
        buf_b = tw * _L1_TILE_K_ELEMS * max(1, int(round(float(dtype_bytes(src_dtype)))))
        buffers: tuple[LiveBufferSpec, ...] = (
            LiveBufferSpec("tile_a", "l1", buf_b, 0, 1, owner_kind="aic", slots=2),
            LiveBufferSpec("tile_b", "l1", buf_b, 0, 1, owner_kind="aic", slots=2),
        )
        candidates.append(TileCandidate(
            "resident_1pass", TileShape(tw, tw, _L1_TILE_K_ELEMS),
            2, (1, 1), 1, 1, buffers, owner_axis="aic",
        ))
    else:
        buf_b = _L0C_TILE_ELEMS * _L0C_TILE_ELEMS * _FP32_UPCAST_BYTES
        buffers = (
            LiveBufferSpec("tile_acc", "l0c", buf_b, 0, 1, owner_kind="aic", slots=1),
        )
        candidates.append(TileCandidate(
            "resident_1pass", TileShape(_L0C_TILE_ELEMS, _L0C_TILE_ELEMS, _L1_TILE_K_ELEMS),
            1, (1, 1), 1, 1, buffers, owner_axis="aic",
        ))
    buffer_units: dict[str, int] = {"l2": 1}
    pool_buffers: dict[str, int] = dict(path.buffers)
    hw = SimpleNamespace(datapath=path, buffers=pool_buffers, buffer_units=buffer_units, stream_owners=None)
    spec = TilePipelineSpec(str(source.family or "fused"), tuple(candidates), simt_ub_carveout_bytes=carveout)
    try:
        solve(spec, Slot.of(source), hw)
    except TileInfeasibleError as exc:
        _LOGGER.debug("Resident handoff %s -> %s rejected: %s", source.op_id, target.op_id, exc)
        return False
    return True


_FLOAT_PRECISION_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_QUANT_PRECISION_DTYPES = frozenset({
    "int8", "int4", "w8a8", "w4a8", "fp8", "fp8_e4m3", "fp8_e5m2",
    "mxfp8", "mxfp4", "fp4", "fp4_e2m1",
})


def _activation_quant_key(op: OpSpec) -> tuple[str, int | None, str]:
    """Return canonical ``(a_dtype, group_size, scale_format)`` activation contract."""
    quant = op.quant
    activation_format = quant.activation_format.value.value if quant.activation_format.present else ""
    dtype_a = quant.dtype_a.value.value if quant.dtype_a.present else ""
    a_dt = (activation_format or quant.input_format.text_or("") or dtype_a or op.dtype).strip().lower()
    if not a_dt:
        raise ModelingError(f"rewrite_missing_activation_dtype:{op.op_id}")
    declared_group = quant.activation_group_size.value_or(quant.group_size.value_or(0))
    scale_fmt = quant.activation_scale_format.text_or("").strip().lower()
    return a_dt, declared_group if declared_group > 0 else None, scale_fmt


def has_illegal_cross_precision_merge(ops: Sequence[OpSpec]) -> bool:
    """Return True if matrix ops mix FLOAT and quantized precisions or incompatible ``TensorPrecisionABI``s."""
    matrix_ops = [op for op in ops if float(op.flops or 0.0) > 0.0 or bool(op.matrix_flops)]
    if len(matrix_ops) < 2:
        return False
    classes: set[str] = set()
    abis = []
    for op in matrix_ops:
        abi = op.precision_abi.value if op.precision_abi.present else None
        if abi is not None:
            has_cast = bool(abi.explicit_cast_on_entry or abi.explicit_cast_on_exit)
            dts = {
                str(abi.input_dtype).strip().lower(),
                str(abi.weight_dtype).strip().lower(),
                str(abi.compute_dtype).strip().lower(),
            }
            abis.append(abi)
        else:
            quant = op.quant
            has_cast = False
            dts = {dtype.strip().lower() for dtype in (
                *(value.value for value in quant.activation_format.entries),
                *quant.weight_format.entries,
                *quant.compute_format.entries,
            ) if dtype}
            if not dts:
                raw_dt = str(op.dtype or "").strip().lower()
                if not raw_dt:
                    raise ModelingError(f"rewrite_missing_precision_dtype:{op.op_id}")
                dts.add(raw_dt)
        if not has_cast:
            if dts & _QUANT_PRECISION_DTYPES:
                classes.add("quant")
            elif dts & _FLOAT_PRECISION_DTYPES:
                classes.add("float")
    if "float" in classes and "quant" in classes:
        return True
    return len(abis) >= 2 and any(not abis[0].is_fusion_compatible(other) for other in abis[1:])


def _law2_sibling_key(
    op: OpSpec, all_ops: Mapping[str, OpSpec] | None = None,
) -> _SiblingKey | None:
    """Return canonical shared-activation key over explicit ports, ``(M, K)``, ABI, and sharding."""
    if str(op.family or "").strip().lower() in _GROUPED_MATMUL_FAMILIES or bool(op.sharding.group_rows):
        return None
    if not (op.flops > 0 and not op.link_bytes and len(op.local_shape) == _GEMM_SHAPE_RANK):
        return None
    controls = control_dependency_names(op, all_ops or {})

    def _is_data(pid: str) -> bool:
        return bool(pid) and not pid.startswith("control:") and pid not in controls and (
            all_ops is None or pid not in all_ops
            or str(all_ops[pid].family or "").strip().lower() not in _NON_DATA_PRODUCER_FAMILIES
        )

    typed = tuple(tensor for tensor in op.ports.tensor_inputs if tensor.producer.present)
    if typed:
        act_ports = tuple(
            _tensor_source_key(tensor) for tensor in typed
            if tensor.port.value.lower() not in _NON_ACTIVATION_ROLES and _is_data(tensor.producer.value.value)
        )
    elif (explicit := input_port_entries(op)):
        act_ports = tuple(
            (dep, _positional_name(dep, port), 0)
            for dep, port in explicit
            if _positional_name(dep, port) != "weight" and _is_data(dep)
        )
    elif (named := {k: v for k, v in _named_inputs(op).items() if "weight" not in k.lower()}):
        act_ports = tuple((dep, key, 0) for key, dep in sorted(named.items()) if _is_data(dep))
    else:
        data_deps = tuple(d for d in op.deps if _is_data(d))
        if len(data_deps) != 1 or all_ops is None or (prod_op := all_ops.get(data_deps[0])) is None or len(set(prod_op.returns)) > 1:
            return None
        act_ports = ((data_deps[0], "output", 0),)
    if not act_ports:
        return None
    a_dt, group_size, scale_fmt = _activation_quant_key(op)
    abi = op.precision_abi.value if op.precision_abi.present else None
    quant = op.quant
    weight = quant.weight_dtype.value.value if quant.weight_dtype.present else ""
    w_dt = (quant.weight_format.text_or("") or weight or (abi.weight_dtype if abi else "") or op.dtype).strip().lower()
    out_dt = (quant.output_format.text_or("") or (abi.output_dtype if abi else "") or op.dtype).strip().lower()
    comp_dt = (quant.compute_format.text_or("") or (abi.compute_dtype if abi else "") or op.dtype).strip().lower()
    if not out_dt or not comp_dt:
        raise ModelingError(f"rewrite_missing_precision_dtype:{op.op_id}")
    abi_sig = (
        abi.abi_signature if abi is not None else quant.precision_abi_signature.value_or(""),
        (quant.linear_method.value if quant.linear_method.present else abi.linear_method if abi else "").strip().lower(),
        out_dt,
        comp_dt,
    )
    rewrite = op.execution.rewrite.value_or(_EMPTY_REWRITE)
    axis = op.sharding.group_axis.value.value if op.sharding.group_axis.present else ""
    shard = (
        rewrite.sharding.text_or("") or rewrite.shard_rule.text_or("") or domain_id_text(rewrite.parallel_axis),
        axis or domain_id_text(rewrite.output_collective_group),
    )
    model_scope = rewrite.model_scope.value_or("target").strip().lower()
    return (act_ports, int(op.local_shape[0]), int(op.local_shape[2]), a_dt, group_size, scale_fmt, w_dt, shard, abi_sig, model_scope)


def _resident_savings_detail(
    members: Sequence[OpSpec], kernel_for: Mapping[str, int], preserved: set[str], external_reads: set[str],
    path: DatapathCapabilitySpec, all_ops: Mapping[str, OpSpec] | None = None,
) -> tuple[float, float, float, float, float]:
    """Return ``(saved_read, saved_write, saved_aic_read, saved_aiv_read, fixpipe_bytes)``."""
    scope_ops = all_ops if all_ops is not None else {op.op_id: op for op in members}
    saved_read = saved_write = saved_aic = saved_aiv = fixpipe_b = 0.0
    for source in members:
        if source.op_id in preserved or source.op_id in external_reads:
            continue
        write_bytes = source.execution.operands.value_or(_EMPTY_OPERANDS).primary_write_bytes
        writes = write_bytes.value_or(min(source.hbm_bytes, source.mte3_bytes))
        if not 0.0 < writes <= min(float(source.hbm_bytes), float(source.mte3_bytes)):
            continue
        consumers = []
        for op in members:
            ports = full_operand_ports(op, scope_ops)
            if (
                any(dep == source.op_id for dep, _ in ports)
                or any(
                    port.producer.present and port.producer.value.value == source.op_id
                    and port.port.value.lower() not in _NON_ACTIVATION_ROLES
                    for port in op.ports.tensor_inputs
                )
                or source.op_id in _named_inputs(op).values()
                or (source.op_id in op.deps and source.op_id not in control_dependency_names(op, scope_ops) and not ports)
            ):
                consumers.append(op)
        if len(consumers) != 1 or kernel_for[source.op_id] != kernel_for[(target := consumers[0]).op_id]:
            continue
        s_owner = domain_id_text(source.execution.rewrite.value_or(_EMPTY_REWRITE).owner_id)
        t_owner = domain_id_text(target.execution.rewrite.value_or(_EMPTY_REWRITE).owner_id)
        src_is_mat, tgt_is_mat = bool(source.flops or source.matrix_flops), bool(target.flops or target.matrix_flops)
        if src_is_mat and not tgt_is_mat:
            route = bool(path.has_l0c_to_ub) and _tile_fits_resident_pool(source, target, "ub", path)
        elif not src_is_mat and tgt_is_mat:
            route = bool(path.has_ub_to_l1) and _tile_fits_resident_pool(source, target, "l1", path)
        elif not src_is_mat and not tgt_is_mat:
            route = (not s_owner or not t_owner or s_owner == t_owner) and _tile_fits_resident_pool(source, target, "ub", path)
        else:
            route = bool(s_owner) and s_owner == t_owner and _tile_fits_resident_pool(source, target, "l0c", path)
        inputs = tuple(
            port for port in target.ports.tensor_inputs
            if port.producer.present and port.producer.value.value == source.op_id
        )
        explicit_read = inputs[0].storage_bytes if len(inputs) == 1 else EMPTY_SLOT
        if write_bytes.present and explicit_read.present and explicit_read.value != writes:
            continue
        handoff = min(writes, explicit_read.value if explicit_read.present else min(target.hbm_bytes, target.mte2_bytes))
        if route and 0.0 < handoff <= min(float(target.hbm_bytes), float(target.mte2_bytes)):
            saved_read += handoff
            saved_write += handoff
            if tgt_is_mat:
                saved_aic += handoff
            else:
                saved_aiv += handoff
                if src_is_mat and path.has_l0c_to_ub:
                    fixpipe_b += handoff
    raw_saved_read = saved_read
    saved_read = min(saved_read, sum(float(op.mte2_bytes) for op in members))
    saved_write = min(saved_write, sum(float(op.mte3_bytes) for op in members))
    max_hbm = sum(float(op.hbm_bytes) for op in members)
    if saved_read + saved_write > max_hbm:
        excess = saved_read + saved_write - max_hbm
        trim_r = min(saved_read, excess)
        saved_read -= trim_r
        saved_write = max(0.0, saved_write - (excess - trim_r))
    if raw_saved_read > 0.0 and saved_read < raw_saved_read:
        scale = saved_read / raw_saved_read
        saved_aic *= scale
        saved_aiv *= scale
        fixpipe_b *= scale
    return saved_read, saved_write, saved_aic, saved_aiv, fixpipe_b


_EMPTY_REWRITE = RewriteExecutionDeclaration()


def _fused_owner_execution(
    ordered: Sequence[OpSpec], execution: OpExecutionContract,
    fused_mte2: float, saved_aic: float, saved_aiv: float,
) -> OpExecutionContract:
    """Resolve the per-owner MTE2 split and SIMT mode of a fused operator."""
    cube = tuple(op for op in ordered if op.flops > 0 or op.matrix_flops_typed or op.matrix_flops)
    other = tuple(op for op in ordered if not (op.flops > 0 or op.matrix_flops_typed or op.matrix_flops))
    read_pipe: Slot[op_enums.MemoryPipe] = EMPTY_SLOT
    aic_bytes: Slot[float] = EMPTY_SLOT
    aiv_bytes: Slot[float] = EMPTY_SLOT
    if cube and any(op.vector_ops > 0 for op in other) and fused_mte2 > 0.0:
        res_aic = max(0.0, sum(op.mte2_bytes for op in cube) - saved_aic)
        res_aiv = max(0.0, sum(op.mte2_bytes for op in other) - saved_aiv)
        if (total := res_aic + res_aiv) > 0.0 and total != fused_mte2:
            ratio = fused_mte2 / total
            res_aic, res_aiv = res_aic * ratio, res_aiv * ratio
        if res_aic > 0.0 and res_aiv > 0.0:
            aic_bytes, aiv_bytes = Slot.of(res_aic), Slot.of(res_aiv)
        elif res_aiv > 0.0:
            read_pipe = Slot.of("aiv")
        elif res_aic > 0.0:
            read_pipe = Slot.of("aic")
    uses_simt = any(
        rewrite.uses_simt.value_or(False) or rewrite.tile_uses_simt.value_or(False)
        or rewrite.template_param_uses_simt.value_or(False)
        or rewrite.backend_target.text_or("").strip().lower() in _SIMT_BACKENDS
        for op in ordered for rewrite in (op.execution.rewrite.value_or(_EMPTY_REWRITE),)
    )
    rewrite = replace(execution.rewrite.value_or(_EMPTY_REWRITE),
                      fused_mte2_aic_bytes=aic_bytes, fused_mte2_aiv_bytes=aiv_bytes,
                      uses_simt=Slot.of(uses_simt))
    return replace(execution, rewrite=Slot.of(rewrite), memory=replace(execution.memory, read_pipe=read_pipe))


class _RankDraft:
    def __init__(self, entry: RankOps, stream: StreamPlan | None) -> None:
        self.replica = entry.replica
        self.ops = {op.op_id: op for op in entry.ops}
        if len(self.ops) != len(entry.ops):
            raise ModelingError(f"rewrite_duplicate_atom:{entry.replica}")
        self.handles: dict[str, tuple[str, ...]] = {}
        self.stream = stream
        self.absorbed: dict[str, tuple[str, ...]] = {}
        self.tiers: dict[str, FusionTier] = {}
        self.leases: list[PrefetchLease] = []
        self.templates: list[TemplateBinding] = []
        self.tiles: list[TileBinding] = []
        self.collectives: list[CollectiveRewriteRecord] = []
        self.hoisted: list[str] = []
        self.elided: list[str] = []
        self._cand_refs: dict[str, set[str]] = {}
        self._base_deps: dict[str, set[str]] = {}
        self._base_users: dict[str, set[str]] = {k: set() for k in self.ops}
        self._consumers: dict[str, set[str]] = {}
        for oid, op in self.ops.items():
            refs = _op_candidate_refs(op)
            self._cand_refs[oid] = refs
            deps = {r for r in refs if r in self.ops and r != oid}
            self._base_deps[oid] = deps
            for dep in deps:
                self._base_users[dep].add(oid)
            for ref in refs:
                self._consumers.setdefault(ref, set()).add(oid)
        self._topo_pos: dict[str, float] | None = None

    def fork(self) -> _RankDraft:
        draft = copy(self)
        draft.ops = self.ops.copy()
        draft.handles = self.handles.copy()
        draft.absorbed = self.absorbed.copy()
        draft.tiers = self.tiers.copy()
        draft.leases = self.leases.copy()
        draft.templates = self.templates.copy()
        draft.tiles = self.tiles.copy()
        draft.collectives = self.collectives.copy()
        draft.hoisted = self.hoisted.copy()
        draft.elided = self.elided.copy()
        draft._cand_refs = {key: value.copy() for key, value in self._cand_refs.items()}
        draft._base_deps = {key: value.copy() for key, value in self._base_deps.items()}
        draft._base_users = {key: value.copy() for key, value in self._base_users.items()}
        draft._consumers = {key: value.copy() for key, value in self._consumers.items()}
        if self._topo_pos is not None:
            draft._topo_pos = self._topo_pos.copy()
        return draft

    def executable(self, *, edited: bool) -> tuple[OpSpec, ...]:
        ordered = _topological(self.ops, dependencies=self._base_deps) if edited else tuple(self.ops.values())
        ordered = _materialize_control_deps(ordered)
        return _check_stream(ordered, self.stream) if self.stream is not None else ordered

    def _reindex_op_inputs(self, oid: str) -> None:
        for ref in self._cand_refs.get(oid, ()):
            cons = self._consumers.get(ref)
            if cons is not None:
                cons.discard(oid)
                if not cons:
                    del self._consumers[ref]
        for dep in self._base_deps.get(oid, ()):
            users = self._base_users.get(dep)
            if users is not None:
                users.discard(oid)
        op = self.ops[oid]
        refs = _op_candidate_refs(op)
        self._cand_refs[oid] = refs
        deps = {r for r in refs if r in self.ops and r != oid}
        self._base_deps[oid] = deps
        self._base_users.setdefault(oid, set())
        for dep in deps:
            self._base_users.setdefault(dep, set()).add(oid)
        for ref in refs:
            self._consumers.setdefault(ref, set()).add(oid)

    def _remove_op_index(self, oid: str) -> None:
        for ref in self._cand_refs.pop(oid, ()):
            cons = self._consumers.get(ref)
            if cons is not None:
                cons.discard(oid)
                if not cons:
                    del self._consumers[ref]
        for dep in self._base_deps.pop(oid, ()):
            users = self._base_users.get(dep)
            if users is not None:
                users.discard(oid)
        for user in self._base_users.pop(oid, ()):
            user_deps = self._base_deps.get(user)
            if user_deps is not None:
                user_deps.discard(oid)

    def _consumer_ids(self, keys: set[str]) -> set[str]:
        found: set[str] = set()
        for key in keys:
            cons = self._consumers.get(key)
            if cons:
                found.update(cons)
        found.difference_update(keys)
        return found

    def _effective_deps_for(self, keys: set[str]) -> dict[str, set[str]]:
        deps = {k: set(self._base_deps[k]) for k in keys}
        if self.stream is not None:
            for event in self.stream.events:
                if event.record_after in self.ops:
                    for target in event.wait_before:
                        if target in deps:
                            deps[target].add(event.record_after)
        return deps

    def _is_convex(self, keys: set[str]) -> bool:
        if self.stream is None or not self.stream.events:
            if self._topo_pos is None:
                self._topo_pos = {key: float(pos) for key, pos in _compute_topo_pos(self._base_deps).items()}
            return _convex_from_index(self._base_users, keys, self._topo_pos)
        deps = {k: set(v) for k, v in self._base_deps.items()}
        users = {k: set(v) for k, v in self._base_users.items()}
        for event in self.stream.events:
            if event.record_after in deps:
                for target in event.wait_before:
                    if target in deps:
                        deps[target].add(event.record_after)
                        users[event.record_after].add(target)
        return _convex_from_index(users, keys, _compute_topo_pos(deps))

    def _update_topo_after_replace(
        self, removed: set[str], replacement: str | None, *, extra_added: bool = False,
    ) -> None:
        if self._topo_pos is None:
            return
        if extra_added or (self.stream is not None and self.stream.events):
            self._topo_pos = None
            return
        for key in removed:
            self._topo_pos.pop(key, None)
        if replacement is None or replacement not in self.ops:
            return
        preds = self._base_deps.get(replacement, ())
        succs = self._base_users.get(replacement, ())
        if any(p not in self._topo_pos for p in preds) or any(s not in self._topo_pos for s in succs):
            self._topo_pos = None
            return
        if replacement in self._topo_pos:
            pos = self._topo_pos[replacement]
            if any(self._topo_pos[p] >= pos for p in preds) or any(
                self._topo_pos[s] <= pos for s in succs
            ):
                self._topo_pos = None
            return
        p_max = max((self._topo_pos[p] for p in preds), default=None)
        s_min = min((self._topo_pos[s] for s in succs), default=None)
        if p_max is None:
            self._topo_pos[replacement] = 0.0 if s_min is None else s_min - 1.0
        elif s_min is None:
            self._topo_pos[replacement] = p_max + 1.0
        elif p_max < s_min:
            mid = p_max + (s_min - p_max) * _MIDPOINT_FACTOR
            if p_max < mid < s_min:
                self._topo_pos[replacement] = mid
            else:
                self._topo_pos = None
        else:
            self._topo_pos = None

    def resolve(self, ref: OpRef) -> OpSpec:
        ids = (ref.id,) if ref.kind == "atom" else self.handles.get(ref.id, ())
        if len(ids) != 1 or ids[0] not in self.ops:
            raise ModelingError(f"rewrite_unresolved_op:{ref.kind}:{ref.id}")
        op = self.ops[ids[0]]
        if ref.output != "op" and not any(port.name == ref.output for port in _ports(op)):
            raise ModelingError(f"rewrite_unknown_output:{op.op_id}:{ref.output}")
        return op

    def port(self, ref: PortRef, *, include_inputs: bool = False) -> OpSpec:
        _validate_port_ref(ref)
        op = self.resolve(ref.op)
        identity = replace(ref, op=OpRef("atom", op.op_id))
        if ref.op.output not in {"op", ref.name} or identity not in _ports(op, include_inputs=include_inputs):
            raise ModelingError(f"rewrite_unknown_port:{op.op_id}:{ref.name}:{ref.version}")
        return op

    def _rebind_leases_after_replace(self, removed: set[str], replacement: str | None) -> None:
        if not self.leases:
            return
        updated: list[PrefetchLease] = []
        seen_targets: set[str] = set()
        rebound_any = False
        for lease in self.leases:
            target_hit = lease.target_op in removed
            anchor_hit = lease.window_anchor_op in removed
            if not target_hit and not anchor_hit:
                if lease.target_op in seen_targets:
                    raise ModelingError(f"rewrite_prefetch_duplicate_target:{lease.target_op}")
                seen_targets.add(lease.target_op)
                updated.append(lease)
                continue
            rebound_any = True
            new_target = replacement if target_hit else lease.target_op
            new_anchor = replacement if anchor_hit else lease.window_anchor_op
            if (
                new_target is None or new_anchor is None
                or new_target not in self.ops or new_anchor not in self.ops
                or new_target == new_anchor
            ):
                raise ModelingError(f"rewrite_prefetch_composition_invalid:{lease.edit_id}")
            if new_target in seen_targets:
                raise ModelingError(f"rewrite_prefetch_duplicate_target:{new_target}")
            seen_targets.add(new_target)
            target_op = self.ops[new_target]
            if target_hit:
                weight = _static_weight_value(target_op).value_or(0)
                if (
                    not isfinite(weight) or weight < lease.max_bytes
                    or target_op.hbm_bytes < lease.max_bytes or _has_dynamic_weight(target_op)
                ):
                    raise ModelingError(f"rewrite_prefetch_composition_invalid:{lease.edit_id}")
            updated.append(replace(lease, target_op=new_target, window_anchor_op=new_anchor))
        if rebound_any:
            topo = {
                op.op_id: index
                for index, op in enumerate(_topological(self.ops, dependencies=self._base_deps))
            }
            for lease in updated:
                if topo[lease.window_anchor_op] >= topo[lease.target_op]:
                    raise ModelingError(f"rewrite_prefetch_anchor_not_ready:{lease.edit_id}")
        self.leases = updated

    def replace_nodes(
        self, removed: set[str], replacement: str | None, outputs: _PortNames | None = None,
    ) -> None:
        removed = removed - {replacement}
        affected = [key for key in self._consumer_ids(removed) if key in self.ops]
        def endpoint(dep: str) -> str | None:
            return replacement if dep in removed else dep

        for key in affected:
            op = self.ops[key]
            ports = input_port_entries(op)
            controls = declared_control_order(op)
            tensor_producers = tuple(
                port.producer.value.value for port in op.ports.tensor_inputs if port.producer.present
            )
            named = tuple(dep for dep in _named_inputs(op).values() if dep in self.ops or dep in removed)
            inputs = (*op.deps, *controls, *(dep for dep, _ in ports), *tensor_producers, *named)
            if removed.intersection(inputs):
                def position(dep: str, port: str, producer: str) -> tuple[str, str]:
                    name = (outputs or {}).get((dep, _positional_name(dep, port), 0),
                                               port.removeprefix(dep + ":"))
                    if name == "output" and port == f"{dep}:out":
                        name = "out"
                    return producer, f"{replacement}:{name}" if dep in removed else port

                if outputs is not None:
                    ports = full_operand_ports(op, self.ops)
                bindings = tuple(
                    position(dep, port, positional_producer) for dep, port in ports
                    if (positional_producer := endpoint(dep))
                )
                if bindings or op.ports.input_bindings.present or ports:
                    op = replace_input_ports(op, bindings)
                if op.ports.control_edges.present or controls:
                    declared_edges = op.ports.control_edges.value_or(tuple(
                        ControlEdgeRecord(NodeId(producer)) for producer in controls
                    ))
                    control_edges = rewritten_control_metadata(
                        declared_edges,
                        dict.fromkeys(removed, (replacement,) if replacement else ()),
                    )
                    op = op.with_ports(replace(op.ports, control_edges=Slot.of(control_edges)))
                if op.ports.tensor_inputs:
                    tensor_inputs = []
                    for port in op.ports.tensor_inputs:
                        if not port.producer.present or port.producer.value.value not in removed:
                            tensor_inputs.append(port)
                        elif replacement is not None:
                            source_key = _tensor_source_key(port)
                            name = source_key[1]
                            renamed = outputs.get(source_key, name) if outputs is not None else name
                            tensor_inputs.append(replace(
                                port, producer=Slot.of(NodeId(replacement)), producer_port=Slot.of(PortName(renamed)),
                            ))
                    op = op.with_ports(replace(op.ports, tensor_inputs=tuple(tensor_inputs)))
                def producer_endpoint(binding: Slot[NodeId]) -> Slot[NodeId]:
                    if binding.present and binding.value.value in removed:
                        return Slot.of(NodeId(replacement)) if replacement is not None else EMPTY_SLOT
                    return binding

                port_contract = op.ports
                producer_link = port_contract.producer_link
                if producer_link.present:
                    link = producer_link.value
                    source = producer_endpoint(Slot.of(link.producer))
                    producer_link = Slot.of(replace(link, producer=source.value)) if source.present else EMPTY_SLOT
                op = op.with_ports(replace(
                    port_contract, activation_producer=producer_endpoint(port_contract.activation_producer),
                    payload_producer=producer_endpoint(port_contract.payload_producer),
                    topk_ids_producer=producer_endpoint(port_contract.topk_ids_producer),
                    alias_of=producer_endpoint(port_contract.alias_of), producer_link=producer_link,
                ))
                execution = op.execution
                if execution.operands.present:
                    operands = execution.operands.value
                    execution = replace(execution, operands=Slot.of(replace(
                        operands, activation_scale_producer=producer_endpoint(operands.activation_scale_producer),
                        group_list_producer=producer_endpoint(operands.group_list_producer),
                        inverse_index_producer=producer_endpoint(operands.inverse_index_producer),
                    )))
                if execution.matrix.present and execution.matrix.value.backing.present:
                    matrix = execution.matrix.value
                    backing = matrix.backing.value
                    execution = replace(execution, matrix=Slot.of(replace(matrix, backing=Slot.of(replace(
                        backing, weight_scale_producer=producer_endpoint(backing.weight_scale_producer),
                    )))))
                execution = replace(execution, moe=replace(
                    execution.moe, mc2_active_mask_producer=producer_endpoint(execution.moe.mc2_active_mask_producer),
                ))
                op = op.with_execution(execution)
                deps = tuple(_unique_keys(dep for src in inputs
                    if (dep := endpoint(src)) and dep != key))
                self.ops[key] = replace(op, deps=deps)
        for key in removed:
            del self.ops[key]
            self._remove_op_index(key)
        if replacement is not None and replacement in self.ops:
            self._reindex_op_inputs(replacement)
        for key in affected:
            self._reindex_op_inputs(key)
        if self.stream is not None:
            assign = dict(self.stream.assignments)
            if replacement is not None:
                lanes = {assign.get(key, MAIN_STREAM) for key in removed}
                if replacement in assign:
                    lanes.add(assign[replacement])
                if len(lanes) > 1:
                    raise ModelingError("rewrite_cross_stream_contraction")
                if lanes:
                    assign[replacement] = lanes.pop()
            def stream_endpoint(key: str) -> str | None:
                return replacement if key in removed else key

            events = []
            for event in self.stream.events:
                rec = stream_endpoint(event.record_after)
                waits = tuple(_unique_keys(t for item in event.wait_before if (t := stream_endpoint(item)) and t != rec))
                if rec and waits:
                    events.append(replace(event, record_after=rec, wait_before=waits))
            self.stream = replace(self.stream, assignments=tuple(
                (key, value) for key, value in assign.items() if key not in removed
            ), events=tuple(events))
        self._update_topo_after_replace(removed, replacement)
        self._rebind_leases_after_replace(removed, replacement)

    def _assemble_fused_op(
        self, *, fused_id: str, spec: FuseRegion, ordered: tuple[OpSpec, ...], keys: set[str],
        kernel_for: Mapping[str, int], dependencies: Mapping[str, set[str]],
        boundary: tuple[tuple[str, str], ...], typed: tuple[TensorGeometry, ...],
        named: Mapping[str, str], cut: set[str], live: set[_PortKey],
        read: float, write: float, saved_aic: float = 0.0, saved_aiv: float = 0.0,
        fixpipe_bytes: float = 0.0,
    ) -> tuple[OpSpec, _PortNames]:
        tail = ordered[-1]
        matrix: dict[str, float] = {}
        for op in ordered:
            typed_flops = tuple((row.dtype.value, row.flops) for row in op.matrix_flops_typed)
            for dtype, amount in typed_flops or op.matrix_flops or (((op.dtype, op.flops),) if op.flops else ()):
                matrix[dtype] = matrix.get(dtype, 0) + amount
        typed_matrix = tuple(DTypeFlops(DTypeCode(dtype), flops) for dtype, flops in sorted(matrix.items())) if all(
            op.matrix_flops_typed or not (op.matrix_flops or op.flops) for op in ordered
        ) else ()
        link_scope = next((item.link_scope for item in ordered if item.link_bytes), tail.link_scope)
        boundary_abis = tuple(b.abi_id for b in spec.kernel_boundaries)
        abi = boundary_abis[0] if len(boundary_abis) == 1 else "+".join(boundary_abis)
        reserved = {name for _, name, _ in live} | set(tail.returns) | {"op", "out"}
        outputs: _PortNames = {}
        used: set[tuple[str, int]] = set()

        def output_order(item: _PortKey) -> tuple[bool, _PortKey]:
            return item[0] != tail.op_id, item

        for dep, name, version in sorted(live, key=output_order):
            port = name
            while (port, version) in used or (port != name and port in reserved):
                port = f"{port}__{dep}"
            outputs[dep, name, version] = port
            used.add((port, version))
        fused_outputs: list[TensorGeometry] = []
        for op in ordered:
            for tensor in op.ports.tensor_outputs:
                identity = _geometry_port(OpRef("atom", op.op_id), tensor)
                tensor_key = (op.op_id, identity.name, identity.version)
                if tensor_key in outputs:
                    fused_outputs.append(replace(
                        tensor, port=PortName(outputs[tensor_key]), producer=Slot.of(NodeId(fused_id)),
                    ))
        represented = {(port.port.value, port.data_version.value_or(0)) for port in fused_outputs}
        fused_outputs.extend(
            TensorGeometry(PortName(name), producer=Slot.of(NodeId(fused_id)), data_version=Slot.of(version))
            for (_, _, version), name in outputs.items() if (name, version) not in represented
        )
        law2_keys = [_law2_sibling_key(op, all_ops=self.ops) for op in ordered]
        is_law2_sibling_gemm = (
            len(ordered) >= 2 and len(set(kernel_for.values())) == 1
            and all(not (dependencies[op.op_id] & keys) for op in ordered)
            and all(k is not None for k in law2_keys) and len(set(law2_keys)) == 1
            and all(not any(prod_id in keys for prod_id, _, _ in k[0]) for k in law2_keys if k is not None)
        )
        fused_shape = (
            (int(ordered[0].local_shape[0]), sum(int(op.local_shape[1]) for op in ordered), int(ordered[0].local_shape[2]))
            if is_law2_sibling_gemm else tail.local_shape
        )
        fused_mte2 = sum(op.mte2_bytes for op in ordered) - read
        fused_mte3 = sum(op.mte3_bytes for op in ordered) - write
        fused_hbm = sum(op.hbm_bytes for op in ordered) - read - write
        provenance = tail.provenance
        for key, val in (
            ("abi_query_digest", spec.abi_query_digest),
            ("lowering_id", spec.lowering_id), ("lowering_sha256", spec.lowering_sha256),
        ):
            if val:
                provenance = provenance.with_entry(key, val)
        if spec.abi_verdict is not None:
            provenance = provenance.with_entry("abi_verdict_status", spec.abi_verdict.status)
            provenance = provenance.with_entry("abi_verdict_entry_id", spec.abi_verdict.matched_entry_id)
            provenance = provenance.with_entry("abi_verdict_manifest_sha256", spec.abi_verdict.probe_manifest_sha256)
        lowering = replace(tail.execution.lowering, law2_block_gemm=Slot.of(is_law2_sibling_gemm))
        execution = _fused_owner_execution(ordered, tail.execution, fused_mte2, saved_aic, saved_aiv)
        rewrite = replace(
            execution.rewrite.value, fusion_tier=Slot.of(op_enums.parse_fusion_tier(spec.fusion_tier)),
            backend_target=Slot.of(op_enums.parse_transport_backend(spec.backend_target)) if spec.backend_target else EMPTY_SLOT,
        )
        memory = replace(
            execution.memory,
            ub_peak_bytes=Slot.of(float(spec.ub_peak_bytes)) if spec.ub_peak_bytes > 0 else EMPTY_SLOT,
            ub_wall_bytes=Slot.of(float(spec.ub_wall_bytes)) if spec.ub_wall_bytes > 0 else EMPTY_SLOT,
        )
        execution = replace(execution, lowering=lowering, memory=memory, rewrite=Slot.of(rewrite))
        quant = replace(tail.quant, fixpipe_bytes=Slot.of(fixpipe_bytes) if fixpipe_bytes > 0 else EMPTY_SLOT)
        if is_law2_sibling_gemm:
            packed = [member.quant.packed_weight_bytes for member in ordered]
            weight_scales = [member.quant.weight_scale_bytes for member in ordered]
            act_scales = [member.quant.activation_scale_bytes for member in ordered]
            quant = replace(
                quant,
                packed_weight_bytes=Slot.of(sum(slot.value for slot in packed)) if all(slot.present for slot in packed) else EMPTY_SLOT,
                weight_scale_bytes=Slot.of(sum(slot.value for slot in weight_scales)) if all(slot.present for slot in weight_scales) else EMPTY_SLOT,
                activation_scale_bytes=Slot.of(max(slot.value for slot in act_scales)) if all(slot.present for slot in act_scales) else EMPTY_SLOT,
            )
            weights = [member.execution.operands.value_or(_EMPTY_OPERANDS).weight_bytes for member in ordered]
            weight_bytes = Slot.of(sum(slot.value for slot in weights)) if all(slot.present for slot in weights) else EMPTY_SLOT
            execution = replace(execution, operands=Slot.of(replace(
                execution.operands.value_or(_EMPTY_OPERANDS), weight_bytes=weight_bytes,
            )))
        group_axis = next((op.sharding.group_axis for op in ordered if op.sharding.group_axis.present), EMPTY_SLOT)
        def named_producer(key: str) -> Slot[NodeId]:
            return Slot.of(NodeId(named[key])) if key in named else EMPTY_SLOT

        ports = replace(
            tail.ports, tensor_inputs=typed, tensor_outputs=tuple(fused_outputs),
            activation_producer=named_producer("activation_producer"),
            payload_producer=named_producer("payload_producer"),
            topk_ids_producer=named_producer("topk_ids_producer"),
        )
        operands = execution.operands.value_or(_EMPTY_OPERANDS)
        operands = replace(
            operands, activation_scale_producer=named_producer("activation_scale_producer"),
            group_list_producer=named_producer("group_list_producer"),
            inverse_index_producer=named_producer("inverse_index_producer"),
        )
        matrix_contract = execution.matrix.value_or(_EMPTY_MATRIX)
        backing = matrix_contract.backing.value_or(_EMPTY_BACKING)
        backing = replace(backing, weight_scale_producer=named_producer("weight_scale_producer"))
        if backing != _EMPTY_BACKING or matrix_contract.backing.present:
            matrix_contract = replace(matrix_contract, backing=Slot.of(backing))
        execution = replace(
            execution,
            operands=Slot.of(operands) if operands != _EMPTY_OPERANDS or execution.operands.present else EMPTY_SLOT,
            matrix=Slot.of(matrix_contract) if matrix_contract != _EMPTY_MATRIX or execution.matrix.present else EMPTY_SLOT,
            moe=replace(execution.moe, mc2_active_mask_producer=named_producer("mc2_active_mask_producer")),
        )
        fused = replace(
            tail, op_id=fused_id, family="rewrite_fused", recipe=abi, source_boundary="",
            semantic_shape=fused_shape if is_law2_sibling_gemm else tail.semantic_shape,
            local_shape=fused_shape,
            padded_shape=fused_shape if is_law2_sibling_gemm else tail.padded_shape,
            launch_shape=fused_shape if is_law2_sibling_gemm else tail.launch_shape,
            returns=tuple(_unique_keys((*tail.returns, *(ref.name for ref in spec.preserve_ports),
                                        *outputs.values()))),
            flops=sum(op.flops for op in ordered),
            matrix_flops_typed=typed_matrix or dtype_flop_entries(sorted(matrix.items())), vector_ops=sum(op.vector_ops for op in ordered),
            link_bytes=sum(op.link_bytes for op in ordered), link_scope=link_scope,
            hbm_bytes=fused_hbm, mte2_bytes=fused_mte2, mte3_bytes=fused_mte3,
            ports=ports, quant=quant, execution=execution, provenance=provenance,
            sharding=replace(tail.sharding, group_axis=group_axis),
        )
        fused = apply_incoming_controls(fused, ordered, keys, boundary, self.ops)
        explicit = {port for op in ordered for port in input_port_entries(op)}
        fused = replace_input_ports(fused, tuple(port for port in boundary if port in explicit))
        return replace(fused, deps=tuple(_unique_keys((*fused.deps, *sorted(cut))))), outputs

    def fuse(self, edit: Edit, scenario: ResolvedScenario, spec: FuseRegion) -> _EditOutcome:
        members = tuple(self.resolve(ref) for ref in spec.members)
        keys = {op.op_id for op in members}
        if not members or len(members) != len(keys) or not spec.kernel_boundaries:
            raise ModelingError("rewrite_fusion_members_invalid")
        kernel_for = {}
        for index, kernel in enumerate(spec.kernel_boundaries):
            if not kernel.abi_id or not kernel.members:
                raise ModelingError("rewrite_empty_kernel_boundary")
            for ref in kernel.members:
                op_id = self.resolve(ref).op_id
                if op_id in kernel_for:
                    raise ModelingError("rewrite_duplicate_kernel_member")
                kernel_for[op_id] = index
        if keys != kernel_for.keys():
            raise ModelingError("rewrite_kernel_boundary_membership")
        assignments = dict(self.stream.assignments) if self.stream is not None else {}
        if len({(op.stage, op.phase, assignments.get(op.op_id, op.stream or MAIN_STREAM))
                for op in members}) != 1:
            raise ModelingError("rewrite_fusion_cross_execution_domain")
        if not self._is_convex(keys):
            raise ModelingError(f"NON_CONVEX_REGION:{edit.edit_id}")
        ordered = tuple(op for op in _topological(self.ops, dependencies=self._base_deps) if op.op_id in keys)
        dependencies = self._effective_deps_for(keys)
        if any(kernel_for[dep] > kernel_for[op.op_id]
               for op in ordered for dep in dependencies[op.op_id] if dep in keys):
            raise ModelingError("rewrite_kernel_boundary_dependency_order")
        boundary = tuple(_unique_keys(port for op in ordered
                         for port in (*full_operand_ports(op, self.ops), *input_port_entries(op))
                         if port[0] not in keys))
        typed = tuple(
            port for op in ordered for port in op.ports.tensor_inputs
            if not port.producer.present or port.producer.value.value not in keys
        )
        named = {
            key: dep for op in ordered for key, dep in _named_inputs(op).items()
            if dep not in keys and dep in self.ops
        }
        cut = {dep for op in ordered for dep in (*op.deps, *dependencies[op.op_id]) if dep not in keys}
        users = tuple(self.ops[cid] for cid in self._consumer_ids(keys) if cid in self.ops)
        declared_ports = {
            replace(_geometry_port(OpRef("atom", producer), port), name=name, version=version)
            for op in users for port in op.ports.tensor_inputs
            if port.producer.present and port.producer.value.value in keys
            for producer, name, version in (_tensor_source_key(port),)
        }
        declared = {(port.op.id, port.name, port.version) for port in declared_ports}
        retained_ports = {replace(ref, op=OpRef("atom", self.port(ref).op_id)) for ref in spec.preserve_ports}
        retained = {(port.op.id, port.name, port.version) for port in retained_ports}
        # A typed operand takes precedence over an inferred positional operand
        # for the same producer. Explicit positional operands remain distinct.
        typed_edges = {(op.op_id, port.producer.value.value) for op in users
                       for port in op.ports.tensor_inputs if port.producer.present and port.producer.value.value in keys}
        consumed = {(dep, _positional_name(dep, port), 0) for op in users
                    for dep, port in full_operand_ports(op, self.ops) if dep in keys
                    and ((op.op_id, dep) not in typed_edges or (dep, port) in input_port_entries(op))}
        named_outputs = {(dep, "output", 0) for op in users for dep in _named_inputs(op).values()
                         if dep in keys and (op.op_id, dep) not in typed_edges}
        live_out = consumed | declared | named_outputs
        readers = {dep for dep, _, _ in live_out}
        preserved = {dep for dep, _, _ in retained}
        if preserved - (keys | cut):
            raise ModelingError("rewrite_fusion_port_outside_cut")
        tail_id = ordered[-1].op_id
        if any(key[0] != tail_id for key in live_out - retained) or any(
            port.op.id != tail_id for port in declared_ports - retained_ports
        ):
            raise ModelingError("rewrite_fusion_live_out_unpreserved")
        if any(op.link_bytes for op in ordered) and len({op.link_scope for op in ordered if op.link_bytes}) > 1:
            raise ModelingError("rewrite_fusion_mixed_link_scopes")
        if (
            len(ordered) >= 2 and len(set(kernel_for.values())) == 1
            and not any(dependencies[op.op_id] & keys for op in ordered)
            and has_illegal_cross_precision_merge(ordered)
        ):
            raise ModelingError("rewrite_fusion_precision_abi_mismatch")
        fused_id = f"rewrite:{edit.edit_id}"
        if fused_id in self.ops:
            raise ModelingError(f"rewrite_duplicate_fused_id:{fused_id}")
        path = _path(scenario, self.replica, ordered[-1].stage)
        read, write, saved_aic, saved_aiv, fixpipe_b = _resident_savings_detail(
            ordered, kernel_for, preserved, readers, path, all_ops=self.ops,
        )
        live = live_out | {key for key in retained if key[0] in keys}
        fused, outputs = self._assemble_fused_op(
            fused_id=fused_id, spec=spec, ordered=ordered, keys=keys,
            kernel_for=kernel_for, dependencies=dependencies, boundary=boundary,
            typed=typed, named=named, cut=cut, live=live,
            read=read, write=write, saved_aic=saved_aic, saved_aiv=saved_aiv, fixpipe_bytes=fixpipe_b,
        )
        insertion = next(key for key in self.ops if key in keys)
        self.ops = {key: item for previous, op in self.ops.items() for key, item in (
            ((fused_id, fused), (previous, op)) if previous == insertion else ((previous, op),))}
        self._reindex_op_inputs(fused_id)
        self.replace_nodes(keys, fused_id, outputs)
        self.absorbed[fused_id] = tuple(atom for op in ordered
                                        for atom in self.absorbed.pop(op.op_id, (op.op_id,)))
        self.tiers[fused_id] = spec.fusion_tier
        for key in keys:
            self.tiers.pop(key, None)
        return tuple(op.op_id for op in ordered), (fused_id,)

    def hoist(self, spec: HoistOrDeduplicate) -> _EditOutcome:
        members = tuple(self.resolve(ref) for ref in spec.targets)
        if not members or len({op.op_id for op in members}) != len(members):
            raise ModelingError("rewrite_hoist_targets_invalid")
        ids = tuple(op.op_id for op in members)
        if spec.scope == "device_group_list_elide_d2h":
            for op in members:
                transport = op.execution.transport.value_or(_EMPTY_TRANSPORT)
                if not (transport.device_group_list_elide_d2h.value_or(False)
                        or op.family in {"split", "routing", "router"} | _HOST_SYNC_FAMILIES):
                    raise ModelingError(f"rewrite_d2h_ineligible:{op.op_id}")
                if op.family in _HOST_SYNC_FAMILIES:
                    if (len(op.deps) != 1 or op.deps[0] not in self.ops or op.flops
                            or op.matrix_flops or op.vector_ops or op.link_bytes):
                        raise ModelingError(f"rewrite_d2h_dependency_unbound:{op.op_id}")
                    source, = op.deps
                    self.ops[source] = _with_device_group_list(self.ops[source])
                    self.replace_nodes({op.op_id}, source)
                    continue
                self.ops[op.op_id] = _with_device_group_list(op, elide_d2h=True)
            self.elided.extend(ids)
            return ids, tuple(key for key in ids if key in self.ops)
        if any(op.link_bytes or op.execution.rewrite.value_or(_EMPTY_REWRITE).state_effect.value_or(False)
               or op.op_id in self.absorbed for op in members):
            raise ModelingError("rewrite_hoist_effectful")
        if spec.scope == "load_time":
            initialized = set(self.hoisted)
            for op in _topological(self.ops, dependencies=self._base_deps):
                if _immutable(op) and self._base_deps[op.op_id] <= initialized:
                    initialized.add(op.op_id)
            if set(ids) - initialized:
                raise ModelingError("rewrite_load_time_dynamic_input")
            self.replace_nodes(set(ids), None)
            self.hoisted.extend(ids)
            return ids, ()
        def signature(op: OpSpec) -> str:
            return _json_digest(replace(op, op_id="").semantic_projection(), default=_schema_digest_default)
        expected = signature(members[0])
        if any(not op.execution.rewrite.value_or(_EMPTY_REWRITE).pure.value_or(False) or signature(op) != expected
               for op in members):
            raise ModelingError("rewrite_cse_signature_mismatch")
        canonical = next(key for key in self.ops if key in ids)
        deleted = tuple(key for key in ids if key != canonical)
        self.replace_nodes(set(deleted), canonical)
        return deleted, (canonical,)
def replay_ops(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    replay = []
    for op in ops:
        rewrite = op.execution.rewrite
        if rewrite.present and rewrite.value.fuse_regions:
            op = op.with_execution(replace(op.execution, rewrite=Slot.of(replace(rewrite.value, fuse_regions=()))))
        replay.append(op)
    return tuple(replay)


def _immutable(op: OpSpec) -> bool:
    rewrite = op.execution.rewrite.value_or(_EMPTY_REWRITE)
    return (rewrite.constant.value_or(False) or rewrite.immutable.value_or(False)
            or rewrite.load_time.value_or(False) or op.family == "constant") and not (
        op.link_bytes or rewrite.state_effect.value_or(False)
    )
class _LanePoolOwners(Protocol):
    @property
    def isolation(self) -> str: ...

    @property
    def aic(self) -> tuple[int, ...]: ...

    @property
    def aiv(self) -> tuple[int, ...]: ...

    @property
    def pool_aic(self) -> tuple[int, ...]: ...

    @property
    def pool_aiv(self) -> tuple[int, ...]: ...

    @property
    def aic_limit(self) -> int: ...

    @property
    def aiv_limit(self) -> int: ...


def _lane_pool_unit_ids(lane_owners: _LanePoolOwners | None, pool: str, total_units: int) -> tuple[int, ...]:
    """Resolve physical pool unit IDs owned by ``lane_owners`` for ``pool``."""
    count = max(1, int(total_units))
    if lane_owners is None:
        return tuple(range(count))
    if pool in {"l1", "l0a", "l0b", "l0c"}:
        if lane_owners.isolation == "disjoint" and lane_owners.aic:
            return tuple(int(u) for u in lane_owners.aic)
        pool_ids = tuple(int(u) for u in lane_owners.pool_aic) if lane_owners.pool_aic else tuple(range(count))
        lim = int(lane_owners.aic_limit) if lane_owners.aic_limit else len(pool_ids)
        return pool_ids[:max(1, min(lim, len(pool_ids)))]
    if pool == "ub":
        if lane_owners.isolation == "disjoint" and lane_owners.aiv:
            return tuple(int(u) for u in lane_owners.aiv)
        pool_ids = tuple(int(u) for u in lane_owners.pool_aiv) if lane_owners.pool_aiv else tuple(range(count))
        lim = int(lane_owners.aiv_limit) if lane_owners.aiv_limit else len(pool_ids)
        return pool_ids[:max(1, min(lim, len(pool_ids)))]
    return tuple(range(count))


def _prefetch(draft: _RankDraft, edit: Edit, scenario: ResolvedScenario, spec: WeightPrefetch) -> _EditOutcome:
    target = draft.port(spec.target_port, include_inputs=True)
    anchor = draft.port(spec.window_anchor)
    if spec.target_port.name != "weight":
        raise ModelingError("rewrite_prefetch_static_weight_required")
    if target.stage != anchor.stage or target.op_id == anchor.op_id:
        raise ModelingError("rewrite_prefetch_window_invalid")
    ordered = {op.op_id: i for i, op in enumerate(_topological(draft.ops, dependencies=draft._base_deps))}
    if ordered[anchor.op_id] >= ordered[target.op_id]:
        raise ModelingError("rewrite_prefetch_anchor_not_ready")
    weight = _static_weight_value(target).value_or(0)
    if (not isfinite(weight) or weight <= 0
            or _has_dynamic_weight(target) or spec.target_port.version != 0):
        raise ModelingError("rewrite_prefetch_static_weight_required")
    if spec.max_bytes is not None and (type(spec.max_bytes) is not int or spec.max_bytes < 0):
        raise ModelingError("rewrite_prefetch_max_bytes_invalid")
    if any(lease.target_op == target.op_id for lease in draft.leases):
        raise ModelingError("rewrite_prefetch_duplicate_target")
    die = _die(scenario, draft.replica, target.stage)
    path = _path(scenario, draft.replica, target.stage)
    if draft.stream is not None:
        assignments = dict(draft.stream.assignments)
        lane = assignments.get(target.op_id, target.stream or MAIN_STREAM)
    else:
        lane = target.stream or MAIN_STREAM
    lane_owners = bind_stream_owners(draft.stream, path).get(lane) if draft.stream is not None else None
    unit_ids = _lane_pool_unit_ids(lane_owners, spec.pool, max(1, int(die.pool_units(spec.pool))))
    units = len(unit_ids)
    cap = path.usable_bytes(spec.pool) * units
    limit = cap if spec.max_bytes is None else min(cap, spec.max_bytes)
    amount = min(int(weight), int(target.hbm_bytes), limit)
    if amount:
        draft.leases.append(PrefetchLease(
            edit.edit_id, target.op_id, spec.target_port.name,
            anchor.op_id, spec.pool, amount, replica=draft.replica,
            physical_units=units, physical_unit_ids=unit_ids,
        ))
    return ((target.op_id,) if amount else ()), (target.op_id,)
def _quantize(draft: _RankDraft, spec: QuantizeContract, scenario: ResolvedScenario) -> _EditOutcome:
    if spec.group_size is not None and spec.group_size < 0:
        raise ModelingError("rewrite_quant_group_invalid")
    for dtype in (spec.w_dtype, spec.a_dtype, spec.kv_dtype):
        if dtype is not None:
            dtype_bytes(dtype)
    if spec.scale_dtype is not None and spec.scale_dtype != "":
        dtype_bytes(spec.scale_dtype)
    model_quant = scenario.case.model.quant
    contract = model_quant.value if model_quant.present else None
    if contract is not None:
        declared = (contract.weight_format, contract.activation_format, contract.kv_dtype)
        if declared != (spec.w_dtype, spec.a_dtype, spec.kv_dtype) or (
            spec.group_size is not None and spec.group_size != contract.activation_group_size
        ) or (spec.scale_dtype is not None and spec.scale_dtype != contract.activation_scale_format):
            raise ModelingError("rewrite_quant_precision_mismatch")
    active = set(spec.scope) - set(spec.exclusions)
    found = []
    for op in draft.ops.values():
        rewrite = op.execution.rewrite.value_or(_EMPTY_REWRITE)
        scopes = {op.op_id, op.family, *rewrite.model_scope.entries, *rewrite.quant_scope.entries}
        if not (scopes & active) or scopes.intersection(spec.exclusions):
            continue
        quant = op.quant
        declared_formats = (
            (quant.weight_format.text_or(""), spec.w_dtype),
            (quant.weight_dtype.value.value if quant.weight_dtype.present else "", spec.w_dtype),
            (quant.activation_format.value.value if quant.activation_format.present else "", spec.a_dtype),
            (quant.kv_cache_dtype.value.value if quant.kv_cache_dtype.present else "", spec.kv_dtype),
        )
        if any(actual and actual != expected for actual, expected in declared_formats):
            raise ModelingError(f"rewrite_quant_precision_mismatch:{op.op_id}")
        if contract is None and op.flops and op.dtype not in {spec.w_dtype, spec.a_dtype}:
            raise ModelingError(f"rewrite_quant_precision_mismatch:{op.op_id}")
        found.append(op.op_id)
    return tuple(found), tuple(found)
def _schedule(
    draft: _RankDraft, spec: StreamSchedule, scenario: ResolvedScenario, all_ids: set[str],
) -> _EditOutcome:
    def present(ref: OpRef) -> bool:
        return ref.id in (draft.ops if ref.kind == "atom" else draft.handles)

    assignments = tuple((draft.resolve(ref).op_id, lane)
                        for ref, lane in spec.assignments if present(ref))
    events = []
    for event in spec.events:
        endpoints = {event.record_after, *event.wait_before}
        if endpoints <= draft.ops.keys():
            events.append(event)
        elif endpoints & draft.ops.keys() or endpoints - all_ids:
            raise ModelingError(f"rewrite_stream_event_endpoint_missing:{event.event_id}")
    plan = StreamPlan(draft.replica, spec.lanes, assignments, tuple(events))
    for stage in {op.stage for op in draft.ops.values()}:
        bind_stream_owners(plan, _path(scenario, draft.replica, stage))
    _check_stream(_topological(draft.ops, dependencies=draft._base_deps), plan)
    draft.stream = plan
    draft._topo_pos = None
    return tuple(key for key, _ in assignments), ()
def _target_edit(
    draft: _RankDraft, edit: Edit, scenario: ResolvedScenario, spec: SelectTemplate | PipelineTiles | CollectiveTransform,
) -> _EditOutcome:
    target = draft.resolve(spec.target)
    key = target.op_id
    rewrite = target.execution.rewrite.value_or(_EMPTY_REWRITE)
    if isinstance(spec, SelectTemplate):
        params = {param.name: param.value for param in spec.params}
        if (not spec.template_id or len(params) != len(spec.params)
                or any(type(key) is not str or type(value) not in {str, int, bool}
                       for key, value in params.items())):
            raise ModelingError("rewrite_template_params_invalid")
        uses_simt = params.get("uses_simt")
        rewrite = replace(
            rewrite, template_id=Slot.of(KernelId(spec.template_id)),
            template_param_uses_simt=Slot.of(uses_simt) if isinstance(uses_simt, bool) else EMPTY_SLOT,
        )
        draft.ops[key] = target.with_execution(replace(target.execution, rewrite=Slot.of(rewrite)))
        draft.templates.append(TemplateBinding(
            edit.edit_id, key, spec.tier, spec.template_id, spec.params, replica=draft.replica,
        ))
    elif isinstance(spec, PipelineTiles):
        tile = spec.tile_spec
        if isinstance(tile, VariantRef):
            variant = next((item for item in rewrite.tile_variants if item.variant_id == tile.variant_id), None)
            if variant is None:
                raise ModelingError(f"rewrite_tile_variant_unknown:{tile.variant_id}")
            tile = _tile_pipeline(variant)
        if tile is None and spec.cohort_split == "none":
            return (), (key,)
        if spec.cohort_split == "dbo_2cohort":
            if target.family not in _DBO_FAMILIES:
                raise ModelingError(f"rewrite_dbo_family_unsupported:{target.family}")
            matrix = target.execution.matrix.value_or(_EMPTY_MATRIX)
            rows = matrix.routed_rows.value_or(target.local_shape[0] if target.local_shape else 0)
            if target.execution.lowering.matrix_group_rows:
                rows = sum(target.execution.lowering.matrix_group_rows)
            if rows // 2 <= 0:
                raise ModelingError(f"rewrite_dbo_empty_cohort:{key}")
        if tile is not None:
            _, candidate = _solve_tiles(scenario, draft.replica, target, tile, draft.stream)
            rewrite = replace(rewrite, tile_uses_simt=Slot.of(candidate.uses_simt))
            draft.ops[key] = target.with_execution(replace(target.execution, rewrite=Slot.of(rewrite)))
        draft.tiles.append(TileBinding(edit.edit_id, key, spec.cohort_split, tile, replica=draft.replica))
    elif isinstance(spec, CollectiveTransform):
        if not (target.link_bytes > 0 or target.family in _COLLECTIVE_FAMILIES):
            raise ModelingError(f"rewrite_collective_target_invalid:{key}")
        if not spec.mode or not any(link.name == spec.topology_route for link in scenario.case.machine.links):
            raise ModelingError(f"rewrite_collective_route_unknown:{spec.topology_route}")
        transport = target.execution.transport.value_or(_EMPTY_TRANSPORT)
        collective = replace(
            transport.collective.value_or(_EMPTY_COLLECTIVE), topology_route=Slot.of(spec.topology_route),
        )
        draft.ops[key] = target.with_execution(replace(
            target.execution, transport=Slot.of(replace(transport, collective=Slot.of(collective))),
        ))
        draft.collectives.append(CollectiveRewriteRecord(
            edit.edit_id, key, spec.mode, spec.topology_route, replica=draft.replica,
        ))
    return (key,), (key,)
def _execute(draft: _RankDraft, edit: Edit, scenario: ResolvedScenario, all_ids: set[str]) -> _EditOutcome:
    match edit.operation:
        case EllipsisType():
            raise ModelingError(f"rewrite_edit_operation_invalid:{edit.edit_id}")
        case FuseRegion() as spec:
            return draft.fuse(edit, scenario, spec)
        case HoistOrDeduplicate() as spec:
            return draft.hoist(spec)
        case WeightPrefetch() as spec:
            return _prefetch(draft, edit, scenario, spec)
        case StreamSchedule() as spec:
            return _schedule(draft, spec, scenario, all_ids)
        case QuantizeContract() as spec:
            return _quantize(draft, spec, scenario)
        case spec:
            return _target_edit(draft, edit, scenario, spec)

def _apply_edit(edit: Edit, drafts: list[_RankDraft], scenario: ResolvedScenario) -> tuple[EditReceipt, tuple[str, ...]]:
    refs = tuple(_schema_references(edit.operation))
    if any(ref.kind == "atom" and not any(ref.id in d.ops for d in drafts) for ref in refs):
        raise ModelingError(f"rewrite_unresolved_atom:{edit.edit_id}")
    all_ids = (
        {key for draft in drafts for key in draft.ops}
        if isinstance(edit.operation, StreamSchedule)
        else set()
    )
    affected: dict[str, None] = {}
    results: dict[str, None] = {}
    eligible = 0
    for draft in drafts:
        if refs and not isinstance(edit.operation, StreamSchedule) and not all(
            ref.id in (draft.ops if ref.kind == "atom" else draft.handles) for ref in refs
        ):
            continue
        eligible += 1
        touched, output = _execute(draft, edit, scenario, all_ids)
        draft.handles[edit.edit_id] = output
        affected.update(_unique_keys(touched))
        results.update(_unique_keys(output))
    if not eligible:
        raise ModelingError(f"rewrite_no_matching_rank:{edit.edit_id}")
    operation = edit.operation
    changes_streams = isinstance(operation, StreamSchedule) and (operation.events or operation.lanes != (StreamLane(MAIN_STREAM),)
                                    or scenario.stream_plans or any(op.stream not in {"", MAIN_STREAM}
                                        for rank in scenario.atomic_ops for op in rank.ops))
    status: Literal["applied", "noop"] = "applied" if affected or changes_streams else "noop"
    return EditReceipt(edit.edit_id, type(edit.operation).__name__, status, tuple(affected)), tuple(results)


@memoized_operation
def apply_plan(plan: RewritePlan, scenario: ResolvedScenario) -> AppliedPlan:
    """Apply dependency-ordered edits with atomic publication of each named bundle."""
    # An empty plan has no atom or workload references to bind.
    if plan.edits:
        if plan.base_graph_sha256 != scenario.base_graph_sha256:
            raise ModelingError("rewrite_digest_mismatch:base_graph_sha256")
        if plan.framing_sha256 != scenario.framing_sha256:
            raise ModelingError("rewrite_digest_mismatch:framing_sha256")
    streams = {stream.rank: stream for stream in scenario.stream_plans}
    drafts = [_RankDraft(entry, streams.get(entry.replica)) for entry in scenario.atomic_ops]
    receipts, handles, quantized = [], [], []
    rejected: set[str] = set()
    for transaction in _edit_transactions(plan.edits):
        bundle = transaction[0].bundle_id
        candidate = [draft.fork() for draft in drafts] if bundle is not None else drafts
        results: list[tuple[EditReceipt, tuple[str, ...]]] = []
        try:
            for edit in transaction:
                if _edit_dependencies(edit) & rejected:
                    raise ModelingError(f"rewrite_rejected_dependency:{edit.edit_id}")
                results.append(_apply_edit(edit, candidate, scenario))
            if bundle is not None:
                for draft in candidate:
                    draft.executable(edited=True)
        except ModelingError as error:
            if bundle is None and not (_edit_dependencies(transaction[0]) & rejected):
                raise
            for edit in transaction:
                rejected.add(edit.edit_id)
                receipts.append(EditReceipt(edit.edit_id, type(edit.operation).__name__, "rejected", (), str(error)))
            continue
        drafts = candidate
        for edit, (receipt, output) in zip(transaction, results, strict=True):
            receipts.append(receipt)
            handles.append(EditHandle(edit.edit_id, output))
            if isinstance(edit.operation, QuantizeContract) and receipt.affected_ops:
                quantized.append(edit.operation)

    executable = tuple(RankOps(draft.replica, draft.executable(edited=bool(plan.edits))) for draft in drafts)

    def collect(read: Callable[[_RankDraft], Iterable[_Collected]]) -> tuple[_Collected, ...]:
        seen_vals: list[_Collected] = []
        for draft in drafts:
            seen_vals.extend(v for v in read(draft) if v not in seen_vals)
        return tuple(seen_vals)

    hoisted_sites = tuple(
        _unique_keys((draft.replica, oid) for draft in drafts for oid in draft.hoisted)
    )
    elided_sites = tuple(
        _unique_keys((draft.replica, oid) for draft in drafts for oid in draft.elided)
    )
    return AppliedPlan(
        plan, plan_sha256(plan), scenario.scenario_sha256, executable,
        tuple(draft.stream for draft in drafts if draft.stream is not None),
        tuple(handles), tuple(receipts),
        tuple(_unique_keys(AbsorbedRegion(region, atoms) for draft in drafts for region, atoms in draft.absorbed.items())),
        collect(lambda draft: draft.leases), collect(lambda draft: draft.templates),
        collect(lambda draft: draft.tiles), collect(lambda draft: draft.hoisted),
        collect(lambda draft: draft.elided), tuple(quantized), collect(lambda draft: draft.collectives),
        tuple(_unique_keys(RegionTier(region, tier) for draft in drafts for region, tier in draft.tiers.items())),
        hoisted_load_time_sites=hoisted_sites,
        elided_d2h_sites=elided_sites,
    )

apply = apply_plan

__all__ = (
    "ResolvedScenario", "EditReceipt", "PrefetchLease", "TemplateBinding", "TileBinding",
    "CollectiveRewriteRecord", "EditHandle", "AbsorbedRegion", "RegionTier", "InPlaceAlias",
    "AppliedPlan", "resolve_scenario", "apply_plan", "apply",
)
