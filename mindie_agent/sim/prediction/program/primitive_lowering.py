# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower calibrated L0 primitives into the shared finite execution engine.

[Role] Bind primitive geometry, service bands, placement, STARS descriptor
  queues, collective framing, and causal dependencies for P01..P20 onto the
  shared discrete-event ``Engine``.
[Invariants] Keep serialized delays separate from work and retain native units.
[Timeouts & Locks] Finite host-side lowering with no locks or device waits.
[Side-Effect Policy] Lowering previews memory state. Submission changes only the
  caller's engine and commits memory admission when its access becomes ready.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from graphlib import TopologicalSorter
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Never,
    Protocol,
    Required,
    TypeAlias,
    TypedDict,
    TypeGuard,
    Unpack,
    overload,
    runtime_checkable,
)
from weakref import WeakKeyDictionary

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.ir.total_values import JsonNull as JsonNull
from mindie_agent.sim.prediction.collectives.ports import RootComplexKey
from mindie_agent.sim.prediction.collectives.protocol import (
    frame_wire_bytes as _protocol_frame_wire_bytes,
)
from mindie_agent.sim.prediction.collectives.transport import DEFAULT_MAX_PHYSICAL_CHUNKS
from mindie_agent.sim.prediction.program.binding import RecipeContext, _burst_rule
from mindie_agent.sim.prediction.program.catalog import submit_pipeline_catalog
from mindie_agent.sim.prediction.program.stages import (
    PIPELINE_UNROLL_LIMIT,
    KernelProgram,
    Program,
    Stage,
    scope_allocations,
)
from mindie_agent.sim.prediction.runtime.engine import Engine, Event, Resource
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView, bind_memory_access
from mindie_agent.sim.prediction.runtime.memory_physics import (
    CACHE_POLICY_DISABLE,
    CACHE_POLICY_NORMAL,
    DEFAULT_L2_GRANULE_BYTES,
    DEFAULT_SECTOR_BYTES,
    AddressRun,
    AddressRunPlan,
    BoundAccess,
    BurstTurnRule,
    ByteLedger,
    CachePolicy,
    ConstraintTerm,
    CounterTerm,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
    VisibilityContract,
)
from mindie_agent.sim.prediction.runtime.prepared_terms import (
    BoundVectorOp,
    VectorInstructionGroup,
    bind_vector_groups,
)
from mindie_agent.sim.prediction.runtime.ring_buffer import (
    GenerationEvents,
    RingBuffer,
    lower_generation,
)
from mindie_agent.sim.prediction.runtime.state import _AccessState
from mindie_agent.sim.prediction.runtime.tile_solver import DEFAULT_INST_BLOCK_DIM
from mindie_agent.sim.prediction.streams import apply_stream_owners_to_program, bind_stream_owners
from mindie_agent.sim.primitives.loader import (
    RateRole,
    _declared_mode,
    _optional_rate,
    _simulation_warnings,
)
from mindie_agent.sim.primitives.loader import (
    _nonnegative_int as _int,
)
from mindie_agent.sim.primitives.schema import (
    PRIMITIVE_IDS,
    PrimitiveCell,
    PrimitiveModeValue,
    PrimitiveTable,
)
from mindie_agent.sim.schema.common import (
    ModelingError,
    UnmodeledCapabilityError,
    align_up,
    dtype_bytes,
)
from mindie_agent.sim.schema.datapath import (
    GENERIC_ARCH_ID,
    DatapathCapabilitySpec,
    KernelBufferUse,
    OwnerSelection,
    TileSelection,
)
from mindie_agent.sim.schema.device_input import (
    MemoryAccessBurstPenalty,
    MemoryAccessSpec,
    StarsSpec,
)
from mindie_agent.sim.schema.hardware_links import CollectiveBandSpec
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan

from ..runtime.host_submission import StarsDescriptorQueue, resolve_stars_launch_eligibility

BYTES_PER_S_TO_MS = 1.0 / 1000.0
NS_TO_MS = 1e-6
US_TO_MS = 1e-3
MS_PER_SECOND = 1000.0
FRACTAL_BYTES = 512
FRACTAL_DIM = DEFAULT_INST_BLOCK_DIM
L0C_ACCUMULATOR_BYTES = 4
FIXPIPE_OUTPUT_BYTES_PER_CYCLE = 128
FIXPIPE_INPUT_BYTES_PER_CYCLE = 256
FIXPIPE_NZ2DN_STRIDED_DIVISOR = 4
PIPE_M_BARRIER_FRACTALS = 10
VECTOR_WIDTH_BYTES = 256
MX_SCALE_GROUP = 32
LOAD_DATA_BYTES_PER_CYCLE = 256
MX_SCALE_BYTES_PER_CYCLE = 32
MIB = 1024 ** 2
SORT_BLOCK_ELEMS = 32
UB_BLOCK_BYTES = 32
SORTALL_LENGTHS = (64, 128, 256, 512, 1024, 2048)
_SORT_ALGORITHMS = frozenset({"sort32_mrgsort4", "masked_hist256"})
MERGE_FAN_IN = 4
HISTOGRAM_TRUNK_ELEMS = 16384
HISTOGRAM_BINS = 256
SIMT_WARP_THREADS = 32
SIMT_THREAD_LIMITS = {"tla_dsl": 2048, "catlass": 1024}
SIMT_WARP_SCHEDULERS = 4
SIMT_REGISTER_FILE_BYTES = 128 * 1024
SIMT_REGISTER_BYTES = 4
INTRACORE_EVENT_IDS = 8
INTRACORE_SYSTEM_EVENT_START = 6
INTER_BLOCK_IDS = {"aiv": 8, "aic": 9}
SUBBLOCK_BARRIER_ID = 10
PAIRED_EVENT_IDS = 16
INTRA_BLOCK_MODE = 4
INTRA_BLOCK_PAIRED_AIVS = 2
REVERSE_DEPTH = 15
HW_MUTEX_IDS = 32
CATLASS_MUTEX_BUDGET = 28
SIMT_REGISTER_LIMIT = 127
SIMT_REGISTER_THREAD_TIERS = (256, 512, 1024, 2048)
SIMT_DCACHE_SECTOR_BYTES = 128
TOKEN_FRAME_PAYLOAD_BYTES = 480
TOKEN_FRAME_WIRE_BYTES = 512
_FRAME_POLICIES = ("exact_plus_header", "pad_full_frame")
ShortFramePolicy = Literal["exact_plus_header", "pad_full_frame"]
_ROW_FALLBACKS = {
    "vec_issue": ("vec_issue", "pipe_v_issue", "vector"), "vec_alu": ("vec_alu", "reg_alu_lanes", "vector"),
    "vec_sfu": ("vec_sfu", "reg_special_lanes", "vector"), "vec_reduce": ("vec_reduce", "reg_reduce_lanes", "vector"),
    "vbitsort32": ("vbitsort32", "vector"), "vmrgsort4": ("vmrgsort4", "vector"),
    "vhist256": ("vhist256", "vector"), "simt": ("simt", "vector"),
}
_Dependencies: tuple[str, ...] = ()
_ReadyEvents: tuple[Event, ...] = ()
_StageValue = bool | int | float | str
_LiveAccess = tuple[str, MemoryAccessPattern, HbmBusSpec]
_RequiredResources = tuple[tuple[str, float, str, int], ...]
_AccessPattern = MemoryAccessPattern | Callable[[], MemoryAccessPattern]
_AccessMemory = AdmissionMemoryView | _AccessState


@dataclass(frozen=True, slots=True)
class _StarsWork:
    resource: str
    amount: float


@dataclass(frozen=True, slots=True)
class _StarsDescriptor:
    replay_id: int
    stream_id: str
    host_submit_ms: float
    work: tuple[_StarsWork, ...] = ()


@dataclass(frozen=True, slots=True)
class _StarsPlan:
    die: int
    namespace: str
    descriptors: tuple[_StarsDescriptor, ...]


class _SubmitBoundAccess(Protocol):
    def __call__(
        self, name: str, bound: BoundAccess, *, after: Sequence[Event],
        memory_state: _AccessMemory | None, pattern: _AccessPattern | None,
    ) -> Event: ...
_Direction = Literal["read", "write"]
_CopyPipe = Literal["mte2_aic", "mte2_aiv", "mte3", "fixpipe"]
_VectorPipe = Literal["vec_alu", "vec_sfu", "vec_reduce"]
_JsonInput = JsonValue | FrozenJsonMapping | tuple["FrozenJsonValue", ...]
_ENGINE_STARS_QUEUES: WeakKeyDictionary[Engine, dict[tuple[str, str], StarsDescriptorQueue]] = WeakKeyDictionary()


class _AddressRunFields(TypedDict, total=False):
    base_byte: Required[int]
    rows: Required[int]
    row_bytes: Required[int]
    stride_bytes: Required[int]
    layout: str
    proven_alias_group: Slot[str]


class _ReuseKeyFields(TypedDict, total=False):
    die: Required[int]
    backing_allocation: Required[str]
    tensor_version: Required[int]
    reuse_stream: str


class _VisibilityFields(TypedDict, total=False):
    producer_event: str
    scope: Literal["owner", "die", "device", "host"]
    live_out: bool
    private_workspace: bool
    proven_alias: bool


class _VectorGroupFields(TypedDict, total=False):
    group_id: Required[str]
    pipe: Required[_VectorPipe]
    count: Required[int]
    issue_slots: int
    initiation_cycles: int
    result_latency_cycles: int
    dependencies: tuple[str, ...]
    owner: int
    last_issue_mark: bool


class _MutexEntry(TypedDict, total=False):
    addr: _JsonInput
    coord: _JsonInput
    work: Mapping[str, float]
    duration_ms: int | float | str


class _DescriptorFields(TypedDict, total=False):
    replay: int | float | str
    stream: _JsonInput
    host_submit_ns: int | float | str
    work: Mapping[str, float]


_RunInput = AddressRunPlan | Sequence[AddressRun | _AddressRunFields]
_GroupInput = Sequence[VectorInstructionGroup | _VectorGroupFields]
_PeerPayloads = Mapping[int | str, float]
_WorkingSetSweep = Mapping[int | str, float]
_BurstRuleInput = BurstTurnRule | MemoryAccessBurstPenalty | _JsonInput
_BurstRules = Sequence[_BurstRuleInput]
_BurstRuleRecord: TypeAlias = "BurstTurnRule | MemoryAccessBurstPenalty | Mapping[str, JsonValue | FrozenJsonValue]"
_PrimitiveParameter: TypeAlias = (
    _JsonInput | _RunInput | _GroupInput | _ReuseKeyFields | _VisibilityFields | ReuseKey
    | VisibilityContract | MemoryAccessPattern | Sequence[_PeerPayloads] | _PeerPayloads
    | Sequence[Mapping[str, _MutexEntry]] | Sequence[_DescriptorFields] | Program | StreamPlan
    | OwnerSelection | _BurstRules | Mapping[int | str, str] | Mapping[str, str]
    | Sequence[tuple[int | str, int | str]]
)


class _MemoryBindOptions(TypedDict):
    hbm_bus: HbmBusSpec
    burst_rules: tuple[BurstTurnRule, ...]
    copy_hit_bytes_per_ms: float
    copy_miss_bytes_per_ms: float
    l2_bytes_per_ms: float


def _primitive_integer(value: _PrimitiveParameter | PrimitiveModeValue | None, label: str, minimum: int = 0) -> int:
    if type(value) is not int:
        raise ModelingError(f"primitive_integer_invalid:{label}")
    return _int(value, label, minimum)


def _primitive_mode(cell: PrimitiveCell, mode: _PrimitiveParameter | None) -> Slot[str]:
    return _declared_mode(cell, mode) if isinstance(mode, str) else EMPTY_SLOT


def _ceil(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


class _WireBandParser(Protocol):
    def __call__(self, raw: Mapping[str, _PrimitiveParameter | None], /) -> CollectiveBandSpec: ...


class _WireBandFactory(Protocol):
    def __call__(self, **fields: _PrimitiveParameter | None) -> _FramedCollectiveBand: ...


@dataclass(frozen=True, slots=True)
class _FramedCollectiveBand(CollectiveBandSpec):
    short_final_frame_policy: ShortFramePolicy = "exact_plus_header"

    def __post_init__(self) -> None:
        CollectiveBandSpec.__post_init__(self)
        if self.short_final_frame_policy not in _FRAME_POLICIES:
            raise ModelingError("primitive_short_frame_policy_invalid")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, _PrimitiveParameter | None]) -> _FramedCollectiveBand:
        # CollectiveBandSpec reads its scalar fields from this shared wire mapping.
        parse_band: _WireBandParser = partial(CollectiveBandSpec.from_mapping)
        base = parse_band(raw)
        # Keep the primitive's wire-field forwarding and the inherited validation order.
        build: _WireBandFactory = cls.__call__
        return build(**{
            **base.to_dict(),
            "short_final_frame_policy": raw.get("short_final_frame_policy", "exact_plus_header"),
        })

    def wire_bytes_for(self, payload_bytes: float) -> tuple[int, int]:
        if isinstance(payload_bytes, float) and payload_bytes.is_integer():
            payload_bytes = int(payload_bytes)
        if (
            any(type(v) is not int for v in (payload_bytes, self.payload_bytes_per_frame, self.wire_bytes_per_frame))
            or payload_bytes < 0
        ):
            raise ModelingError("primitive_frame_geometry_invalid")
        frames, wire_total = _protocol_frame_wire_bytes(payload_bytes, self)
        return int(round(wire_total)), int(frames)

    def to_dict(self) -> JsonObject:
        return {**CollectiveBandSpec.to_dict(self), "short_final_frame_policy": self.short_final_frame_policy}


def frame_wire_bytes(
    payload_bytes: int, payload_bytes_per_frame: int, wire_bytes_per_frame: int,
    short_final_frame_policy: ShortFramePolicy = "exact_plus_header",
) -> tuple[int, int]:
    """Return exact wire bytes and frame count, sharing production protocol framing."""
    payload, size, wire = payload_bytes, payload_bytes_per_frame, wire_bytes_per_frame
    if any(type(value) is not int for value in (payload, size, wire)) or payload < 0 or not 1 <= size <= wire:
        raise ModelingError("primitive_frame_geometry_invalid")
    if short_final_frame_policy not in _FRAME_POLICIES:
        raise ModelingError("primitive_short_frame_policy_invalid")
    band = _FramedCollectiveBand.from_mapping({
        "payload_bytes_per_frame": size,
        "wire_bytes_per_frame": wire,
        "evidence_id": "frame_wire_bytes",
        "short_final_frame_policy": short_final_frame_policy,
    })
    frames, wire_total = _protocol_frame_wire_bytes(payload, band)
    return int(round(wire_total)), int(frames)


def _submit_stars_plan(
    engine: Engine, stars_spec: StarsSpec, stars_plan: _StarsPlan, after: Sequence[Event], name: str,
) -> Event:
    """Submit a descriptor sequence through production ``StarsDescriptorQueue``."""
    die, ns = stars_plan.die, stars_plan.namespace
    scope_key = f"die{int(die)}" if stars_spec.queue_scope == "die" else str(stars_spec.queue_scope)
    queue_key = (str(ns), scope_key)
    per_engine = _ENGINE_STARS_QUEUES.setdefault(engine, {})
    queue = per_engine.get(queue_key)
    if queue is None:
        queue = StarsDescriptorQueue(stars_spec, die_id=die, namespace=ns)
        per_engine[queue_key] = queue
    elif queue.spec != stars_spec:
        queue.spec = stars_spec
        if int(stars_spec.lanes) > len(queue.lane_names):
            queue.lane_names = tuple(
                f"{queue.namespace}stars:{queue.scope_key}:lane{idx}"
                for idx in range(int(stars_spec.lanes))
            )
    queue.ensure_engine_resources(engine)
    prev_host, done_events = tuple(after), []
    base_occ = queue.descriptor_count
    for occ, descriptor in enumerate(stars_plan.descriptors):
        ready = engine.submit(f"{name}:host_submit:{occ}", after=prev_host, latency=descriptor.host_submit_ms)
        prev_host = (ready,)
        k_done, _ = queue.submit_kernel(
            engine, replay=descriptor.replay_id, stream=descriptor.stream_id, kernel_occurrence=base_occ + occ,
            descriptor_ready=ready, work={row.resource: row.amount for row in descriptor.work},
            owner=name, die=Slot.of(die),
        )
        done_events.append(k_done)
    return done_events[-1] if len(done_events) == 1 else engine.boundary(f"{name}:complete", after=tuple(done_events))


@runtime_checkable
class _ResourceNames(Protocol):
    @property
    def resource_names(self) -> Mapping[str, str]: ...


@runtime_checkable
class _ResourceRates(Protocol):
    @property
    def rates(self) -> Mapping[str, float]: ...


@runtime_checkable
class _ResourceUnits(Protocol):
    @property
    def resource_units(self) -> Mapping[str, int]: ...


_ScratchContext = _ResourceNames | _ResourceRates | _ResourceUnits


def _scratch_rates(
    ctx: _ScratchContext | _PoolNames | _PoolCapacities | _PoolUnits | None,
) -> Mapping[str, float]:
    return ctx.rates if isinstance(ctx, _ResourceRates) else {}


def _scratch_resources(
    rows: Sequence[str], ctx: _ScratchContext | _PoolNames | _PoolCapacities | _PoolUnits | None,
    caps: Mapping[str, float] | None = None, max_owner: Mapping[str, int] | None = None,
) -> list[Resource]:
    role_by_row = {v: k for k, v in ctx.resource_names.items()} if isinstance(ctx, _ResourceNames) else {}
    rates = _scratch_rates(ctx)
    units_map = ctx.resource_units if isinstance(ctx, _ResourceUnits) else {}
    caps = caps or {}
    owners_map = max_owner or {}
    out = []
    distinct_rows: dict[str, None] = dict.fromkeys(rows)
    for row in distinct_rows:
        if row in rates:
            role = role_by_row.get(row, row)
            units = int(units_map.get(row, units_map.get(role, 1)))
            if row in owners_map:
                units = max(units, int(owners_map[row]) + 1)
            out.append(Resource(row, float(rates[row]), units=units))
        elif row in caps:
            units = int(owners_map[row]) + 1 if row in owners_map else 1
            out.append(Resource(row, float(caps[row]) * units, units=units))
        else:
            raise ModelingError(f"missing_resource_rate:{row}")
    return out


def _stars_plan_span_ms(
    stars_spec: StarsSpec, stars_plan: _StarsPlan, *, ctx: RecipeContext | None = None,
) -> float:
    needed = [row.resource for descriptor in stars_plan.descriptors for row in descriptor.work]
    scratch = Engine(
        _scratch_resources(needed, ctx), backend=Slot.of("python"),
        pipeline_catalog_submitter=Slot.of(submit_pipeline_catalog),
    )
    done = _submit_stars_plan(scratch, stars_spec, stars_plan, (), "stars")
    scratch.advance(until=(done,))
    if TYPE_CHECKING:
        assert done.time is not None  # Advancing until done resolves its timestamp.
    return float(done.time)


@runtime_checkable
class _AllocationPool(Protocol):
    @property
    def pool(self) -> str: ...


@runtime_checkable
class _PoolAllocation(_AllocationPool, Protocol):
    @property
    def size(self) -> float: ...


@runtime_checkable
class _PlacedAllocation(Protocol):
    @property
    def units(self) -> Sequence[int]: ...


@runtime_checkable
class _ProgramGroup(Protocol):
    @property
    def programs(self) -> Sequence[Program]: ...


@runtime_checkable
class _ProgramBranches(Protocol):
    @property
    def branches(self) -> Sequence[Program]: ...


@runtime_checkable
class _ProgramWrapper(Protocol):
    @property
    def program(self) -> Program | None: ...


@runtime_checkable
class _ProgramTiles(Protocol):
    @property
    def count(self) -> int: ...
    @property
    def tile(self) -> Callable[[int], Sequence[Stage]]: ...


@runtime_checkable
class _ProgramStages(Protocol):
    @property
    def stages(self) -> Sequence[Stage]: ...


def _collect_stage_resources(
    stages: Sequence[Stage],
    rows: list[str],
    caps: dict[str, float],
    max_owner: dict[str, int],
    pools: dict[str, float],
    pool_units: dict[str, int],
    walk_fn: Callable[[Program], None],
) -> None:
    for st in stages:
        for row in st.work:
            rows.append(row)
            if row in st.caps:
                caps[row] = max(caps.get(row, 0.0), float(st.caps[row]))
            owners = st.placement.get(row, ())
            if owners:
                max_owner[row] = max(max_owner.get(row, 0), max(owners))
        acquisitions: Sequence[_PoolAllocation | tuple[str, float]] = st.acquire
        for acquire in acquisitions:
            if isinstance(acquire, _AllocationPool):
                if TYPE_CHECKING:
                    match acquire:
                        case _PoolAllocation():
                            pass
                        case _:
                            raise AssertionError
                pool, sz = acquire.pool, acquire.size
            else:
                pool, sz = acquire
            pools[pool] = pools.get(pool, 0.0) + float(sz)
            units: Sequence[int] = acquire.units if isinstance(acquire, _PlacedAllocation) else ()
            if units:
                pool_units[pool] = max(pool_units.get(pool, 1), max(int(u) for u in units) + 1)
        releases: Sequence[_PoolAllocation | tuple[str, float]] = st.free
        for free in releases:
            if isinstance(free, _AllocationPool):
                units = free.units if isinstance(free, _PlacedAllocation) else ()
                if units:
                    pool_units[free.pool] = max(pool_units.get(free.pool, 1), max(int(u) for u in units) + 1)
        if st.program.present:
            walk_fn(st.program.value)


@runtime_checkable
class _PoolNames(Protocol):
    @property
    def pool_names(self) -> Mapping[str, str]: ...


@runtime_checkable
class _PoolCapacities(Protocol):
    @property
    def pool_capacities(self) -> Mapping[str, float]: ...


@runtime_checkable
class _PoolUnits(Protocol):
    @property
    def pool_units(self) -> Mapping[str, int]: ...


def _program_span_ms(
    program: Program, ctx: _ScratchContext | _PoolNames | _PoolCapacities | _PoolUnits | None,
) -> float:
    """Derive exact isolated span of a nested ``KernelProgram`` via ``Engine``."""
    rows: list[str] = []
    caps: dict[str, float] = {}
    max_owner: dict[str, int] = {}
    pools: dict[str, float] = {}
    pool_units: dict[str, int] = {}

    def _walk(prog: Program) -> None:
        match prog:
            case _ProgramGroup():
                for child in prog.programs:
                    _walk(child)
            case _ProgramBranches():
                for branch in prog.branches:
                    _walk(branch)
            case _ProgramWrapper() if prog.program is not None:
                _walk(prog.program)
            case _ProgramTiles():
                for idx in range(int(prog.count)):
                    _collect_stage_resources(
                        tuple(prog.tile(idx)), rows, caps, max_owner, pools, pool_units, _walk,
                    )
            case _ProgramStages():
                _collect_stage_resources(prog.stages, rows, caps, max_owner, pools, pool_units, _walk)

    _walk(program)
    if ctx is not None:
        match ctx:
            case _PoolNames(pool_names=pnames):
                pnames = pnames or {}
            case _:
                pnames = {}
        if isinstance(ctx, _PoolCapacities) and ctx.pool_capacities:
            for role, cap in ctx.pool_capacities.items():
                pname = pnames.get(role)
                if pname:
                    pools[pname] = float(cap)
        if isinstance(ctx, _PoolUnits) and ctx.pool_units:
            for role, count in ctx.pool_units.items():
                pname = pnames.get(role, role)
                pool_units[pname] = max(pool_units.get(pname, 1), int(count))
    scratch = Engine(
        _scratch_resources(rows, ctx, caps, max_owner),
        backend=Slot.of("python"),
        pools=pools,
        pool_units=pool_units,
        pipeline_catalog_submitter=Slot.of(submit_pipeline_catalog),
    )
    done = program.start(scratch, "span", scratch.submit("span:start"))
    scratch.advance(until=(done,))
    if TYPE_CHECKING:
        assert done.time is not None  # Advancing until done resolves its timestamp.
    return float(done.time)


@dataclass(frozen=True, slots=True)
class PrimitiveLoweringFacts:
    logical_bytes: Slot[int] = EMPTY_SLOT
    aligned_transfer_bytes: Slot[int] = EMPTY_SLOT
    dram_sector_bytes: Slot[int] = EMPTY_SLOT
    dram_service_bytes: Slot[float] = EMPTY_SLOT
    l0a_bytes: Slot[int] = EMPTY_SLOT
    l0b_bytes: Slot[int] = EMPTY_SLOT
    n_eff: Slot[int] = EMPTY_SLOT
    output_bytes: Slot[int] = EMPTY_SLOT
    input_l0c_bytes: Slot[int] = EMPTY_SLOT
    effective_l2_bytes: Slot[int] = EMPTY_SLOT
    cache_bypass: Slot[bool] = EMPTY_SLOT
    l2_hit_bytes: Slot[int] = EMPTY_SLOT
    issued_flops: Slot[int] = EMPTY_SLOT
    logical_flops: Slot[int] = EMPTY_SLOT
    a3_sub_32b_aligned: Slot[bool] = EMPTY_SLOT
    active_warps: Slot[int] = EMPTY_SLOT
    warp_schedulers: Slot[int] = EMPTY_SLOT
    registers_per_thread_limit: Slot[int] = EMPTY_SLOT
    simt_ub_carveout_bytes: Slot[int] = EMPTY_SLOT
    wire_bytes: Slot[float] = EMPTY_SLOT
    frames: Slot[int] = EMPTY_SLOT
    short_final_frame_policy: Slot[str] = EMPTY_SLOT
    token_wire_bytes: Slot[int] = EMPTY_SLOT
    transport: Slot[str] = EMPTY_SLOT
    direction: Slot[str] = EMPTY_SLOT
    startup_metric: Slot[str] = EMPTY_SLOT
    event_id: Slot[int] = EMPTY_SLOT
    unit_flag: Slot[bool] = EMPTY_SLOT
    src_pipe: Slot[str] = EMPTY_SLOT
    dst_pipe: Slot[str] = EMPTY_SLOT
    reverse_depth: Slot[int] = EMPTY_SLOT
    mutex_ids: Slot[int] = EMPTY_SLOT
    l1_reuse_hits: Slot[int] = EMPTY_SLOT
    aic_owners: Slot[tuple[int, ...]] = EMPTY_SLOT
    aiv_owners: Slot[tuple[int, ...]] = EMPTY_SLOT
    aic_limit: Slot[int] = EMPTY_SLOT
    aiv_limit: Slot[int] = EMPTY_SLOT
    isolation: Slot[str] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class PrimitiveLoweringResult:
    primitive_id: str
    stages: tuple[Stage, ...]
    program: KernelProgram
    analytical_ms: float
    bound_access: BoundAccess | None = None
    bound_vector: BoundVectorOp | None = None
    ring_buffers: tuple[RingBuffer, ...] = ()
    stars_spec: StarsSpec | None = None
    collective_band: CollectiveBandSpec | None = None
    sort_plan: Sort32MrgSort4Plan | None = None
    warnings: tuple[str, ...] = ()
    facts: PrimitiveLoweringFacts = PrimitiveLoweringFacts()
    _live_access: _LiveAccess | None = field(default=None, kw_only=True, repr=False)
    _stars_plan: _StarsPlan | None = field(default=None, kw_only=True, repr=False)
    _required_resources: _RequiredResources = field(default=(), kw_only=True, repr=False)

    def _start_lowered(
        self, engine: Engine, after: Sequence[Event], memory_state: _AccessMemory | None,
        pattern: _AccessPattern | None, name_prefix: str,
    ) -> Event:
        """Submit the lowered DAG with live admission or STARS descriptor queue."""
        name = name_prefix or self.primitive_id
        missing = [
            Resource(r_name, r_rate, r_unit, units=r_units)
            for r_name, r_rate, r_unit, r_units in self._required_resources
            if r_name not in engine.resources
        ]
        if missing:
            engine.extend(missing)
        if self.stars_spec is not None and self._stars_plan is not None:
            return _submit_stars_plan(engine, self.stars_spec, self._stars_plan, after, name)
        if self.bound_access is None:
            return self.program.start(engine, name, engine.boundary(f"{name}:ready", after=after))
        # The engine treats an explicit None like an omitted access option.
        submit_access: _SubmitBoundAccess = partial(engine.submit_bound_access)
        if self._live_access is None:
            return submit_access(name, self.bound_access, after=after,
                                              memory_state=memory_state, pattern=pattern)
        access_name, built_pattern, bus = self._live_access
        pattern = built_pattern if pattern is None else pattern
        missing_bus = [Resource(row, 1.0, "progress") for row in (bus.row_r, bus.row_w) if row not in engine.resources]
        if missing_bus:
            engine.extend(missing_bus)
        events: dict[str, Event] = {}
        consumed: set[str] = set()
        for stage in self.stages:
            consumed.update(stage.after)
            ready = tuple(events[key] for key in stage.after) if stage.after else tuple(after)
            stage_name = f"{name}:{stage.name}"
            if stage.name == access_name:
                events[stage.name] = submit_access(
                    stage_name, self.bound_access, after=ready, memory_state=memory_state, pattern=pattern,
                )
            else:
                events[stage.name] = stage.submit(engine, stage_name, ready, lambda items: scope_allocations(name, items), "")
        sinks = tuple(value for key, value in events.items() if key not in consumed)
        return sinks[0] if len(sinks) == 1 else engine.boundary(f"{name}:complete", after=sinks)


def _address_plan(
    values: _Lowering, size: int | None = None, *, sector_bytes: int | None = None,
) -> AddressRunPlan:
    integer = values.integer
    values_for = values.get
    runs = values_for("runs")
    if isinstance(runs, AddressRunPlan):
        if sector_bytes is not None and not runs.sector_bytes.present:
            return replace(runs, sector_bytes=Slot.of(sector_bytes))
        return runs
    if runs is None:
        row = integer("row_bytes", size if size is not None else values_for("payload_bytes", values_for("bytes", 0)))
        runs = (AddressRun(integer("base_byte"), integer("rows", 1), row, integer("stride_bytes", row)),)
    return AddressRunPlan(
        tuple(run if isinstance(run, AddressRun) else AddressRun(**run) for run in runs),
        integer("alignment_bytes", DEFAULT_SECTOR_BYTES, 1), integer("scale_bytes"),
        Slot.of(sector_bytes) if sector_bytes is not None else EMPTY_SLOT,
    )


def submit_lowered_primitive(
    engine: Engine, result: PrimitiveLoweringResult, *, after: Sequence[Event] = _ReadyEvents,
    memory_state: _AccessMemory | None = None, pattern: _AccessPattern | None = None,
    name_prefix: str = "",
) -> Event:
    """Submit the lowered DAG, using the supplied memory state for live admission."""
    return result._start_lowered(engine, after, memory_state, pattern, name_prefix)


class _SpeedOptions(TypedDict, total=False):
    default: float | None
    mode: str | None
    pid: str | None


class _Lowering:
    def __init__(
        self, primitive_id: str, params: Mapping[str, _PrimitiveParameter | None], table: PrimitiveTable,
        datapath: DatapathCapabilitySpec | None, context: RecipeContext | None,
        memory_state: AdmissionMemoryView | None, role: RateRole, allow: bool,
    ) -> None:
        self.pid, self.p, self.table = primitive_id, params, table
        self.dp, self.ctx, self.state, self.role, self.allow = datapath, context, memory_state, role, allow
        self.cell = table.cell(primitive_id)
        self.stages: list[Stage] = []
        self.times: dict[str, float] = {}
        self.facts = PrimitiveLoweringFacts()
        self.bound_access: BoundAccess | None = None
        self.bound_vector: BoundVectorOp | None = None
        self.ring_buffers: tuple[RingBuffer, ...] = ()
        self.stars_spec: StarsSpec | None = None
        self.collective_band: CollectiveBandSpec | None = None
        self.sort_plan: Sort32MrgSort4Plan | None = None
        self.warnings = list(table.warnings)
        self.live: _LiveAccess | None = None
        self.stars_plan: _StarsPlan | None = None
        self.selected_mode: str | None = None
        self.req_res: dict[str, tuple[str, float, str, int]] = {}

    def gap(self, code: str) -> Never:
        raise UnmodeledCapabilityError(capability=self.pid, entry="lower_primitive", code=code, message=f"{self.pid} requires {code}")

    @property
    def arch35(self) -> bool:
        arch = self.dp.arch_id if self.dp is not None else GENERIC_ARCH_ID
        return (self.table.arch_preset if arch == GENERIC_ARCH_ID else arch) == "npu_arch_3510"

    # Keep the parameter/table precedence, including explicit None values. The
    # overloads describe the shapes consumed by the individual primitive recipes.
    @overload
    def get(self, key: Literal["runs"], default: None = None) -> _RunInput | None: ...
    @overload
    def get(self, key: Literal["groups"], default: None = None) -> _GroupInput | None: ...
    @overload
    def get(self, key: Literal["reuse_key"], default: None = None) -> ReuseKey | _ReuseKeyFields | None: ...
    @overload
    def get(
        self, key: Literal["visibility"], default: VisibilityContract,
    ) -> VisibilityContract | _VisibilityFields: ...
    @overload
    def get(self, key: Literal["pattern"], default: None = None) -> MemoryAccessPattern | None: ...
    @overload
    def get(
        self, key: Literal["ws_sweep_bytes_per_s"], default: _WorkingSetSweep,
    ) -> _WorkingSetSweep: ...
    @overload
    def get(
        self, key: Literal["reuse_distance_bytes", "aiv_subblock", "clock_hz", "k0", "lanes"], default: None = None,
    ) -> int | None: ...
    @overload
    def get(
        self, key: Literal["kappa_trans", "transpose_factor", "l2_effective_fraction", "copy_miss_bytes_per_ms"],
        default: float,
    ) -> float: ...
    @overload
    def get(self, key: Literal["owner_group"], default: int) -> OwnerSelection | None: ...
    @overload
    def get(self, key: Literal["tile"], default: None = None) -> TileSelection | None: ...
    @overload
    def get(self, key: Literal["direction"], default: _Direction) -> _Direction: ...
    @overload
    def get(self, key: Literal["cache_policy"], default: CachePolicy) -> CachePolicy: ...
    @overload
    def get(
        self, key: Literal["short_final_frame_policy"], default: ShortFramePolicy,
    ) -> ShortFramePolicy: ...
    @overload
    def get(self, key: Literal["core_kind"], default: Literal["aic", "aiv"]) -> Literal["aic", "aiv"]: ...
    @overload
    def get(
        self, key: Literal["src", "dst", "mode", "edge", "src_pipe", "dst_pipe"], default: None = None,
    ) -> str | None: ...
    @overload
    def get(
        self, key: Literal[
            "operand", "owner_kind", "mode", "dst", "rep", "pipe", "tensor_id", "native_mode",
            "split_mode", "prologue", "frontend", "namespace", "root_complex_id", "peer_resource",
            "endpoint_resource", "queue_scope", "release_policy", "stream_id", "transport",
        ],
        default: str,
    ) -> str: ...
    @overload
    def get(self, key: Literal["last_issue_mark"], default: bool) -> bool: ...
    @overload
    def get(self, key: Literal["lane_addresses", "thread_block_dim"], default: None = None) -> Sequence[_JsonInput] | None: ...
    @overload
    def get(self, key: Literal["token_payload_bytes"], default: Sequence[_JsonInput]) -> Sequence[_JsonInput]: ...
    @overload
    def get(self, key: Literal["peer_edges"], default: None = None) -> Sequence[tuple[int | str, int | str]] | None: ...
    @overload
    def get(self, key: Literal["phases"], default: Sequence[_PeerPayloads]) -> Sequence[_PeerPayloads]: ...
    @overload
    def get(self, key: Literal["peer_payloads"], default: _PeerPayloads) -> _PeerPayloads: ...
    @overload
    def get(self, key: Literal["peer_resources"], default: Mapping[int | str, str]) -> Mapping[int | str, str]: ...
    @overload
    def get(self, key: Literal["steps"], default: None = None) -> Sequence[Mapping[str, _MutexEntry]] | None: ...
    @overload
    def get(
        self, key: Literal["descriptors"], default: int,
    ) -> int | Sequence[_DescriptorFields]: ...
    @overload
    def get(self, key: Literal["stream_plan"], default: None = None) -> StreamPlan | None: ...
    @overload
    def get(self, key: Literal["program"], default: None = None) -> Program | None: ...
    @overload
    def get(self, key: Literal["quota_resources"], default: None = None) -> Mapping[str, str] | None: ...
    @overload
    def get(
        self, key: str, default: _PrimitiveParameter | PrimitiveModeValue | None = None,
    ) -> _PrimitiveParameter | PrimitiveModeValue | None: ...
    def get(
        self, key: str, default: _PrimitiveParameter | PrimitiveModeValue | None = None,
    ) -> _PrimitiveParameter | PrimitiveModeValue | None:
        return self.p.get(key, self.cell.parameters.get(key, default))

    def integer(self, key: str, default: _PrimitiveParameter | PrimitiveModeValue | None = 0, minimum: int = 0) -> int:
        return _primitive_integer(self.get(key, default), key, minimum)

    def require_format(self, *keys: str) -> str:
        for key in keys:
            value = self.get(key)
            if value is None or value == "":
                continue
            if not isinstance(value, str) or not value.strip():
                raise ModelingError(f"primitive_format_invalid:{self.pid}:{key}")
            return value.strip().lower()
        raise ModelingError(f"primitive_format_required:{self.pid}:{'/'.join(keys)}")

    def address_plan(self, size: int | None = None) -> AddressRunPlan:
        # The primitive table's DMA granule does not declare the access's DRAM sectors.
        sector = self.p.get("sector_bytes")
        if sector is not None:
            sector = _primitive_integer(sector, "sector_bytes", 1)
        return _address_plan(self, size, sector_bytes=sector)

    def value(
        self, metric: str, default: float | None = None, *,
        mode: str | None = None, pid: str | None = None,
    ) -> float:
        if mode is None and (pid is None or pid == self.pid):
            mode = self.selected_mode if self.selected_mode is not None else (declared_mode_entry.value if (declared_mode_entry := _primitive_mode(self.cell, self.p.get("mode", ""))).present else None)
        value, warnings = _optional_rate(
            self.table, pid or self.pid, metric, Slot.of(mode) if mode is not None else EMPTY_SLOT,
            self.role, self.allow, Slot.of(default) if default is not None else EMPTY_SLOT,
        )
        self.warnings.extend(warnings)
        return value

    def speed(self, metric: str, **kwargs: Unpack[_SpeedOptions]) -> float:
        rate = self.value(metric, **kwargs) * BYTES_PER_S_TO_MS
        if rate <= 0:
            self.gap(f"positive_rate_required:{metric}")
        return rate

    def owner_count(self, kind: Literal["aic", "aiv"]) -> int:
        device = self.dp or self.table.provenance.silicon_fingerprint
        return device.aic_count if kind == "aic" else device.aiv_count

    def owner(self, kind: Literal["aic", "aiv"]) -> int:
        owner = self.integer(f"{kind}_id", self.get("owner", 0))
        if owner >= self.owner_count(kind):
            raise ModelingError(f"primitive_owner_out_of_range:{kind}:{owner}")
        return owner

    def _resolve_row(self, key: str) -> tuple[str, str]:
        if self.ctx is None:
            return key, key
        for cand in _ROW_FALLBACKS.get(key, (key,)):
            if cand in self.ctx.resource_names:
                return cand, self.ctx.resource_names[cand]
        return key, key

    def row(self, key: str) -> str:
        return self._resolve_row(key)[1]

    def _ctx_owner_rate(self, role: str, row: str, owner: int | None) -> float | None:
        if self.ctx is None or row not in self.ctx.rates:
            return None
        phys, _ = self._resolve_row(role)
        units = self.ctx.resource_units.get(row, self.ctx.resource_units.get(phys, self.ctx.resource_units.get(role, 1)))
        return float(self.ctx.rates[row]) / float(units if owner is not None else 1)

    def append(self, stage: Stage, duration: float | None = None) -> str:
        ready = max((self.times[key] for key in stage.after), default=0.0)
        self.times[stage.name] = ready + (stage.latency if duration is None else duration)
        self.stages.append(stage)
        return stage.name

    def delay(
        self, name: str, metric: str | None = None, after: Sequence[str] = _Dependencies, *,
        ms: float | None = None, metadata: Mapping[str, _StageValue] | None = None, mode: str | None = None,
    ) -> str:
        if ms is None:
            if TYPE_CHECKING:
                assert metric is not None
            duration = self.value(metric, 0, mode=mode) * NS_TO_MS
        else:
            duration = ms
        return self.append(Stage(name, after=after, latency=duration, keep_empty=True, metadata=metadata or {}))

    def work(
        self, name: str, rows: Sequence[tuple[str, float, float]], after: Sequence[str] = _Dependencies, *,
        owner: int | None = None, metadata: Mapping[str, _StageValue] | None = None,
        scale_pipe: bool = True, deliveries: Sequence[tuple[str, float]] = (),
    ) -> str:
        """Emit work in production row units while preserving native counters."""
        work_map: dict[str, float] = {}
        caps_map: dict[str, float] = {}
        delivs: list[tuple[str, float]] = list(deliveries)
        dur = 0.0
        for role, amount, rate in rows:
            if not amount:
                continue
            row = self.row(role)
            row_dur = float(amount) / float(rate)
            dur = max(dur, row_dur)
            nominal = self._ctx_owner_rate(role, row, owner) if scale_pipe else None
            if nominal is not None:
                mapped = row_dur * nominal
                work_map[row] = max(work_map.get(row, 0.0), mapped)
                caps_map[row] = nominal
                if role != "cube":
                    delivs.append((f"{role}_native", float(amount)))
            else:
                work_map[row] = max(work_map.get(row, 0.0), float(amount))
                caps_map[row] = float(rate)
                if self.ctx is not None:
                    prev = self.req_res.get(row)
                    if prev is None or float(rate) > prev[1]:
                        self.req_res[row] = (row, float(rate), "work", 1)
        return self.append(Stage(
            name, work=work_map, after=after,
            placement={key: (owner,) for key in work_map} if owner is not None else {},
            caps=caps_map, coupled=len(work_map) > 1,
            deliveries=tuple(delivs), metadata=metadata or {},
        ), dur)

    def route(self, src: str, dst: str, owner: int, *, flag: str | None = None) -> None:
        if self.dp is not None:
            selected_owner = self.get("owner_group", owner)
            tile = self.get("tile")
            self.dp.route(
                src, dst, self.get("rep", ""),
                Slot.of(selected_owner) if selected_owner is not None else Slot(),
                Slot.of(tile) if tile is not None else Slot(),
            )
        elif flag is not None and not self.cell.parameters.get(flag, False):
            self.gap(f"datapath_route_unsupported:{src}->{dst}")

    def _has_concurrent_shared_resource(self) -> bool:
        if len(self.stages) < 2 or self.live is not None or self.stars_plan is not None:
            return False
        if all(self.stages[i - 1].name in self.stages[i].after for i in range(1, len(self.stages))):
            return False
        seen_rows: set[str] = set()
        shared_rows: set[str] = set()
        for stage in self.stages:
            for row in stage.work:
                if row in seen_rows:
                    shared_rows.add(row)
                else:
                    seen_rows.add(row)
        if not shared_rows:
            return False
        row_stages: dict[str, list[str]] = {}
        ancestors: dict[str, set[str]] = {}
        for stage in self.stages:
            anc: set[str] = set()
            for dep in stage.after:
                anc.add(dep)
                anc.update(ancestors.get(dep, ()))
            ancestors[stage.name] = anc
            for row in stage.work:
                if row not in shared_rows:
                    continue
                prev = row_stages.setdefault(row, [])
                if any(other not in anc for other in prev):
                    return True
                prev.append(stage.name)
        return False

    def _engine_span_ms(self, program: KernelProgram) -> float | None:
        ctx_rates = _scratch_rates(self.ctx)
        for stage in self.stages:
            if stage.program.present or any(
                row not in ctx_rates and row not in stage.caps for row in stage.work
            ):
                return None
        return _program_span_ms(program, self.ctx)

    def finish(self) -> PrimitiveLoweringResult:
        stages = tuple(self.stages)
        program = KernelProgram(stages)
        span_ms = (
            self._engine_span_ms(program) if self._has_concurrent_shared_resource() else None
        )
        if span_ms is None:
            span_ms = max(self.times.values(), default=0.0)
        elif self.bound_vector is not None:
            self.bound_vector = replace(self.bound_vector, span_ms=span_ms)
        distinct_warnings: dict[str, None] = dict.fromkeys(self.warnings)
        return PrimitiveLoweringResult(
            self.pid, stages, program, span_ms, self.bound_access, self.bound_vector,
            self.ring_buffers, self.stars_spec, self.collective_band, self.sort_plan,
            tuple(distinct_warnings), self.facts,
            _live_access=self.live, _stars_plan=self.stars_plan, _required_resources=tuple(self.req_res.values()),
        )


def _pos_param_int(mapping: Mapping[str, _JsonInput], key: str) -> int | None:
    value = mapping.get(key)
    if type(value) is int and value > 0:
        return value
    return None


def _table_memory_access(table: PrimitiveTable) -> MemoryAccessSpec | None:
    """Derive memory-access geometry from P01/P05 parameters when datapath is absent."""
    p01 = table.cell("P01_datacopy").parameters
    p05 = table.cell("P05_l2_residency_reuse").parameters
    has_geom = (
        any(key in p01 for key in ("hbm_burst_granule_bytes", "hbm_scatter_row_open_bytes"))
        or any(key in p05 for key in ("l2_line_bytes", "l2_sector_bytes"))
    )
    if not has_geom:
        return None
    raw: JsonObject = {}
    sector = _pos_param_int(p01, "sector_bytes")
    if sector is not None:
        raw["sector_bytes"] = sector
    burst = _pos_param_int(p01, "hbm_burst_granule_bytes")
    if burst is not None:
        raw["hbm_burst_granule_bytes"] = burst
    scatter = p01.get("hbm_scatter_row_open_bytes")
    if type(scatter) is int and scatter >= 0:
        raw["hbm_scatter_row_open_bytes"] = scatter
    l2_line = _pos_param_int(p05, "l2_line_bytes")
    if l2_line is not None:
        raw["l2_line_bytes"] = l2_line
    l2_sector = _pos_param_int(p05, "l2_sector_bytes") or _pos_param_int(p05, "granule_bytes")
    effective_l2_line = l2_line if l2_line is not None else MemoryAccessSpec().l2_line_bytes
    if l2_sector is not None and effective_l2_line % l2_sector == 0:
        raw["l2_sector_bytes"] = l2_sector
    return MemoryAccessSpec.from_mapping(raw)


class _AtomicAccessReplace(Protocol):
    def __call__(
        self, bound: BoundAccess, /, *, constraints: tuple[ConstraintTerm, ...],
        deliveries: tuple[CounterTerm, ...], bind_config: None, ledger: ByteLedger,
    ) -> BoundAccess: ...


if TYPE_CHECKING:
    def _is_copy_pipe(pipe: str) -> TypeGuard[_CopyPipe]:
        return pipe in ("mte2_aic", "mte2_aiv", "mte3", "fixpipe")

    def _is_burst_rules(rules: _PrimitiveParameter | None) -> TypeGuard[Sequence[_BurstRuleRecord]]:
        return isinstance(rules, Sequence) and all(
            isinstance(rule, (BurstTurnRule, MemoryAccessBurstPenalty, Mapping)) for rule in rules
        )


def _memory(
    b: _Lowering, name: str, pipe: str, direction: _Direction, owner: int,
    plan: AddressRunPlan, copy_rate: float, after: tuple[str, ...] = _Dependencies, *,
    atomic_rate: float | None = None, logical_size: int | None = None, pipe_units: int = 1,
) -> None:
    die, version = b.integer("die"), b.integer("version")
    reuse = b.get("reuse_key")
    if isinstance(reuse, Mapping):
        reuse = ReuseKey(**reuse)
    visibility = b.get("visibility", VisibilityContract())
    if isinstance(visibility, Mapping):
        visibility = VisibilityContract(**visibility)
    logical = b.integer("logical_bytes", sum(run.rows * run.row_bytes for run in plan.runs) + plan.scale_bytes
                        if logical_size is None else logical_size)
    policy = CACHE_POLICY_DISABLE if atomic_rate else b.get("cache_policy", CACHE_POLICY_NORMAL)
    # Admission uses its existing copy classes; the actual engine row can
    # be a separate instruction owner such as the DCache or AIC MTE3.
    access_pipe = {"dcache": "mte2_aiv" if direction == "read" else "mte3", "mte3_aic": "mte3"}.get(pipe, pipe)
    if TYPE_CHECKING:
        assert _is_copy_pipe(access_pipe)
    pattern = MemoryAccessPattern(
        b.get("tensor_id", name), version, die, owner, direction, access_pipe, logical, plan,
        Slot.of(reuse) if reuse is not None else EMPTY_SLOT, Slot.of(distance) if (distance := b.get("reuse_distance_bytes")) is not None else EMPTY_SLOT, visibility, policy,
    )
    read = b.speed("hbm_read_bytes_per_s", pid="P01_datacopy")
    write = b.speed("hbm_write_bytes_per_s", pid="P01_datacopy")
    alpha = b.value("hbm_rw_alpha", 0, pid="P01_datacopy")
    if atomic_rate is not None:
        read, write, alpha = min(read, atomic_rate), min(write, atomic_rate), 1.0
    hbm = b.row("hbm")
    mem_access = b.dp.memory_access.value if b.dp is not None and b.dp.memory_access.present else None
    if mem_access is None:
        mem_access = _table_memory_access(b.table)
    bus = HbmBusSpec(die, read, write, alpha, *((
        f"{hbm}:r", f"{hbm}:w", f"{hbm}:ctr_r", f"{hbm}:ctr_w",
    ) if hbm != "hbm" else ()), memory_access=Slot.of(mem_access) if mem_access is not None else EMPTY_SLOT)
    l2 = b.speed("l2_die_bytes_per_s", pid="P05_l2_residency_reuse")
    profile_rules = bus.memory_access.value.burst_turn_penalty if bus.memory_access.present else ()
    raw_rules = b.p.get("burst_turn_penalty", profile_rules or b.table.cell("P01_datacopy").parameters.get("burst_turn_penalty", ()))
    if TYPE_CHECKING:
        assert _is_burst_rules(raw_rules)
    rules = () if b.role == "dual" else tuple(map(_burst_rule, raw_rules))
    config: _MemoryBindOptions = dict(hbm_bus=bus, burst_rules=rules, copy_hit_bytes_per_ms=copy_rate,
                  copy_miss_bytes_per_ms=b.get("copy_miss_bytes_per_ms", copy_rate), l2_bytes_per_ms=l2)
    if b.ctx is not None and pipe == access_pipe:
        bound = b.ctx.bind_access(pattern, b.state, **config)
        if "l2" not in b.ctx.resource_names:
            b.req_res.setdefault(bound.l2_row_id, (bound.l2_row_id, l2, "bytes", 1))
    else:
        pipe_row, l2_row = b.row(pipe), b.row("l2")
        nominal = b._ctx_owner_rate(pipe, pipe_row, owner)
        bound = bind_memory_access(pattern, Slot.of(b.state) if b.state is not None else EMPTY_SLOT, **config, pipe_row_id=pipe_row, l2_row_id=l2_row,
                                   nominal_pipe_bytes_per_ms=Slot.of(nominal) if nominal is not None else EMPTY_SLOT)
        if b.ctx is not None:
            if nominal is None:
                b.req_res[pipe_row] = (pipe_row, copy_rate * pipe_units, "bytes", pipe_units)
            if "l2" not in b.ctx.resource_names:
                b.req_res.setdefault(l2_row, (l2_row, l2, "bytes", 1))
    if atomic_rate is not None:
        ledger = bound.ledger
        service = ledger.dram_bus_transaction_bytes
        read_terms = bus.terms_for("read", service)
        terms = tuple(ConstraintTerm(term.row_id, term.ms_per_progress + next(
            (extra.ms_per_progress for extra in read_terms if extra.row_id == term.row_id), 0,
        )) for term in bound.constraints)
        replace_atomic: _AtomicAccessReplace = replace
        bound = replace_atomic(bound, constraints=terms, deliveries=(*bound.deliveries, CounterTerm(bus.ctr_r, float(ledger.dram_sector_bytes))),
                        bind_config=None, ledger=replace(ledger, dram_sector_bytes=2 * ledger.dram_sector_bytes,
                                                       dram_bus_transaction_bytes=2 * service))
    # External visibility is resolved by the caller's ready events.
    b.append(replace(bound.to_stage(name), after=after),
             max((term.ms_per_progress for term in bound.constraints), default=0.0))
    b.live = (name, pattern, bus)
    b.bound_access = bound
    b.facts = PrimitiveLoweringFacts(
        logical_bytes=Slot.of(logical),
        aligned_transfer_bytes=Slot.of(bound.ledger.aligned_transfer_bytes),
        dram_sector_bytes=Slot.of(bound.ledger.dram_sector_bytes),
        dram_service_bytes=Slot.of(bound.ledger.dram_bus_transaction_bytes),
    )


def _datacopy(b: _Lowering) -> None:
    direction = b.get("direction", "write" if b.get("dst") == "gm" else "read")
    src, dst = b.get("src"), b.get("dst")
    direct_aic = (src in (None, "gm") and dst in {"l1", "l0a", "l0b"}) or (src == "l1" and dst in (None, "gm"))
    if b.arch35 and ((src in (None, "gm") and dst in {"l0a", "l0b"}) or (src == "l1" and dst in (None, "gm"))):
        b.gap(f"datapath_route_unsupported:{src or 'gm'}->{dst or 'gm'}")
    owner_kind = "aic" if direct_aic else b.get("owner_kind", "aiv")
    if direction == "read":
        pipe = f"mte2_{owner_kind}" if direct_aic else b.get("pipe", f"mte2_{owner_kind}")
        rate = b.speed(f"{pipe}_hit_bytes_per_s_per_core")
    elif src == "l1":
        pipe = "mte3_aic"
        rate = b.speed("mte3_store_bytes_per_s_per_aic", default=b.value("hbm_write_bytes_per_s"))
    else:
        pipe = b.get("pipe", "mte3")
        rate = b.speed("mte3_store_bytes_per_s_per_aiv", pid="P04_mte3_store")
    core_kind: Literal["aic", "aiv"] = "aic" if pipe in {"mte2_aic", "mte3_aic", "fixpipe"} else "aiv"
    owner = b.owner(core_kind)
    if src is not None and dst is not None:
        b.route(src, dst, owner)
    _memory(b, "datacopy", pipe, direction, owner, b.address_plan(), rate,
            pipe_units=b.owner_count(core_kind))


def _load_data_clock_hz(b: _Lowering) -> float:
    # The A-side certified 256 B/cycle route supplies the table's clock basis.
    bandwidth = b.table.cell("P02_load_data").band("l1_to_l0a_bytes_per_s_per_aic").certified_upper_capacity
    return bandwidth / LOAD_DATA_BYTES_PER_CYCLE


def _mx_scale_rate(b: _Lowering) -> float:
    return _load_data_clock_hz(b) * MX_SCALE_BYTES_PER_CYCLE * BYTES_PER_S_TO_MS


def _load_data(b: _Lowering) -> None:
    owner, k = b.owner("aic"), b.integer("k", minimum=1)
    k0 = b.get("k0")
    if k0 is None:
        k0 = int(DEFAULT_SECTOR_BYTES / dtype_bytes(b.require_format("dtype")))
    k0 = _int(k0, "k0", 1)
    transposed = b.get("ifTranspose", b.get("transpose", False))
    transpose = b.get("kappa_trans", b.get("transpose_factor", 1)) if transposed else 1
    if not math.isfinite(transpose) or transpose <= 0:
        raise ModelingError("primitive_load_data_transpose_factor_invalid")
    eff_transpose = max(1.0, float(transpose))
    target = b.get("operand", "both").lower()
    after: tuple[str, ...] = _Dependencies
    if target not in {"a", "b", "both", "l0a", "l0b"}:
        raise ModelingError("primitive_load_data_operand_invalid")
    for operand, dimension in (("a", "m"), ("b", "n")):
        if target not in {"both", operand, f"l0{operand}"}:
            continue
        amount = _ceil(b.integer(dimension, minimum=1), FRACTAL_DIM) * _ceil(k, k0) * FRACTAL_BYTES
        scale_bytes = b.integer(f"mx_scale_bytes_{operand}", b.get("mx_scale_bytes", 0))
        if scale_bytes and not b.arch35:
            b.gap("load_data_mx_requires_dav_3510")
        trans_metric = f"l1_to_l0{operand}_transpose_bytes_per_s_per_aic"
        if transposed and trans_metric in b.cell.metrics:
            eff_rate = b.speed(trans_metric)
        else:
            rate = b.speed(f"l1_to_l0{operand}_bytes_per_s_per_aic")
            slowdown = max(2, eff_transpose) if b.arch35 and transposed and operand == "b" else eff_transpose
            eff_rate = rate / slowdown
        setup = b.delay(f"load_{operand}:setup", "setup_ns", after)
        after = (b.work(f"load_{operand}", (("mte1", amount, eff_rate),), (setup,),
                        owner=owner, metadata={"fractal_bytes": amount}),)
        if scale_bytes:
            after = (b.work(f"load_{operand}:scales", (("mte1", scale_bytes, _mx_scale_rate(b)),), after,
                            owner=owner, metadata={"mx_scale_bytes": scale_bytes}),)
        if operand == "a":
            b.facts = replace(b.facts, l0a_bytes=Slot.of(amount))
        else:
            b.facts = replace(b.facts, l0b_bytes=Slot.of(amount))


def _fixpipe(b: _Lowering) -> None:
    dst, owner = b.get("dst", "gm"), b.owner("aic")
    m, n = b.integer("m", minimum=1), b.integer("n", minimum=1)
    if dst not in {"gm", "ub", "l1"}:
        raise ModelingError("primitive_fixpipe_destination_invalid")
    b.route("l0c", dst, owner, flag=None if dst == "gm" else f"has_l0c_to_{dst}")
    width = dtype_bytes(b.require_format("dst_dtype", "dtype"))
    split = b.get("split_mode", "NO_SPLIT")
    dual = dst == "ub" and split in {"SPLIT_M", "SPLIT_N"}
    if split != "NO_SPLIT" and not (b.arch35 and dual):
        raise ModelingError("primitive_fixpipe_split_invalid")
    granule = b.integer("ele_per_blk", int(DEFAULT_SECTOR_BYTES / width), 1)
    if split == "SPLIT_N":
        granule *= 2
    n_eff = align_up(n, granule) if dst == "ub" else n
    out, inp = math.ceil(m * n_eff * width), L0C_ACCUMULATOR_BYTES * m * n
    out_metric, in_metric = "fixpipe_out_bytes_per_s_per_aic", "fixpipe_in_bytes_per_s_per_aic"
    out_rate, in_rate = b.speed(out_metric), b.speed(in_metric)
    in_band, out_band = b.cell.band(in_metric), b.cell.band(out_metric)
    # Older primitive envelopes stored the output-width ceiling on both sides.
    if in_band.certified_upper_capacity == out_band.certified_upper_capacity:
        in_rate *= FIXPIPE_INPUT_BYTES_PER_CYCLE / FIXPIPE_OUTPUT_BYTES_PER_CYCLE
    if width == dtype_bytes("int8"):
        out_rate /= 2
    if dual:
        out_rate *= 2
    conversion = str(b.get("conversion", b.get("layout", b.get("format", "NZ2NZ")))).upper()
    stride = b.integer("srcNzC0Stride", b.get("src_nz_c0_stride", 1), 1)
    if conversion == "NZ2DN" and stride > 1:
        out_rate /= FIXPIPE_NZ2DN_STRIDED_DIVISOR
    b.facts = PrimitiveLoweringFacts(
        n_eff=Slot.of(n_eff), output_bytes=Slot.of(out), input_l0c_bytes=Slot.of(inp),
    )
    after = (b.delay("fixpipe:setup", "setup_ns"),)
    if dst == "gm":
        plan = b.address_plan(out)
        effective_rate = min(out_rate, plan.aligned_copy_bytes() * in_rate / inp)
        _memory(b, "fixpipe", "fixpipe", "write", owner, plan, effective_rate, after)
    else:
        b.work("fixpipe", (("fixpipe", out, min(out_rate, out * in_rate / inp)),), after, owner=owner)


def _mte3(b: _Lowering) -> None:
    dst, owner = b.get("dst", "gm"), b.owner("aiv")
    plan = b.address_plan()
    rate = b.speed("mte3_store_bytes_per_s_per_aiv")
    after = (b.delay("mte3:setup", "setup_ns"),)
    atomic = b.get("atomic", False)
    if dst == "l1" and not atomic:
        b.route("ub", "l1", owner, flag="has_ub_to_l1")
        b.work("mte3", (("mte3", plan.aligned_copy_bytes(), rate),), after, owner=owner)
    elif dst == "gm":
        if atomic:
            after = (b.delay("mte3:atomic", "atomic_contention_ns", after),)
        _memory(b, "mte3", "mte3", "write", owner, plan, rate, after,
                atomic_rate=b.speed("atomic_rmw_bytes_per_s") if atomic else None)
    else:
        b.gap(f"mte3_destination_unsupported:{dst}")


def _l2(b: _Lowering) -> None:
    die = b.integer("die")
    capacity = (b.dp.usable_bytes("l2") if b.dp is not None and "l2" in dict(b.dp.buffers) else
                b.integer("l2_bytes", b.table.provenance.silicon_fingerprint.l2_bytes))
    granule = b.integer("granule_bytes", DEFAULT_L2_GRANULE_BYTES, 1)
    metric: Literal["l2_effective_fraction"] = "l2_effective_fraction"
    measured = b.role == "sim" and metric in b.cell.metrics and b.cell.band(metric).p50.present
    fraction = b.get(metric, b.value(metric) if measured else 1) if b.role == "sim" else 1
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ModelingError("primitive_l2_effective_fraction_invalid")
    available = (b.state.effective_l2_bytes(die) if b.state is not None else
                 max(0, capacity - b.integer("reserved_bytes", b.get("l2_reserved_bytes", 0)))
                 / b.integer("n_active_streams", 1, 1))
    knee = granule * math.floor(available * fraction / granule)
    bypass = b.get("cache_policy") == CACHE_POLICY_DISABLE
    work = b.integer("working_set_bytes", b.get("bytes", 0))
    pattern = b.get("pattern")
    samples = b.get("ws_sweep_bytes_per_s", {}) if b.role == "sim" else {}
    if bypass:
        hit = 0
    elif pattern is not None and b.state is not None:
        hit, _ = b.state.preview_access(pattern, Slot.of(pattern.runs.aligned_copy_bytes()))
    else:
        hits = b.integer("hit_bytes")
        residency = AdmissionMemoryView({die: capacity}, ws_sweep=samples)
        hit = round(hits * residency._hit_fraction(work, knee, die=die))
    b.facts = PrimitiveLoweringFacts(
        effective_l2_bytes=Slot.of(knee), cache_bypass=Slot.of(bypass), l2_hit_bytes=Slot.of(hit),
    )
    b.work("l2_reuse", (("l2", hit, b.speed("l2_die_bytes_per_s")),))
    if samples and not bypass and work:
        def sweep_point(key: int | str, value: float) -> tuple[int, float]:
            if str(key).endswith("MiB"):
                if TYPE_CHECKING:
                    assert isinstance(key, str)
                return int(key[:-len("MiB")]) * MIB, float(value)
            return int(key), float(value)

        points = sorted(sweep_point(key, value) for key, value in samples.items())
        pos = bisect_left(points, (work,))
        rate = None
        if pos < len(points) and points[pos][0] == work:
            rate = points[pos][1] * BYTES_PER_S_TO_MS
        elif 0 < pos < len(points):
            lo, low_rate = points[pos - 1]
            hi, high_rate = points[pos]
            rate = (low_rate + (work - lo) / (hi - lo) * (high_rate - low_rate)) * BYTES_PER_S_TO_MS
        if rate is not None:
            # The working-set sweep times the whole copy, including cold misses.
            b.delay("working_set_sweep", ms=work / rate)


def _mmad(b: _Lowering) -> None:
    requested = b.require_format("mode", "dtype")
    conversions = {"w4a8": "int8", "a8w4_mx": "mxfp8"}
    native_mode = conversions.get(requested, requested)
    mode = requested if requested in b.cell.modes else native_mode
    b.warnings.extend(_simulation_warnings(b.cell, Slot.of(mode) if mode is not None else EMPTY_SLOT, b.role, b.allow))
    m, n, k = dims = tuple(b.integer(axis, minimum=1) for axis in ("m", "n", "k"))
    data = b.cell.modes[mode]
    wave = next((item for item in b.dp.subtile_wave if item.native_mode == mode), None) if b.dp is not None else None
    declared = (declared_entry.value if (declared_entry := b.dp.compute_arch.declared).present else None) if b.dp is not None else None
    native = b.get("native_mode", native_mode)
    if declared is not None and not declared.supports_native("matrix", native):
        b.gap(f"native_matrix_mode_required:{native}")
    defaults = (
        wave.independently_issuable_m if wave else data.get("m_iss", data.get("tile_m", FRACTAL_DIM)),
        wave.tile_n if wave else data.get("n_iss", data.get("tile_n", FRACTAL_DIM)),
        wave.tile_k if wave else data.get("k_iss", data.get("tile_k", FRACTAL_DIM)),
    )
    issued_elements: int = math.prod(align_up(dim, b.integer(key, default, 1))
                                     for dim, key, default in zip(dims, ("m_iss", "n_iss", "k_iss"), defaults, strict=True))
    issued = 2 * issued_elements
    b.facts = PrimitiveLoweringFacts(
        issued_flops=Slot.of(issued), logical_flops=Slot.of(2 * m * n * k),
    )
    after: tuple[str, ...] = _Dependencies
    prologue = b.get("prologue", requested if requested in {"w4a8", "a8w4_mx"} else "")
    if prologue == "w4a8":
        owner = b.owner("aiv")
        packed = _ceil(n * k, 2)
        read = b.work("unpack:packed_read", (("mte2_aiv", packed, b.speed("mte2_aiv_hit_bytes_per_s_per_core", pid="P01_datacopy")),), owner=owner)
        cast_rate = b.speed("cast_bytes_per_s_per_aiv", pid="P09_vec_reduce_cast")
        cast1 = b.work("unpack:cast_first", (("vec_alu", n * k, cast_rate),), (read,), owner=owner)
        barrier = b.delay("unpack:PipeBarrier<PIPE_V>", "unpack_barrier_ns", (cast1,), mode=mode)
        cast2 = b.work("unpack:cast_second", (("vec_alu", n * k, cast_rate),), (barrier,), owner=owner)
        after = (b.work("unpack:workspace_write", (("mte3", n * k, b.speed("mte3_store_bytes_per_s_per_aiv", pid="P04_mte3_store")),), (cast2,), owner=owner),)
    elif prologue == "a8w4_mx":
        if not b.arch35:
            b.gap("mmad_mx_requires_dav_3510")
        owner = b.owner("aic")
        rate = b.speed("l1_to_l0a_bytes_per_s_per_aic", pid="P02_load_data")
        scales = b.integer("mx_scale_bytes", n * _ceil(k, MX_SCALE_GROUP))
        if scales:
            load = b.work("mx:operand_b", (("mte1", n * k, rate),), owner=owner)
            after = (b.work("mx:decompress_b", (("mte1", scales, _mx_scale_rate(b)),), (load,), owner=owner),)
        else:
            after = (b.work("mx:decompress_b", (("mte1", n * k, rate),), owner=owner),)
    elif prologue and not (b.arch35 and requested == prologue == "fp8_e5m2"):
        b.gap(f"mmad_prologue_unsupported:{prologue}")
    cube = b.work("mmad", (("cube", issued, b.speed("cube_only_rate", mode=mode)),), after,
                  owner=b.owner("aic"), metadata={"issued_flops": issued},
                  deliveries=(("cube_flops", float(issued)),))
    if (m // FRACTAL_DIM) * (n // FRACTAL_DIM) < PIPE_M_BARRIER_FRACTALS:
        b.delay("PipeBarrier<PIPE_M>", "pipe_m_barrier_ns", (cube,))


class _CalibratedVectorGroup(Protocol):
    def __call__(
        self, name: str, pipe: _VectorPipe, count: int, issue_slots: int,
        initiation_cycles: int, cycles: float, dependencies: tuple[str, ...],
        owner: int, last_issue_mark: bool, /,
    ) -> VectorInstructionGroup: ...


def _vector_group_fields(owner: int, fields: _VectorGroupFields) -> _VectorGroupFields:
    return {"owner": owner, **fields}


def _vector(b: _Lowering) -> None:
    pipes: dict[str, _VectorPipe] = {"P07_vec_alu": "vec_alu", "P08_vec_sfu": "vec_sfu", "P09_vec_reduce_cast": "vec_reduce"}
    pipe = pipes[b.pid]
    owner = b.owner("aiv")
    lanes = b.get("lanes")
    if lanes is None:
        vector_width = b.integer("vector_width_bytes", VECTOR_WIDTH_BYTES, 1)
        lanes = int(vector_width / dtype_bytes(b.require_format("dtype")))
    lanes = _int(lanes, "lanes", 1)
    elems, rows = b.integer("elements", b.get("n", 0)), b.integer("rows", 1)
    ops_per_elem = b.integer("ops_per_element", 1, 1)
    width = b.integer("reduction_dim", b.get("d", elems))
    raw = b.value("raw_latency_cycles", 0)
    if pipe == "vec_reduce" and width:
        depth = min(width, lanes, MX_SCALE_GROUP if b.get("mx_dynamic_quant") else lanes)
        raw += b.value("tree_base_cycles", 0) + b.value("tree_step_cycles", 0) * (depth - 1).bit_length()
    repeats = rows * (_ceil(width, lanes) if pipe == "vec_reduce" else ops_per_elem * _ceil(elems, lanes))
    declared_groups = b.get("groups")
    if declared_groups is None:
        graph: list[tuple[str, _VectorPipe, int, float]] = [(pipe, pipe, repeats, raw)]
        if b.get("mx_dynamic_quant", False):
            if pipe != "vec_reduce" or not b.cell.parameters.get("mx_dynamic_quant_supported", False):
                b.gap("mx_dynamic_quant_required")
            scales = rows * _ceil(width, MX_SCALE_GROUP)
            graph = [("vabs", "vec_alu", repeats, 0), ("vreduce_max", pipe, scales, raw),
                     ("e8m0_scale", "vec_alu", _ceil(scales, lanes), 0), ("vmul", "vec_alu", repeats, 0),
                     ("vcast_pack", "vec_alu", repeats, 0)]
        elif pipe == "vec_reduce" and b.get("cast", False):
            graph.append(("vcast_pack", "vec_alu", repeats, 0))
        # Primitive rate bands supply floating-point cycles and the group stores them verbatim.
        build_group: _CalibratedVectorGroup = VectorInstructionGroup.__call__
        groups = tuple(build_group(
            name, subpipe, count, b.integer("issue_slots", 1, 1), b.integer("initiation_cycles", 1, 1),
            cycles, (graph[index - 1][0],) if index else (), owner, b.get("last_issue_mark", True),
        ) for index, (name, subpipe, count, cycles) in enumerate(graph))
    else:
        groups = tuple(group if isinstance(group, VectorInstructionGroup) else
                       VectorInstructionGroup(**_vector_group_fields(owner, group))
                       for group in declared_groups)
    groups = tuple(replace(group, result_latency_cycles=0) if not group.count else group for group in groups)
    rates: dict[str, float] = {}
    for subpipe in {group.pipe for group in groups}:
        fallback = b.value(f"{subpipe}_cycles_per_s", 0)
        if not fallback and subpipe == "vec_alu" and pipe == "vec_reduce":
            cast_w = (
                dtype_bytes(b.require_format("src_dtype", "dtype"))
                + dtype_bytes(b.require_format("dst_dtype", "dtype"))
                if ("src_dtype" in b.p or "dst_dtype" in b.p)
                else dtype_bytes(b.require_format("dtype"))
            )
            fallback = b.value("cast_bytes_per_s_per_aiv") / (lanes * cast_w)
        if not fallback:
            fallback = b.value(f"{subpipe}_ops_per_s_per_aiv") / lanes
        rates[subpipe] = fallback * BYTES_PER_S_TO_MS
    issue = b.value("vec_issue_cycles_per_s", b.value("issue_cycles_per_s", 0)) * BYTES_PER_S_TO_MS
    declared = (declared_entry.value if (declared_entry := b.dp.compute_arch.declared).present else None) if b.dp is not None else None
    clock = b.get("clock_hz") or next((s.clock_hz.value for s in (declared.instruction_services if declared is not None else ())
                                     if s.name == "vec_issue" and s.clock_hz.present), None)
    if clock is None and any(group.result_latency_cycles for group in groups):
        b.gap("vector_clock_required")
    issue = issue or (clock * BYTES_PER_S_TO_MS if clock else max(rates.values(), default=1))
    bound = bind_vector_groups(groups, issue_rate_per_ms=issue, pipe_rates_per_ms=rates,
                               clock_hz=clock or 1, resource_names={key: key for key in (*rates, "vec_issue")})
    orig_rates = {**rates, "vec_issue": issue}
    mapped_stages = []
    for stage in bound.stages:
        work_map: dict[str, float] = {}
        caps_map: dict[str, float] = {}
        place_map: dict[str, tuple[int, ...]] = {}
        delivs = list(stage.deliveries)
        for key, amount in stage.work.items():
            row = b.row(key)
            r_own = b._ctx_owner_rate(key, row, owner)
            if r_own is not None:
                mapped = (float(amount) / float(orig_rates[key])) * r_own
                work_map[row] = max(work_map.get(row, 0.0), mapped)
                caps_map[row] = r_own
                delivs.append((f"{key}_native", float(amount)))
            else:
                work_map[row] = max(work_map.get(row, 0.0), float(amount))
                caps_map[row] = float(orig_rates[key])
                if b.ctx is not None:
                    b.req_res.setdefault(row, (row, float(orig_rates[key]), "ops", 1))
            if key in stage.placement:
                place_map[row] = stage.placement[key]
            elif owner is not None:
                place_map[row] = (owner,)
        mapped_stages.append(replace(stage, work=work_map, caps=caps_map, placement=place_map, deliveries=tuple(delivs)))
    stages = tuple(mapped_stages)
    b.stages.extend(stages)
    b.times["vector"] = bound.span_ms
    b.bound_vector = replace(bound, stages=stages)


def _resolve_sort_selection(b: _Lowering) -> tuple[str, str | None]:
    explicit_alg = b.p.get("algorithm")
    explicit_mode = b.p.get("mode")
    if (
        isinstance(explicit_alg, str)
        and isinstance(explicit_mode, str)
        and explicit_alg != explicit_mode
    ):
        raise ModelingError(f"primitive_sort_mode_algorithm_mismatch:{explicit_mode}:{explicit_alg}")
    algorithm: _PrimitiveParameter | None
    if explicit_alg is not None:
        algorithm = explicit_alg
    elif isinstance(explicit_mode, str) and explicit_mode in _SORT_ALGORITHMS:
        algorithm = explicit_mode
    else:
        algorithm = b.cell.parameters.get("sort_algorithm")
    if algorithm not in _SORT_ALGORITHMS:
        b.gap("sort_algorithm_required")
    if algorithm == "masked_hist256" and (
        not b.arch35 or b.cell.parameters.get("masked_hist256_supported") is False
    ):
        b.gap("masked_hist256_requires_dav_3510")
    requested_mode = explicit_mode if explicit_mode is not None else algorithm
    if b.cell.modes:
        mode = requested_mode if isinstance(requested_mode, str) else None
    else:
        mode = (declared_mode_entry.value if (declared_mode_entry := _primitive_mode(b.cell, requested_mode)).present else None)
    return str(algorithm), mode


@dataclass(frozen=True, slots=True)
class Sort32MrgSort4Plan:
    """Native padded/tail AscendC ``Sort32`` + ``MrgSort4`` schedule plan."""

    raw_n: int
    padded_n: int
    sort32_blocks: int
    merge_passes: int
    mrgsort4_beats: float
    needs_copyback: bool
    tail_passes: int
    pass_specs: tuple[tuple[int, int, int, int], ...]
    raw_row_bytes: int | None = None
    aligned_row_bytes: int | None = None
    sub_32b_aligned: bool = False


def plan_sort32_mrgsort4(n: int, *, elem_bytes: int | None = None) -> Sort32MrgSort4Plan:
    """Compute exact native ``Sort32`` + ``MrgSort4`` rounds for any width ``n >= 1``."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ModelingError("primitive_sortall_length_unsupported")
    if elem_bytes is not None and (isinstance(elem_bytes, bool) or not isinstance(elem_bytes, int) or elem_bytes <= 0):
        raise ModelingError("primitive_sort_elem_bytes_invalid")
    sort32_blocks = _ceil(n, SORT_BLOCK_ELEMS)
    padded_n = sort32_blocks * SORT_BLOCK_ELEMS
    groups = sort32_blocks
    pass_specs: list[tuple[int, int, int, int]] = []
    tail_passes = 0
    while groups > 1:
        full_merges = groups // MERGE_FAN_IN
        tail_blocks = groups % MERGE_FAN_IN
        groups_out = _ceil(groups, MERGE_FAN_IN)
        if tail_blocks:
            tail_passes += 1
        pass_specs.append((groups, full_merges, tail_blocks, groups_out))
        groups = groups_out
    merge_passes = len(pass_specs)
    mrgsort4_beats = (padded_n / float(MERGE_FAN_IN)) * float(merge_passes)
    needs_copyback = merge_passes > 0 and merge_passes % 2 == 0
    raw_row_bytes = n * elem_bytes if elem_bytes is not None else None
    aligned_row_bytes = (
        align_up(raw_row_bytes, UB_BLOCK_BYTES) if raw_row_bytes is not None else None
    )
    sub_32b_aligned = bool(raw_row_bytes is not None and raw_row_bytes < UB_BLOCK_BYTES)
    return Sort32MrgSort4Plan(
        raw_n=n,
        padded_n=padded_n,
        sort32_blocks=sort32_blocks,
        merge_passes=merge_passes,
        mrgsort4_beats=mrgsort4_beats,
        needs_copyback=needs_copyback,
        tail_passes=tail_passes,
        pass_specs=tuple(pass_specs),
        raw_row_bytes=raw_row_bytes,
        aligned_row_bytes=aligned_row_bytes,
        sub_32b_aligned=sub_32b_aligned,
    )


def _sort(b: _Lowering) -> None:
    n, owner = b.integer("n"), b.owner("aiv")
    algorithm, _ = _resolve_sort_selection(b)
    metric = "sort_elems_per_s_per_aiv"
    mode_entry = b.cell.modes.get(b.selected_mode, {}) if b.selected_mode is not None else {}
    mode_nested = mode_entry.get("metrics", {}) if isinstance(mode_entry.get("metrics"), Mapping) else {}
    if TYPE_CHECKING:
        assert isinstance(mode_nested, Mapping)
    if metric not in b.cell.metrics and metric not in mode_entry and metric not in mode_nested:
        metric = "sort_elems_per_s"
    aggregate = b.speed(metric)
    if metric == "sort_elems_per_s" and not str(b.cell.units.get("rate", "")).endswith("_per_aiv"):
        aiv_count = max(1, int((b.dp or b.table.provenance.silicon_fingerprint).aiv_count))
        aggregate /= float(aiv_count)
    if algorithm == "sort32_mrgsort4":
        raw_elem_bytes = b.p.get("elem_bytes")
        raw_dtype = b.p.get("dtype")
        if raw_elem_bytes is not None:
            elem_b = b.integer("elem_bytes", minimum=1)
        elif raw_dtype is not None:
            elem_b = int(dtype_bytes(str(raw_dtype)))
        else:
            elem_b = None
        plan = plan_sort32_mrgsort4(n, elem_bytes=elem_b)
        after: tuple[str, ...] = _Dependencies
        include_dma = bool(plan.aligned_row_bytes is not None and b.get("include_aligned_dma", False))
        aligned_row_bytes = plan.aligned_row_bytes
        if include_dma:
            if TYPE_CHECKING:
                assert aligned_row_bytes is not None
            dma_bytes = aligned_row_bytes * b.integer("rows", 1, 1)
        else:
            dma_bytes = 0
        if include_dma:
            if TYPE_CHECKING:
                assert aligned_row_bytes is not None
            after = (b.work(
                "sort_dma_read",
                (("hbm", dma_bytes, b.speed("hbm_read_bytes_per_s", pid="P01_datacopy")),),
                after,
                metadata={"sub_32b_aligned": plan.sub_32b_aligned, "aligned_row_bytes": aligned_row_bytes},
                scale_pipe=False,
            ),)
        steps: list[tuple[str, str, int, float, dict[str, _StageValue]]] = [(
            "Sort32",
            "vbitsort32",
            plan.sort32_blocks,
            float(SORT_BLOCK_ELEMS),
            {"padded_elems": plan.padded_n, "sub_32b_aligned": plan.sub_32b_aligned},
        )]
        for pass_idx, (groups_in, full_merges, tail_blocks, groups_out) in enumerate(plan.pass_specs, start=1):
            fan_in = min(MERGE_FAN_IN, groups_in)
            steps.append((
                f"MrgSort:{pass_idx}",
                "vmrgsort4",
                groups_out,
                plan.padded_n / float(groups_out),
                {
                    "fan_in": fan_in,
                    "full_merges": full_merges,
                    "tail_blocks": tail_blocks,
                    "merge_beats": plan.padded_n / float(MERGE_FAN_IN),
                    "padded_elems": plan.padded_n,
                },
            ))
        if plan.needs_copyback:
            steps.append(("copyback", "vec_alu", plan.padded_n, 1.0, {"padded_elems": plan.padded_n}))
        for name, pipe, count, width, annotations in steps:
            rate = b.speed(f"{pipe}_per_s", default=aggregate * MS_PER_SECOND / width)
            done = b.work(name, ((pipe, count, rate),), after, owner=owner, metadata=annotations)
            after = (b.delay(f"{name}:PipeBarrier<PIPE_V>", "pipe_v_barrier_ns", (done,)),)
        if include_dma:
            if TYPE_CHECKING:
                assert aligned_row_bytes is not None
            b.work(
                "sort_dma_write",
                (("hbm", dma_bytes, b.speed("hbm_write_bytes_per_s", pid="P01_datacopy")),),
                after,
                metadata={"sub_32b_aligned": plan.sub_32b_aligned, "aligned_row_bytes": aligned_row_bytes},
                scale_pipe=False,
            )
        b.sort_plan = plan
        if plan.aligned_row_bytes is not None:
            b.facts = PrimitiveLoweringFacts(
                a3_sub_32b_aligned=Slot.of(plan.sub_32b_aligned and not b.arch35),
            )
        return
    after = _Dependencies
    for start in range(0, n, HISTOGRAM_TRUNK_ELEMS):
        width = min(n - start, HISTOGRAM_TRUNK_ELEMS)
        for phase, elems in (("high_histogram", width), ("threshold", HISTOGRAM_BINS),
                             ("masked_low_histogram", width), ("tie_prefix", width)):
            name = b.work(f"{phase}:{start}", (("vhist256", elems, aggregate),), after,
                          owner=owner, metadata={"bins": HISTOGRAM_BINS})
            after = (name,)
    splits = b.integer("splits", 1, 1)
    if splits > 1:
        k = b.integer("k", minimum=1)
        default_bytes = splits * k * 2 * L0C_ACCUMULATOR_BYTES
        write_bytes = b.integer("workspace_write_bytes", default_bytes)
        read_bytes = b.integer("merge_bytes", default_bytes)
        write = b.work(
            "split_merge:workspace_write",
            (("hbm", write_bytes, b.speed("hbm_write_bytes_per_s", pid="P01_datacopy")),),
            after,
            metadata={"workspace": "split_merge", "direction": "write"},
            scale_pipe=False,
        )
        read = b.work(
            "split_merge:workspace_read",
            (("hbm", read_bytes, b.speed("hbm_read_bytes_per_s", pid="P01_datacopy")),),
            (write,),
            metadata={"workspace": "split_merge", "direction": "read"},
            scale_pipe=False,
        )
        b.work("split_merge", (("vhist256", splits * k, aggregate),), (read,), owner=owner)


def _simt(b: _Lowering) -> None:
    if b.dp is None or not b.dp.simt_ub_carveout_bytes or b.cell.parameters.get("supported") is False:
        b.gap("simt_ub_carveout_required")
    frontend = b.get("frontend", "tla_dsl")
    if frontend not in SIMT_THREAD_LIMITS:
        raise ModelingError("primitive_simt_frontend_invalid")
    dims = b.get("thread_block_dim")
    threads = b.integer("threads", math.prod(_int(dim, "thread_block_dim", 1) for dim in dims)
                        if dims is not None else SIMT_WARP_THREADS, 1)
    if threads > SIMT_THREAD_LIMITS[frontend]:
        raise ModelingError("primitive_simt_thread_limit")
    owner, warps = b.owner("aiv"), _ceil(threads, SIMT_WARP_THREADS)
    thread_tier = next(tier for tier in SIMT_REGISTER_THREAD_TIERS if threads <= tier)
    register_cap = min(SIMT_REGISTER_LIMIT, SIMT_REGISTER_FILE_BYTES // (thread_tier * SIMT_REGISTER_BYTES))
    if b.integer("registers_per_thread") > register_cap:
        raise ModelingError("primitive_simt_register_limit")
    if "ub" in dict(b.dp.buffers) and b.integer("ub_bytes") > b.dp.usable_bytes("ub", kernel=KernelBufferUse(simt=True)):
        b.gap("simt_ub_capacity_exceeded")
    b.facts = PrimitiveLoweringFacts(
        active_warps=Slot.of(warps), warp_schedulers=Slot.of(SIMT_WARP_SCHEDULERS),
        registers_per_thread_limit=Slot.of(register_cap), simt_ub_carveout_bytes=Slot.of(b.dp.simt_ub_carveout_bytes),
    )
    after = (b.delay("simt_launch", "simt_launch_ns"),)
    addresses = b.get("lane_addresses")
    if addresses is not None:
        width = b.integer("access_width", minimum=1)
        mask = b.integer("active_lane_mask", (1 << len(addresses)) - 1)
        plan = AddressRunPlan(tuple(AddressRun(_int(addr, "lane_address"), 1, width, width)
                                    for lane, addr in enumerate(addresses) if mask & (1 << lane)),
                              sector_bytes=Slot.of(SIMT_DCACHE_SECTOR_BYTES))
        # Canonical sector intervals deduplicate arbitrary coalesced lane accesses.
        sectors = replace(plan, runs=tuple(AddressRun(lo, 1, hi - lo, hi - lo)
                                          for lo, hi in plan.sector_intervals()),
                          alignment_bytes=SIMT_DCACHE_SECTOR_BYTES)
        direction = b.get("direction", "read")
        nominal = b._ctx_owner_rate("dcache", b.row("dcache"), owner)
        if nominal is None:
            # Without a DCache issue-rate declaration, only shared memory limits are known.
            nominal = b.speed(f"hbm_{direction}_bytes_per_s", pid="P01_datacopy")
        rate = b.speed("dcache_bytes_per_s_per_aiv", default=nominal * MS_PER_SECOND)
        _memory(b, "simt_memory", "dcache", direction, owner, sectors, rate, after,
                logical_size=len(plan.runs) * width, pipe_units=b.dp.aiv_count)
        after = ("simt_memory",)
    arch = (declared_entry.value if (declared_entry := b.dp.compute_arch.declared).present else None)
    aiv_clock = next(((clock_hz_entry.value if (clock_hz_entry := item.clock_hz).present else None) for item in arch.instruction_services
                      if item.name == "pipe_s_issue"), None) if arch is not None else None
    # The legacy SIMT rate copied the vector lane ceiling. This is warp issue.
    warp_rate = b.speed("simt_warp_instructions_per_s_per_aiv",
                        default=(aiv_clock or _load_data_clock_hz(b)) * SIMT_WARP_SCHEDULERS)
    waves = _ceil(warps, SIMT_WARP_SCHEDULERS)
    warp_rate *= warps / (waves * SIMT_WARP_SCHEDULERS)
    done = b.work("simt", (("simt", warps * b.integer("warp_instructions", 1), warp_rate),), after, owner=owner)
    b.delay("sync_threads", "syncthreads_ns", (done,))


def _aicpu(b: _Lowering) -> None:
    host = b.delay("host_select", "host_select_ns")
    mode = b.get("mode")
    kernel_ns = b.value("aicpu_base_ns", mode=mode) + b.integer("batch", 1) * (
        b.value("aicpu_per_batch_ns", 0, mode=mode)
        + b.integer("candidates") * b.value("aicpu_per_candidate_ns", 0, mode=mode))
    kernel = b.work("aicpu_kernel", (("aicpu", kernel_ns * NS_TO_MS, 1.0),), (host,), scale_pipe=False)
    pub = b.delay("gm_pub", "gm_pub_ns", (kernel,))
    if b.get("eager_readback", True) and not b.get("aclgraph_cached", False):
        b.delay("eager_readback", "eager_d2h_sync_ns", (pub,))


def _collective(b: _Lowering) -> None:
    stack = str(b.get("stack", "eager") or "eager").strip().lower()
    if stack not in {"eager", "blocked", "default"}:
        raise ModelingError(f"primitive_collective_stack_invalid:{stack}")
    blk_band = b.cell.metrics.get("startup_blocked_ns")
    startup_metric = (
        "startup_blocked_ns"
        if stack == "blocked" and blk_band is not None and blk_band.p50.present
        else "startup_ns"
    )
    startup = b.value(startup_metric) * NS_TO_MS
    params = dict(b.cell.parameters)
    if b.arch35 and (params.get("payload_bytes_per_frame"), params.get("wire_bytes_per_frame")) == (
        TOKEN_FRAME_PAYLOAD_BYTES, TOKEN_FRAME_WIRE_BYTES,
    ):
        params.pop("payload_bytes_per_frame")
        params.pop("wire_bytes_per_frame")
    band = _FramedCollectiveBand.from_mapping({**params, **b.p, "startup_us": startup / US_TO_MS,
                                             "evidence_id": b.cell.evidence_id or "undeclared"})
    b.collective_band = band
    rate = b.speed("link_bytes_per_s")
    payload = b.integer("payload_bytes", b.get("bytes", 0))
    if not band.matches_payload(payload) or not band.group_min <= b.integer("group_size", band.group_min, 1) <= band.group_max:
        b.gap("collective_outside_band")
    after: tuple[str, ...] = (b.delay("collective_startup", ms=startup),) if band.startup_scope == "collective" else ()
    wire_total = frames_total = 0
    for phase, peers in enumerate(b.get("phases", (b.get("peer_payloads", {"link": payload}),))):
        ready = (b.delay(f"phase:{phase}:startup", ms=startup, after=after),) if band.startup_scope == "phase" else after
        done: list[str] = []
        for peer, amount in peers.items():
            name = f"phase:{phase}:peer:{peer}"
            dep = (b.delay(f"{name}:startup", ms=startup, after=ready),) if band.startup_scope == "hop" else ready
            wire, frames = band.wire_bytes_for(amount)
            wire_total, frames_total = wire_total + wire, frames_total + frames
            row = b.get("peer_resources", {}).get(peer, str(peer) if peer == "link" else f"link:{b.integer('die')}->{peer}")
            credit = band.credit_bytes or wire or 1
            if _ceil(wire, credit) > DEFAULT_MAX_PHYSICAL_CHUNKS:
                b.gap("collective_credit_window_too_small")
            for chunk, start in enumerate(range(0, wire, credit)):
                dep = (b.work(f"{name}:{chunk}", ((row, min(credit, wire - start), rate),), dep),)
            done.extend(dep)
        distinct_done: dict[str, None] = dict.fromkeys(done)
        after = tuple(distinct_done) or ready
    b.facts = PrimitiveLoweringFacts(
        wire_bytes=Slot.of(wire_total), frames=Slot.of(frames_total),
        short_final_frame_policy=Slot.of(band.short_final_frame_policy),
    )


def _peer(b: _Lowering) -> None:
    tokens = tuple(_int(size, "token_payload_bytes") for size in b.get("token_payload_bytes", ()))
    rank, target = b.integer("die"), b.integer("peer", 1)
    if target == rank:
        raise ModelingError("primitive_peer_self_invalid")
    explicit_edges, dp_edges = b.get("peer_edges"), (b.dp.ub_peer_edges if b.dp is not None else None)
    if explicit_edges is not None:
        edges = tuple((int(u), int(v)) for u, v in explicit_edges)
        if dp_edges is not None and not set(edges).issubset(set(dp_edges)):
            b.gap("direct_peer_edge_required")
    else:
        edges = dp_edges or ()
    if (dp_edges is not None or explicit_edges is not None) and (rank, target) not in edges:
        b.gap("direct_peer_edge_required")
    transport = b.p.get("transport", b.get("transport", "a5_ub_shmem_mte") if b.arch35 else
                        "a3_sio_hccs" if b.table.sku.startswith("Ascend910_") else "a2_hccs")
    if TYPE_CHECKING:
        assert isinstance(transport, str)
    if b.arch35 and transport == "a5_ub_shmem_mte":
        payload_frame = b.integer("token_payload_bytes_per_frame", TOKEN_FRAME_PAYLOAD_BYTES, 1)
        wire_frame = b.integer("token_wire_bytes_per_frame", TOKEN_FRAME_WIRE_BYTES, 1)
        policy = b.get("short_final_frame_policy", "pad_full_frame")
        wire = sum(frame_wire_bytes(size, payload_frame, wire_frame, policy)[0] for size in tokens)
    elif b.arch35 and "ccu" in transport.lower():
        wire = sum(align_up(size, TOKEN_FRAME_WIRE_BYTES) for size in tokens)
    else:
        wire = sum(tokens)
    status = b.integer("status_bytes")

    def token_delay(
        name: str, metric: str, after: Sequence[str] = _Dependencies, *,
        metadata: Mapping[str, _StageValue] | None = None,
    ) -> str:
        return b.delay(name, after=after, ms=len(tokens) * b.value(metric, 0) * NS_TO_MS, metadata=metadata)

    frame = token_delay("per_token_frame", "frame_ns", (token_delay("pack", "pack_ns"),),
                        metadata={"wire_bytes": wire})
    rate = b.speed("peer_bytes_per_s")
    rows = (b.get("peer_resource", f"peer:{rank}->{target}"), b.get("endpoint_resource", f"peer_egress:d{rank}"))
    endpoint_rate = b.speed("endpoint_bytes_per_s", default=rate * MS_PER_SECOND * b.integer("fanout", max(1, sum(src == rank for src, _ in edges)), 1))
    transfer = b.work("transfer", ((rows[0], wire, rate), (rows[1], wire, endpoint_rate)), (frame,))
    sent = b.work("status", ((rows[0], status, rate), (rows[1], status, endpoint_rate)), (transfer,))
    token_delay("unpack", "unpack_ns", (token_delay("status_sync", "status_sync_ns", (sent,)),))
    b.facts = PrimitiveLoweringFacts(
        wire_bytes=Slot.of(wire + status), token_wire_bytes=Slot.of(wire), transport=Slot.of(transport),
    )


def _dma(b: _Lowering) -> None:
    direction = str(b.get("direction", "d2h")).strip().lower()
    if direction not in {"h2d", "d2h"}:
        raise ModelingError(f"primitive_dma_direction_invalid:{direction}")
    namespace, die = b.get("namespace", ""), b.integer("die")
    root = RootComplexKey(b.integer("node"), b.get("root_complex_id", "0"), direction)
    rate = b.speed(f"host_{direction}_bytes_per_s")
    shared = b.speed(f"host_rc_{direction}_bytes_per_s", default=rate * MS_PER_SECOND)
    pinned = b.get("pinned", b.get("memory_kind", "pinned") == "pinned")
    mem_kind = "pinned" if pinned else "pageable"
    dir_metric = f"{mem_kind}_{direction}_startup_ns"
    generic_metric = f"{mem_kind}_dma_startup_ns"
    dir_band = b.cell.metrics.get(dir_metric)
    gen_band = b.cell.metrics.get(generic_metric)
    startup_metric = (
        dir_metric
        if (dir_band is not None and (dir_band.p50.present or gen_band is None or not gen_band.p50.present))
        else generic_metric
    )
    setup = b.delay("dma_startup", startup_metric)
    amount = b.integer("payload_bytes", b.get("bytes", 0))
    done = b.work("dma", ((f"{namespace}host_solo:{direction}:d{die}", amount, rate),
                          (root.resource_name(namespace), amount, shared)), (setup,))
    if direction == "d2h" and b.get("eager_readback", False):
        b.delay("eager_d2h_sync", "eager_d2h_sync_ns", (done,))
    b.facts = PrimitiveLoweringFacts(direction=Slot.of(direction), startup_metric=Slot.of(startup_metric))


def _single_l0c(b: _Lowering) -> None:
    if b.get("enable_unit_flag", False) and b.integer("l0c_stages", b.get("l0c", 1), 1) != 1:
        raise ModelingError("primitive_unit_flag_requires_single_l0c_stage")


def _intracore(b: _Lowering) -> None:
    _single_l0c(b)
    event = b.integer("event_id")
    if event >= INTRACORE_EVENT_IDS:
        raise ModelingError("primitive_intracore_event_id_invalid")
    if event >= INTRACORE_SYSTEM_EVENT_START:
        b.warnings.append(f"primitive_intracore_event_id_system_reserved:{event}")
    unitflag = b.get("enable_unit_flag", False)
    src_pipe, dst_pipe = b.get("src_pipe"), b.get("dst_pipe")
    if (src_pipe is None) != (dst_pipe is None):
        raise ModelingError("primitive_intracore_requires_both_pipes")
    annotations: dict[str, _StageValue] = {"event_id": event, "unit_flag": bool(unitflag)}
    if src_pipe is not None:
        if TYPE_CHECKING:
            assert dst_pipe is not None
        annotations.update(src_pipe=src_pipe, dst_pipe=dst_pipe)
    b.facts = PrimitiveLoweringFacts(
        event_id=Slot.of(event), unit_flag=Slot.of(bool(unitflag)),
        src_pipe=Slot.of(src_pipe) if src_pipe is not None else EMPTY_SLOT,
        dst_pipe=Slot.of(dst_pipe) if dst_pipe is not None else EMPTY_SLOT,
    )
    metric_base = "unitflag" if unitflag else "flag"
    edge = b.get("edge")
    if edge and edge not in b.cell.modes and f"{metric_base}_{edge}_ns" in b.cell.metrics:
        b.delay(metric_base, f"{metric_base}_{edge}_ns", metadata=annotations)
    else:
        b.delay(metric_base, f"{metric_base}_ns", mode=edge, metadata=annotations)


def _crosscore(b: _Lowering) -> None:
    mode = b.integer("mode", 2)
    kind = b.get("core_kind", "aiv" if mode == 1 else "aic")
    if mode not in (0, 1, 2, INTRA_BLOCK_MODE) or kind not in INTER_BLOCK_IDS or (mode == 1 and kind == "aic"):
        raise ModelingError("primitive_crosscore_scope_invalid")
    if mode == INTRA_BLOCK_MODE and not b.arch35:
        b.gap("crosscore_mode4_requires_dav_3510")
    key = f"mode0_{kind}_barrier" if mode == 0 else {
        1: "mode1_subblock", 2: "mode2_paired", INTRA_BLOCK_MODE: "mode4_intra_block",
    }[mode]
    count = b.integer("core_count", 1, 1)
    if mode == 0 and count > b.owner_count(kind):
        raise ModelingError("primitive_crosscore_count_invalid")
    metric = f"{key}_{count}_ns" if mode == 0 and f"{key}_{count}_ns" in b.cell.metrics else f"{key}_ns"
    subblock = b.get("aiv_subblock")
    first_event = INTER_BLOCK_IDS[kind] if mode == 0 else SUBBLOCK_BARRIER_ID if mode == 1 else 0
    if mode == INTRA_BLOCK_MODE and subblock is not None:
        subblock = b.integer("aiv_subblock")
        if subblock >= INTRA_BLOCK_PAIRED_AIVS:
            raise ModelingError("primitive_crosscore_subblock_invalid")
        if kind == "aic":
            first_event = subblock * PAIRED_EVENT_IDS
    event = b.integer("event_id", first_event)
    reverse, first = b.get("with_reverse", False), b.integer("generation")
    reverse_id = b.integer("reverse_id", event ^ 1 if mode == INTRA_BLOCK_MODE else 1)
    limit = PAIRED_EVENT_IDS * INTRA_BLOCK_PAIRED_AIVS if mode == INTRA_BLOCK_MODE and kind == "aic" else PAIRED_EVENT_IDS
    if event >= limit or (reverse and mode in (2, INTRA_BLOCK_MODE) and (reverse_id == event or reverse_id >= limit)):
        raise ModelingError("primitive_crosscore_event_id_invalid")
    if mode == INTRA_BLOCK_MODE and kind == "aic":
        event_subblock = event // PAIRED_EVENT_IDS
        if ((subblock is not None and subblock != event_subblock)
                or (reverse and reverse_id // PAIRED_EVENT_IDS != event_subblock)):
            raise ModelingError("primitive_crosscore_subblock_invalid")
        subblock = event_subblock
    latency = b.value(metric)
    if mode == INTRA_BLOCK_MODE and b.role == "sim" and latency <= 0:
        b.gap(f"positive_latency_required:{metric}")
    previous: tuple[str, ...] = _Dependencies
    credit: dict[int, str] = {}
    for index in range(first, first + b.integer("notifications", 1, 1)):
        group = max(0, index // REVERSE_DEPTH - 1)
        deps = previous + ((credit[group],) if reverse and index >= REVERSE_DEPTH and group in credit else ())
        annotations: dict[str, _StageValue] = {"mode": mode, "scope": kind if mode == 0 else key, "core_count": count, "event_id": event}
        if mode == INTRA_BLOCK_MODE:
            annotations.update(core_kind=kind, local_event_id=event % PAIRED_EVENT_IDS,
                        pipe=b.get("pipe", "PIPE_S"))
            if subblock is not None:
                annotations["aiv_subblock"] = subblock
        previous = (b.delay(f"crosscore:{index}", after=deps, metadata=annotations,
                            ms=latency * NS_TO_MS),)
        if reverse and (index + 1) % REVERSE_DEPTH == 0:
            reverse_meta = {**annotations, "event_id": reverse_id}
            if mode == INTRA_BLOCK_MODE:
                reverse_meta["local_event_id"] = reverse_id % PAIRED_EVENT_IDS
            credit[index // REVERSE_DEPTH] = b.delay(f"reverse_credit:{index}", after=previous,
                                                     ms=b.value("reverse_ns", latency) * NS_TO_MS,
                                                     metadata=reverse_meta)
    b.facts = PrimitiveLoweringFacts(
        event_id=Slot.of(event), reverse_depth=Slot.of(REVERSE_DEPTH if reverse else 0),
    )


def _mutex_write_duration_ms(b: _Lowering, work: Mapping[str, float], owner: int) -> float:
    """Resolve isolated producer work duration when ``duration_ms`` is omitted."""
    if not work:
        return 0.0
    role_by_row = {v: k for k, v in b.ctx.resource_names.items()} if b.ctx is not None else {}
    duration = 0.0
    for row, amount in work.items():
        amt = float(amount)
        if amt <= 0.0:
            continue
        if b.ctx is None:
            raise ModelingError(f"primitive_mutex_work_rate_missing:{row}")
        resolved_row = row if row in b.ctx.rates else b.row(row)
        role = role_by_row.get(resolved_row, row)
        rate = b._ctx_owner_rate(role, resolved_row, owner)
        if rate is None or rate <= 0.0:
            raise ModelingError(f"primitive_mutex_work_rate_missing:{row}")
        duration = max(duration, amt / rate)
    return duration


def _mutex(b: _Lowering) -> None:
    if not b.arch35:
        b.gap("async_mutex_requires_dav_3510")
    _single_l0c(b)
    pools = {"l1a": "l1", "l1b": "l1", "l0a": "l0a", "l0b": "l0b", "l0c": "l0c"}
    depths = {name: b.integer(f"{name}_stages", b.get(name, 1), 1) for name in pools}
    total = sum(depths.values()) + 2 * bool(b.get("has_bias", False))
    frontend = b.get("frontend", "catlass")
    if frontend not in {"catlass", "hardware"}:
        raise ModelingError("primitive_mutex_frontend_invalid")
    limit = CATLASS_MUTEX_BUDGET if frontend == "catlass" else HW_MUTEX_IDS
    if total > limit:
        raise ModelingError("primitive_mutex_id_limit")
    owner = b.owner("aic")
    rings = {name: RingBuffer(allocation=name, pool=b.ctx.pool_names.get(pool, pool) if b.ctx else pool,
                              slot_bytes=b.integer(f"{name}_slot_bytes"), depth=depths[name],
                              die=b.integer("die"), owner=owner) for name, pool in pools.items()}
    steps = b.get("steps")
    count = len(steps) if steps is not None else b.integer("k_steps", 1, 1)
    if count > PIPELINE_UNROLL_LIMIT:
        raise ModelingError("primitive_mutex_window_too_large")
    tau = b.value("mutex_overhead_ns") * NS_TO_MS
    resident: dict[tuple[str, int], tuple[_JsonInput | None, _JsonInput | None]] = {}
    hits = 0
    durations = {}
    for index, step in enumerate(steps if steps is not None else ({},) * count):
        events: dict[str, GenerationEvents] = {}
        for name, ring in rings.items():
            entry = step.get(name, {})
            slot = (name, ring.slot(index))
            identity = entry.get("addr"), entry.get("coord")
            reuse = name.startswith("l1") and None not in identity and resident.get(slot) == identity
            resident[slot] = identity
            hits += reuse
            work = {} if reuse else entry.get("work", {})
            dependency = {"l0a": ("l1a",), "l0b": ("l1b",), "l0c": ("l0a", "l0b")}.get(name, ())
            downstream = {"l1a": "l0a", "l1b": "l0b", "l0a": "l0c", "l0b": "l0c"}.get(name)
            wait = (f"{downstream}:g{index}:write:produce",) if downstream else ()
            events[name] = lower_generation(
                ring, index, "produce", ("consume",), producer_work=work,
                producer_placement={key: (owner,) for key in work}, visibility_latency_ms=tau,
                producer_extra_after=tuple(events[dep].publish for dep in dependency),
                consumer_extra_after={"consume": wait},
            )
            if reuse:
                write_dur = 0.0
            elif "duration_ms" in entry:
                write_dur = float(entry["duration_ms"])
            else:
                write_dur = _mutex_write_duration_ms(b, work, owner)
            durations[events[name].write] = write_dur
    nodes = {stage.name: stage for ring in rings.values() for stage in ring.to_stages()}
    for name in TopologicalSorter({name: stage.after for name, stage in nodes.items()}).static_order():
        b.append(nodes[name], durations.get(name))
    b.ring_buffers = tuple(rings.values())
    b.facts = PrimitiveLoweringFacts(mutex_ids=Slot.of(total), l1_reuse_hits=Slot.of(hits))


def _stars(b: _Lowering) -> None:
    declared = (stars_spec_entry.value if (stars_spec_entry := b.dp.stars_spec).present else None) if b.dp is not None else None
    owner_kind = str(b.get("owner_kind", "aic") or "aic").strip().lower()
    die, ns = b.integer("die"), str(b.get("namespace", ""))
    default_host_ms = b.value("host_submit_ns", 0) * NS_TO_MS
    raw_descs = b.get("descriptors", 1)
    descs = (
        (_StarsDescriptor(0, str(b.get("stream", "main")), default_host_ms),) * max(1, raw_descs)
        if isinstance(raw_descs, int) else
        tuple(_StarsDescriptor(
            int(d.get("replay", 0)), str(d.get("stream", "main")),
            float(d.get("host_submit_ns", default_host_ms / NS_TO_MS)) * NS_TO_MS,
            tuple(_StarsWork(resource, amount) for resource, amount in sorted(d.get("work", {}).items())),
        ) for d in raw_descs)
    )
    has_kernel_work = any(descriptor.work for descriptor in descs)
    elig = resolve_stars_launch_eligibility(
        Slot.of(b.table),
        owner_kind=owner_kind,
        has_kernel_work=has_kernel_work,
        declared_spec=EMPTY_SLOT if declared is None else Slot.of(declared),
        metric_reader=Slot.of(b.value),
    )
    interval = elig.issue_interval_ns
    first_extra = elig.first_issue_extra_ns
    spec = StarsSpec(b.get("queue_scope", declared.queue_scope if declared else "die"),
                     b.integer("queue_depth", declared.queue_depth if declared else 1, 1),
                     b.integer("lanes", declared.lanes if declared else 1, 1),
                     interval * NS_TO_MS / US_TO_MS, first_extra * NS_TO_MS / US_TO_MS,
                     b.get("release_policy", declared.release_policy if declared else "descriptor_ready"),
                     b.cell.evidence_id or (declared.evidence_id if declared else "undeclared"))
    b.stars_spec = spec
    b.stars_plan = _StarsPlan(die, ns, descs)
    for descriptor in descs:
        for term in descriptor.work:
            row = term.resource
            if b.ctx is None or row not in b.ctx.rates:
                b.req_res.setdefault(row, (row, 1.0, "work", 1))
    b.delay("descriptor_issue", ms=_stars_plan_span_ms(spec, b.stars_plan, ctx=b.ctx))


def _streams(b: _Lowering) -> None:
    mode = b.get("mode", "disjoint")
    if mode not in {"disjoint", "shared_cap"}:
        raise ModelingError("primitive_stream_isolation_invalid")
    plan, program = b.get("stream_plan"), b.get("program")
    need_limit = b.get("set_limit", plan is not None or (
        "set_limit_ns" in b.cell.metrics and (b.role == "dual" or b.cell.band("set_limit_ns").p50.present)))
    setup = (b.delay("set_limit", "set_limit_ns", metadata={"isolation": mode}),) if need_limit else ()
    after = (b.delay("stream_event", "stream_event_ns", setup),)
    if plan is not None:
        if b.dp is None:
            b.gap("stream_datapath_required")
        owners = bind_stream_owners(plan, b.dp)[b.get("stream_id", "main")]
        b.facts = PrimitiveLoweringFacts(
            aic_owners=Slot.of(owners.aic), aiv_owners=Slot.of(owners.aiv),
            aic_limit=Slot.of(owners.aic_limit), aiv_limit=Slot.of(owners.aiv_limit),
        )
        if program is not None:
            ctx = b.ctx
            if ctx is None:
                b.gap("stream_recipe_context_required")
            program = apply_stream_owners_to_program(
                program, owners, b.dp, resource_names=ctx.resource_names, rates=ctx.rates,
                resource_units=ctx.resource_units, quota_resources=b.get("quota_resources"),
                stream_id=b.get("stream_id", "main"),
            )
    if program is not None:
        span_ms = b.p["work_ms"] if "work_ms" in b.p else _program_span_ms(program, b.ctx)
        if TYPE_CHECKING:
            assert span_ms is None or isinstance(span_ms, (int, float))
        b.append(Stage("stream_work", after=after, program=Slot.of(program) if program is not None else EMPTY_SLOT), span_ms)
    b.facts = replace(b.facts, isolation=Slot.of(mode))


_LOWERERS: Mapping[str, Callable[[_Lowering], None]] = MappingProxyType(dict(zip(PRIMITIVE_IDS, (
    _datacopy, _load_data, _fixpipe, _mte3, _l2, _mmad, _vector, _vector, _vector, _sort, _simt,
    _intracore, _crosscore, _mutex, _stars, _streams, _aicpu, _collective, _peer, _dma,
), strict=True)))


@runtime_checkable
class _ContextDatapath(Protocol):
    @property
    def datapath(self) -> DatapathCapabilitySpec | None: ...


def _context_datapath(ctx: _ContextDatapath | _ResourceRates | None) -> DatapathCapabilitySpec | None:
    return ctx.datapath if isinstance(ctx, _ContextDatapath) else None


def lower_primitive(
    primitive_id: str, params: Mapping[str, _PrimitiveParameter | None], table: PrimitiveTable, *,
    datapath: DatapathCapabilitySpec | None = None, context: RecipeContext | None = None,
    memory_state: AdmissionMemoryView | None = None, role: RateRole = "sim",
    allow_uncalibrated_declaration: bool = False,
) -> PrimitiveLoweringResult:
    """Lower a primitive and return executable stages plus their isolated span."""
    if role not in {"sim", "dual"} or not isinstance(params, Mapping):
        raise ModelingError("primitive_lowering_input_invalid")
    datapath = datapath if datapath is not None else _context_datapath(context)
    lowering = _Lowering(primitive_id, params, table, datapath, context, memory_state, role,
                         allow_uncalibrated_declaration)
    if primitive_id == "P10_sort_topk":
        _, selected = _resolve_sort_selection(lowering)
        lowering.selected_mode = selected
        lowering.warnings.extend(_simulation_warnings(lowering.cell, Slot.of(selected) if selected is not None else EMPTY_SLOT, role, allow_uncalibrated_declaration))
    elif primitive_id != "P06_mmad":
        selected = (declared_mode_entry.value if (declared_mode_entry := _primitive_mode(lowering.cell, params.get("mode", ""))).present else None)
        lowering.selected_mode = selected
        lowering.warnings.extend(_simulation_warnings(lowering.cell, Slot.of(selected) if selected is not None else EMPTY_SLOT, role, allow_uncalibrated_declaration))
    _LOWERERS[primitive_id](lowering)
    return lowering.finish()


__all__ = [
    "BYTES_PER_S_TO_MS", "NS_TO_MS", "US_TO_MS", "MS_PER_SECOND", "ShortFramePolicy",
    "INTRA_BLOCK_MODE", "MERGE_FAN_IN", "SORTALL_LENGTHS", "SORT_BLOCK_ELEMS", "UB_BLOCK_BYTES",
    "PrimitiveLoweringResult", "Sort32MrgSort4Plan", "frame_wire_bytes",
    "lower_primitive", "plan_sort32_mrgsort4", "submit_lowered_primitive",
]
