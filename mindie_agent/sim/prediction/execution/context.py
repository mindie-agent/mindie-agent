# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage hardware profiles, recipe context binding, and program lowering helpers.

[Role]
  Build immutable per-stage hardware profiles (including per-unique
  ``(node, root_complex_id, direction)`` Kunpeng Host-HCCS contention
  resources), bind ``RecipeContext`` objects and ``CostLedger`` views, and
  handle operator preparation and lowered-program caching.

[Invariants]
  * ``build_stage_profiles`` validates homogeneous owner topology across a
    representative shard and builds host root-complex resources for every
    unique ``(die.node, die.root_complex_id)`` in the stage (never collapsing
    multi-node stages onto ``dies[0].node``).
  * Lowered program and preparation caches are strictly bounded and never store
    simulated durations.
  * Architecture capabilities flow through ``ComputeArchSpec`` /
    ``DatapathCapabilitySpec`` with zero service-mode or peak-threshold sniffing.

[Timeouts & Locks]
  Bounded in-memory dictionary merges and cache lookups; no I/O or locks.

[Side-Effect Policy]
  Mutates only per-Execution bounded preparation/lowering caches and CostLedger.
"""
from __future__ import annotations

import hashlib
import math
import weakref
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    overload,
    runtime_checkable,
)

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_devices
from mindie_agent.sim.schema.hardware import NATIVE_WORK_UNITS, Device
from mindie_agent.sim.schema.invocation import InvocationTiming, invocation_wire_json
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import (
    IterationWork,
    OpSpec,
    Work,
)
from mindie_agent.sim.schema.physical_mechanisms import PhysicalMechanismSpec

from ..collectives.ports import root_complex_resources_for_dies
from ..collectives.transport import TransportOptions
from ..program.binding import Recipe, RecipeContext
from ..program.invocation import hardware_invocation_for_roles
from ..program.stages import KernelProgram
from ..runtime.engine import Engine, Resource
from ..runtime.stage import Program, Stage
from .streams import (
    _DEVICE_UNITS_CACHE,
    _CollectivePlanBinding,
    _freeze_key,
    _LedgerBoundCost,
    _MetadataValue,
    _rank_token,
    _ServiceCurve,
    apply_stream_owners,
)

if TYPE_CHECKING:
    from mindie_agent.sim.primitives.loader import CalibratedDispatchEnvelope, CalibratedRateOverlay
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.schema.compute_arch import ComputeArchSpec
    from mindie_agent.sim.schema.hardware_links import MessageFlow
    from mindie_agent.sim.schema.workload import RequestView

    from ..collectives.band_plan import BandCollectivePlan
    from ..collectives.direct_peer import DirectMeshPlan
    from ..collectives.ring_pairwise import OneShotPlan, PairwisePlan, RingPlan
    from ..collectives.topology import Topology
    from ..collectives.waves import WavePlan
    from ..communication import CommunicationWork, RoutedMessage
    from ..mechanism import Geometry
    from ..program.binding import _IdentityValue, _ServiceRecorder
    from ..program.invocation import InvocationPolicy
    from ..program.stages import NativeProgram
    from ..runtime.l2_residency import AdmissionMemoryView, _ResidentL2Entry
    from ..runtime.memory_physics import ReuseKey
    from ..streams import StreamOwners

class _NativeTransport(TypedDict):
    group: tuple[int, ...]
    sources: tuple[int, ...]
    route: Callable[[MessageFlow], RoutedMessage]
    destination_memory: dict[int, _MaybeResource]
    canonical_mirror: NotRequired[dict[tuple[int, int], tuple[int, int]]]
    canonical_frame_mirror: NotRequired[bool]


_MaybeResource = str | None

_InvocationSelection: TypeAlias = tuple[InvocationTiming, Mapping[str, _MetadataValue]]
_StageKey: TypeAlias = tuple[int, int]
_DeclaredRateTable: TypeAlias = Mapping[str, float] | Mapping[str, tuple[str, float]]
_ServiceRecord: TypeAlias = tuple[_ServiceCurve, str, bool]
_ProgramCacheEntry: TypeAlias = "tuple[Program | NativeProgram, tuple[JsonObject, ...], tuple[_ServiceRecord, ...]]"
_OperatorSequence = TypeVar("_OperatorSequence", bound=Sequence[OpSpec])
_SlotValue = TypeVar("_SlotValue")
_Mechanism = TypeVar("_Mechanism")
_AdmissionView = TypeVar("_AdmissionView")
_RecipeOrPlan = TypeVar("_RecipeOrPlan")
_EngineOwner = TypeVar("_EngineOwner")
_JointCollectivePlan: TypeAlias = "DirectMeshPlan | OneShotPlan | PairwisePlan | RingPlan | WavePlan"

if TYPE_CHECKING:
    def _freeze_recipe_key(recipe: Recipe) -> Hashable: ...

    # The factory is stored without invoking it or inspecting its result.
    def _lazy_collective_binding(
        algorithm: str, *, factory: Callable[[], _JointCollectivePlan],
    ) -> _CollectivePlanBinding: ...
else:
    from .streams import _CollectivePlanBinding as _lazy_collective_binding
    from .streams import _freeze_key as _freeze_recipe_key


@runtime_checkable
class _LoweringRecipe(Recipe, Protocol):
    pass


@runtime_checkable
class _ContextBindingRecipe(Protocol):
    @property
    def bind_context(self) -> Callable[[RecipeContext], RecipeContext] | None: ...


@runtime_checkable
class _NativeRecipe(Protocol):
    @property
    def native(self) -> bool: ...


@runtime_checkable
class _AlgorithmRecipe(Protocol):
    @property
    def algorithm(self) -> str | None: ...


@runtime_checkable
class _MeshCapableRecipe(Protocol):
    @property
    def mesh_capable(self) -> bool: ...


@runtime_checkable
class _SignedMechanism(Protocol):
    @property
    def signature(self) -> Hashable: ...


def _is_native(recipe: Recipe | None) -> bool:
    return recipe is not None and isinstance(recipe, _NativeRecipe) and bool(recipe.native)


def _recipe_algorithm(recipe: _RecipeOrPlan) -> str | None:
    return recipe.algorithm if isinstance(recipe, _AlgorithmRecipe) else None


def _mechanism_signature(mechanisms: _Mechanism) -> Hashable:
    return mechanisms.signature if isinstance(mechanisms, _SignedMechanism) else None


@overload
def _startup_waves_binding(op: OpSpec, recipe: Recipe, mode: str) -> Recipe: ...


@overload
def _startup_waves_binding(op: OpSpec, recipe: Recipe | None, mode: str) -> Recipe | None: ...


def _startup_waves_binding(op: OpSpec, recipe: Recipe | None, mode: str) -> Recipe | None:
    from ..collectives.waves import startup_waves_recipe

    bind: Callable[[OpSpec, Recipe | None, str], Recipe | None] = startup_waves_recipe
    return bind(op, recipe, mode)


def _slot_value(slot: Slot[_SlotValue]) -> _SlotValue | None:
    return slot.value if slot.present else None


MS_PER_S = 1000.0
_RATE_EQ_REL_TOL = 1e-9
PREPARE_CACHE_LIMIT = 512
PREPARED_OPS_CACHE_LIMIT = 16384
DEVICE_UNITS_CACHE_LIMIT = 64
SERVICE_IDENTITY_CACHE_LIMIT = 1024
INLINE_FRONTIER_TASK_CAP = 49152
PROGRAM_CACHE_ENTRY_LIMIT = 768
DIGEST_PREFIX_CHARS = 12
_EXECUTION_CLASS_HARDWARE_ROLES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "mixed_aic_aiv": ("cube", "vector"),
    "mixed_aiv_aic_overlap": ("cube", "vector"),
    "mixed_aic_aiv_mc2": ("cube", "vector"),
    "aiv_only": ("vector",),
    "vector_aiv": ("vector",),
    "aic_only": ("cube",),
    "cube_aic": ("cube",),
})
_ORDINARY_HARDWARE_CLASSES = frozenset({"cube", "vector"})
_CATALOG_VECTOR_BASELINE_BASES = frozenset({
    "arch2201_baseline_extrapolation",
    "arch2201_baseline_declaration",
    "stream_saturated_event_median",
})
_NON_KERNEL_FAMILIES = frozenset({
    "barrier", "token_commit", "collective", "allreduce", "allgather",
    "reduce_scatter", "alltoall", "alltoallv", "transport",
})


def _at_registry_mode_rate(reg_modes: Mapping[str, tuple[str, float]], mode: str, rate: float) -> bool:
    """Whether ``rate`` still equals the SKU registry default for service ``mode``."""
    reg_mode = reg_modes.get(mode)
    reg_rate = reg_mode[1] if reg_mode is not None else 0.0
    return reg_rate > 0.0 and abs(rate - reg_rate) <= _RATE_EQ_REL_TOL * reg_rate


def _is_catalog_vector_baseline(timing: InvocationTiming) -> bool:
    """Return True only when every selected device vector declaration came from a catalog baseline."""
    prov = timing.provenance
    declarations = prov.get("declarations") if isinstance(prov, dict) else None
    if not isinstance(declarations, (list, tuple)) or not declarations:
        return False
    for entry in declarations:
        if not isinstance(entry, dict):
            return False
        entry_prov = entry.get("provenance")
        basis = entry_prov.get("basis") if isinstance(entry_prov, dict) else None
        if basis not in _CATALOG_VECTOR_BASELINE_BASES:
            return False
    return True


_UPGRADED_INVOCATION_CACHE_MAX = 128


@_bounded_lru_cache(maxsize=_UPGRADED_INVOCATION_CACHE_MAX)
def _upgraded_hardware_invocation(
    timing: IdentityKey[InvocationTiming], startup_ms: float, minimum_ms: float, evidence: str,
) -> tuple[InvocationTiming, str]:
    upgraded = InvocationTiming.create(
        startup_ms=startup_ms,
        minimum_ms=minimum_ms,
        provenance={**dict(timing.value.provenance), "dispatch_envelope": evidence},
    )
    payload = invocation_wire_json(upgraded.to_dict())
    return upgraded, hashlib.sha256(payload.encode()).hexdigest()


def _active_aiv_blocks(
    op: OpSpec, envelope: CalibratedDispatchEnvelope,
) -> int:
    """Resolve active AIV block count from declared launch grid or I/O tile footprint."""
    from mindie_agent.sim.primitives.loader import AIV_MIN_TILE_BYTES

    lowering = op.execution.lowering
    declared = lowering.launched_blocks.value_or(0) or lowering.active_aivs.value_or(0)
    if isinstance(declared, int) and not isinstance(declared, bool) and declared > 0:
        return max(1, min(envelope.aiv_count, declared))
    io_bytes = max(
        float(op.mte2_bytes or 0.0),
        float(op.mte3_bytes or 0.0),
        float(op.hbm_bytes or 0.0),
    )
    vector_ops = float(op.vector_ops or 0.0)
    if vector_ops > 0.0:
        dtype = op.dtype
        if not dtype or not dtype.strip():
            raise ModelingError(f"active_aiv_blocks_dtype_required:{op.op_id}")
        io_bytes = max(io_bytes, vector_ops * dtype_bytes(dtype))
    if io_bytes <= 0.0:
        return 1
    return max(1, min(envelope.aiv_count, math.ceil(io_bytes / float(AIV_MIN_TILE_BYTES))))


def _apply_calibrated_dispatch_floor(
    context: RecipeContext,
    dies: Sequence[Device],
    selected: _InvocationSelection | None,
    envelope: CalibratedDispatchEnvelope | None,
) -> _InvocationSelection | None:
    """Apply calibrated P12/P13/P15/P16 block-dispatch floor without overriding explicit rules."""
    if context.service_boundary != "device_kernel" or not context.work:
        return selected
    op = context.op
    assert isinstance(op, OpSpec)
    if op.family in _NON_KERNEL_FAMILIES or context.native_work.get("link", 0):
        return selected
    lowering = op.execution.lowering
    execution = lowering.program_execution
    explicit_class = lowering.invocation_class.text_or("") or (
        execution.value.execution_class.text_or("") if execution.present else ""
    ) or None
    mapped_roles = _EXECUTION_CLASS_HARDWARE_ROLES.get(str(explicit_class)) if explicit_class else None
    if selected is None and mapped_roles is not None:
        selected = hardware_invocation_for_roles(dies, mapped_roles)
    if selected is None or envelope is None:
        return selected
    timing, record = selected
    if record.get("source") != "device.kernel_invocations":
        return selected
    if (explicit_class is not None
            and explicit_class not in _ORDINARY_HARDWARE_CLASSES
            and mapped_roles is None):
        return selected
    has_cube = float(context.native_work.get("cube", 0.0) or 0.0) > 0.0
    has_vec = float(context.native_work.get("vector", 0.0) or 0.0) > 0.0
    target_startup_ms = timing.startup_ms
    if mapped_roles == ("cube", "vector") or (explicit_class is None and has_cube and has_vec):
        cube_floor_ms = max(
            (t.minimum_ms for d in dies for role, t in d.kernel_invocations if role == "cube"),
            default=timing.minimum_ms,
        )
        floor_ms = envelope.mix_aic_floor_ms(cube_floor_ms)
        kind = "mixed_aic_aiv"
    elif mapped_roles == ("vector",) or (explicit_class in (None, "vector") and has_vec and not has_cube):
        active_blocks = _active_aiv_blocks(op, envelope)
        floor_ms = envelope.aiv_floor_ms(active_blocks)
        kind = "vector"
        if (
            target_startup_ms <= 0.0
            and lowering.vector_submode.text_or("")
            in {"broadcast_elementwise", "outer_axis_reduction"}
        ):
            # Non-streaming CANN BroadcastSch / ReduceOpTilingDataNonContiguous
            # AIV kernels serialize block tiling & scalar coordinate setup before
            # the steady-state UB pipe loop (ops-math/math/{mul,reduce_sum}/op_kernel).
            target_startup_ms = floor_ms
    else:
        return selected
    if kind == "vector":
        has_declared_blocks = lowering.launched_blocks.present or lowering.active_aivs.present
        if has_declared_blocks and _is_catalog_vector_baseline(timing):
            target_min_ms = floor_ms
        else:
            target_min_ms = max(timing.minimum_ms, floor_ms)
    else:
        target_min_ms = max(timing.minimum_ms, floor_ms)
    if target_min_ms == timing.minimum_ms and target_startup_ms <= timing.startup_ms:
        return selected
    evidence = f"p15_p13:{envelope.sku}:{envelope.envelope_sha256[:DIGEST_PREFIX_CHARS]}:{kind}"
    upgraded, digest = _upgraded_hardware_invocation(
        IdentityKey(timing), target_startup_ms, target_min_ms, evidence,
    )
    return upgraded, {**record, **upgraded.to_dict(), "id": digest}


def _execution_geometry(device: Device) -> tuple[Hashable, ...]:
    """A representative shard requires identical physical owner topology."""
    roles = dict(device.rates).keys() | {"cube", "host"}
    units_by_role = dict(device.work_units)
    return (
        device.compute_units,
        tuple(sorted((role, device.units(role)) for role in roles)),
        tuple(sorted((pool, device.pool_units(pool)) for pool, _ in device.buffers)),
        tuple(sorted((mode, role) for mode, (role, _) in device.service_modes)),
        tuple(sorted(dict(device.compute_peaks))),
        tuple(sorted((role, units_by_role.get(role, NATIVE_WORK_UNITS.get(role, "work")))
                     for role in roles | dict(device.service_modes).keys())),
    )


@dataclass(frozen=True)
class StageProfile:
    """Immutable cluster-level rates, pools and die geometry for one stage."""

    replica: int
    stage: int
    dies: tuple[Device, ...]
    geometry: tuple[Hashable, ...]
    rates: dict[str, tuple[float, str]]
    names: dict[str, str]
    resources: tuple[Resource, ...]
    stage_pools: dict[str, str]
    pools: dict[str, float]
    pool_units: dict[str, int]
    pool_units_by_name: dict[str, int]
    units: dict[str, int]
    compute_peaks: dict[str, float]
    pool_capacities: dict[str, float]
    service_modes: dict[str, tuple[str, float]]
    work_units: dict[str, str]
    store_queues: dict[str, dict[str, float | str]]
    physical_mechanisms: PhysicalMechanismSpec | None
    compute_arch: ComputeArchSpec | None = None
    datapath: DatapathCapabilitySpec | None = None
    host_rc_resources: tuple[Resource, ...] = ()
    primitive_table: PrimitiveTable | None = None
    primitive_identity: tuple[Hashable, ...] = ()
    primitive_coverage_gaps: tuple[str, ...] = ()
    dispatch_envelope: CalibratedDispatchEnvelope | None = None
    declared_physical_rates: Mapping[str, _DeclaredRateTable] | None = None

    @property
    def profile_key(self) -> tuple[Hashable, ...]:
        stage_ranks = frozenset(int(d.rank) for d in self.dies)
        die_sig = tuple(
            (
                str(d.sku), float(d.launch_us), _freeze_key(d.kernel_invocations),
                _freeze_key(d.memory_access),
                d.hbm_read_bytes_per_s, d.hbm_write_bytes_per_s, d.hbm_rw_alpha,
                int(d.simt_ub_carveout_bytes), _freeze_key(d.subtile_wave),
                _freeze_key(d.dispatch_sync),
            )
            for d in self.dies
        )
        dp_sig = None
        if self.datapath is not None:
            ub_edges = self.datapath.ub_peer_edges or ()
            in_stage_ub = sum(1 for src, dst in ub_edges if src in stage_ranks and dst in stage_ranks)
            out_stage_ub = sum(1 for src, dst in ub_edges if src in stage_ranks and dst not in stage_ranks)
            dp_sig = self.datapath._signature((in_stage_ub, out_stage_ub))
        arch_sig = None
        if self.compute_arch is not None:
            from mindie_agent.sim.schema.datapath import _arch_capability_key
            arch_sig = (
                _arch_capability_key(self.compute_arch),
                tuple(
                    (rt.name, rt.provides, _freeze_key(rt.conditions))
                    for rt in self.compute_arch.runtimes
                ),
            )
        rc_sig = tuple(sorted(
            (
                str(res.name).rsplit(":", 1)[-1],
                float(res.rate), str(res.unit), str(res.policy), int(res.units),
            )
            for res in self.host_rc_resources
        ))
        return (
            int(self.stage),
            self.geometry,
            self.primitive_identity,
            tuple(sorted((str(k), (float(r), str(u))) for k, (r, u) in self.rates.items())),
            tuple(sorted((str(k), float(v)) for k, v in self.compute_peaks.items())),
            tuple(sorted((str(k), float(v)) for k, v in self.pool_capacities.items())),
            tuple(sorted((str(k), (str(role), float(r))) for k, (role, r) in self.service_modes.items())),
            _freeze_key(self.store_queues),
            self.physical_mechanisms.signature if self.physical_mechanisms is not None else None,
            tuple(sorted((str(k), int(v)) for k, v in self.units.items())),
            tuple(sorted((str(k), int(v)) for k, v in self.pool_units_by_name.items())),
            rc_sig,
            die_sig,
            dp_sig,
            arch_sig,
        )


@runtime_checkable
class _SourceBoundRecipe(Protocol):
    @property
    def source_bound(self) -> bool: ...


def _resolve_stage_service_modes(
    dies: Sequence[Device],
    orig_rates_s: Mapping[str, float],
    orig_service_modes: Mapping[str, tuple[str, float]],
    overlay_rates: Mapping[str, float],
    overlay: CalibratedRateOverlay | None,
    names: Mapping[str, str],
) -> dict[str, tuple[str, float]]:
    reg_rates: Mapping[str, float] = {}
    reg_modes: Mapping[str, tuple[str, float]] = {}
    if dies[0].sku:
        from mindie_agent.sim.backends.ascend import profile_device_rates_and_modes

        reg_rates, reg_modes = profile_device_rates_and_modes(str(dies[0].sku))
    mte1_modes_at_registry = all(
        _at_registry_mode_rate(reg_modes, mode, m_rate)
        for mode, (role, m_rate) in orig_service_modes.items() if role == "mte1"
    )
    service_modes: dict[str, tuple[str, float]] = {}
    for mode, (role, m_rate) in orig_service_modes.items():
        if mode in {"mte2_aic_dram", "mte2_aiv_dram"} and overlay and overlay.hbm_read_bytes_per_s.present:
            m_rate = min(m_rate, overlay.hbm_read_bytes_per_s.value)
        elif role in overlay_rates and orig_rates_s.get(role, 0.0) > 0.0:
            m_rate = m_rate * (overlay_rates[role] / orig_rates_s[role])
        elif (role == "mte1" and mte1_modes_at_registry and orig_rates_s.get(role, 0.0) > 0.0
              and float(reg_rates.get(role, 0.0) or 0.0) > 0.0):
            m_rate = m_rate * (orig_rates_s[role] / float(reg_rates[role]))
        service_modes[mode] = (role, m_rate)
    hbm_cap_s = orig_rates_s.get("hbm", 0.0)
    if "mte2_aiv_dram" not in service_modes and overlay and overlay.hbm_read_bytes_per_s.present:
        hbm_r = overlay.hbm_read_bytes_per_s.value
        service_modes["mte2_aiv_dram"] = ("mte2_aiv", min(hbm_r, hbm_cap_s) if hbm_cap_s > 0.0 else hbm_r)
    if overlay is not None:
        for mode_name, rate in (
            ("hbm_write_dram", overlay.hbm_write_bytes_per_s),
            ("hbm_rw11_dram", overlay.hbm_rw11_bytes_per_s),
            ("hbm_rw21_dram", overlay.hbm_rw21_bytes_per_s),
        ):
            if rate.present:
                value = min(rate.value, hbm_cap_s) if hbm_cap_s > 0.0 else rate.value
                service_modes[mode_name] = ("hbm", value)
    l2_pipe = "mte2_aiv" if "mte2_aiv" in names else ("mte2" if "mte2" in names else None)
    if l2_pipe is not None and overlay and overlay.l2_die_bytes_per_s.present:
        service_modes["l2_die_bw"] = (l2_pipe, overlay.l2_die_bytes_per_s.value)
    if l2_pipe is not None and overlay and overlay.l2_contiguous_bytes_per_s.present:
        service_modes["l2_contiguous_bw"] = (l2_pipe, overlay.l2_contiguous_bytes_per_s.value)
    return service_modes


class _DatapathUpdates(TypedDict, total=False):
    hbm_read_bytes_per_s: Slot[float]
    hbm_write_bytes_per_s: Slot[float]
    hbm_rw_alpha: float
    compute_peaks: tuple[tuple[str, float], ...]


def _shared_store_queues(dies: Sequence[Device]) -> dict[str, dict[str, float | str]]:
    queues_by_die = tuple(dict(die.store_queues) for die in dies)
    return {
        name: dict(queue) for name, queue in dies[0].store_queues
        if all(queues.get(name) == queue for queues in queues_by_die)
    }


def build_stage_profiles(case: CaseSpec, namespace: str = "", *,
                         replicas: Iterable[int | str] | None = None,
                         primitive_table: PrimitiveTable | None = None) -> tuple[StageProfile, ...]:
    """Resolve every stage's immutable hardware binding exactly once."""
    p = case.runtime.parallel
    placement = case.machine.validate_placement(p)
    width = p.tp * p.pcp
    selected = range(p.dp) if replicas is None else tuple(replicas)
    total_replicas = max(1, int(p.external_dp) * int(p.dp))
    profiles: list[StageProfile] = []
    for replica in selected:
        rep_i = int(replica)
        if rep_i < 0 or rep_i >= total_replicas:
            raise ModelingError("placement_exceeds_physical_devices")
        for stage in range(p.pp):
            ranks = placement.stage_ranks(rep_i, stage)
            dies = tuple(placement.die_for_rank(rank) for rank in ranks)
            if len(dies) != width:
                raise ModelingError("placement_exceeds_physical_devices")
            geometry = _execution_geometry(dies[0])
            if any(_execution_geometry(die) != geometry for die in dies[1:]):
                raise ModelingError(
                    "representative_shard_requires_matching_resource_geometry:"
                    f"replica={replica}:stage={stage};"
                    "heterogeneous_owners_require_per_rank_execution")
            compute_arch, datapath = datapath_for_devices(
                dies, links=case.machine.links,
                transfer_channels=case.machine.transfer_channels,
            )
            peak_aliases = dict(dies[0].compute_peak_aliases)
            roles = dict(dies[0].rates)
            work_units = {**NATIVE_WORK_UNITS, **dict(dies[0].work_units)}
            orig_rates_s = {
                role: min(dict(die.rates)[role] for die in dies)
                for role in roles
            }
            overlay = None
            dispatch_envelope = None
            overlay_rates: dict[str, float] = {}
            overlay_peaks: dict[str, float] = {}
            if primitive_table is not None:
                from mindie_agent.sim.primitives.loader import (
                    resolve_dispatch_envelope,
                    resolve_sim_rate_overlay,
                )
                overlay = resolve_sim_rate_overlay(primitive_table, datapath, sku=dies[0].sku)
                dispatch_envelope = _slot_value(resolve_dispatch_envelope(primitive_table, datapath))
                overlay_rates = {
                    role: (min(val, orig_rates_s[role]) if orig_rates_s.get(role, 0.0) > 0.0 else val)
                    for role, val in overlay.rates
                }
                overlay_peaks = {
                    dt: pk for dt, pk in dict(overlay.compute_peaks).items()
                    if dt not in peak_aliases
                    and (not compute_arch.has_native_modes() or compute_arch.supports_native("matrix", dt))
                }
                hbm_cap_s = orig_rates_s.get("hbm", 0.0)
                dp_updates: _DatapathUpdates = {}
                if overlay.hbm_read_bytes_per_s.present:
                    hbm_r = overlay.hbm_read_bytes_per_s.value
                    dp_updates["hbm_read_bytes_per_s"] = Slot.of(
                        min(hbm_r, hbm_cap_s) if hbm_cap_s > 0.0 else hbm_r
                    )
                if overlay.hbm_write_bytes_per_s.present:
                    hbm_w = overlay.hbm_write_bytes_per_s.value
                    dp_updates["hbm_write_bytes_per_s"] = Slot.of(
                        min(hbm_w, hbm_cap_s) if hbm_cap_s > 0.0 else hbm_w
                    )
                if overlay.hbm_rw_alpha.present:
                    dp_updates["hbm_rw_alpha"] = overlay.hbm_rw_alpha.value
                if overlay_peaks:
                    merged_caps = {**dict(datapath.compute_peaks), **overlay_peaks}
                    dp_updates["compute_peaks"] = tuple(sorted(merged_caps.items()))
                datapath = replace(datapath, **dp_updates)
            rates = {
                role: (overlay_rates.get(role, orig_rates_s[role]) / MS_PER_S,
                       work_units.get(role, "work"))
                for role in roles
            }
            rates.update({"cube": (1, "peak_ms"), "host": (1, "ms")})
            names: dict[str, str] = {}
            stage_resources: list[Resource] = []
            for kind, (rate, unit) in rates.items():
                label = {"cube": "matrix", "hbm": "memory"}.get(kind, kind)
                name = f"{namespace}{label}@r{replica}:s{stage}"
                stage_resources.append(Resource(
                    name, rate, unit, "fifo" if kind == "host" else "fair",
                    dies[0].units(kind)))
                names[kind] = name
            host_rc = root_complex_resources_for_dies(
                case.machine, dies, namespace=namespace
            )
            stage_pools: dict[str, str] = {}
            pools: dict[str, float] = {}
            pool_units: dict[str, int] = {}
            for pool in dict(dies[0].buffers):
                key = f"{namespace}{pool}@r{replica}:s{stage}"
                pools[key] = min(dict(die.buffers)[pool] for die in dies)
                pool_units[key] = dies[0].pool_units(pool)
                stage_pools[str(pool)] = key
            orig_compute_peaks = {
                dtype: min(die.peak(dtype) for die in dies)
                for dtype, _ in dies[0].compute_peaks
                if dtype not in peak_aliases
            }
            compute_peaks = {**orig_compute_peaks, **overlay_peaks}
            orig_service_modes = {
                mode: (role, min(dict(die.service_modes)[mode][1] for die in dies))
                for mode, (role, _) in dies[0].service_modes
            }
            declared_physical_rates: dict[str, _DeclaredRateTable] = {
                "resources": {**orig_rates_s, "cube": MS_PER_S, "host": MS_PER_S},
                "compute_peaks": orig_compute_peaks,
                "service_modes": orig_service_modes,
            }
            service_modes = _resolve_stage_service_modes(
                dies, orig_rates_s, orig_service_modes, overlay_rates, overlay, names,
            )
            store_queues = _shared_store_queues(dies)
            profiles.append(StageProfile(
                replica=int(replica), stage=int(stage), dies=dies, geometry=geometry,
                rates=rates, names=names, resources=tuple(stage_resources),
                stage_pools=stage_pools, pools=pools, pool_units=pool_units,
                units={role: dies[0].units(role) for role in names},
                pool_units_by_name={pool: dies[0].pool_units(pool) for pool in dict(dies[0].buffers)},
                compute_peaks=compute_peaks,
                pool_capacities={pool: min(dict(die.buffers)[pool] for die in dies) for pool in dict(dies[0].buffers)},
                service_modes=service_modes, work_units=work_units, store_queues=store_queues,
                physical_mechanisms=dies[0].physical_mechanisms, compute_arch=compute_arch,
                datapath=datapath, host_rc_resources=host_rc, primitive_table=primitive_table,
                primitive_identity=() if overlay is None else overlay.identity,
                primitive_coverage_gaps=() if overlay is None else overlay.coverage_gaps,
                dispatch_envelope=dispatch_envelope,
                declared_physical_rates=declared_physical_rates,
            ))
    return tuple(profiles)


@runtime_checkable
class _L2BudgetView(Protocol):
    def effective_l2_bytes(self, die: int) -> int: ...


@runtime_checkable
class _L2CapacityView(Protocol):
    @property
    def _l2_capacity(self) -> Mapping[int, int] | None: ...


@runtime_checkable
class _L2FingerprintView(Protocol):
    def residency_fingerprint(self, die: Slot[int]) -> str: ...


@runtime_checkable
class _ResidentView(Protocol):
    @property
    def _resident(self) -> Mapping[ReuseKey, _ResidentL2Entry] | None: ...


def _admission_l2_cache_key(
    view: _AdmissionView, die_id: int,
) -> tuple[int | None, str | None] | None:
    """Live per-die L2 budget and residency fingerprint for prepare/program caches."""
    if view is None:
        return None
    match view:
        case _L2CapacityView(_l2_capacity=caps):
            pass
        case _:
            caps = None
    eff = (
        int(view.effective_l2_bytes(die_id))
        if isinstance(view, _L2BudgetView) and callable(view.effective_l2_bytes)
        and (caps is None or die_id in caps)
        else None
    )
    fp = (
        str(view.residency_fingerprint(Slot.of(die_id)))
        if isinstance(view, _L2FingerprintView) and callable(view.residency_fingerprint)
        else None
    )
    return (eff, fp)


def _live_residency_op_scope(
    view: AdmissionMemoryView | None, die_id: int, op: OpSpec,
) -> tuple[int, int, tuple[str, ...], Hashable] | None:
    """Distinguish absolute producer bindings when ``view`` has live resident tensors on ``die_id``."""
    resident = view._resident if isinstance(view, _ResidentView) else None
    if not resident or not any(
        entry.key.die == die_id and not entry.evicted for entry in resident.values()
    ):
        return None
    from ..program.implementation_audit import input_ports

    return (op.stage, op.layer, op.deps, _freeze_key(input_ports(op)))


class _BandPlan(Protocol):
    def __call__(
        self, op: OpSpec, participants: Mapping[int, float], /, *, algorithm: str,
        transport: TransportOptions,
    ) -> BandCollectivePlan | None: ...


class _RouteAccounting(Protocol):
    def __call__(
        self, op: OpSpec, replica: int, /, *, volume: float,
        transport: TransportOptions = ...,
    ) -> CommunicationWork: ...


@runtime_checkable
class _CachedCollectivePlan(Protocol):
    def cache_key(self) -> Hashable: ...


@runtime_checkable
class _LocalWorkCollectivePlan(Protocol):
    def lower_with_local_work(self, context: RecipeContext, program: Program) -> Program: ...


def _band_accounting(plan: BandCollectivePlan) -> CommunicationWork:
    accounting: Callable[[], CommunicationWork] = plan.accounting
    return accounting()


@runtime_checkable
class _HasEngine(Protocol):
    @property
    def engine(self) -> Engine | None: ...


def _engine_of(owner: _EngineOwner) -> Engine | None:
    return owner.engine if isinstance(owner, _HasEngine) else None


class _StageContextOptions(TypedDict):
    record_mapping: Callable[[JsonObject], None]
    record_service: _ServiceRecorder
    admission_memory_view: AdmissionMemoryView | None
    allocation_versions: Mapping[str, int]


class _PreparationPrograms(Protocol):
    def prepare(self, op: OpSpec, geometry: Geometry, /) -> tuple[OpSpec, Recipe]: ...


class _PreparationCache(Protocol):
    def get(self, key: tuple[Hashable, ...], /) -> _ProgramCacheEntry | None: ...

    def put(self, key: tuple[Hashable, ...], value: _ProgramCacheEntry, /) -> _ProgramCacheEntry: ...


class _ContextMixin:
    """Operator preparation, stage context binding, and program lowering."""

    case: CaseSpec
    topology: Topology
    recipes: _PreparationPrograms
    cost: _LedgerBoundCost
    invocations: InvocationPolicy
    namespace: str
    engine: Engine
    resource_rates: Mapping[str, float]
    allocation_versions: Mapping[str, int]
    admission_memory_view: AdmissionMemoryView | None = None
    stage_profiles: dict[_StageKey, StageProfile]
    stage_geometry: dict[_StageKey, Geometry]
    stage_dies: dict[_StageKey, tuple[Device, ...]]
    stage_names: dict[_StageKey, dict[str, str]]
    stage_contexts: dict[_StageKey, RecipeContext]
    stream_owners: dict[tuple[int, int, str], StreamOwners]
    stream_quota_by_res: dict[tuple[str, str], str]
    schedule_replay: bool
    _compact_step: bool
    _prepare_cache: dict[tuple[Hashable, ...], tuple[OpSpec, OpSpec, Recipe]]
    _program_cache: dict[tuple[Hashable, ...], _ProgramCacheEntry]
    _service_identity_cache: dict[Hashable, Mapping[str, _IdentityValue]]
    _transport_options: dict[tuple[str, str, int], TransportOptions]
    _shared_eval_cache: _PreparationCache | None
    _cohort_views: dict[int, tuple[RequestView, ...]] | None
    _last_invocation_record: Mapping[str, _MetadataValue] | None

    prepared_ops: dict[tuple[int, str], OpSpec] | None = None
    _priced_cube_service_ms: dict[tuple[int, str], float] | None = None
    _active_requests: tuple[RequestView, ...] = ()
    _active_padded_tokens: int = 0
    _active_layout: str = ""
    _stage_geom_keys: dict[tuple[Hashable, ...], Hashable] | None = None
    _admission_view_tokens: weakref.WeakKeyDictionary[AdmissionMemoryView, int] | None = None
    _next_admission_view_token: int = 0
    _last_admission_view: AdmissionMemoryView | None = None
    _last_admission_view_token: int

    if TYPE_CHECKING:
        def _op_key(self, op: OpSpec) -> tuple[Hashable, ...]: ...
        def native_transport(self, op: OpSpec, replica: int) -> _NativeTransport: ...

    @staticmethod
    def lower_program(context: RecipeContext, recipe: Recipe) -> Program | NativeProgram:
        effective_recipe = context.program_recipe or recipe
        joint_native_service: Mapping[str, _MetadataValue] | None = context.joint_native_service
        if joint_native_service is not None:
            return KernelProgram((Stage("joint_native_service", context.work),))
        from ..program.invocation import lower_invocation

        lower: Callable[[Recipe, RecipeContext], Program] = lower_invocation
        assert isinstance(effective_recipe, _LoweringRecipe)
        return lower(effective_recipe, context)

    def transport_options_for(
        self, op: OpSpec, replica: int = 0, scope: str = "none",
    ) -> TransportOptions | None:
        """Return the exact TransportOptions bound for this occurrence."""
        return self._transport_options.get((str(scope), op.op_id, replica))


    def _apply_stream_owners_program(
        self, context: RecipeContext, program: Program | NativeProgram,
    ) -> Program | NativeProgram:
        return apply_stream_owners(self.stream_quota_by_res, context, program)

    def _shared_prepared_ops(self) -> dict[tuple[int, str], OpSpec] | None:
        return None

    def _record_prepared_op(self, replica: int, op: OpSpec) -> None:
        """Persist the prepared executable OpSpec on Execution and EvaluationContext."""
        op_id = op.op_id
        if not op_id:
            return
        key = (int(replica), str(op_id))
        own_map = self.prepared_ops
        if own_map is None:
            own_map = {}
            self.prepared_ops = own_map
        if len(own_map) >= PREPARED_OPS_CACHE_LIMIT and key not in own_map:
            own_map.pop(next(iter(own_map)))
        own_map[key] = op
        eval_map = self._shared_prepared_ops()
        if eval_map is not None:
            if len(eval_map) >= PREPARED_OPS_CACHE_LIMIT and key not in eval_map:
                eval_map.pop(next(iter(eval_map)))
            eval_map[key] = op

    def _live_admission_memory_view(self) -> AdmissionMemoryView | None:
        """Return the live engine-attached AdmissionMemoryView, falling back to self."""
        engine = _engine_of(self)
        attached = engine.admission_memory_view if engine is not None else EMPTY_SLOT
        view = _slot_value(attached)
        return view if view is not None else self.admission_memory_view

    def _admission_view_identity(self, view: AdmissionMemoryView | None) -> int | None:
        """Return a monotonic per-Execution identity token immune to Python id() reuse."""
        if view is None:
            return None
        tokens = self._admission_view_tokens
        if tokens is None:
            tokens = weakref.WeakKeyDictionary()
            self._admission_view_tokens = tokens
        try:
            token = tokens.get(view)
        except TypeError:
            current = self._last_admission_view
            if current is view:
                return int(self._last_admission_view_token)
            token = int(self._next_admission_view_token) + 1
            self._next_admission_view_token = token
            self._last_admission_view = view
            self._last_admission_view_token = token
            return token
        if token is None:
            token = int(self._next_admission_view_token) + 1
            self._next_admission_view_token = token
            tokens[view] = token
        return int(token)

    def prepare(self, op: OpSpec, replica: int = 0) -> tuple[OpSpec, Recipe]:
        from ..network.unmodeled_gate import assert_timing_supported
        assert_timing_supported(None, (op,), entry="execution_prepare")
        stage_key = (replica, op.stage)
        geom = self.stage_geometry[stage_key]
        stream_owners = self.stream_owners.get((replica, op.stage, op.stream or "main"))
        active_reqs = tuple(self._active_requests or ())
        active_padded = int(self._active_padded_tokens or 0)
        active_layout = str(self._active_layout or "")
        admission_view = self._live_admission_memory_view()
        if (stream_owners is not None or geom.replica != int(replica)
                or admission_view is not None or active_reqs or active_padded or active_layout):
            geom = replace(
                geom, replica=int(replica), stream_owners=stream_owners,
                admission_memory_view=admission_view,
                requests=active_reqs, padded_tokens=active_padded, layout=active_layout,
            )
        geom_keys = self._stage_geom_keys
        if geom_keys is None:
            geom_keys = {}
            self._stage_geom_keys = geom_keys
        gcache_key = (stage_key, stream_owners, active_reqs, active_padded, active_layout)
        frozen_geom = geom_keys.get(gcache_key)
        if frozen_geom is None:
            frozen_geom = _freeze_key(replace(geom, admission_memory_view=None))
            geom_keys[gcache_key] = frozen_geom
        startup_mode = self.case.runtime.collective_startup_mode
        die_id = 0 if geom.rank is None else int(geom.rank)
        l2_state_key = _admission_l2_cache_key(admission_view, die_id)
        l2_op_scope = _live_residency_op_scope(admission_view, die_id, op)
        view_token = self._admission_view_identity(admission_view)
        prep_key = (
            id(self.recipes), frozen_geom, view_token, l2_state_key, l2_op_scope,
            stream_owners, startup_mode, op.stage,
            op.family, op.recipe, op.phase, op.dtype, op.layout, op.requests,
            op.semantic_shape, op.local_shape, op.padded_shape,
            op.launch_shape, op.flops, op.matrix_flops, op.mte2_bytes,
            op.mte3_bytes, op.vector_ops, op.hbm_bytes, op.link_bytes,
            op.link_scope, op.source_boundary, op.returns,
            _freeze_key(_slot_value(op.precision_abi)),
            _freeze_key(_slot_value(op.kernel_binding)),
            _freeze_key(_slot_value(op.owner_schedule)),
            _freeze_key(op.port_precision_reqs),
            op.coverage,
            self._op_key(op),
            _mechanism_signature(geom.physical_mechanisms),
        )
        hit = self._prepare_cache.get(prep_key)
        if hit is not None and hit[0] is op:
            _, resolved, recipe = hit
            self._record_prepared_op(replica, resolved)
            return resolved, recipe
        res_op, recipe = self.recipes.prepare(op, geom)
        recipe = _startup_waves_binding(res_op, recipe, startup_mode)
        stage_dies = self.stage_dies.get((replica, res_op.stage))
        if stage_dies:
            from mindie_agent.sim.backends.matrix_precision import resolve_matrix_precision
            res_op = resolve_matrix_precision(
                res_op, devices=stage_dies,
                policy=self.case.runtime.matrix_compute_policy,
                source_bound=recipe is not None and isinstance(recipe, _SourceBoundRecipe) and bool(recipe.source_bound),
            )
        if len(self._prepare_cache) >= PREPARE_CACHE_LIMIT:
            self._prepare_cache.pop(next(iter(self._prepare_cache)))
        self._prepare_cache[prep_key] = (op, res_op, recipe)
        self._record_prepared_op(replica, res_op)
        return res_op, recipe

    def destination_window_resource(self, destination_rank: int, stage: int) -> str | None:
        """Return the declared resident memory resource for one represented rank."""
        for (replica, owner_stage), names in self.stage_names.items():
            if owner_stage != stage:
                continue
            ranks = self.topology.ranks(replica, stage)
            if ranks and ranks[0] == destination_rank:
                return names.get("hbm")
        return None

    def _stage_context(self, key: _StageKey, dies: tuple[Device, ...]) -> RecipeContext:
        replica, stage = key
        profile = self.stage_profiles.get(key)
        common: _StageContextOptions = {
            "record_mapping": self.cost.record_mapping,
            "record_service": self.cost.record_service,
            "admission_memory_view": self.admission_memory_view,
            "allocation_versions": self.allocation_versions,
        }
        if profile is None:
            names = self.stage_names[key]
            compute_arch, datapath = datapath_for_devices(
                dies, links=self.case.machine.links,
                transfer_channels=self.case.machine.transfer_channels,
            )
            return RecipeContext(
                None, {}, names, self.resource_rates, dies[0].aic_count,
                pool_names={pool: f"{self.namespace}{pool}@r{replica}:s{stage}"
                            for pool in dict(dies[0].buffers)},
                resource_units={role: dies[0].units(role) for role in names},
                compute_peaks={dtype: min(d.peak(dtype) for d in dies)
                               for dtype, _ in dies[0].compute_peaks
                               if dtype not in dict(dies[0].compute_peak_aliases)},
                pool_units={pool: dies[0].pool_units(pool) for pool in dict(dies[0].buffers)},
                pool_capacities={pool: min(dict(d.buffers)[pool] for d in dies)
                                 for pool in dict(dies[0].buffers)},
                service_modes={mode: (role, min(dict(d.service_modes)[mode][1] for d in dies))
                               for mode, (role, _) in dies[0].service_modes},
                work_units={**NATIVE_WORK_UNITS, **dict(dies[0].work_units)},
                store_queues=_shared_store_queues(dies),
                physical_mechanisms=dies[0].physical_mechanisms,
                compute_arch=compute_arch, datapath=datapath, **common,
            )
        store_queues = {name: dict(queue) for name, queue in profile.store_queues.items()}
        return RecipeContext(
            None, {}, profile.names, self.resource_rates, profile.dies[0].aic_count,
            pool_names=dict(profile.stage_pools), resource_units=dict(profile.units),
            compute_peaks=dict(profile.compute_peaks),
            pool_units=dict(profile.pool_units_by_name),
            pool_capacities=dict(profile.pool_capacities),
            service_modes=dict(profile.service_modes),
            work_units=dict(profile.work_units),
            store_queues=store_queues,
            physical_mechanisms=profile.physical_mechanisms,
            compute_arch=profile.compute_arch, datapath=profile.datapath,
            primitive_table=profile.primitive_table,
            primitive_coverage_gaps=profile.primitive_coverage_gaps,
            declared_physical_rates=profile.declared_physical_rates, **common,
        )

    def _context(
        self, op: OpSpec, replica: int, scope: str, *, recipe: Recipe | None = None,
    ) -> RecipeContext:
        from mindie_agent.sim.backends.matrix_precision import (
            execution_compute_peaks,
            resolve_matrix_precision,
        )

        from ..collectives.direct_peer import resolve_transport_options
        recipe = _startup_waves_binding(
            op, recipe, self.case.runtime.collective_startup_mode)
        dies = self.stage_dies[replica, op.stage]
        orig_op = op
        op = resolve_matrix_precision(
            op, devices=dies,
            policy=self.case.runtime.matrix_compute_policy,
            source_bound=recipe is not None and isinstance(recipe, _SourceBoundRecipe) and bool(recipe.source_bound),
        )
        if op is not orig_op or (replica, op.op_id) not in (self.prepared_ops or ()):
            self._record_prepared_op(replica, op)
        cost = self.cost.price(op, scope)
        template = self.stage_contexts[replica, op.stage]
        transport_options = (resolve_transport_options(recipe, op)
                             if recipe is not None else TransportOptions())
        self._transport_options[(str(scope), op.op_id, replica)] = transport_options
        peaks = execution_compute_peaks(
            op, devices=dies, base_peaks=template.compute_peaks)
        sid = self._cached_service_identity(op, replica, scope, dies[0])
        declared = op.execution.fusion.fusion_group_key.present
        stream_owners = self.stream_owners.get((replica, op.stage, op.stream or "main"))
        live_admission_view = self._live_admission_memory_view()
        requests = tuple(self._active_requests or ())
        context = replace(
            template, op=op, native_work=cost.work, compute_peaks=peaks,
            service_identity=sid,
            service_boundary="resource_phase" if declared else "device_kernel",
            stream_owners=stream_owners,
            admission_memory_view=(
                template.admission_memory_view if live_admission_view is None
                else live_admission_view
            ),
            requests=requests,
            padded_tokens=int(self._active_padded_tokens or 0),
            layout=str(self._active_layout or ""))
        if recipe is not None and isinstance(recipe, _ContextBindingRecipe):
            bind_context = recipe.bind_context
            if bind_context is not None:
                context = bind_context(context)
        demands, frames, setup, plan_binding, phase_links = self._bind_context_work(
            context, op, replica, recipe, cost.work, transport_options)
        cube_service = self._priced_cube_service_ms
        cube_demand = demands.get(context.resource_names["cube"], 0.0)
        if cube_service is not None and cube_demand > 0.0:
            cube_service[(replica, op.op_id)] = cube_demand
        transport_identity: dict[str, _IdentityValue] = {**context.service_identity, "transport_options": transport_options}
        context = replace(
            context, work=demands,
            setup_ms=setup,
            service_identity=transport_identity,
            transaction_frames=frames,
            collective_plan=plan_binding,
            phase_link_work=phase_links)
        self._last_invocation_record = None
        selected: _InvocationSelection | None = None
        if not _is_native(recipe):
            selected = self.invocations.select(context, recipe, devices=dies)
        if not _is_native(recipe):
            profile = self.stage_profiles.get((replica, op.stage))
            envelope = profile.dispatch_envelope if profile is not None else None
            selected = _apply_calibrated_dispatch_floor(context, dies, selected, envelope)
        if selected is not None:
            timing, record = selected
            from ..program.invocation import _declared_launch_count
            launch_count = _declared_launch_count(context.program_recipe or recipe, context)
            if launch_count > 0:
                self._last_invocation_record = record
                for _ in range(launch_count):
                    self.cost.record_invocation(record)
                context = replace(context, invocation_timing=timing)
        return context

    def _cached_service_identity(
        self, op: OpSpec, replica: int, scope: str, device: Device,
    ) -> Mapping[str, _IdentityValue]:
        device_units = _DEVICE_UNITS_CACHE.table()
        from ..program.invocation import invocation_identity

        cache: dict[int, tuple[Device, Hashable]] = device_units
        units_key = cache.get(id(device))
        if units_key is None or units_key[0] is not device:
            units_key = (device, _freeze_key(dict(device.resource_units)))
            if len(cache) >= DEVICE_UNITS_CACHE_LIMIT:
                cache.clear()
            cache[id(device)] = units_key
        sid_key = (
            replica, op.stage, device.rank, device.compute_units,
            units_key[1],
            op.family, op.recipe, op.dtype, op.layout, scope,
            self._op_key(op),
        )
        sid = self._service_identity_cache.get(sid_key)
        if sid is None:
            sid = invocation_identity(self.case, op, scope, device)
            if len(self._service_identity_cache) >= SERVICE_IDENTITY_CACHE_LIMIT:
                self._service_identity_cache.pop(next(iter(self._service_identity_cache)))
            self._service_identity_cache[sid_key] = sid
        return sid

    def _route_link_phase(
        self, phase_op: OpSpec, replica: int, volume: float, transport_options: TransportOptions,
        *, algorithm: str,
    ) -> tuple[dict[str, float], Mapping[str, tuple[int, int]], float]:
        band_plan: BandCollectivePlan | None = None
        if volume and algorithm in {"ring", "pairwise", "auto"}:
            band_collective_plan: _BandPlan = self.topology.band_collective_plan
            try:
                band_plan = band_collective_plan(
                    phase_op, {replica: volume}, algorithm=algorithm,
                    transport=transport_options,
                )
            except ModelingError as exc:
                if not str(exc).startswith("joint_collective_group_membership"):
                    raise
        if band_plan is not None:
            band_plan.register_die_injection_resources(self.engine)
        accounting: _RouteAccounting = self.topology.accounting
        routed = (
            _band_accounting(band_plan)
            if band_plan is not None
            else accounting(
                phase_op, replica, volume=volume, transport=transport_options
            )
        )
        return (self._bind_route_resources(phase_op, routed.wire_by_resource),
                routed.transaction_frames, float(routed.setup_ms))

    def _bind_route_resources(self, op: OpSpec, demands: Mapping[str, float]) -> dict[str, float]:
        missing = {name for name, amount in demands.items()
                   if amount > 0.0 and name not in self.engine.resources}
        if missing:
            topology_resources: Callable[[], Iterable[Resource]] = self.topology.resources
            resources = tuple(res for res in topology_resources() if res.name in missing)
            unbound = missing.difference(res.name for res in resources)
            if unbound:
                raise ModelingError(f"transport_resources_unbound:{op.op_id}:{sorted(unbound)}")
            self.engine.extend(resources)
        return dict(demands)

    def _route_megamoe_link_phases(
        self, op: OpSpec, replica: int, amount: float, transport_options: TransportOptions,
    ) -> tuple[dict[str, float], dict[str, tuple[int, int]], float, dict[str, dict[str, float]]]:
        phases = op.execution.fusion.fusion_phases
        disp_vol = next((phase.link_bytes.value_or(0.0) for phase in phases if phase.name == "dispatch"), 0.0)
        comb_vol = next((phase.link_bytes.value_or(0.0) for phase in phases if phase.name == "combine"), 0.0)
        declared_sum = disp_vol + comb_vol
        if declared_sum <= 0.0:
            disp_vol = float(amount)
        elif not math.isclose(declared_sum, float(amount), rel_tol=1e-9, abs_tol=1e-9):
            scale = float(amount) / declared_sum
            disp_vol *= scale
            comb_vol *= scale
        axis = op.sharding.group_axis.value_or(AxisName("ep"))
        collective = op.sharding.collective.value_or("alltoall")
        demands: dict[str, float] = {}
        frames: dict[str, tuple[int, int]] = {}
        phase_wires: dict[str, dict[str, float]] = {}
        setup = 0.0
        for phase_name, phase_vol in (("dispatch", disp_vol), ("combine", comb_vol)):
            if phase_vol <= 0.0:
                phase_wires[phase_name] = {}
                continue
            sharding = replace(
                op.sharding, group_axis=Slot.of(axis), collective=Slot.of(collective),
            )
            phase_op = replace(op, family=collective, link_bytes=phase_vol, sharding=sharding)
            algorithm = "pairwise" if sharding.peer_traffic.present else "ring"
            wire, p_frames, p_setup = self._route_link_phase(
                phase_op, replica, phase_vol, transport_options, algorithm=algorithm,
            )
            phase_wires[phase_name] = wire
            for res_name, val in wire.items():
                demands[res_name] = demands.get(res_name, 0.0) + val
            frames.update(p_frames)
            setup += p_setup
        return demands, frames, setup, phase_wires

    def _bind_context_work(
        self, context: RecipeContext, op: OpSpec, replica: int, recipe: Recipe | None,
        work: Mapping[str, float], transport_options: TransportOptions,
    ) -> tuple[
        dict[str, float], dict[str, tuple[int, int]], float,
        _CollectivePlanBinding | None, dict[str, dict[str, float]],
    ]:
        is_megamoe = op.execution.moe.megamoe_geometry.present
        explicit_algorithm = _recipe_algorithm(recipe)
        algorithm = explicit_algorithm or "ring"
        plan_algorithm = explicit_algorithm or "auto"
        if (not is_megamoe and algorithm == "ring" and recipe is not None
                and isinstance(recipe, _MeshCapableRecipe) and recipe.mesh_capable
                and self.topology.declares_direct_mesh(op, replica)):
            algorithm = "direct_mesh"
        band_plan: BandCollectivePlan | None = None
        link_vol = work.get("link", 0)
        if is_megamoe:
            plan_binding = None
        elif algorithm == "direct_mesh":
            plan = self.topology.joint_plan(op, {replica: link_vol}, algorithm=algorithm, transport=transport_options)
            if TYPE_CHECKING:
                assert isinstance(plan, DirectMeshPlan)
            self.topology.bind_direct_mesh(op, replica, plan)
            plan_binding = _CollectivePlanBinding(algorithm, plan=plan)
        else:
            if link_vol and plan_algorithm in {"ring", "pairwise", "auto"}:
                band_collective_plan: _BandPlan = self.topology.band_collective_plan
                try:
                    band_plan = band_collective_plan(
                        op, {replica: link_vol}, algorithm=plan_algorithm,
                        transport=transport_options,
                    )
                except ModelingError as exc:
                    if not str(exc).startswith("joint_collective_group_membership"):
                        raise
            if band_plan is not None:
                band_plan.register_die_injection_resources(self.engine)
            if band_plan is not None:
                plan_binding = _CollectivePlanBinding(algorithm, plan=band_plan)
            else:
                make_joint_plan = self.topology.joint_plan
                plan_binding = _lazy_collective_binding(
                    algorithm,
                    factory=lambda: make_joint_plan(
                        op, {replica: link_vol},
                        algorithm=algorithm, transport=transport_options))
        demands: dict[str, float] = {}
        frames: dict[str, tuple[int, int]] = {}
        setup = 0.0
        phase_links: dict[str, dict[str, float]] = {}
        accounting: _RouteAccounting = self.topology.accounting
        if op.sharding.peer_traffic.present and not link_vol and not is_megamoe:
            accounting(op, replica, volume=link_vol)
        for resource, amount in work.items():
            if resource == "link":
                if is_megamoe:
                    link_demands, link_frames, link_setup, phase_links = (
                        self._route_megamoe_link_phases(
                            op, replica, amount, transport_options,
                        )
                    )
                    for name, value in link_demands.items():
                        demands[name] = demands.get(name, 0.0) + value
                    frames.update(link_frames)
                    setup += link_setup
                    continue
                routed = (
                    _band_accounting(band_plan)
                    if band_plan is not None
                    else accounting(
                        op, replica, volume=amount, transport=transport_options)
                )
                demands.update(self._bind_route_resources(op, routed.wire_by_resource))
                frames.update(routed.transaction_frames)
                setup = routed.setup_ms
                continue
            if resource == "cube":
                portions = (tuple((row.dtype.value, row.flops) for row in op.matrix_flops_typed)
                            or op.matrix_flops or ((op.dtype or self.case.model.compute_dtype, amount),))
                bound = context.bind(Work(matrix=dict(portions)))
            else:
                bound = context.bind(Work(resources={resource: amount}))
            for name, value in bound.items():
                demands[name] = demands.get(name, 0) + value
        return demands, frames, setup, plan_binding, phase_links


    def _program_inputs(
        self, context: RecipeContext, recipe: Recipe, engine: Engine,
        replica: int | None, op: OpSpec, owner: str,
    ) -> tuple[_NativeTransport | None, tuple[Hashable, ...], bool, bool]:
        """Virtual-time-free lowering inputs of one operator occurrence."""
        transport = (
            self.native_transport(op, replica)
            if replica is not None and _is_native(recipe)
            else None)
        live_rates = tuple(
            (role, context.rates.get(res_name))
            for role, res_name in sorted(context.resource_names.items())
            if res_name in context.rates
        )
        inv_t = context.invocation_timing
        assert inv_t is None or isinstance(inv_t, InvocationTiming)
        do_compact = not engine.trace.maxlen or self._compact_step
        cp_binding = context.collective_plan
        cp_plan = cp_binding.plan if isinstance(cp_binding, _CollectivePlanBinding) else None
        band_key: Hashable = None
        if isinstance(cp_plan, _CachedCollectivePlan):
            cache_key: Callable[[], Hashable] = cp_plan.cache_key
            band_key = cache_key()
        stage_geom = (
            self.stage_geometry.get((replica, op.stage))
            if replica is not None else None
        )
        die_rank = stage_geom.rank if stage_geom is not None else None
        if die_rank is None and replica is not None:
            dies = self.stage_dies.get((replica, op.stage))
            if dies:
                die_rank = int(dies[0].rank)
        die_id = 0 if die_rank is None else int(die_rank)
        view = context.admission_memory_view
        l2_state_key = _admission_l2_cache_key(view, die_id)
        joint_native_service: Mapping[str, _MetadataValue] | None = context.joint_native_service
        prog_key = (
            owner, do_compact, _freeze_recipe_key(recipe), op.family, op.recipe, op.phase, op.stage,
            op.dtype, op.layout, op.requests, op.semantic_shape, op.local_shape, op.padded_shape,
            op.launch_shape, op.flops, op.matrix_flops, op.mte2_bytes,
            op.mte3_bytes, op.vector_ops, op.hbm_bytes, op.link_bytes,
            op.link_scope, op.source_boundary, op.returns,
            _freeze_key(_slot_value(op.precision_abi)),
            _freeze_key(_slot_value(op.kernel_binding)),
            _freeze_key(_slot_value(op.owner_schedule)),
            _freeze_key(op.port_precision_reqs),
            op.coverage,
            self._op_key(op), context.setup_ms, context.minimum_ms,
            (inv_t.startup_ms, inv_t.minimum_ms) if inv_t is not None else None,
            _freeze_key(joint_native_service),
            tuple(sorted(context.work.items())),
            tuple(sorted(context.service_caps.items())),
            tuple((k, tuple(sorted(v.items()))) for k, v in sorted(context.phase_link_work.items())),
            live_rates,
            context.group_buffers,
            _mechanism_signature(context.physical_mechanisms),
            op.stream or "main",
            context.stream_owners,
            band_key,
            l2_state_key,
        )
        token = _rank_token(context)
        replayable = (
            type(self).schedule_replay and token is not None
            and not op.link_bytes and not _recipe_algorithm(recipe)
            and (op.sharding.group_axis.value.value if op.sharding.group_axis.present
                 else "") not in {"ep", "local_tp"}
        )
        return transport, prog_key, do_compact, replayable

    def _lower_operator_program(
        self, context: RecipeContext, recipe: Recipe, engine: Engine, replica: int | None,
        name: str, prog_key: tuple[Hashable, ...], do_compact: bool,
    ) -> tuple[_ProgramCacheEntry, bool]:
        """Return ``((program, mapped, services), from_cache)`` for one operator."""
        hit = self._program_cache.get(prog_key)
        if hit is None and self._shared_eval_cache is not None:
            read: Callable[[tuple[Hashable, ...]], _ProgramCacheEntry | None] = self._shared_eval_cache.get
            hit = read(prog_key)
            if hit is not None:
                self._program_cache[prog_key] = hit
        if hit is not None:
            return hit, True
        mapped_list: list[JsonObject] = []
        svc_list: list[_ServiceRecord] = []
        orig_rec: Callable[[JsonObject], None] | None = context.record_mapping
        orig_svc: _ServiceRecorder | None = context.record_service

        def cap_map(rec: JsonObject) -> None:
            mapped_list.append(deepcopy(rec))
            if orig_rec is not None:
                orig_rec(rec)

        def cap_svc(curve: _ServiceCurve, basis: str, *, capacity_limited: bool = False) -> None:
            svc_list.append((deepcopy(curve), basis, capacity_limited))
            if orig_svc is not None:
                orig_svc(curve, basis, capacity_limited=capacity_limited)

        run_ctx = replace(
            context,
            record_mapping=cap_map if orig_rec is not None else None,
            record_service=cap_svc if orig_svc is not None else None,
        )
        program = self.lower_program(run_ctx, recipe)
        cp_binding = context.collective_plan
        cp_plan = cp_binding.plan if isinstance(cp_binding, _CollectivePlanBinding) else None
        joint_native_service: Mapping[str, _MetadataValue] | None = context.joint_native_service
        if (isinstance(cp_plan, _LocalWorkCollectivePlan)
                and _recipe_algorithm(recipe) is None
                and _recipe_algorithm(cp_binding) != "direct_mesh"
                and joint_native_service is None):
            if TYPE_CHECKING:
                assert not isinstance(program, NativeProgram)
            program = cp_plan.lower_with_local_work(context, program)
        program = self._apply_stream_owners_program(context, program)
        if do_compact:
            from ..program.coalesce import coalesce_execution_program
            program = coalesce_execution_program(program)
        entry = (program, tuple(mapped_list), tuple(svc_list))
        if len(self._program_cache) >= PROGRAM_CACHE_ENTRY_LIMIT:
            self._program_cache.pop(next(iter(self._program_cache)))
        self._program_cache[prog_key] = entry
        if self._shared_eval_cache is not None:
            put: Callable[[tuple[Hashable, ...], _ProgramCacheEntry], _ProgramCacheEntry] = self._shared_eval_cache.put
            put(prog_key, entry)
        return entry, False

    def _program_uses_fifo(self, context: RecipeContext, engine: Engine) -> bool:
        """True when FIFO arbitration could order this program by sequence."""
        names = engine.fifo_resource_names()
        if not names:
            return False
        if engine._fifo_live > 0:
            return True
        return any(resource in names for resource in context.resource_names.values())

    def _post_local_tp_transform(
        self, ops: _OperatorSequence,
    ) -> _OperatorSequence | tuple[OpSpec, ...]:
        """Apply TP/Local-TP MC2 overlap fusion after Local-TP sharding."""
        if (
            "tp_mc2_overlap" in tuple(self.case.runtime.lowering_passes or ())
            or bool(declared_field(self.case.runtime.metadata, "tp_mc2_overlap").value_or(False))
        ):
            from ..sharding.local_tp import tp_mc2_overlap_fusion
            act_dt = self.case.model.activation_dtype.strip()
            if not act_dt:
                raise ModelingError("tp_mc2_overlap_activation_dtype_required")
            return tuple(tp_mc2_overlap_fusion(ops, act_dt))
        return ops

    def _lower_local_tp_work(self, work: IterationWork, replica: int) -> IterationWork:
        """Apply the declared node-local dense placement once per graph."""
        parallel = self.case.runtime.parallel
        from ..sharding.local_tp import local_projection_policy, lower_local_projection_tp
        policy = local_projection_policy(self.case.runtime)
        if policy is None and not parallel.linear_sharding.placements:
            return work

        cohort_views = self._cohort_views
        if cohort_views is None:
            if (int(parallel.tp) == 1 and (parallel.linear_sharding.placements or policy is not None)
                    and (work.plan.requests or work.mode != "graph")):
                from ..sharding.local_tp import local_tp_replica_cohorts
                cohorts = local_tp_replica_cohorts(
                    self.case.machine, parallel, policy=policy)
                peers = next((group for group in cohorts if replica in group),
                             (replica,))
                cohort_views = {
                    int(rank): work.plan.requests
                    for peer in peers
                    for rank in self.topology.ranks(peer, 0)
                }
            else:
                cohort_views = (
                    {int(rank): work.plan.requests
                     for rank in self.topology.ranks(replica, 0)}
                    if work.plan.requests or work.mode != "graph"
                    else {}
                )
        ops = lower_local_projection_tp(
            work.ops, model=self.case.model, runtime=self.case.runtime,
            machine=self.case.machine, replica=replica,
            cohort_views=cohort_views, scope="target", policy=policy)
        ops = self._post_local_tp_transform(ops)
        return work if ops is work.ops else replace(work, ops=ops)
