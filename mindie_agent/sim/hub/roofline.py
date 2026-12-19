# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical roofline cuts from occurrence service and wall-clock intervals."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import ceil, inf, isfinite
from types import MappingProxyType
from typing import Literal, NamedTuple, TypeAlias

from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.core.memo_scope import IdentityKey, ScopedMemo
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    FabricPortKey,
    FabricTier,
    OccurrenceKey,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.hbm import hbm_linear_alpha, hbm_row_times
from mindie_agent.sim.ir.leaf_linkage import CoreType, TheoreticalLowerBound
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    ResourceWorkTerms,
    StageRole,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CollectiveKernelSpec,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.origin_receipt import (
    BoundType,
    EvaluatedKernelReceipt,
    PerDieSummaryMetrics,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot, int_present, scalar_present
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LeafAccessKey,
    LeafServiceModes,
    resolve_leaf_service_modes,
)
from mindie_agent.sim.schema.common import _DTYPE_BYTES, ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format, resolve_compute_peak_name

US_PER_MS = 1_000.0
PS_PER_US = 1_000_000
_LOW_PIPE_UTILIZATION = 0.15  # Same cutoff as silicon PMU attribution.
_LAUNCH_CLAMP_TOLERANCE_US = 0.001
_TFLOPS_TO_OPS_PER_MS = 1e9
_LINK_PIPES = frozenset({"hccl", "link"})
_LINK_SYNC_ROLES = frozenset({
    StageRole.RANK_BARRIER, StageRole.WIRE_STARTUP,
    StageRole.CCU_PRESYNC, StageRole.CCU_POSTSYNC, StageRole.PEER_ARRIVAL,
})

CubeWork: TypeAlias = tuple[tuple[ComputePrecision, float], ...]
CubeTimes: TypeAlias = dict[tuple[tuple[ComputePrecision, str], ...], float]
_Interval: TypeAlias = tuple[float, float]


def ratio(value: float, total: float) -> float:
    return value / total if total else 0.0


def resolve_cube_peak_flops_per_us(hw: ResolvedHardwareEnv, precision: str) -> float:
    key = resolve_compute_peak_name(canonical_format(precision.lower()), hw.cube_peak_aliases)
    peaks = dict(hw.cube_peaks_tflops)
    if key in peaks:
        return peaks[key] * 1e6
    for base, members in (("fp8", {"fp8_e4m3", "fp8_e5m2"}), ("fp4", {"fp4_e2m1", "mxfp4"})):
        if key in members and base in peaks:
            return peaks[base] * 1e6
        if key == base:
            rates = {peaks[member] for member in members & peaks.keys()}
            if len(rates) == 1:
                return rates.pop() * 1e6
    raise ModelingError(f"cube_peak_precision_unsupported:{hw.canonical_sku}:{precision}")


def _hbm_times(read_bytes: float, write_bytes: float, read_gbps: float, write_gbps: float,
               alpha: float) -> tuple[float, float, float]:
    read = read_bytes / (read_gbps * 1_000)
    write = write_bytes / (write_gbps * 1_000)
    return read, write, hbm_service_time(read, write, alpha)


def coupled_hbm_mbu(read_bytes: float, write_bytes: float, duration_us: float,
                    read_gbps: float, write_gbps: float, alpha: float) -> float:
    """Utilization from post-L2 directional DRAM bytes and decimal GB/s peaks."""
    return ratio(_hbm_times(read_bytes, write_bytes, read_gbps, write_gbps, alpha)[2], duration_us)


@dataclass(frozen=True, slots=True)
class DramService:
    read_bytes: int = 0
    write_bytes: int = 0
    l2_hit_bytes: int = 0
    bypass_read_bytes: int = 0
    copy_pipe_hit_bytes: int = 0
    writeback_bytes: int = 0
    # Private stores allocate fresh lines and still consume L2 bandwidth.
    allocated_write_bytes: int = 0


@dataclass(slots=True)
class SettledAccessService:
    """Admitted traffic across executions of one leaf stage access."""

    executions: int = 0
    dram_bytes: float = 0.0
    l2_hit_bytes: int = 0
    miss_copy_bytes: int = 0


def dram_service(
    program: LeafExecutionProgram, *, read_adjustment: float = 0.0, write_adjustment: float = 0.0,
    hit_adjustment: int = 0, writeback_bytes: float = 0.0,
) -> DramService:
    """Count admitted DRAM service and L2 hits once across all executed stage runs."""
    read = write = hits = bypass_read = 0.0
    copy_hits = 0
    bypass = program.hbm_bus_policy == "l2_bypass"
    for stage, count in program.stage_runs():
        if not stage.hbm_accesses:
            read += count * stage.work.hbm_read_bytes
            write += count * stage.work.hbm_write_bytes
            continue
        for access in stage.hbm_accesses:
            amount = count * access.dram_service_bytes
            if access.direction == "read":
                read += amount
                if access.l2_bypass:
                    bypass_read += amount
            else:
                write += amount
            if not access.l2_bypass and not bypass:
                hits += count * access.hit_bytes
                if access.l2_hits_on_copy_pipe:
                    copy_hits += count * access.hit_bytes
    if program.execution_kind == "native_peer":
        delta = program.memory_delta
        return DramService(delta.hbm_read_bytes, delta.hbm_write_bytes, delta.l2_hit_bytes)
    return DramService(
        round(read + read_adjustment), round(write + write_adjustment + writeback_bytes), round(hits) + hit_adjustment,
        round(read if bypass else bypass_read), copy_hits, round(writeback_bytes),
    )


def _bus_times(hw: ResolvedHardwareEnv, service: DramService, *, scalar: bool,
               physical: bool = False) -> tuple[float, float, float]:
    arch = hw.microarch.value if hw.microarch.present else None
    if scalar or arch is None:
        return _hbm_times(service.read_bytes, service.write_bytes, hw.hbm_peak_gbps, hw.hbm_peak_gbps, 1.0)
    overlay = hw.rate_overlay.value if hw.rate_overlay.present else None
    read, write, alpha = arch.hbm_read_gbps, arch.hbm_write_gbps, arch.hbm_rw_alpha
    if overlay is not None:
        read_rate, write_rate, interleave = overlay.hbm_read_rate, overlay.hbm_write_rate, overlay.hbm_interleave_alpha
        read = read_rate.value / 1e9 if read_rate.status == "present" else read
        write = write_rate.value / 1e9 if write_rate.status == "present" else write
        alpha = interleave.value if interleave.status == "present" else alpha
    if physical:
        read = max(read, arch.hbm_read_gbps, hw.hbm_peak_gbps)
        write = max(write, arch.hbm_write_gbps, hw.hbm_peak_gbps)
        # An aggregate cut cannot assume simultaneous reads and writes.
        alpha = hbm_linear_alpha(min(alpha, arch.hbm_rw_alpha))
    return _hbm_times(service.read_bytes, service.write_bytes, read, write, alpha)


def _matrix_payload_bytes(elements: int, dtype: str) -> int:
    # Only representations with a known width contribute a byte guarantee.
    return ceil(elements * _DTYPE_BYTES.get(canonical_format(dtype.lower()), 0))


def _matrix_dram_floor(kernel: PhysicalKernelOp, spec: MatrixKernelSpec,
                       service: DramService) -> DramService:
    """Bound distinct operand loads before applying any warm L2 credit."""
    left = _matrix_payload_bytes(spec.m * spec.k, spec.dtype_a)
    right = _matrix_payload_bytes(spec.n * spec.k, spec.dtype_b)
    bypass = min(service.bypass_read_bytes, right) if spec.l2_weight_cache_disable else service.bypass_read_bytes
    # The operands may alias. Ports may also supply data from on-chip buffers.
    cacheable = left if spec.l2_weight_cache_disable else max(left, right)
    if any(port.onchip_ub_resident for port in kernel.input_ports):
        cacheable = 0
    read = min(service.read_bytes, max(bypass, cacheable))
    return DramService(read, service.write_bytes, bypass_read_bytes=min(read, bypass))


def link_peak_gbps(hw: ResolvedHardwareEnv, group: Slot[HcclCommGroup]) -> float:
    if not group.present or group.value.fabric_tier == "infer":
        raise ModelingError("link_fabric_tier_missing")
    binding = group.value
    if binding.effective_rank_peak_gbps:
        return binding.effective_rank_peak_gbps
    for overlay in hw.links:
        if overlay.fabric_tier == binding.fabric_tier:
            return overlay.physical_peak_gbps or overlay.bw_gbps
    raise ModelingError(f"link_fabric_tier_missing:{binding.fabric_tier}")


def _cube_time(hw: ResolvedHardwareEnv, terms: CubeWork) -> Fraction:
    return sum((Fraction(str(amount)) / Fraction(str(resolve_cube_peak_flops_per_us(hw, dtype)))
                for dtype, amount in terms if amount), start=Fraction())


def _cube_time_cached(hw: ResolvedHardwareEnv, terms: CubeWork, memo: Slot[CubeTimes]) -> float:
    if not memo.present:
        return float(_cube_time(hw, terms))
    # Use the exact decimal representation that feeds the computation.
    key = tuple((dtype, str(amount)) for dtype, amount in terms if amount)
    cache = memo.value
    if key not in cache:
        cache[key] = float(_cube_time(hw, terms))
    return cache[key]


_AIV_PIPES = frozenset({"vector", "mte2_aiv", "mte3", "scalar_store_issue", "gm_hbm_cacheline_128b"})
_AIV_PIPE_PREFIXES = ("mte2_aiv_", "mte3_", "reg_", "ub_", "pipe_", "simt")


def _is_aiv_pipe(pipe: str) -> bool:
    return pipe in _AIV_PIPES or pipe.startswith(_AIV_PIPE_PREFIXES)


def _vector_time(hw: ResolvedHardwareEnv, work: ResourceWorkTerms, *, physical: bool = True) -> float:
    base = work.vector_time_us(dict(hw.vector_peaks_tflops))
    rates = dict(hw.microarch.value.pipe_rates_per_s) if hw.microarch.present else {}
    extended: defaultdict[str, float] = defaultdict(float)
    for term in work.extended:
        if term.amount and term.pipe in rates and _is_aiv_pipe(term.pipe):
            extended[term.pipe] += term.amount
    def rate(pipe: str) -> float:
        if physical:
            return hw.chip_physical_upper_rate(pipe)
        return hw.pipe_rate_contract(pipe).value.replay_rate

    return max(base, max((amount * 1e6 / rate(pipe) for pipe, amount in extended.items()), default=0.0))


def fixpipe_rate(hw: ResolvedHardwareEnv, occurrence: OccurrenceKey) -> float:
    if hw.rate_overlay.present:
        for pipe, rate in hw.rate_overlay.value.rates:
            if pipe == "fixpipe":
                return rate
    if hw.microarch.present:
        try:
            return hw.microarch.value.chip_pipe_rate("fixpipe")
        except ValueError as exc:
            raise ModelingError(f"fixpipe_rate_required:{occurrence}") from exc
    raise ModelingError(f"fixpipe_rate_required:{occurrence}")


def l2_service_rate(hw: ResolvedHardwareEnv) -> float:
    return hw.l2_service_bytes_per_s


_HwPipeTablesResolver = Callable[
    [ResolvedHardwareEnv],
    tuple[Mapping[str, float], LeafServiceModes, float],
]
_cache_hw_pipe_tables: Callable[[_HwPipeTablesResolver], _HwPipeTablesResolver] = lru_cache(maxsize=32)


@_cache_hw_pipe_tables
def _hw_scheduled_pipe_tables(
    hw: ResolvedHardwareEnv,
) -> tuple[Mapping[str, float], LeafServiceModes, float]:
    arch = hw.microarch.value
    peaks = dict(hw.vector_peaks_tflops)
    scopes = dict(arch.pipe_rate_scopes)
    rates = {
        pipe: arch.resolve_chip_rate(raw, scope if (scope := scopes.get(pipe)) is not None else "chip_total") / US_PER_MS
        for pipe, raw in arch.pipe_rates_per_s if raw > 0
    }
    if hw.rate_overlay.present:
        rates.update((pipe, rate / US_PER_MS) for pipe, rate in hw.rate_overlay.value.rates if rate > 0)
    modes = resolve_leaf_service_modes(hw)
    rates.update((name, mode.rate_per_s / US_PER_MS) for name, mode in modes.items())
    vector_peak = peaks.get("vector")
    vector_rate = (vector_peak if vector_peak is not None else 0.0) * _TFLOPS_TO_OPS_PER_MS
    rates.setdefault("vector", vector_rate)
    rates["cube"] = 1.0  # The engine normalizes precision-specific Cube demand to milliseconds.
    l2_rate = l2_service_rate(hw)
    if l2_rate > 0:
        rates["l2"] = l2_rate / US_PER_MS
    return MappingProxyType(rates), modes, vector_rate


class _PipeContext(NamedTuple):
    hardware: IdentityKey[ResolvedHardwareEnv]
    aic_units: int
    aiv_units: int
    bus_policy: str
    vector_core: bool
    barrier: bool
    link_group: bool
    collective_sync: bool
    link_rate: float


_AdmittedBytes: TypeAlias = tuple[tuple[float, float, float], ...]
_StageTimes: TypeAlias = tuple[float, float, float, float, float]
_ServiceKey: TypeAlias = tuple[_PipeContext, LeafStageSpec, int, _AdmittedBytes]
_STAGE_TIMES = ScopedMemo[_ServiceKey, _StageTimes]()
_STAGE_MEMO_LIMIT = 16384


def _admitted_bytes(
    stage: LeafStageSpec, settled_accesses: Mapping[LeafAccessKey, SettledAccessService] | None,
) -> _AdmittedBytes:
    """Snapshot actual per-execution service before reusing a stage projection."""
    if not stage.hbm_accesses:
        return ()
    values: list[tuple[float, float, float]] = []
    for access in stage.hbm_accesses:
        settled = settled_accesses.get((id(stage), id(access))) if settled_accesses else None
        if settled:
            values.append((settled.dram_bytes / settled.executions, settled.l2_hit_bytes / settled.executions,
                           settled.miss_copy_bytes / settled.executions))
        else:
            values.append((access.dram_service_bytes, access.hit_bytes, access.miss_bytes))
    return tuple(values)


def _scheduled_pipe_times_us(
    kernel: PhysicalKernelOp, leaf: LeafExecutionProgram, hw: ResolvedHardwareEnv, floors: Mapping[BoundType, float],
    group: HcclCommGroup | None, link_pipe: Literal["link", "host_dma"],
    *, settled_accesses: Mapping[LeafAccessKey, SettledAccessService] | None = None,
) -> dict[BoundType, float]:
    """Project stage service for attribution without changing the compulsory cut."""
    scheduled: dict[BoundType, float] = dict(floors)
    if not hw.microarch.present:
        return scheduled
    arch = hw.microarch.value
    base_rates, modes, vector_rate = _hw_scheduled_pipe_tables(hw)
    peaks = dict(hw.vector_peaks_tflops)
    fabric = hw.fabric.value if hw.fabric.present else None
    tier_result = fabric.tier(group.fabric_tier) if fabric is not None and group is not None else None
    tier = tier_result.value if tier_result is not None and tier_result.found else None
    link_rate = tier.service_bw_gbps * tier.rails * 1e6 if tier is not None else inf
    rates: Mapping[str, float]
    if "hccl" in base_rates and "link" in base_rates:
        rates = base_rates
    else:
        mut_rates = dict(base_rates)
        mut_rates.setdefault("hccl", link_rate)
        mut_rates.setdefault("link", link_rate)
        rates = mut_rates

    def port_rate(port: FabricPortKey) -> float:
        result = fabric.tier(port.port_or_rail_id.partition(":")[0]) if fabric is not None else None
        if result is not None and result.found:
            return result.value.service_bw_gbps * result.value.rails * 1e6
        return link_rate

    def pipe_time(stage: LeafStageSpec, amount: float, pipe: str, *, default_rate: float = inf,
                  fabric_pipe: bool = False) -> float:
        if not amount:
            return 0.0
        mode = modes.resolve(pipe)
        role = mode.value.role if mode.present else pipe
        if role in {"aic", "mte1", "mte2_aic", "fixpipe"} or role.startswith(("mte1_", "mte2_aic_")):
            partition, installed = leaf.stream_overlap.aic_core_partition, arch.aic_count
        elif role == "aiv" or _is_aiv_pipe(role):
            partition, installed = leaf.stream_overlap.aiv_core_partition, arch.aiv_count
        else:
            partition, installed = (), 1
        placed = next((len(term.units) for term in stage.placement if term.pipe in (pipe, role)), 0)
        active = placed or len(partition) or installed
        row = "vector" if pipe == "aiv" else "cube" if pipe == "aic" else pipe
        rate = rates.get(row, default_rate) * (active / installed) if installed else inf
        for cap in stage.caps:
            if cap.pipe_name == pipe or (fabric_pipe and cap.pipe_name in _LINK_PIPES):
                rate = min(rate, cap.resolved_chip_rate(arch, active_units=active))
        return amount * US_PER_MS / rate if rate > 0 else 0.0

    aiv_us = aic_us = hbm_us = l2_us = link_us = 0.0
    scalar = leaf.hbm_bus_policy == "legacy_scalar"
    collective_sync = group is not None and kernel.family != "barrier" and (
        isinstance(kernel.spec, CollectiveKernelSpec)
        or (isinstance(kernel.spec, VectorNormKernelSpec) and kernel.abi_binding.implementation_id == "allreduce")
    )
    context = _PipeContext(
        IdentityKey(hw), len(leaf.stream_overlap.aic_core_partition), len(leaf.stream_overlap.aiv_core_partition),
        leaf.hbm_bus_policy, leaf.core_type == "AIV", kernel.family == "barrier",
        group is not None, collective_sync, link_rate,
    )
    cache = _STAGE_TIMES.table()

    def project(stage: LeafStageSpec, owners: int, admitted: _AdmittedBytes) -> _StageTimes:
        work = stage.work
        vector = pipe_time(stage, work.vector_time_us(peaks) * vector_rate / US_PER_MS, "aiv")
        cube = pipe_time(stage, sum(flops / (hw.native_cube_peak_tflops(dtype) * _TFLOPS_TO_OPS_PER_MS)
                                    for dtype, flops in work.aic_flops if flops), "aic")
        vector_pipes: defaultdict[str, float] = defaultdict(float)
        mode_times: defaultdict[str, float] = defaultdict(float)
        for term in work.extended:
            mode = modes.resolve(term.pipe)
            if mode.present:
                mode_times[mode.value.role] += pipe_time(stage, term.amount, term.pipe)
            elif _is_aiv_pipe(term.pipe) and not term.pipe.startswith(("mte2_", "mte3")):
                vector_pipes[term.pipe] += term.amount
        aiv = max(vector + mode_times["vector"],
                  max((pipe_time(stage, amount, pipe) for pipe, amount in vector_pipes.items()), default=0.0))
        fixpipe = max(work.fixpipe_bytes, sum(access.aligned_bytes for access in stage.hbm_accesses
                                             if access.copy_pipe == "fixpipe"))
        aic = max(cube, pipe_time(stage, work.mte1_bytes, "mte1") + mode_times["mte1"],
                  pipe_time(stage, fixpipe, "fixpipe") + mode_times["fixpipe"])
        read, write = work.hbm_read_bytes, work.hbm_write_bytes
        hits = work.l2_bytes
        if stage.hbm_accesses:
            read = write = 0.0
            copy_bytes: defaultdict[str, float] = defaultdict(float)
            for access, (dram, hit, miss) in zip(stage.hbm_accesses, admitted, strict=True):
                if access.direction == "read":
                    read += dram
                else:
                    write += dram
                if not (access.l2_bypass or access.l2_hits_on_copy_pipe):
                    hits += hit
                if access.copy_pipe != "fixpipe":
                    # Attribute warm service to shared L2 when it has its own row.
                    copy_bytes[access.copy_pipe] += miss + (hit if access.l2_hits_on_copy_pipe else 0)
            copy_us = max((pipe_time(stage, amount, pipe) for pipe, amount in copy_bytes.items()), default=0.0)
        else:
            copy_us = max(pipe_time(stage, min(read, work.mte2_aic_bytes), "mte2_aic"),
                          pipe_time(stage, min(read, work.mte2_aiv_bytes), "mte2_aiv"),
                          pipe_time(stage, min(write, work.mte3_bytes), "mte3"))
        read_us, write_us, bus_us = _bus_times(hw, DramService(round(read), round(write)), scalar=scalar)
        if not scalar and read_us and write_us:
            overlay = hw.rate_overlay.value if hw.rate_overlay.present else None
            alpha = (overlay.hbm_interleave_alpha.value if overlay is not None
                     and overlay.hbm_interleave_alpha.status == "present" else arch.hbm_rw_alpha)
            row_r, row_w = hbm_row_times(read_us, write_us, alpha)
            read *= row_r / read_us
            write *= row_w / write_us
        hbm = max(copy_us, bus_us, pipe_time(stage, read, "hbm_r"), pipe_time(stage, write, "hbm_w"),
                  *(mode_times[role] for role in ("mte2", "mte2_aic", "mte2_aiv", "mte3", "hbm")))
        # Every owner consumes physical bandwidth. The fixed wait is shared
        # by concurrent templates and occurs once per wave.
        latency = stage.latency_ms * US_PER_MS / owners
        port_work: defaultdict[str, float] = defaultdict(float)
        port_rates: dict[str, float] = {}
        for term in work.extended:
            if term.fabric.present:
                binding = term.fabric.value
                port = binding.port
                row = port.engine_resource_name
                port_work[row] += term.amount
                port_rates[row] = binding.port_rate or port_rate(port)
            elif term.pipe in {"hccl_tx", "hccl_rx", "switch_plane"}:
                port_work[term.pipe] += term.amount
                port_rates.setdefault(term.pipe, link_rate)
        for port_term in work.fabric_work:
            row = port_term.port.engine_resource_name
            port_work[row] += port_term.byte_count
            port_rates[row] = next(iter(port_term.explicit_bytes_per_ms), port_rate(port_term.port))
        if work.hccl_bytes:
            port_work["hccl"] += work.hccl_bytes
            port_rates.setdefault("hccl", link_rate)
        local_memory = (stage.hbm_accesses or read or write or hits
                        or work.mte2_aic_bytes or work.mte2_aiv_bytes or work.mte3_bytes)
        is_fixpipe_setup = stage.stage_role == "fixpipe_setup" or any(
            place.pipe == "fixpipe" for place in stage.placement
        )
        link_wait = (
            group is not None and kernel.family != "barrier"
            and (collective_sync or stage.stage_role in _LINK_SYNC_ROLES)
            and latency and not (aic or aiv or work.aicpu_ms or local_memory or is_fixpipe_setup)
        )
        link = 0.0
        if port_work or link_wait:
            transfer = max((pipe_time(stage, amount, pipe, fabric_pipe=True, default_rate=port_rates[pipe])
                            for pipe, amount in port_work.items()), default=0.0)
            # The replay stage completes after both its latency and wire service.
            link = max(transfer, latency)
        elif fixpipe or is_fixpipe_setup:
            aic += latency
        elif local_memory:
            hbm += latency
        elif aic:
            aic += latency
        elif aiv or (leaf.core_type == "AIV" and kernel.family != "barrier" and not work.aicpu_ms
                     and stage.stage_role != "launch"):
            aiv += latency
        l2 = pipe_time(stage, hits, "l2") if leaf.hbm_bus_policy != "l2_bypass" else 0.0
        return aiv, aic, hbm, l2, link

    for stage, repeats, owners in leaf.service_runs():
        admitted = _admitted_bytes(stage, settled_accesses)
        key = context, stage, owners, admitted
        times = cache.get(key)
        if times is None:
            times = project(stage, owners, admitted)
            if len(cache) < _STAGE_MEMO_LIMIT:
                cache[key] = times
        aiv, aic, hbm, l2, link = times
        count = repeats * owners
        aiv_us += aiv * count
        aic_us += aic * count
        hbm_us += hbm * count
        l2_us += l2 * count
        link_us += count * link
    stage_times: dict[BoundType, float] = {
        "aiv": aiv_us, "aic": aic_us, "hbm": hbm_us, "l2": l2_us, link_pipe: link_us,
    }
    # The floors include admitted DRAM and shared L2 service after residency settles.
    for pipe, busy in stage_times.items():
        scheduled[pipe] = max(scheduled[pipe], busy)
    return scheduled


def _classify(scheduled: Mapping[BoundType, float], duration: float, *, barrier: bool) -> BoundType:
    work_pipes = {pipe: busy for pipe, busy in scheduled.items() if pipe != "launch"}
    best_pipe = max(work_pipes, key=work_pipes.__getitem__)
    best_us = work_pipes[best_pipe]
    if not best_us:
        return ("overlap_wait" if barrier else "launch") if duration else "zero_work"
    launch = scheduled["launch"]
    if best_us >= _LOW_PIPE_UTILIZATION * duration and (
        best_pipe in {"link", "host_dma"} or best_us >= launch or duration > launch + _LAUNCH_CLAMP_TOLERANCE_US
    ):
        return best_pipe
    return "launch"


def _union(intervals: Iterable[_Interval]) -> float:
    total = end = 0.0
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def paired_compute_overlap(cube: Sequence[_Interval], vector: Sequence[_Interval]) -> float:
    """Union of Cube/AIV intersections within one paired engine occurrence."""
    common = _union((max(a, c), min(b, d)) for a, b in cube for c, d in vector if max(a, c) < min(b, d))
    return ratio(common, min(_union(cube), _union(vector)))


def kernel_receipt(kernel: PhysicalKernelOp, hw: ResolvedHardwareEnv, start_us: float, duration_us: float,
                   program: Slot[LeafExecutionProgram], *, exposed_us: float = 0.0,
                   transport_cut_us: Slot[float] = EMPTY_SLOT, cv_overlap_ratio: float = 0.0) -> EvaluatedKernelReceipt:
    return kernel_roofline(kernel, hw, start_us, duration_us, program, exposed_us=exposed_us,
                           transport_cut_us=transport_cut_us, cv_overlap_ratio=cv_overlap_ratio)[0]


@dataclass(frozen=True, slots=True)
class KernelReplayTiming:
    start_ns: int
    end_ns: int
    host_ns: int = 0
    descriptor_ns: int = 0


@dataclass(frozen=True, slots=True)
class KernelResourceWork:
    """Physical work on shared die resources for the step-level resource cut."""

    rank: int
    dram: DramService
    cube_us: float
    vector_us: float
    fixpipe_us: float
    l2_us: float
    fabric_tier: FabricTier | Literal["none"]
    compulsory_link_us: float
    cacheable_matrix_read_bytes: int = 0
    fabric_port_us: tuple[tuple[FabricPortKey, float], ...] = ()


def _physical_fabric_rows(
    hw: ResolvedHardwareEnv, work: ResourceWorkTerms, leaf: LeafExecutionProgram | None,
    tier: FabricTier | Literal["none"],
) -> tuple[tuple[FabricPortKey, float], ...]:
    ports: defaultdict[FabricPortKey, float] = defaultdict(float)
    rates: defaultdict[FabricPortKey, float] = defaultdict(float)

    def collect(terms: ResourceWorkTerms, count: int) -> None:
        for term in terms.extended:
            if term.fabric.present and term.amount:
                binding = term.fabric.value
                ports[binding.port] += count * term.amount
                rates[binding.port] = max(rates[binding.port], binding.port_rate)
        for item in terms.fabric_work:
            if item.byte_count:
                ports[item.port] += count * item.byte_count
                rates[item.port] = max(rates[item.port], next(iter(item.explicit_bytes_per_ms), 0.0))

    if leaf is not None:
        for stage, count in leaf.stage_runs():
            collect(stage.work, count)
    if not ports:
        collect(work, 1)
    rows = []
    for port, count_bytes in ports.items():
        rate = rates[port]
        if hw.fabric.present:
            fabric = hw.fabric.value
            tier_name, _, endpoint = port.port_or_rail_id.partition(":")
            port_tier = fabric.tier(tier_name)
            if not port_tier.found and tier != "none":
                port_tier = fabric.tier(tier)
            if port_tier.found:
                resolved = port_tier.value
                peak = resolved.physical_peak_gbps
                if port.resource_kind == "pcie_rc" and resolved.node_rc_ceiling_gbps.present:
                    peak = resolved.node_rc_ceiling_gbps.value
                elif port.resource_kind == "switch_rail" and port.port_or_rail_id == resolved.tier:
                    peak = resolved.switch_capacity_gbps.value_or(peak * resolved.rails)
                # Collective ports name a rank, domain, or rank pair. Explicit
                # rail identifiers retain their individual physical peak.
                elif tier_name == resolved.tier and (
                    not endpoint or (port.direction != "bidir" and all(
                        rank.isdecimal() for rank in endpoint.split("_to_", 1)
                    ))
                ):
                    peak *= resolved.rails
                rate = max(rate, peak * 1e6)
        if rate:
            rows.append((port, count_bytes * US_PER_MS / rate))
    return tuple(rows)


def kernel_roofline(kernel: PhysicalKernelOp, hw: ResolvedHardwareEnv, start_us: float, duration_us: float,
                    program: Slot[LeafExecutionProgram], *, exposed_us: float = 0.0,
                    transport_cut_us: Slot[float] = EMPTY_SLOT,
                    cv_overlap_ratio: float = 0.0,
                    admitted_dram: Slot[DramService] = EMPTY_SLOT,
                    cube_times: Slot[CubeTimes] = EMPTY_SLOT,
                    replay_timing: Slot[KernelReplayTiming] = EMPTY_SLOT,
                    capture_segment_key: Slot[CaptureSegmentKey] = EMPTY_SLOT,
                    abi_invocation: Slot[AbiInvocationSpec] = EMPTY_SLOT,
                    settled_accesses: Mapping[LeafAccessKey, SettledAccessService] | None = None,
                    native_accel_used: bool = False,
                    native_disabled_reason: str = "no_engine_replay") -> tuple[EvaluatedKernelReceipt, KernelResourceWork]:
    """INV-ROOFLINE-UPPER-SUPPLY: bound compulsory work using physical supply."""
    leaf = program.value if program.present else None
    work = leaf.total_work if leaf is not None else ResourceWorkTerms()
    useful = leaf.useful_flops.value if leaf and leaf.useful_flops.status == "present" else work.aic_flops
    issued_cube = _cube_time_cached(hw, work.aic_flops, cube_times)
    useful_cube = issued_cube if useful is work.aic_flops else _cube_time_cached(hw, useful, cube_times)
    cube = useful_cube
    if (clock := (hw.observed_clock.value if hw.observed_clock.present else None)) is not None:
        cube *= clock.ratio_vs_nominal
    vector_work = work
    if (leaf is not None and (leaf.family == "collectives" or isinstance(kernel.spec, CollectiveKernelSpec))
            and leaf.core_type != "AIV"
            and not any(stage.work.total_aiv_ops for stage, _ in leaf.stage_runs())):
        # Transport reductions stay in the algebra ledger and issue no AIV arithmetic.
        vector_work = replace(work, aiv_ops=0, aiv_ops_by_dtype=())
    vector = _vector_time(hw, vector_work, physical=False)
    if admitted_dram.present:
        service = admitted_dram.value
    elif leaf is not None:
        service = dram_service(leaf)
    else:
        service = DramService(round(work.hbm_read_bytes), round(work.hbm_write_bytes))
    scalar = leaf is None or leaf.hbm_bus_policy == "legacy_scalar"
    read_us, write_us, hbm = _bus_times(hw, service, scalar=scalar)
    link_bytes = round(work.hccl_bytes)
    group = kernel.hccl_group
    binding = group.value if group.present else None
    tier: FabricTier | Literal["none"] = "none"
    if binding is not None and binding.fabric_tier != "infer":
        tier = binding.fabric_tier
    is_host = tier in {"host_h2d", "host_d2h"}
    fabric_rows = _physical_fabric_rows(hw, work, leaf, tier)
    port_cut = max((time for _, time in fabric_rows), default=0.0)
    link = transport_cut_us.value_or(port_cut)
    if not transport_cut_us.present and not fabric_rows and link_bytes:
        link = link_bytes / (link_peak_gbps(hw, group) * 1_000)
    fixpipe_us = work.fixpipe_bytes * 1e6 / fixpipe_rate(hw, kernel.occurrence_key) if work.fixpipe_bytes else 0.0
    l2_rate = l2_service_rate(hw)
    shared_l2_hits = service.l2_hit_bytes - service.copy_pipe_hit_bytes
    explicit_l2_work = (sum(count * stage.work.l2_bytes for stage, count in leaf.stage_runs())
                        if leaf is not None else work.l2_bytes)
    shared_l2_work = shared_l2_hits + explicit_l2_work
    if shared_l2_work and (not isfinite(l2_rate) or l2_rate <= 0):
        raise ModelingError(f"l2_service_rate_required:{kernel.occurrence_key}")
    l2 = shared_l2_work * 1e6 / l2_rate if shared_l2_work else 0.0
    launch = max(leaf.floor.minimum_ms, leaf.floor.setup_ms, leaf.floor.dispatch_floor_ms,
                 leaf.floor.barrier_floor_ms) * US_PER_MS if leaf else 0.0
    floors: dict[BoundType, float] = {"hbm": hbm, "aic": max(issued_cube, fixpipe_us), "aiv": vector,
        "link": 0.0 if is_host else link, "host_dma": link if is_host else 0.0, "l2": l2, "launch": launch}
    floors["aicpu"] = work.aicpu_ms * US_PER_MS
    physical_service = service
    physical_cube = issued_cube
    physical_vector = _vector_time(hw, vector_work)
    physical_fixpipe = fixpipe_us
    if work.fixpipe_bytes and hw.pipe_rate_contract("fixpipe").present:
        physical_fixpipe = work.fixpipe_bytes * 1e6 / hw.chip_physical_upper_rate("fixpipe")
    physical_l2_rate = l2_rate
    if hw.microarch.present and any(pipe == "l2" for pipe, _ in hw.microarch.value.pipe_rates_per_s):
        physical_l2_rate = max(l2_rate, hw.chip_physical_upper_rate("l2"))
    physical_l2 = shared_l2_work * 1e6 / physical_l2_rate if shared_l2_work else 0.0
    cacheable_matrix_read = 0
    matrix_operand_floor = 0.0
    compulsory_hbm: float | None = None
    match kernel.spec:
        case MatrixKernelSpec() as spec if leaf is not None:
            if spec.grouped.present:
                compulsory_hbm = leaf.lineage.theoretical_bound.hbm_floor_us or None
                physical_service = DramService(service.read_bytes, service.write_bytes)
                physical_cube = useful_cube
                physical_l2 = 0.0
            elif leaf.useful_flops.status == "present":
                physical_cube = useful_cube
                physical_l2 = 0.0
                if hw.microarch.present and hw.microarch.value.l2_bytes and 0 < l2_rate < inf:
                    physical_service = _matrix_dram_floor(kernel, spec, service)
                    cacheable_matrix_read = physical_service.read_bytes - physical_service.bypass_read_bytes
                    if cacheable_matrix_read:
                        # A warm operand can arrive over either path. Their combined peak
                        # bounds delivery without assigning this GEMM the die's L2 capacity.
                        dram_read_us = _bus_times(
                            hw, DramService(cacheable_matrix_read), scalar=scalar, physical=True,
                        )[0]
                        l2_read_us = cacheable_matrix_read * 1e6 / physical_l2_rate
                        matrix_operand_floor = dram_read_us * l2_read_us / (dram_read_us + l2_read_us)
        case AttentionKernelSpec(variant=variant):
            physical_cube = useful_cube
            physical_l2 = 0.0
            if leaf is not None:
                compulsory_hbm = leaf.lineage.theoretical_bound.hbm_floor_us or None
                if variant == "gqa_prefill" and leaf.useful_flops.status == "present":
                    # The tile schedule's softmax rescales and intermediate
                    # handoffs are service costs. Use the invariant QK and PV
                    # arithmetic for the dense prefill compute floor.
                    physical_vector = physical_fixpipe = 0.0
        case (CollectiveKernelSpec(collective="allreduce") | VectorNormKernelSpec()) as spec if (
            leaf is not None and (isinstance(spec, CollectiveKernelSpec)
                                  or kernel.abi_binding.implementation_id == "allreduce")
        ):
            compulsory_hbm = leaf.lineage.theoretical_bound.hbm_floor_us or None
            physical_l2 = 0.0
            compulsory_link = leaf.lineage.theoretical_bound.link_floor_us
            if compulsory_link:
                link = min(link, compulsory_link)
        case MoeDispatchKernelSpec(variant=variant) if leaf is not None and (
            variant.startswith("mc2_") or variant in {"megamoe_fused", "dispatch_ffn_combine"}
        ):
            link = leaf.lineage.theoretical_bound.link_floor_us or link
    if link != port_cut:
        # Attribute a scalar-only compulsory cut to the fabric tier.
        fabric_rows = ()
    kernel_service = replace(physical_service, read_bytes=physical_service.bypass_read_bytes) if (
        cacheable_matrix_read
    ) else physical_service
    physical_hbm = _bus_times(hw, kernel_service, scalar=scalar, physical=True)[2]
    compute_floor = max(physical_cube, physical_fixpipe, physical_vector, floors["aicpu"])
    memory_floor = max(physical_hbm, physical_l2, matrix_operand_floor)
    if compulsory_hbm is not None:
        memory_floor = max(physical_l2, min(physical_hbm, compulsory_hbm))
        if memory_floor < physical_hbm:
            # Preserve the directional mix and round down to whole compulsory bytes.
            scale = memory_floor / physical_hbm
            physical_service = DramService(
                int(physical_service.read_bytes * scale), int(physical_service.write_bytes * scale),
            )
    floor = max(compute_floor, memory_floor, link)
    if round(floor * PS_PER_US) > round(duration_us * PS_PER_US):
        raise ModelingError(f"law1_kernel_conservation_violated:{kernel.occurrence_key}:{floor}>{duration_us}")
    # Preserve exact conservation when the timestamps agree at picosecond precision.
    duration_us = max(duration_us, floor)
    scheduled = _scheduled_pipe_times_us(kernel, leaf, hw, floors, binding,
                                         "host_dma" if is_host else "link",
                                         settled_accesses=settled_accesses) if leaf else floors
    bound = _classify(scheduled, duration_us, barrier=kernel.family == "barrier")
    core: CoreType = "HCCL" if link_bytes else "MIX" if issued_cube and vector else "AIC" if issued_cube else "AIV"
    lineage = replace(leaf.lineage, theoretical_bound=TheoreticalLowerBound(
        compute_floor, memory_floor, link, l_star_us=floor,
    )) if leaf else None
    timing = replay_timing.value if replay_timing.present else None
    abi_core = (kernel.abi_binding.declared_core_type.value if isinstance(kernel.abi_binding, ResolvedAbiCapability)
                and kernel.abi_binding.declared_core_type.present else None)
    receipt = EvaluatedKernelReceipt(
        kernel.occurrence_key, kernel.abi_binding.aclnn_symbol, kernel.family, kernel.stream_id,
        abi_core or (leaf.core_type if leaf else "LAUNCH" if bound == "launch" and not floor else core),
        start_us, duration_us, floor, max(0.0, duration_us - floor), work.total_aic_flops,
        service.read_bytes, service.write_bytes, service.read_bytes + service.write_bytes,
        0 if is_host else link_bytes, ratio(cube, duration_us), ratio(hbm, duration_us),
        ratio(floors["link"], duration_us), bound, exposed_us=exposed_us,
        gap_ratio=scalar_present(duration_us / floor) if floor else Metric.not_applicable(), vector_ops=work.total_aiv_ops,
        l2_hit_bytes=service.l2_hit_bytes - service.allocated_write_bytes,
        host_dma_bytes=link_bytes if is_host else 0, fabric_tier=tier,
        vec_mfu=ratio(vector, duration_us), read_mbu=ratio(read_us, duration_us),
        write_mbu=ratio(write_us, duration_us), host_dma_util=ratio(floors["host_dma"], duration_us),
        roofline_efficiency=ratio(floor, duration_us), cv_overlap_ratio=cv_overlap_ratio,
        active_feature_flags=kernel.abi_binding.active_feature_flags,
        capture_lineage=Slot.of(lineage) if lineage is not None else Slot(), issued_work=Slot.of(work),
        useful_flops=sum(amount for _, amount in useful), traffic_basis="executed_leaf" if leaf else "legacy_declared",
        l2_miss_bytes=int_present(leaf.memory_delta.l2_miss_bytes) if leaf else Metric.unobserved(),
        implementation_id=kernel.abi_binding.implementation_id if timing is not None else "",
        start_ns=timing.start_ns if timing is not None else 0,
        end_ns=timing.end_ns if timing is not None else 0,
        duration_ns=timing.end_ns - timing.start_ns if timing is not None else 0,
        host_submit_ns=timing.host_ns if timing is not None else 0,
        descriptor_issue_ns=timing.descriptor_ns if timing is not None else 0,
        capture_segment_key=capture_segment_key,
        abi_invocation=abi_invocation,
        native_accel_used=native_accel_used,
        native_disabled_reason="" if native_accel_used else native_disabled_reason or "no_native_window",
    )
    return receipt, KernelResourceWork(
        kernel.occurrence_key[2], physical_service, physical_cube,
        min(physical_vector, vector_work.vector_time_us(dict(hw.vector_peaks_tflops))), physical_fixpipe, physical_l2,
        tier, link, cacheable_matrix_read, fabric_rows,
    )


def _step_resource_cut(hw: ResolvedHardwareEnv, kernel_work: tuple[KernelResourceWork, ...],
                       scalar_ranks: frozenset[int]) -> float:
    """Sum work that shares a physical resource and take the busiest resource."""
    by_rank: defaultdict[int, list[KernelResourceWork]] = defaultdict(list)
    by_fabric: defaultdict[tuple[int, FabricTier | Literal["none"]], float] = defaultdict(float)
    by_port: defaultdict[tuple[int, FabricPortKey], float] = defaultdict(float)
    for work in kernel_work:
        by_rank[work.rank].append(work)
        if work.fabric_port_us:
            for port, port_us in work.fabric_port_us:
                by_port[work.rank, port] += port_us
        else:
            by_fabric[work.rank, work.fabric_tier] += work.compulsory_link_us
    cut = max(max(by_fabric.values(), default=0.0), max(by_port.values(), default=0.0))
    l2_capacity = hw.microarch.value.l2_bytes if hw.microarch.present else 0
    for rank, rows in by_rank.items():
        # Cacheable operands share one initial residency budget on the die.
        warm_bytes = min(l2_capacity, sum(row.cacheable_matrix_read_bytes for row in rows))
        service = DramService(sum(row.dram.read_bytes for row in rows) - warm_bytes,
                              sum(row.dram.write_bytes for row in rows))
        cut = max(cut, _bus_times(hw, service, scalar=rank in scalar_ranks, physical=True)[2],
                  sum(row.cube_us for row in rows), sum(row.vector_us for row in rows),
                  sum(row.fixpipe_us for row in rows), sum(row.l2_us for row in rows))
    return cut


def _die_metrics(rank: int, kernels: Sequence[EvaluatedKernelReceipt], duration: float,
                 hw: ResolvedHardwareEnv, scalar: bool) -> PerDieSummaryMetrics:
    active = _union((k.start_us, k.start_us + k.duration_us) for k in kernels if k.duration_us)
    cube = sum(k.mfu * k.duration_us for k in kernels)
    vector = sum(k.vec_mfu * k.duration_us for k in kernels)
    service = DramService(sum(k.hbm_read_bytes for k in kernels), sum(k.hbm_write_bytes for k in kernels))
    read, write, hbm = _bus_times(hw, service, scalar=scalar)
    return PerDieSummaryMetrics(rank, active, ratio(duration - active, duration), ratio(cube, duration),
                                ratio(vector, duration), ratio(read, duration), ratio(write, duration),
                                ratio(hbm, duration), ratio(cube, active), ratio(hbm, active))


def step_roofline(summary: StepSummaryMetrics, kernels: tuple[EvaluatedKernelReceipt, ...],
                  hw: ResolvedHardwareEnv, *, scalar_ranks: frozenset[int],
                  critical_path_us: float, resource_cut_us: float = 0.0,
                  kernel_work: Slot[tuple[KernelResourceWork, ...]] = EMPTY_SLOT) -> StepSummaryMetrics:
    groups: defaultdict[int, list[EvaluatedKernelReceipt]] = defaultdict(list)
    for kernel in kernels:
        groups[kernel.occurrence_key[2]].append(kernel)
    duration = summary.step_span_us
    per_die = tuple(_die_metrics(rank, ops, duration, hw, rank in scalar_ranks)
                    for rank, ops in sorted(groups.items()))
    count = len(per_die)
    active = sum(d.active_span_us for d in per_die)
    fleet_time = count * duration
    cube = sum(d.step_mfu * duration for d in per_die)
    hbm = sum(d.step_mbu * duration for d in per_die)
    links: defaultdict[tuple[int, str], float] = defaultdict(float)
    for kernel in kernels:
        links[kernel.occurrence_key[2], kernel.fabric_tier] += kernel.link_util * kernel.duration_us
    if kernel_work.present:
        physical_cut = _step_resource_cut(hw, kernel_work.value, scalar_ranks)
    else:
        # Without leaf work this projection can only aggregate admitted DRAM service.
        physical_cut = max((_bus_times(hw, DramService(
            sum(k.hbm_read_bytes for k in ops), sum(k.hbm_write_bytes for k in ops),
        ), scalar=rank in scalar_ranks, physical=True)[2] for rank, ops in groups.items()), default=0.0)
    effective_resource_cut = max(resource_cut_us, physical_cut)
    floor = max(effective_resource_cut, critical_path_us)
    if round(floor * PS_PER_US) > round(duration * PS_PER_US):
        raise ModelingError(f"law1_step_conservation_violated:{floor}>{duration}")
    floor = min(floor, duration)
    return replace(summary, l_star_step_us=floor, overlap_efficiency=ratio(floor, duration),
                   l_star_resource_cut_us=effective_resource_cut, l_star_critical_path_us=critical_path_us,
                   mfu=ratio(cube, fleet_time), mbu=ratio(hbm, fleet_time),
                   link_util=ratio(max(links.values(), default=0.0), duration),
                   active_span_us=ratio(active, count), bubble_ratio=ratio(fleet_time - active, fleet_time),
                   active_mfu=ratio(cube, active), active_mbu=ratio(hbm, active),
                   vec_mfu=ratio(sum(d.step_vec_mfu for d in per_die), count),
                   read_mbu=ratio(sum(d.step_read_mbu for d in per_die), count),
                   write_mbu=ratio(sum(d.step_write_mbu for d in per_die), count),
                   peak_die_mfu=max((d.step_mfu for d in per_die), default=0.0),
                   peak_die_mbu=max((d.step_mbu for d in per_die), default=0.0), per_die=per_die)
