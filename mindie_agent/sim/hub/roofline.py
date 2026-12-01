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
from dataclasses import dataclass, replace
from fractions import Fraction

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.origin_receipt import (
    BoundType,
    EvaluatedKernelReceipt,
    PerDieSummaryMetrics,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format, resolve_compute_peak_name

US_PER_MS = 1_000.0
PS_PER_US = 1_000_000


def ratio(value: float, total: float) -> float:
    return value / total if total else 0.0


def resolve_cube_peak_flops_per_us(hw: ResolvedHardwareEnv, precision: str) -> float:
    key = resolve_compute_peak_name(canonical_format(precision.lower()), hw.cube_peaks_tflops, hw.cube_peak_aliases)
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
    return read, write, max(read + alpha * write, write + alpha * read)


def coupled_hbm_mbu(read_bytes: float, write_bytes: float, duration_us: float,
                    read_gbps: float, write_gbps: float, alpha: float) -> float:
    """Utilization from post-L2 directional DRAM bytes and decimal GB/s peaks."""
    return ratio(_hbm_times(read_bytes, write_bytes, read_gbps, write_gbps, alpha)[2], duration_us)


@dataclass(frozen=True, slots=True)
class DramService:
    read_bytes: int = 0
    write_bytes: int = 0
    l2_hit_bytes: int = 0


def dram_service(program: LeafExecutionProgram) -> DramService:
    """Count admitted DRAM service and L2 hits once across all executed stage runs."""
    read = write = hits = 0.0
    for stage, count in program.stage_runs():
        if not stage.hbm_accesses:
            read += count * stage.work.hbm_read_bytes
            write += count * stage.work.hbm_write_bytes
            continue
        for access in stage.hbm_accesses:
            amount = count * access.dram_service_bytes
            if access.direction == "read":
                read += amount
            else:
                write += amount
            if not access.l2_bypass and program.hbm_bus_policy != "l2_bypass":
                hits += count * access.hit_bytes
    if program.execution_kind == "native_peer":
        delta = program.memory_delta
        return DramService(delta.hbm_read_bytes, delta.hbm_write_bytes, delta.l2_hit_bytes)
    return DramService(round(read), round(write), round(hits))


def _bus_times(hw: ResolvedHardwareEnv, service: DramService, *, scalar: bool) -> tuple[float, float, float]:
    arch = hw.microarch
    if scalar or arch is None:
        return _hbm_times(service.read_bytes, service.write_bytes, hw.hbm_peak_gbps, hw.hbm_peak_gbps, 1.0)
    return _hbm_times(service.read_bytes, service.write_bytes, arch.hbm_read_gbps,
                      arch.hbm_write_gbps, arch.hbm_rw_alpha)


def link_peak_gbps(hw: ResolvedHardwareEnv, group: HcclCommGroup | None) -> float:
    if group is None or group.fabric_tier is None:
        raise ModelingError("link_fabric_tier_missing")
    if group.effective_rank_peak_gbps:
        return group.effective_rank_peak_gbps
    for overlay in hw.links:
        if overlay.fabric_tier == group.fabric_tier:
            return overlay.physical_peak_gbps or overlay.bw_gbps
    raise ModelingError(f"link_fabric_tier_missing:{group.fabric_tier}")


def _cube_time(hw, terms):
    return sum((Fraction(str(amount)) / Fraction(str(resolve_cube_peak_flops_per_us(hw, dtype)))
                for dtype, amount in terms if amount), start=Fraction())


_AIV_PIPES = frozenset({"vector", "mte2_aiv", "mte3", "scalar_store_issue", "gm_hbm_cacheline_128b"})
_AIV_PIPE_PREFIXES = ("mte2_aiv_", "mte3_", "reg_", "ub_", "pipe_", "simt")


def _is_aiv_pipe(pipe: str) -> bool:
    return pipe in _AIV_PIPES or pipe.startswith(_AIV_PIPE_PREFIXES)


def _vector_time(hw, work):
    base = work.vector_time_us(dict(hw.vector_peaks_tflops))
    rates = dict(hw.microarch.pipe_rates_per_s) if hw.microarch else {}
    extended = defaultdict(float)
    for term in work.extended:
        if term.amount and term.pipe in rates and _is_aiv_pipe(term.pipe):
            extended[term.pipe] += term.amount
    return max(base, max((amount * 1e6 / rates[pipe] for pipe, amount in extended.items()), default=0.0))


def _classify(floors: dict[BoundType, float], duration: float, *, barrier: bool) -> BoundType:
    bound = max(floors, key=floors.__getitem__)
    work = max(value for name, value in floors.items() if name != "launch")
    if not work:
        return ("overlap_wait" if barrier else "launch") if duration else "zero_work"
    if not (floors["link"] or floors["host_dma"]) and duration <= 6.0 and work < 0.25 * duration:
        return "launch"
    return bound


def _union(intervals) -> float:
    total = end = 0.0
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def paired_compute_overlap(cube, vector) -> float:
    """Union of Cube/AIV intersections within one paired engine occurrence."""
    common = _union((max(a, c), min(b, d)) for a, b in cube for c, d in vector if max(a, c) < min(b, d))
    return ratio(common, min(_union(cube), _union(vector)))


def kernel_receipt(kernel: PhysicalKernelOp, hw: ResolvedHardwareEnv, start_us: float, duration_us: float,
                   program: LeafExecutionProgram | None, *, exposed_us: float = 0.0,
                   transport_cut_us: float | None = None, cv_overlap_ratio: float = 0.0) -> EvaluatedKernelReceipt:
    work = program.total_work if program else kernel.declared_work
    useful = program.useful_flops if program and program.useful_flops is not None else work.aic_flops
    issued_cube = float(_cube_time(hw, work.aic_flops))
    cube = float(_cube_time(hw, useful))
    vector = _vector_time(hw, work)
    service = dram_service(program) if program else DramService(round(work.hbm_read_bytes), round(work.hbm_write_bytes))
    read_us, write_us, hbm = _bus_times(hw, service, scalar=program is None or program.hbm_bus_policy == "legacy_scalar")
    link_bytes = round(work.hccl_bytes)
    group = kernel.hccl_group
    tier = group.fabric_tier if group and group.fabric_tier is not None else "none"
    is_host = tier in {"host_h2d", "host_d2h"}
    link = transport_cut_us if transport_cut_us is not None else (
        link_bytes / (link_peak_gbps(hw, group) * 1_000) if link_bytes else 0.0
    )
    rates = dict(hw.microarch.pipe_rates_per_s) if hw.microarch else {}
    fixpipe_rate = rates.get("fixpipe", 0.0)
    fixpipe_us = work.fixpipe_bytes * 1e6 / fixpipe_rate if (work.fixpipe_bytes and fixpipe_rate) else 0.0
    l2_rate = hw.l2_service_bytes_per_s
    l2 = service.l2_hit_bytes * 1e6 / l2_rate if l2_rate else 0.0
    launch = max(program.floor.minimum_ms, program.floor.setup_ms, program.floor.dispatch_floor_ms,
                 program.floor.barrier_floor_ms) * US_PER_MS if program else 0.0
    floors: dict[BoundType, float] = {"hbm": hbm, "aic": max(issued_cube, fixpipe_us), "aiv": vector,
        "link": 0.0 if is_host else link, "host_dma": link if is_host else 0.0, "l2": l2, "launch": launch}
    floor = max(floors.values())
    if round(floor * PS_PER_US) > round(duration_us * PS_PER_US):
        raise ModelingError(f"law1_kernel_conservation_violated:{kernel.occurrence_key}:{floor}>{duration_us}")
    # Preserve exact conservation when the timestamps agree at picosecond precision.
    duration_us = max(duration_us, floor)
    bound = _classify(floors, duration_us, barrier=kernel.family == "barrier")
    core = "HCCL" if link_bytes else "MIX" if issued_cube and vector else "AIC" if issued_cube else "AIV"
    return EvaluatedKernelReceipt(
        kernel.occurrence_key, kernel.abi_binding.aclnn_symbol, kernel.family, kernel.stream_id,
        program.lineage.core_type if program else "LAUNCH" if bound == "launch" and not floor else core,
        start_us, duration_us, floor, max(0.0, duration_us - floor), work.total_aic_flops,
        service.read_bytes, service.write_bytes, service.read_bytes + service.write_bytes,
        0 if is_host else link_bytes, ratio(cube, duration_us), ratio(hbm, duration_us),
        ratio(floors["link"], duration_us), bound, exposed_us=exposed_us,
        gap_ratio=duration_us / floor if floor else None, vector_ops=work.total_aiv_ops,
        l2_hit_bytes=service.l2_hit_bytes, host_dma_bytes=link_bytes if is_host else 0, fabric_tier=tier,
        vec_mfu=ratio(vector, duration_us), read_mbu=ratio(read_us, duration_us),
        write_mbu=ratio(write_us, duration_us), host_dma_util=ratio(floors["host_dma"], duration_us),
        roofline_efficiency=ratio(floor, duration_us), cv_overlap_ratio=cv_overlap_ratio,
        active_feature_flags=kernel.abi_binding.active_feature_flags,
        capture_lineage=program.lineage if program else None, issued_work=work,
        useful_flops=sum(amount for _, amount in useful), traffic_basis="executed_leaf" if program else "legacy_declared",
    )


def die_coupled_hbm_us(kernels: tuple[EvaluatedKernelReceipt, ...] | list[EvaluatedKernelReceipt],
                       hw: ResolvedHardwareEnv, *, scalar: bool = False) -> float:
    service = DramService(sum(k.hbm_read_bytes for k in kernels), sum(k.hbm_write_bytes for k in kernels))
    _, _, hbm = _bus_times(hw, service, scalar=scalar)
    return hbm


def _die_metrics(rank, kernels, duration, hw, scalar):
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
                  resource_cut_us: float, critical_path_us: float) -> StepSummaryMetrics:
    groups = defaultdict(list)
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
    links = defaultdict(float)
    for kernel in kernels:
        links[kernel.occurrence_key[2], kernel.fabric_tier] += kernel.link_util * kernel.duration_us
    coupled_hbm = max((d.step_mbu * duration for d in per_die), default=0.0)
    effective_resource_cut = max(resource_cut_us, coupled_hbm)
    floor = max(effective_resource_cut, critical_path_us)
    if round(floor * PS_PER_US) > round(duration * PS_PER_US):
        raise ModelingError(f"law1_step_conservation_violated:{floor}>{duration}")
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
