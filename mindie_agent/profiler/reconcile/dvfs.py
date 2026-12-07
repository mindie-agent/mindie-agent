# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Estimate and integrate rank-local DVFS from profiler evidence."""

import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from graphlib import TopologicalSorter
from itertools import chain, groupby
from operator import itemgetter

from mindie_agent.contracts.reconciliation import (
    ClockIntervalSample,
    DvfsEstimate,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedStepPlan,
    ObservedKernelRecord,
    ObservedStepBundle,
    OccurrenceKey,
    RawSignedInterval,
    ReconciliationBoundType,
    is_clock_sensitive_pipe,
)

from .law5_and_waterfall import exposed_buckets

US_TO_NS = 1_000
_SATURATED_KERNEL_MIN_US = 20
_PMU_ENVELOPE_QUANTILE = 0.95
_PMU_ENVELOPE_WINDOW_NS = 1_000_000
_MIN_ENVELOPE_PERCENTILE_SAMPLES = 20
_AI_CORE_FREQ = re.compile(r"AI Core Freq(?:\s+Die\s+[0-9]+)?")
_EXPOSED_BUCKET_BY_BOUND: dict[ReconciliationBoundType, str] = {
    "aic": "cube", "aiv": "vector", "hbm": "hbm", "l2": "hbm", "link": "comm",
    "aicpu": "aicpu", "host_dma": "host_bubble", "launch": "host_bubble",
}
# The six raw owner tags use the evaluator's priority order.
_EXPOSED_BUCKET_PRIORITY = ("comm", "aicpu", "cube", "vector", "hbm", "host_bubble")
_IDLE = "idle_or_wait"
_OWNER_TAGS = {bucket: owner for owner, bucket in enumerate(_EXPOSED_BUCKET_PRIORITY)}
_CLOCK_SENSITIVE_BOUNDS = frozenset({"aic", "aiv", "l2"})
_ALL_CLOCK_SENSITIVE = 1.0


def _trace_clock_mhz(name: str, phase: object, args: Mapping[str, object]) -> float | None:
    if name == "AICORE_FREQ" and phase in ("C", "i", "I", "X", None):
        keys = ("frequency_mhz", "AICORE_FREQ", "MHz")
    elif _AI_CORE_FREQ.fullmatch(name):
        keys = ("MHz", "frequency_mhz", "AICORE_FREQ")
    else:
        return None
    value = next((args[key] for key in keys if key in args), None)
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError("invalid_aicore_freq")
    mhz = float(value)
    if not math.isfinite(mhz) or mhz <= 0:
        raise ValueError("invalid_aicore_freq")
    return mhz


def _saturated_frequency(row: ObservedKernelRecord, total_aic: int, total_aiv: int) -> float | None:
    pmu = row.pmu
    if pmu is None:
        return None
    if pmu.raw_core_type == "MIX_AIV":
        aic_blocks, aiv_blocks = pmu.mix_blocks, pmu.blocks
    elif pmu.raw_core_type == "MIX_AIC" or row.core_type == "MIX":
        aic_blocks, aiv_blocks = pmu.blocks, pmu.mix_blocks
    else:
        aic_blocks = aiv_blocks = pmu.blocks
    candidates = []
    for blocks, installed, duration, cycles in (
        (aic_blocks, total_aic, pmu.aicore_time_us, pmu.aic_total_cycles),
        (aiv_blocks, total_aiv, pmu.aiv_time_us, pmu.aiv_total_cycles),
    ):
        if (blocks and installed > 0 and blocks >= installed and duration is not None
                and math.isfinite(duration) and duration >= _SATURATED_KERNEL_MIN_US and cycles and cycles > 0):
            candidates.append(cycles / (duration * blocks))
    return max(candidates, default=None)

def _pmu_envelope(frequencies: list[float]) -> float:
    if len(frequencies) < _MIN_ENVELOPE_PERCENTILE_SAMPLES:
        return max(frequencies)
    ordered = sorted(frequencies)
    position = (len(ordered) - 1) * _PMU_ENVELOPE_QUANTILE
    lower = int(position)
    return ordered[lower] + (position - lower) * (ordered[lower + 1] - ordered[lower])


def estimate_dvfs(hardware: ExpectedHardwareProfile, bundle: ObservedStepBundle) -> DvfsEstimate:
    """Resolve step-relative clock intervals from counters, then saturated PMU evidence."""
    nominal = hardware.nominal_clock_mhz
    if nominal <= 0:
        raise ValueError("missing_hardware_nominal_clock")
    calibration = hardware.calibration_clock_mhz or nominal
    start = bundle.trace_origin_ns
    if start is None:
        start = min((row.start_ns for row in bundle.kernels), default=0)
    if bundle.clock_samples:
        changes: dict[int, float] = {}
        for sample in bundle.clock_samples:
            if not math.isfinite(sample.mhz) or sample.mhz <= 0:
                raise ValueError("invalid_aicore_freq")
            relative = sample.start_ns - start
            if relative in changes and changes[relative] != sample.mhz:
                raise ValueError("conflicting_aicore_freq_timestamp")
            changes[relative] = sample.mhz
        if min(changes) > 0:
            raise ValueError("aicore_freq_missing_capture_start")
        initial = max(time for time in changes if time <= 0)
        intervals = (ClockIntervalSample(0, changes[initial]), *(
            ClockIntervalSample(time, mhz) for time, mhz in sorted(changes.items()) if time > 0
        ))
        return DvfsEstimate("timestamped", nominal, calibration, intervals, "AICORE_FREQ")

    evidence = sorted(
        (max(0, row.start_ns - start), mhz) for row in bundle.kernels
        if (mhz := _saturated_frequency(row, hardware.aic_count, hardware.aiv_count)) is not None
    )
    if evidence:
        envelope: list[ClockIntervalSample] = []
        window: deque[tuple[int, float]] = deque()
        for time, points in groupby(evidence, key=itemgetter(0)):
            while window and window[0][0] < time - _PMU_ENVELOPE_WINDOW_NS:
                window.popleft()
            window.extend(points)
            mhz = _pmu_envelope([frequency for _, frequency in window])
            if not envelope or envelope[-1].mhz != mhz:
                envelope.append(ClockIntervalSample(time if envelope else 0, mhz))
        return DvfsEstimate("pmu_saturated_envelope", nominal, calibration, tuple(envelope),
                            "saturated kernel_details.csv PMU")
    return DvfsEstimate("nominal_fallback", nominal, calibration, (ClockIntervalSample(0, nominal),),
                        "hardware nominal clock, saturated PMU evidence unavailable")


def _integrate(
    intervals: tuple[ClockIntervalSample, ...], start_ns: Fraction, work_ns: Fraction, reference_mhz: Fraction,
) -> Fraction:
    # Exact service arithmetic avoids rounding an integer crossing up or a fractional crossing down.
    elapsed = start_ns
    first = bisect_right(intervals, math.floor(elapsed), key=lambda sample: sample.start_ns) - 1
    for index in range(first, len(intervals)):
        rate = Fraction(str(intervals[index].mhz)) / reference_mhz
        if index + 1 == len(intervals):
            return elapsed + work_ns / rate
        stop = intervals[index + 1].start_ns
        capacity = (stop - elapsed) * rate
        if work_ns <= capacity:
            return elapsed + work_ns / rate
        work_ns -= capacity
        elapsed = Fraction(stop)
    raise ValueError("aicore_freq_missing_replay_interval")


def integrate_clock_work(estimate: DvfsEstimate, start_ns: int, calibrated_duration_ns: float, *, pipe: str) -> float:
    """Return the completion timestamp of a service span at its pipe's clock rate."""
    if start_ns < 0 or not math.isfinite(calibrated_duration_ns) or calibrated_duration_ns < 0:
        raise ValueError("invalid_dvfs_work_span")
    if not is_clock_sensitive_pipe(pipe):
        return start_ns + calibrated_duration_ns
    return float(_integrate(
        estimate.intervals, Fraction(start_ns), Fraction(str(calibrated_duration_ns)),
        Fraction(str(estimate.calibration_mhz)),
    ))


def integrate_clock_work_ratio(
    estimate: DvfsEstimate, start_ns: int, duration_ns: float, *, clock_sensitive_ratio: float, reference_mhz: float,
    segments: Sequence[tuple[bool, float]] | None = None,
) -> float:
    """Integrate serial service segments, with fixed work first when only a ratio is available."""
    return float(_serial_finish(estimate, start_ns, duration_ns, clock_sensitive_ratio, reference_mhz, segments))


def _serial_finish(
    estimate: DvfsEstimate, start_ns: int, duration_ns: float, clock_sensitive_ratio: float, reference_mhz: float,
    segments: Sequence[tuple[bool, float]] | None = None,
) -> Fraction:
    if (start_ns < 0 or not math.isfinite(duration_ns) or duration_ns < 0
            or isinstance(clock_sensitive_ratio, bool) or not math.isfinite(clock_sensitive_ratio)
            or not 0 <= clock_sensitive_ratio <= _ALL_CLOCK_SENSITIVE
            or isinstance(reference_mhz, bool) or not math.isfinite(reference_mhz) or reference_mhz <= 0):
        raise ValueError("invalid_dvfs_work_span")
    duration = Fraction(str(duration_ns))
    service: tuple[tuple[bool, Fraction], ...]
    if segments is None:
        clocked_work = duration * Fraction(str(clock_sensitive_ratio))
        service = ((False, duration - clocked_work), (True, clocked_work))
    else:
        if (any(type(flag) is not bool or not math.isfinite(ns) or ns < 0 for flag, ns in segments)
                or not math.isclose(math.fsum(ns for _, ns in segments), duration_ns)):
            raise ValueError("invalid_dvfs_work_span")
        service = tuple((flag, Fraction(str(ns))) for flag, ns in segments)

    if all(sample.mhz == reference_mhz for sample in estimate.intervals):
        return start_ns + duration
    completion = Fraction(start_ns)
    reference = Fraction(str(reference_mhz))
    for sensitive, work in service:
        if sensitive and work:
            completion = _integrate(estimate.intervals, completion, work, reference)
        else:
            completion += work
    return completion


def advance_clock_intervals(
    estimate: DvfsEstimate, calibrated_rates: Mapping[str, float], *,
    set_rates: Callable[[Mapping[str, float]], None], advance_until_ns: Callable[[int | None], bool],
) -> None:
    """Drive a causal replay with a horizon at each clock transition.

    The replay adapter supplies its calibrated pipe rates and synchronizes its backend
    before replacing them. The advance call returns True if the step completed, and
    receives None to finish the final unbounded interval.
    """
    intervals = estimate.intervals
    sensitive = {name: rate for name, rate in calibrated_rates.items() if is_clock_sensitive_pipe(name)}
    for index, sample in enumerate(intervals):
        ratio = sample.mhz / estimate.calibration_mhz
        set_rates({name: rate * ratio for name, rate in sensitive.items()})
        horizon = intervals[index + 1].start_ns if index + 1 < len(intervals) else None
        if advance_until_ns(horizon):
            return
    raise ValueError("dvfs_replay_incomplete")


def _mean_clock(estimate: DvfsEstimate, span_ns: int) -> float:
    intervals = estimate.intervals
    if span_ns <= 0:
        return intervals[0].mhz
    ends = chain((sample.start_ns for sample in intervals[1:]), (span_ns,))
    return math.fsum(
        (min(end, span_ns) - sample.start_ns) / span_ns * sample.mhz
        for sample, end in zip(intervals, ends, strict=True)
        if sample.start_ns < span_ns
    )


def _waterfall_bins(first_ns: int, last_ns: int, intervals: Sequence[RawSignedInterval]) -> Counter[str]:
    """Partition the signed marker span by validated raw interval ownership."""
    RawSignedInterval(first_ns, last_ns, 0).validate()
    endpoints: dict[int, Counter[int]] = defaultdict(Counter)
    for interval in intervals:
        start, stop, owner = interval.decode()
        if not first_ns <= start <= stop <= last_ns:
            raise ValueError("dvfs_interval_outside_step")
        if start < stop:
            endpoints[start][owner] += 1
            endpoints[stop][owner] -= 1

    totals = Counter(dict.fromkeys((*_EXPOSED_BUCKET_PRIORITY, _IDLE), 0))
    active: Counter[int] = Counter()
    previous = first_ns
    for time in sorted(endpoints.keys() | {last_ns}):
        bucket = next((name for tag, name in enumerate(_EXPOSED_BUCKET_PRIORITY) if active[tag] > 0), _IDLE)
        totals[bucket] += time - previous
        active.update(endpoints[time])
        previous = time
    return totals


def _kernel_interval(kernel: ExpectedKernelSpec) -> tuple[int, int]:
    # Preserve legacy receipts that only publish a microsecond interval.
    start, end, _ = RawSignedInterval(kernel.start_ns, kernel.end_ns, 0).decode()
    if start == end == 0:
        start, end = kernel.interval_ns
        RawSignedInterval(start, end, 0).validate()
    return start, end


def _kernel_finish(
    kernel: ExpectedKernelSpec, estimate: DvfsEstimate, start: int, duration: int, reference_mhz: float,
) -> tuple[int, ReconciliationBoundType]:
    if kernel.bound_type == "hbm" and not kernel.clock_segments and kernel.core_type in {"AIC", "AIV", "MIX"}:
        # Utilization times duration gives compute work at the reference clock.
        cube_ratio = kernel.mfu if kernel.core_type in {"AIC", "MIX"} and 0 < kernel.mfu <= 1 else 0.0
        ratio = max(cube_ratio, kernel.clock_sensitive_ratio)
        if ratio:
            compute = _integrate(
                estimate.intervals, Fraction(start), duration * Fraction(str(ratio)), Fraction(str(reference_mhz)),
            )
            if compute > start + duration:
                return math.ceil(compute), (
                    "aiv" if kernel.core_type == "AIV"
                    or (kernel.core_type == "MIX" and kernel.clock_sensitive_ratio > cube_ratio) else "aic"
                )
        return start + duration, "hbm"
    finish = _serial_finish(
        estimate, start, duration, kernel.clock_sensitive_ratio, reference_mhz, kernel.clock_segments or None,
    )
    return math.ceil(finish), kernel.bound_type


def _retime_kernels(
    kernels: Sequence[ExpectedKernelSpec], estimate: DvfsEstimate, reference_mhz: float,
) -> tuple[ExpectedKernelSpec, ...]:
    """Schedule absolute releases and predecessor completions (INV-DVFS-CAUSAL-WATERFALL)."""
    intervals = {kernel.occurrence_key: _kernel_interval(kernel) for kernel in kernels}
    if len(intervals) != len(kernels):
        raise ValueError("dvfs_duplicate_occurrence_key")
    ordered = sorted(kernels, key=lambda row: (*intervals[row.occurrence_key], row.occurrence_key))
    by_key = {kernel.occurrence_key: kernel for kernel in ordered}
    predecessors: dict[OccurrenceKey, set[OccurrenceKey]] = {}
    stream_tail: dict[tuple[str, int, int], OccurrenceKey] = {}
    for key, kernel in by_key.items():
        # Scoped plans can omit predecessors outside the capture boundary.
        predecessors[key] = set(chain(
            kernel.causal_predecessors, kernel.fifo_predecessors, kernel.arbitration_predecessors,
        )).intersection(by_key)
        if kernel.core_type != "LAUNCH" and kernel.stream_id >= 0:
            stream = kernel.capture_window_id, kernel.device_id, kernel.stream_id
            if not kernel.fifo_predecessors and (tail := stream_tail.get(stream)) is not None:
                predecessors[key].add(tail)
            stream_tail[stream] = key

    retimed: dict[OccurrenceKey, ExpectedKernelSpec] = {}
    for key in TopologicalSorter(predecessors).static_order():
        kernel = by_key[key]
        start, end = intervals[key]
        preds = predecessors[key]
        release = kernel.release_ns
        dispatch_lag = 0
        if release is None:
            release = start
            if preds:
                nominal_ready = max(intervals[pred][1] for pred in preds)
                if start == nominal_ready or (kernel.traffic_basis == "executed_leaf" and start > nominal_ready):
                    # Scheduled leaves include descriptor issue after their dependencies become ready.
                    dispatch_lag = start - nominal_ready
                    release = 0
        RawSignedInterval(release, release, 0).validate()
        new_start = max(release, max((retimed[pred].end_ns for pred in preds), default=0) + dispatch_lag)
        duration = end - start
        new_end, bound = _kernel_finish(kernel, estimate, new_start, duration, reference_mhz)
        new_duration = new_end - new_start
        l_star_us = kernel.l_star_us
        if bound in _CLOCK_SENSITIVE_BOUNDS and duration > 0:
            l_star_us *= new_duration / duration
        retimed[key] = replace(
            kernel, start_ns=new_start, end_ns=new_end, duration_ns=new_duration, bound_type=bound,
            start_us=new_start / US_TO_NS, duration_us=new_duration / US_TO_NS,
            l_star_us=min(new_duration / US_TO_NS, l_star_us),
        )
    return tuple(retimed[key] for key in by_key)


def apply_piecewise_dvfs(plan: ExpectedStepPlan, estimate: DvfsEstimate) -> ExpectedStepPlan:
    """Retime causal kernels and recompute step accounting in integer nanoseconds."""
    reference_mhz = plan.hardware.observed_clock_mhz or estimate.nominal_mhz
    summary = plan.summary
    base_span_ns = summary.step_span_ns or round(summary.step_span_us * US_TO_NS)
    RawSignedInterval(0, base_span_ns, 0).validate()
    kernels = _retime_kernels(plan.kernels, estimate, reference_mhz)
    if all(sample.mhz == reference_mhz for sample in estimate.intervals):
        original = {row.occurrence_key: row for row in plan.kernels}
        if all(row == original[row.occurrence_key] for row in kernels):
            return plan
    base_end = max((_kernel_interval(row)[1] for row in plan.kernels), default=0)
    span_ns = max((row.end_ns for row in kernels), default=0) + max(0, base_span_ns - base_end)
    if not kernels:
        span_ns = math.ceil(_serial_finish(estimate, 0, base_span_ns, _ALL_CLOCK_SENSITIVE, reference_mhz))
    bins = _waterfall_bins(0, span_ns, tuple(
        RawSignedInterval(row.start_ns, row.end_ns, _OWNER_TAGS[bucket])
        for row in kernels if (bucket := _EXPOSED_BUCKET_BY_BOUND.get(row.bound_type)) is not None
    ))
    conservation_err_ns = (
        base_span_ns - summary.idle_or_wait_ns - sum(round(us * US_TO_NS) for us in exposed_buckets(summary).values())
        if summary.step_span_ns else summary.step_conservation_err_ns
    )
    return replace(
        plan, kernels=kernels,
        summary=replace(
            summary, exposed_cube_us=bins["cube"] / US_TO_NS, exposed_vector_us=bins["vector"] / US_TO_NS,
            exposed_hbm_us=bins["hbm"] / US_TO_NS, exposed_comm_us=bins["comm"] / US_TO_NS,
            exposed_aicpu_us=bins["aicpu"] / US_TO_NS, exposed_host_bubble_us=bins["host_bubble"] / US_TO_NS,
            step_span_ns=span_ns, step_span_us=span_ns / US_TO_NS, idle_or_wait_ns=bins[_IDLE],
            step_conservation_err_ns=conservation_err_ns,
        ),
        hardware=replace(plan.hardware, observed_clock_mhz=_mean_clock(estimate, span_ns)),
    )
