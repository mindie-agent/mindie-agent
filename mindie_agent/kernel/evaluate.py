# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent safety, replay, numerical, quality, timing and diagnostic verdicts."""

from __future__ import annotations

import math
import re
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from mindie_agent.contracts.kernel import (
    COLLECTIVE_CUT_CATEGORIES,
    MAX_GLOBAL_BARRIER_HANDOFF_RATIO,
    SUBLAYER_KINDS,
    UINT64_MAX,
    AntiSerialOverlapGate,
    BenchMode,
    BiuReport,
    BiuStart,
    BlockKernelDispatch,
    CoDesignKind,
    CoDesignOrder,
    DispatchRole,
    Envelope,
    FusionCaptureGate,
    GateCode,
    KernelCutSpec,
    KernelScope,
    Lane,
    LinearityEnvelopeGate,
    LinearityPoint,
    LogitRows,
    MicrokernelBenchmark,
    MicrokernelFloorGate,
    MicrokernelKind,
    MultiRegionTimingRun,
    MultiScheduleExplorationReceipt,
    PhysicsReport,
    PipeSample,
    QualityPair,
    Regime,
    SanitizerReport,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconEfficiencyGate,
    SiliconTier,
    StageTiming,
    StrategyKind,
    StrideDiagnosticReport,
    SublayerDispatchGate,
    SublayerKind,
    TimingPair,
    TimingRun,
    Verdict,
    require_sha256,
)
from mindie_agent.core.sqlite import open_database, readonly_snapshot_policy


class RooflineScorecard(Protocol):
    """The Sim object exports slot values through its public JSON projection."""

    def to_dict(self) -> Mapping[str, object]: ...


LAUNCH_CUT_US = 15.0
MIN_OVERLAP = 0.35
LARGE_SMALL_KERNEL_BYTES = 100_000_000
LARGE_MEGAKERNEL_BYTES = 120_000_000
FLOOR_MBU_BYTES = 64_000_000
MIN_FUSION_CAPTURE_EFFICIENCY = 0.65
MIN_FUSION_ADMISSION_DIVIDEND = 0.10
MIN_LINEARITY_NEIGHBOR_RATIO = 0.75
MICROKERNEL_BARS = {MicrokernelKind.CUBE: 0.80, MicrokernelKind.GATHER: 0.60}
_PIPE_REGIMES = {
    "fixpipe": Regime.FIXPIPE, "cube": Regime.COMPUTE, "vector": Regime.VECTOR,
    "hbm": Regime.HBM, "mte2": Regime.HBM, "mte3": Regime.HBM, "l2": Regime.HBM, "link": Regime.LINK,
}


def _finite(value: object, label: str, *, allow_zero: bool = False) -> float:
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value < 0 or (not allow_zero and not value)):
        raise ValueError(f"invalid finite {label}")
    return float(value)


def silicon_bar(
    regime: Regime,
    tier: SiliconTier,
    pipe: str,
    *,
    scope: KernelScope = KernelScope.MEGAKERNEL,
    compulsory_hbm_bytes: int | None = None,
    has_comm: bool = False,
) -> tuple[str, float]:
    strict = SiliconTier(tier) is SiliconTier.DEEPSEEK_STRICT
    scope = KernelScope(scope)
    if regime is Regime.LAUNCH:
        return "vs_projected_ratio", 1.25 if strict else 1.50
    if regime is Regime.COMPUTE:
        return "mfu", 0.85 if strict else 0.80
    if pipe == "hbm":
        if scope is KernelScope.SMALL_KERNEL:
            if compulsory_hbm_bytes is not None and compulsory_hbm_bytes >= LARGE_SMALL_KERNEL_BYTES:
                return "mbu", 0.80 if strict else 0.70
            return "vs_projected_ratio", 1.25 if strict else 1.50
        if compulsory_hbm_bytes is not None and compulsory_hbm_bytes >= LARGE_MEGAKERNEL_BYTES:
            return "mbu", (0.60 if has_comm else 0.70) if strict else 0.60
        return "mbu", 0.60 if strict else 0.50
    return "dominant_pipe_util", 0.70


def evaluate_silicon(
    scorecard: Mapping[str, object] | RooflineScorecard,
    *,
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT,
    scope: KernelScope = KernelScope.MEGAKERNEL,
    has_comm: bool = False,
) -> SiliconEfficiencyGate:
    """Reprice a measured Sim card or its raw coordinates. Never trust a producer verdict."""
    card = scorecard if isinstance(scorecard, Mapping) else scorecard.to_dict()
    if "schema" in card and card["schema"] != "mindie-sim.formula-score/1":
        raise ValueError("unsupported roofline scorecard schema")

    def number(key: str, *, zero: bool = False) -> float:
        if key not in card:
            raise ValueError(f"missing scorecard field: {key}")
        return _finite(card[key], key, allow_zero=zero)

    floor, measured = number("l_star_us"), number("measured_us")
    floors = {p: number(p + "_floor_us", zero=True) for p in _PIPE_REGIMES
              if p in ("cube", "hbm", "fixpipe", "vector") or p + "_floor_us" in card}
    pipe = card["dominant_pipe"] if "dominant_pipe" in card else max(floors, key=floors.__getitem__)
    if (not isinstance(pipe, str) or pipe not in floors or floors[pipe] != max(floors.values())
            or not math.isclose(floor, floors[pipe])):
        raise ValueError("dominant pipe and L* must match the maximum resource floor")
    regime = Regime.LAUNCH if floor < LAUNCH_CUT_US else _PIPE_REGIMES[pipe]
    if "regime" not in card or card["regime"] != regime:
        raise ValueError(f"scorecard regime must be {regime} for this L* and pipe")
    scope_enum = KernelScope(scope)
    strict = SiliconTier(tier) is SiliconTier.DEEPSEEK_STRICT
    flops = number("total_flops", zero=True)
    traffic = number("compulsory_hbm_bytes", zero=True)
    ridge = number("ridge_point_flops_per_byte", zero=True)
    if (floors["cube"] and not flops) or (floors["hbm"] and not traffic) or (floors["cube"] and traffic and not ridge):
        raise ValueError("inconsistent FLOPs, compulsory bytes or ridge point")
    metric, bar = silicon_bar(
        regime, tier, pipe, scope=scope_enum, compulsory_hbm_bytes=int(traffic), has_comm=has_comm,
    )
    need_projected = metric == "vs_projected_ratio" or "projected_us" in card
    projected = number("projected_us") if need_projected else floor
    if projected < floor:
        raise ValueError("projected_us below L*")

    intensity = flops / traffic if traffic else 0.0
    ceiling = min(1.0, intensity / ridge) if ridge else float(bool(floors["cube"]))
    # Sim may account for several sequential Cube precisions. Its MFU denominator
    # uses the dominant precision peak and excludes vector work.
    mfu = floors["cube"] / measured
    if "cube_flops" in card or "cube_peak_flops_per_s" in card:
        cube_flops = number("cube_flops", zero=True)
        peak = number("cube_peak_flops_per_s", zero=True)
        if cube_flops > flops or bool(cube_flops) != bool(floors["cube"]) or (cube_flops and not peak):
            raise ValueError("invalid Cube work or peak")
        mfu = cube_flops * 1e6 / (measured * peak) if peak else 0.0
    mbu, util = floors["hbm"] / measured, floor / measured
    ratios = {"mfu": mfu, "mbu": mbu, "dominant_pipe_util": util, "vs_projected_ratio": measured / projected}
    observed = ratios[metric]
    if not all(math.isfinite(x) for x in (*ratios.values(), measured / floor, observed * 100)):
        raise ValueError("unrepresentable roofline ratio")
    consistent = floor <= measured * 1.02 and mfu <= 1.02
    if metric == "vs_projected_ratio":
        meets = measured <= projected * bar
        if scope_enum is KernelScope.SMALL_KERNEL and strict and traffic >= FLOOR_MBU_BYTES:
            meets = meets and mbu >= 0.60
    else:
        meets = observed >= bar
        if (regime is Regime.HBM and strict and scope_enum is KernelScope.MEGAKERNEL
                and "projected_us" in card):
            meets = meets and measured <= projected * 1.25
    return SiliconEfficiencyGate(
        GateCode.PASS if consistent and meets else GateCode.SILICON, SiliconTier(tier), regime, pipe,
        metric, observed * 100, round(bar * 100), measured / floor, ceiling, mfu, mbu, util, measured, consistent,
    )


def parse_sanitizer(
    log: str, target: str, calls: int, rc: int | None, *, tool: str = "memcheck",
) -> SanitizerReport:
    """Require CANN's own per-call markers and the independent workload call count."""
    if not target or tool not in {"memcheck", "synccheck", "racecheck"} or type(calls) is not int or calls < 1:
        raise ValueError("expected a named target, sanitizer and positive call count")
    starts = ends = 0
    totals = []
    errors = []
    invalid = False
    for line in map(str.strip, log.splitlines()):
        if m := re.fullmatch(r"direct-elf kernel=(\S+) calls=(\d+)", line):
            invalid |= m[1] != target
            totals.append(int(m[2]))
        elif m := re.fullmatch(r"\[mssanitizer\] Start (\w+) sanitizer on kernel (.+)", line):
            invalid |= starts != ends or (m[1], m[2]) != (tool, target)
            if (m[1], m[2]) == (tool, target):
                starts += 1
        elif m := re.fullmatch(r"\[mssanitizer\] Sanitizer finished on kernel (.+?)\. (.+)", line):
            invalid |= starts != ends + 1 or m[1] != target
            if m[1] == target:
                ends += 1
                if m[2] == "No error detected.":
                    errors.append(0)
                elif count := re.fullmatch(r"(\d+) errors? detected\.", m[2]):
                    errors.append(int(count[1]))
                else:
                    invalid = True
        elif line.startswith(("[mssanitizer]", "direct-elf kernel=")):
            # Unknown or truncated sanitizer output cannot certify the run.
            invalid = True
    actual = totals[0] if len(totals) == 1 else None
    total = sum(errors) if errors and len(errors) == ends else None
    success = not invalid and type(rc) is int and rc == 0 and total == 0 and starts == ends == actual == calls
    verdict = Verdict.PASS if success else Verdict.FAIL
    if rc is None:
        verdict = Verdict.TOOL_UNAVAILABLE if not log else Verdict.UNCOLLECTED
    return SanitizerReport(verdict, target, tool, actual, starts, ends, total, rc)


@dataclass(frozen=True, slots=True)
class ReplaySample:
    input_digest: str
    eager: bytes
    graph: bytes
    expected: bytes


@dataclass(frozen=True, slots=True)
class ReplayReport:
    repeatability: Verdict
    eager_vs_graph: Verdict
    expected_per_input: Verdict
    count: int


@dataclass(frozen=True, slots=True)
class AsyncReplay:
    sample: ReplaySample
    addresses: tuple[int, ...]
    producer_stream: int
    launch_stream: int
    consumer_stream: int
    consumed: bytes


@dataclass(frozen=True, slots=True)
class AsyncReport:
    replay: ReplayReport
    fixed_addresses: Verdict
    multistream_handoff: Verdict
    rebinding_negative: Verdict


def _verdict(ok: bool) -> Verdict:
    return Verdict.PASS if ok else Verdict.FAIL


def evaluate_replay(samples: Sequence[ReplaySample]) -> ReplayReport:
    """Compare each refreshed fixed-address input with its own reference."""
    groups: dict[str, list[bytes]] = defaultdict(list)
    for sample in samples:
        require_sha256(sample.input_digest)
        if not sample.expected:
            raise ValueError("empty replay reference")
        groups[sample.input_digest].append(sample.graph)
    if len(samples) < 10 or len(groups) < 2 or any(
        a.input_digest == b.input_digest for a, b in zip(samples, samples[1:], strict=False)
    ):
        raise ValueError("at least ten alternating, same-address replays required")
    if any(len(set(outputs)) != 1 for outputs in groups.values()):
        repeatability = Verdict.FAIL
    elif any(len(outputs) < 2 for outputs in groups.values()):
        repeatability = Verdict.UNCOLLECTED
    else:
        repeatability = Verdict.PASS
    return ReplayReport(
        repeatability,
        _verdict(all(s.eager == s.graph for s in samples)),
        _verdict(all(s.expected == s.graph for s in samples)),
        len(samples),
    )


def evaluate_async(
    rows: Sequence[AsyncReplay], *, captured: tuple[int, ...], rebound: int,
    rebound_observed: bytes, original_expected: bytes, rebound_expected: bytes,
) -> AsyncReport:
    """The last consumer must see each result. Rebinding a Python name must leave the graph unchanged."""
    if (not captured or any(type(p) is not int or not 0 < p <= UINT64_MAX for p in (*captured, rebound))
            or rebound in captured or not original_expected or not rebound_expected
            or original_expected == rebound_expected):
        raise ValueError("rebinding requires distinguishable addresses and results")
    replay = evaluate_replay(tuple(r.sample for r in rows))
    return AsyncReport(
        replay,
        _verdict(all(r.addresses == captured for r in rows)),
        _verdict(all(len({r.producer_stream, r.launch_stream, r.consumer_stream}) == 3
                     and min(r.producer_stream, r.launch_stream, r.consumer_stream) >= 0
                     and r.consumed == r.sample.graph for r in rows)),
        _verdict(rebound_observed == original_expected),
    )


@dataclass(frozen=True, slots=True)
class NumericReport:
    verdict: Verdict
    sum_sq_diff_over_sum_sq: float | None
    relative_l2: float | None
    max_abs: float | None
    worst_row: int | None
    nonfinite: int


def evaluate_numeric(
    reference: Sequence[Sequence[float]], actual: Sequence[Sequence[float]], *,
    max_abs: float, relative_l2: float,
) -> NumericReport:
    """Scale before squaring to avoid overflowing finite high-magnitude elements."""
    if not reference or not all(math.isfinite(t) and t >= 0 for t in (max_abs, relative_l2)):
        raise ValueError("nonempty reference and finite registered tolerances required")
    if len(reference) != len(actual) or any(
        not a or len(a) != len(b) for a, b in zip(reference, actual, strict=True)
    ):
        raise ValueError("numeric rows do not match")
    nonfinite = sum(not math.isfinite(x) for rows in (reference, actual) for row in rows for x in row)
    if nonfinite:
        return NumericReport(Verdict.FAIL, None, None, None, None, nonfinite)
    scale = max(abs(x) for rows in (reference, actual) for row in rows for x in row)
    if scale == 0:
        # Exact equality is known, but both normalized ratios have a zero denominator.
        return NumericReport(Verdict.PASS, None, None, 0.0, 0, 0)
    a2 = math.fsum((x / scale) ** 2 for row in reference for x in row)
    b2 = math.fsum((x / scale) ** 2 for row in actual for x in row)
    d2 = math.fsum((x / scale - y / scale) ** 2 for a, b in zip(reference, actual, strict=True)
                   for x, y in zip(a, b, strict=True))
    error, worst = max((max(abs(x - y) for x, y in zip(a, b, strict=True)), i)
                       for i, (a, b) in enumerate(zip(reference, actual, strict=True)))
    rel = math.sqrt(d2) / math.sqrt(a2) if a2 else None
    ok = rel is not None and rel <= relative_l2 and error <= max_abs
    return NumericReport(_verdict(ok), d2 / (a2 + b2), rel, error if math.isfinite(error) else None, worst, 0)


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    values: tuple[bytes, ...]
    versions: tuple[int, ...]
    writes: tuple[int, ...]

    def __post_init__(self) -> None:
        if (not self.values or len(self.values) != len(self.versions) or len(self.writes) != len(set(self.writes))
                or any(type(i) is not int or not 0 <= i < len(self.values) for i in self.writes)
                or any(type(v) is not int or not 0 <= v <= UINT64_MAX for v in self.versions)):
            raise ValueError("invalid state snapshot or write set")


def evaluate_state(before: StateSnapshot, expected: StateSnapshot, observed: StateSnapshot) -> Verdict:
    if not len(before.values) == len(expected.values) == len(observed.values):
        raise ValueError("different state extents")
    writes = set(expected.writes)
    for i, old in enumerate(before.versions):
        if i in writes:
            if expected.versions[i] <= old:
                raise ValueError("missing reference version transition")
        elif (expected.versions[i], expected.values[i]) != (old, before.values[i]):
            raise ValueError("reference changed unselected state")
    return _verdict(observed.values == expected.values and observed.versions == expected.versions
                    and set(observed.writes) == writes)


def _log_probs(row: tuple[float, ...]) -> tuple[float, ...]:
    peak = max(row)
    scaled = tuple(x - peak for x in row)
    normalizer = math.log(math.fsum(math.exp(x) for x in scaled))
    return tuple(x - normalizer for x in scaled)


def evaluate_quality(
    a_prefill: LogitRows, a_decode: LogitRows, b_prefill: LogitRows, b_decode: LogitRows,
    b_batch: LogitRows, b_single: LogitRows, *, max_kl: float, max_logprob_delta: float,
    a_batch: LogitRows | None = None, a_single: LogitRows | None = None,
) -> tuple[QualityPair, ...]:
    if not all(t >= 0 and math.isfinite(t) for t in (max_kl, max_logprob_delta)):
        raise ValueError("finite pre-registered quality thresholds required")
    if a_prefill.source_sha256 == b_prefill.source_sha256:
        raise ValueError("same-source A/B cannot establish quality")
    if (a_batch is None) != (a_single is None):
        raise ValueError("partial A batch control")
    pairs = [
        ("A-prefill/A-decode", a_prefill, a_decode),
        ("B-prefill/B-decode", b_prefill, b_decode),
        ("A-prefill/B-prefill", a_prefill, b_prefill),
        ("A-decode/B-decode", a_decode, b_decode),
        ("B-batch/B-single", b_batch, b_single),
    ]
    if a_batch is not None and a_single is not None:
        pairs.append(("A-batch/A-single", a_batch, a_single))
    for group, source in (
        ((a_prefill, a_decode, a_batch, a_single), a_prefill.source_sha256),
        ((b_prefill, b_decode, b_batch, b_single), b_prefill.source_sha256),
    ):
        for item in group:
            if item is not None and (
                item.source_sha256 != source or item.prefix_sha256 != a_prefill.prefix_sha256
                or item.cache_sha256 != a_prefill.cache_sha256 or item.teacher_tokens != a_prefill.teacher_tokens
                or item.positions != a_prefill.positions or len(item.logits[0]) != len(a_prefill.logits[0])
            ):
                raise ValueError("different source, prefix, cache, sequence, position or vocabulary")
    reports = []
    for label, left, right in pairs:
        flips = 0
        distances = []
        for pos, x, y in zip(left.positions, left.logits, right.logits, strict=True):
            if not all(math.isfinite(v) for v in (*x, *y)):
                reports.append(QualityPair(label, Verdict.FAIL, None, None, None, pos))
                break
            p, q = _log_probs(x), _log_probs(y)
            deltas = tuple(u - v for u, v in zip(p, q, strict=True))
            if not all(math.isfinite(v) for v in deltas):
                reports.append(QualityPair(label, Verdict.FAIL, None, None, None, pos))
                break
            kl = math.fsum(math.exp(u) * d for u, d in zip(p, deltas, strict=True))
            flips += int(x.index(max(x)) != y.index(max(y)))
            distances.append((max(0.0, kl), max(map(abs, deltas)), pos))
        else:
            divergence, _, worst = max(distances)
            delta = max(d for _, d, _ in distances)
            ok = left.target_hit and right.target_hit and not flips and divergence <= max_kl and delta <= max_logprob_delta
            reports.append(QualityPair(label, _verdict(ok), divergence, delta, flips, worst))
    return tuple(reports)


def evaluate_timing(
    pairs: Sequence[TimingPair], mode: BenchMode, *, baseline_source: str, candidate_source: str,
    min_ratio: float, instrumented: bool = False, blocking: bool = False,
) -> Envelope:
    for sha in (baseline_source, candidate_source):
        require_sha256(sha)
    if baseline_source == candidate_source:
        raise ValueError("same-source A/B is an ablation, not a promotion comparison")
    if not math.isfinite(min_ratio) or min_ratio <= 0:
        raise ValueError("positive registered ratio required")
    if instrumented or blocking or not isinstance(mode, BenchMode) or mode is BenchMode.PROFILE:
        raise ValueError("timing requires an uninstrumented asynchronous release process")
    if len(pairs) < 2 or {p.order for p in pairs} != {"AB", "BA"}:
        raise ValueError("paired AB and BA windows required")
    ratios = []
    for i, pair in enumerate(pairs):
        require_sha256(pair.initial_state_sha256)
        if (pair.initial_state_sha256 != pair.candidate_state_sha256 or
                (i and pair.order == pairs[i-1].order)):
            raise ValueError("unmatched state snapshot or nonalternating order")
        if (any(type(rc) is not int for rc in pair.flush_rc)
                or pair.flush_rc != ((0, 0) if mode is BenchMode.FLUSH else ())):
            raise ValueError("failed flush or flush in steady measurement")
        if not all(type(t) in (float, int) and t > 0 and math.isfinite(t)
                   for t in (pair.baseline_us, pair.candidate_us)):
            raise ValueError("positive finite device durations required")
        ratio = pair.baseline_us / pair.candidate_us
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("unrepresentable device timing ratio")
        ratios.append(ratio)
    middle = statistics.median(ratios)
    return Envelope(
        mode, _verdict(middle >= min_ratio), tuple(ratios), middle,
        statistics.median(p.baseline_us for p in pairs),
        statistics.median(p.candidate_us for p in pairs),
        ratios.index(min(ratios)),
    )


def check_release_timings(run: TimingRun | MultiRegionTimingRun, reports: Sequence[PhysicsReport]) -> None:
    """Do not substitute the whole-step median for independent region measurements."""
    if not reports:
        return  # Missing physics is reported by the four promotion gates.
    if isinstance(run, TimingRun):
        if len(reports) != 1:
            raise ValueError("multiple physics targets require a MultiRegionTimingRun")
        medians = {reports[0].target: statistics.median(p.candidate_us for p in run.pairs)}
    else:
        pairs = run.overall.pairs
        if len(run.regions) != len(reports) or {r.target for r in run.regions} != {r.target for r in reports}:
            raise ValueError("release timing targets differ from physics targets")
        medians = {}
        for row in run.regions:
            if row.target in medians or len(row.candidate_us) != len(pairs) or any(
                _finite(duration, "release region duration") > pair.candidate_us
                for duration, pair in zip(row.candidate_us, pairs, strict=True)
            ):
                raise ValueError("missing, duplicate or out-of-window release region timings")
            medians[row.target] = statistics.median(row.candidate_us)
    for report in reports:
        if not math.isclose(medians[report.target], report.silicon.measured_us):
            raise ValueError(f"scorecard measured_us differs from the release timing median for {report.target}")


def _union(intervals: list[tuple[float, float]]) -> float:
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = 0.0
    for lo, hi in ordered[1:]:
        if lo > end:
            total += end - start
            start = lo
        end = max(end, hi)
    return total + end - start


def timed_stage(name: str, intervals_us: tuple[tuple[float, float], ...]) -> StageTiming:
    """Union simultaneous observations of this stage across cores."""
    if not intervals_us:
        raise ValueError("empty stage")
    return StageTiming(name, _union(list(intervals_us)), intervals_us)


def evaluate_overlap(
    stage_timings_us: Sequence[StageTiming], global_barrier_count: int, total_measured_us: float, *,
    min_overlap: float = MIN_OVERLAP, fused: bool = False,
) -> AntiSerialOverlapGate:
    """Each logical stage counts once, even when observed across many lanes.

    With durations only, charge all wall time outside the longest stage as
    exposed. With timestamps, subtract that stage from the union of work.
    """
    total = _finite(total_measured_us, "total_measured_us")
    if type(global_barrier_count) is not int or global_barrier_count < 0:
        raise ValueError("invalid global_barrier_count")
    if _finite(min_overlap, "min_overlap") >= 1:
        raise ValueError("min_overlap must be between zero and one")
    stages = tuple(stage_timings_us)
    if not stages or len({s.name.strip() for s in stages}) != len(stages):
        raise ValueError("distinct stage timings required")
    spans: list[tuple[float, float]] = []
    for stage in stages:
        if _finite(stage.stage_us, "stage_us") > total:
            raise ValueError("a stage exceeds the measured duration")
        if bool(stage.intervals_us) != bool(stages[0].intervals_us):
            raise ValueError("partial stage intervals")
        if stage.intervals_us:
            for lo, hi in stage.intervals_us:
                if _finite(lo, "start", allow_zero=True) >= _finite(hi, "end") or hi > total:
                    raise ValueError("stage interval outside measured window")
            if not math.isclose(_union(list(stage.intervals_us)), stage.stage_us):
                raise ValueError("stage intervals disagree with duration")
            spans.extend(stage.intervals_us)
    summed = math.fsum(s.stage_us for s in stages)
    dominant = max(stages, key=lambda s: s.stage_us)
    covered = _union(spans) if spans else total
    if min(summed, covered) < 0.99 * total:
        raise ValueError("stage coverage below 99% of the measured duration")
    overlap = max(0.0, min(1.0, 1.0 - total / summed))
    exposed = max(0.0, (covered - dominant.stage_us) / total)
    serial = (fused or len(stages) >= 2) and (
        overlap < min_overlap
        or (global_barrier_count > 1 and exposed > 0.15)
        or (global_barrier_count > 0 and exposed > 0.25)
    )
    return AntiSerialOverlapGate(
        GateCode.SERIAL if serial else GateCode.PASS, overlap, min_overlap, exposed,
        dominant.name, global_barrier_count, total, summed,
    )


def evaluate_fusion_capture(
    unfused_best_us: float,
    projected_mega_us: float,
    measured_us: float,
    *,
    min_capture_efficiency: float = MIN_FUSION_CAPTURE_EFFICIENCY,
    min_admission_dividend: float = MIN_FUSION_ADMISSION_DIVIDEND,
) -> FusionCaptureGate:
    """Gate MegaKernel fusion gain against the physically recoverable dividend from strong unfused ops."""
    unfused = _finite(unfused_best_us, "unfused_best_us")
    projected = _finite(projected_mega_us, "projected_mega_us")
    measured = _finite(measured_us, "measured_us")
    req_capture = _finite(min_capture_efficiency, "min_capture_efficiency")
    req_dividend = _finite(min_admission_dividend, "min_admission_dividend", allow_zero=True)
    if req_capture > 1.0 or req_dividend >= 1.0:
        raise ValueError("capture efficiency and admission dividend must be valid fractions")
    dividend = max(0.0, (unfused - projected) / unfused)
    gain = (unfused - measured) / unfused
    admitted = dividend >= req_dividend
    if unfused <= projected:
        capture = 1.0 if measured < unfused else 0.0
    else:
        capture = (unfused - measured) / (unfused - projected)
    passed = measured < unfused and capture >= req_capture
    return FusionCaptureGate(
        GateCode.PASS if passed else GateCode.FUSION_CAPTURE,
        unfused,
        projected,
        measured,
        dividend * 100.0,
        gain * 100.0,
        capture,
        req_capture,
        admitted,
    )


def evaluate_linearity(
    points: Sequence[LinearityPoint],
    *,
    min_neighbor_ratio: float = MIN_LINEARITY_NEIGHBOR_RATIO,
    max_regression_ratio: float = 1.01,
) -> LinearityEnvelopeGate:
    """Verify 2D (context x batch) linearity with zero uncertified fallback and zero efficiency cliffs."""
    rows = tuple(points)
    req_ratio = _finite(min_neighbor_ratio, "min_neighbor_ratio")
    reg_limit = _finite(max_regression_ratio, "max_regression_ratio")
    if req_ratio > 1.0 or reg_limit < 1.0:
        raise ValueError("invalid linearity ratio threshold")
    if len(rows) < 2:
        raise ValueError("at least two (context, batch) points are required for linearity gating")
    coords: set[tuple[int, int]] = set()
    efficiencies: dict[tuple[int, int], float] = {}
    fallbacks = 0
    regressions = 0
    worst_point: tuple[int, int] | None = None
    for pt in rows:
        coord = (pt.context, pt.batch)
        if coord in coords:
            raise ValueError(f"duplicate linearity coordinate {coord}")
        coords.add(coord)
        measured = _finite(pt.measured_us, "measured_us")
        baseline = _finite(pt.baseline_us, "baseline_us")
        floor = _finite(pt.floor_us, "floor_us")
        if pt.fell_back:
            fallbacks += 1
            worst_point = worst_point or coord
        if measured > baseline * reg_limit:
            regressions += 1
            worst_point = worst_point or coord
        efficiencies[coord] = floor / measured

    worst_neighbor = 1.0
    by_batch: dict[int, list[LinearityPoint]] = defaultdict(list)
    by_context: dict[int, list[LinearityPoint]] = defaultdict(list)
    for pt in rows:
        by_batch[pt.batch].append(pt)
        by_context[pt.context].append(pt)
    for groups, sort_key in (
        (by_batch.values(), lambda p: p.context),
        (by_context.values(), lambda p: p.batch),
    ):
        for group in groups:
            ordered = sorted(group, key=sort_key)
            for prev, curr in zip(ordered, ordered[1:], strict=False):
                eta_prev = efficiencies[(prev.context, prev.batch)]
                eta_curr = efficiencies[(curr.context, curr.batch)]
                ratio = min(eta_curr / eta_prev, eta_prev / eta_curr)
                if ratio < worst_neighbor:
                    worst_neighbor = ratio
                    if ratio < req_ratio:
                        worst_point = (curr.context, curr.batch)

    reasons: list[str] = []
    if fallbacks:
        reasons.append(f"{fallbacks} point(s) fell back inside certified envelope")
    if regressions:
        reasons.append(f"{regressions} point(s) regressed vs baseline")
    if worst_neighbor < req_ratio:
        reasons.append(f"adjacent normalized efficiency ratio {worst_neighbor:.3f} < {req_ratio:.2f}")
    return LinearityEnvelopeGate(
        GateCode.LINEARITY if reasons else GateCode.PASS,
        len(rows),
        req_ratio,
        worst_neighbor,
        fallbacks,
        regressions,
        worst_point,
        "; ".join(reasons),
    )


def evaluate_stride_diagnostic(
    real_stride_us: float,
    contiguous_us: float,
    l_star_us: float,
    *,
    region: str = "attention",
    layout_penalty_threshold: float = 1.25,
    kernel_headroom_threshold: float = 1.35,
) -> StrideDiagnosticReport:
    """Run 3-Way Sim diagnostic (Real Framework Stride vs Contiguous vs Sim L*)."""
    real_us = _finite(real_stride_us, "real_stride_us")
    contig_us = _finite(contiguous_us, "contiguous_us")
    floor_us = _finite(l_star_us, "l_star_us")
    layout_pen = real_us / contig_us
    headroom = contig_us / floor_us
    if layout_pen >= layout_penalty_threshold:
        order = CoDesignOrder(
            kind=CoDesignKind.FRAMEWORK_LAYOUT,
            region=region,
            framework_gap=(
                f"Non-contiguous framework tensor/KV layout causes {layout_pen:.2f}x penalty "
                f"({real_us:.2f} us real stride vs {contig_us:.2f} us contiguous)."
            ),
            framework_deliverable=(
                "Eliminate hidden contiguous materialization/copies by aligning allocator/KV planes "
                "while preserving paged block_table semantics and KV-transfer/offload compatibility."
            ),
            kernel_deliverable=(
                "Support native outer-stride / plane-stride indexing inside the custom kernel so "
                "zero extra HBM copy occurs even on non-contiguous paged pools."
            ),
            estimated_speedup_x=round(real_us / max(floor_us, contig_us * 0.8), 3),
            evidence=f"real_stride_us={real_us:.3f}, contiguous_us={contig_us:.3f}, l_star_us={floor_us:.3f}",
        )
        return StrideDiagnosticReport(
            GateCode.STRIDE_LAYOUT, region, real_us, contig_us, floor_us,
            layout_pen, headroom, "framework_layout_bound", order,
        )
    classification = "kernel_bound" if headroom >= kernel_headroom_threshold else "near_floor"
    return StrideDiagnosticReport(
        GateCode.PASS, region, real_us, contig_us, floor_us,
        layout_pen, headroom, classification, None,
    )


_STAGE_ORDER: dict[DispatchRole, int] = {
    DispatchRole.PROLOG: 0,
    DispatchRole.CORE: 1,
    DispatchRole.POSTLOG: 2,
    DispatchRole.RESIDUAL: 3,
}


def evaluate_sublayer_dispatch(
    sublayer_kind: SublayerKind,
    dispatches: Sequence[BlockKernelDispatch],
    cuts: Sequence[KernelCutSpec] = (),
    *,
    max_global_barrier_handoff_ratio: float = MAX_GLOBAL_BARRIER_HANDOFF_RATIO,
) -> SublayerDispatchGate:
    """Enforce zero-enumeration Residual_in -> Residual_out dispatch rules (2 sublayer kinds, 3 cuts, 0 glue)."""
    if sublayer_kind not in SUBLAYER_KINDS:
        raise ValueError(f"unsupported sublayer_kind: {sublayer_kind!r}")
    if not math.isfinite(max_global_barrier_handoff_ratio) or not 0.0 < max_global_barrier_handoff_ratio <= 1.0:
        raise ValueError("max_global_barrier_handoff_ratio must lie in (0, 1]")
    rows = tuple(dispatches)
    cut_rows = tuple(cuts)
    if not rows:
        raise ValueError("sublayer dispatch evaluation requires at least one kernel dispatch")
    if len({d.name for d in rows}) != len(rows):
        raise ValueError("duplicate kernel dispatch names within one sublayer")

    prolog = sum(1 for d in rows if d.role is DispatchRole.PROLOG)
    core = sum(1 for d in rows if d.role is DispatchRole.CORE)
    postlog = sum(1 for d in rows if d.role is DispatchRole.POSTLOG)
    residual = sum(1 for d in rows if d.role is DispatchRole.RESIDUAL)
    glue_names = tuple(d.name for d in rows if d.role is DispatchRole.GLUE)
    glue = len(glue_names)
    total = len(rows)

    reasons: list[str] = []
    if glue > 0:
        reasons.append(f"standalone glue kernel(s) forbidden (max 0): {', '.join(glue_names)}")
    if residual > 1:
        reasons.append(f"residual dispatches {residual} > 1")
    if core == 0:
        reasons.append("at least 1 core kernel dispatch required")

    # Enforce monotonic Residual_in -> Residual_out stage ordering across non-glue roles.
    non_glue = tuple(d for d in rows if d.role is not DispatchRole.GLUE)
    for prev, curr in zip(non_glue, non_glue[1:], strict=False):
        if _STAGE_ORDER[curr.role] < _STAGE_ORDER[prev.role]:
            reasons.append(f"out-of-order sublayer stage transition: {prev.name}({prev.role}) -> {curr.name}({curr.role})")

    adjacent: dict[tuple[str, str], tuple[BlockKernelDispatch, BlockKernelDispatch]] = {
        (a.name, b.name): (a, b) for a, b in zip(rows, rows[1:], strict=False)
    }
    cut_by_edge: dict[tuple[str, str], KernelCutSpec] = {}
    validated_core_cuts: set[tuple[str, str]] = set()
    for cut in cut_rows:
        edge = (cut.upstream, cut.downstream)
        if edge in cut_by_edge:
            reasons.append(f"duplicate cut declaration on edge {cut.upstream} -> {cut.downstream}")
            continue
        if edge not in adjacent:
            reasons.append(f"cut {cut.upstream} -> {cut.downstream} does not match adjacent dispatches")
            continue
        cut_by_edge[edge] = cut
        up, down = adjacent[edge]
        if cut.justification == "global_barrier":
            if cut.handoff_bytes <= 0 or cut.stage_hbm_bytes <= 0:
                reasons.append(
                    f"global_barrier cut {cut.upstream} -> {cut.downstream} requires positive handoff_bytes and stage_hbm_bytes"
                )
            else:
                ratio = cut.handoff_bytes / cut.stage_hbm_bytes
                if ratio > max_global_barrier_handoff_ratio:
                    reasons.append(
                        f"global_barrier cut {cut.upstream} -> {cut.downstream} handoff ratio "
                        f"{ratio:.4f} > {max_global_barrier_handoff_ratio:.2f} "
                        f"({cut.handoff_bytes}B / {cut.stage_hbm_bytes}B)"
                    )
                elif up.role is DispatchRole.CORE and down.role is DispatchRole.CORE:
                    validated_core_cuts.add(edge)
                else:
                    reasons.append(
                        f"global_barrier cut {cut.upstream} -> {cut.downstream} applies only between sequence core stages"
                    )
        elif cut.justification == "axis_flip":
            valid_flip = (
                sublayer_kind == "sequence_mixing"
                and (
                    (up.role is DispatchRole.PROLOG and down.role is DispatchRole.CORE)
                    or (up.role is DispatchRole.CORE and down.role is DispatchRole.POSTLOG)
                )
            )
            if not valid_flip:
                reasons.append(
                    f"axis_flip cut {cut.upstream} -> {cut.downstream} is valid only at "
                    "sequence_mixing prolog->core or core->postlog [T,D]<->[B,H,S] boundaries"
                )
        elif cut.justification == "inter_device_collective":
            cat = cut.collective_category
            if cat not in COLLECTIVE_CUT_CATEGORIES:
                reasons.append(
                    f"inter_device_collective cut {cut.upstream} -> {cut.downstream} requires "
                    "collective_category ('non_matmul_sequence_collective' or 'hardware_no_device_launch'); "
                    "Matmul-adjacent collectives MUST fuse (+0 extra kernels, no slow-MC2 fallback)"
                )
            elif cat == "hardware_no_device_launch":
                if not cut.hardware_probe_evidence.strip():
                    reasons.append(
                        f"hardware_no_device_launch cut {cut.upstream} -> {cut.downstream} requires "
                        "hardware/topology probe evidence (performance regression is not an exemption)"
                    )
                elif up.role is DispatchRole.CORE and down.role is DispatchRole.CORE:
                    if sublayer_kind == "sequence_mixing":
                        validated_core_cuts.add(edge)
                    else:
                        reasons.append(
                            f"token_parallel sublayer forbids core-to-core split {cut.upstream} -> {cut.downstream}"
                        )
                elif not (
                    (up.role is DispatchRole.CORE and down.role in (DispatchRole.POSTLOG, DispatchRole.RESIDUAL))
                    or (up.role is DispatchRole.POSTLOG and down.role is DispatchRole.RESIDUAL)
                    or (up.role is DispatchRole.PROLOG and down.role is DispatchRole.CORE)
                ):
                    reasons.append(
                        f"inter_device_collective cut {cut.upstream} -> {cut.downstream} is invalid for roles "
                        f"{up.role} -> {down.role}"
                    )
            else:
                # non_matmul_sequence_collective: only sequence/state parallel comm not adjacent to Matmul
                # (e.g., DCP/PCP/Ring-Attention KV/LSE/Indexer exchange inside sequence_mixing).
                if sublayer_kind != "sequence_mixing":
                    reasons.append(
                        f"non_matmul_sequence_collective cut {cut.upstream} -> {cut.downstream} is forbidden in "
                        "token_parallel sublayers (Matmul-adjacent AllToAllV/AllGather/ReduceScatter MUST fuse)"
                    )
                elif up.role is DispatchRole.CORE and down.role is DispatchRole.CORE:
                    validated_core_cuts.add(edge)
                elif not (up.role is DispatchRole.CORE and down.role is DispatchRole.POSTLOG):
                    reasons.append(
                        f"non_matmul_sequence_collective cut {cut.upstream} -> {cut.downstream} applies only to "
                        "sequence core->core or core->postlog boundaries (Matmul-adjacent postlog->residual "
                        "collectives MUST fuse unless hardware_no_device_launch is probe-verified)"
                    )

    if sublayer_kind == "token_parallel":
        allowed_core = 1
        max_total = 2
        if prolog > 0 or postlog > 0:
            reasons.append(
                f"token_parallel sublayer forbids separate prolog/postlog dispatches (prolog={prolog}, postlog={postlog})"
            )
        if core > 1:
            reasons.append(f"token_parallel sublayer core dispatches {core} > 1 (max <= 1 core + <= 1 residual)")
        if total > max_total:
            reasons.append(f"token_parallel total dispatches {total} > {max_total}")
    else:
        if prolog > 1:
            reasons.append(f"sequence_mixing prolog dispatches {prolog} > 1")
        if postlog > 1:
            reasons.append(f"sequence_mixing postlog dispatches {postlog} > 1")
        for (u_name, d_name), (up, down) in adjacent.items():
            if (
                up.role is DispatchRole.CORE
                and down.role is DispatchRole.CORE
                and (u_name, d_name) not in validated_core_cuts
                and (u_name, d_name) not in cut_by_edge
            ):
                reasons.append(
                    f"unjustified core split {u_name} -> {d_name}: core-to-core splits require "
                    "global_barrier (handoff_bytes/stage_hbm_bytes <= 0.05) or inter_device_collective"
                )
        allowed_core = 1 + len(validated_core_cuts)
        max_total = 1 + allowed_core + 1 + 1
        if core > allowed_core:
            reasons.append(f"sequence_mixing core dispatches {core} > {allowed_core} validated core stages")
        if total > max_total:
            reasons.append(f"sequence_mixing total dispatches {total} > {max_total}")

    has_comm_fused = any(d.comm_fused for d in rows)
    return SublayerDispatchGate(
        GateCode.DISPATCH_BUDGET if reasons else GateCode.PASS,
        sublayer_kind,
        "residual_to_residual",
        total,
        prolog,
        core,
        postlog,
        residual,
        glue,
        allowed_core,
        max_total,
        has_comm_fused,
        rows,
        cut_rows,
        "; ".join(reasons),
    )


def evaluate_microkernel(
    kind: MicrokernelKind, benchmark: MicrokernelBenchmark | None,
) -> MicrokernelFloorGate:
    """Derive standalone utilization from the recorded useful-work floor and device time."""
    kind = MicrokernelKind(kind)
    bar = MICROKERNEL_BARS[kind]
    metric = "standalone_mfu" if kind is MicrokernelKind.CUBE else "standalone_mbu"
    if benchmark is None or benchmark.kind != kind:
        return MicrokernelFloorGate(GateCode.MICROKERNEL, kind, "", metric, 0.0, bar * 100)
    ratio = _finite(benchmark.floor_us, "standalone floor") / _finite(benchmark.measured_us, "standalone time")
    if not math.isfinite(ratio * 100):
        raise ValueError("unrepresentable standalone efficiency")
    return MicrokernelFloorGate(
        GateCode.PASS if bar <= ratio <= 1.02 else GateCode.MICROKERNEL,
        kind, benchmark.benchmark_id, metric, ratio * 100, bar * 100,
    )


def evaluate_schedules(candidates: Sequence[ScheduleCandidate]) -> MultiScheduleExplorationReceipt:
    """Require a genuine design alternative, a disposition for each and exactly one winner."""
    rows = tuple(candidates)
    selected = tuple(c for c in rows if c.status == ScheduleStatus.SELECTED)
    reason = ""
    if any(
        not c.schedule_id.strip() or not c.reason.strip() or c.strategy_kind not in tuple(StrategyKind)
        or c.status not in tuple(ScheduleStatus)
        or _finite(c.predicted_l_star_us, "predicted L*") > _finite(c.predicted_projected_us, "projection")
        or _finite(c.predicted_overlap_ratio, "predicted overlap", allow_zero=True) >= 1
        for c in rows
    ):
        reason = "each schedule needs a strategy, feasible bounds, status and reason"
    elif len(rows) < 2 or len({c.schedule_id.strip() for c in rows}) != len(rows):
        reason = "at least two distinct schedule IDs required"
    elif len({(c.strategy_kind, c.predicted_l_star_us, c.predicted_projected_us,
               c.predicted_overlap_ratio) for c in rows}) < 2:
        reason = "renaming the same mathematical schedule is not exploration"
    elif len(selected) != 1 or selected[0].strategy_kind == StrategyKind.SERIAL:
        reason = "select exactly one non-serial schedule"
    return MultiScheduleExplorationReceipt(
        GateCode.SCHEDULES if reason else GateCode.PASS, rows,
        selected[0].schedule_id if len(selected) == 1 else "", reason,
    )


def evaluate_biu(
    database: Path, starts: Iterable[BiuStart], *, expected_lanes: tuple[Lane, ...],
    hwts_frequency_mhz: float, window_ns: tuple[int, int], overlap: bool = False,
) -> BiuReport:
    """CANN 9.3 BiuInstrStatus. No zero-filling or cross-PIPE summation."""
    def unknown(reason: str) -> BiuReport:
        return BiuReport(Verdict.ATTRIBUTION_UNKNOWN, reason, window_ns, expected_lanes)

    lo, hi = window_ns
    if (lo < 0 or hi <= lo or not math.isfinite(hwts_frequency_mhz) or hwts_frequency_mhz <= 0
            or not expected_lanes or len(set(expected_lanes)) != len(expected_lanes)):
        return unknown("invalid_window_frequency_or_channels")
    if overlap:
        return unknown("ambiguous_overlapping_tasks")
    if not database.is_file():
        return unknown("missing_db")
    lanes: dict[Lane, list[BiuStart]] = defaultdict(list)
    for event in starts:
        if event.lane not in expected_lanes or not event.pipe or min(event.block, event.start_ns) < 0:
            return unknown("invalid_json_event")
        lanes[event.lane].append(event)
    if not lanes:
        return unknown("empty_capture")
    counts: dict[Lane, int] = defaultdict(int)
    intervals: dict[tuple[Lane, str], list[tuple[float, float]]] = defaultdict(list)
    blocks = set()
    clipped = 0
    origin: tuple[int, float] | None = None
    try:
        db = open_database(database, policy=readonly_snapshot_policy(database))
        if db is None:
            return unknown("missing_db")
        with closing(db):
            columns = tuple(row[1] for row in db.execute("PRAGMA table_info(BiuInstrStatus)"))
            if columns != ("group_id", "core_type", "block_id", "instruction", "timestamp", "duration", "checkpoint_info"):
                return unknown("unsupported_schema")
            rows = db.execute("SELECT group_id, core_type, block_id, instruction, timestamp, duration, "
                              "checkpoint_info FROM BiuInstrStatus ORDER BY rowid")
            for group, core, block, pipe, tick, duration, checkpoint in rows:
                lane = Lane(group, core)
                index = counts[lane]
                if index >= len(lanes[lane]):
                    return unknown("unmatched_db_event")
                marker = lanes[lane][index]
                counts[lane] += 1
                if (block, pipe, checkpoint) != (marker.block, marker.pipe, marker.checkpoint):
                    return unknown("misaligned_block_pipe_or_checkpoint")
                if (not all(type(v) in (int, float) and math.isfinite(v) for v in (tick, duration))
                        or duration <= 0 or tick < 0):
                    return unknown("invalid_db_ticks")
                if origin is None:
                    origin = (marker.start_ns, tick)
                # Relative coordinates avoid destroying sub-microsecond resolution at Unix epoch scale.
                skew = (marker.start_ns - origin[0]) - (tick - origin[1]) * 1000 / hwts_frequency_mhz
                if abs(skew) > 2:
                    return unknown("unaligned_clock_domain")
                start = marker.start_ns - lo
                end = start + duration * 1000 / hwts_frequency_mhz
                if start < hi - lo and end > 0:
                    blocks.add(block)
                    clipped += int(start < 0 or end > hi - lo)
                    intervals[lane, pipe].append((max(0, start), min(hi - lo, end)))
    except TimeoutError:
        raise
    except (OSError, sqlite3.DatabaseError) as exc:
        return unknown(f"db_error:{exc}")
    if any(counts[lane] != len(items) for lane, items in lanes.items()):
        return unknown("unmatched_json_event")
    if not intervals:
        return unknown("no_events_in_window")
    sampled = tuple(sorted({lane for lane, _ in intervals}))
    complete = set(sampled) == set(expected_lanes)
    samples = tuple(
        PipeSample(lane, pipe, busy, busy / (hi - lo))
        for (lane, pipe), spans in sorted(intervals.items()) for busy in (_union(spans),)
    )
    return BiuReport(
        Verdict.PASS if complete else Verdict.ATTRIBUTION_UNKNOWN,
        "sampled" if complete else "partial_channels", window_ns, expected_lanes, sampled,
        tuple(sorted(blocks)), samples, clipped,
    )
