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
    CUT_JUSTIFICATIONS,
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
    CollectiveCutCategory,
    CutJustification,
    DecoupledSiliconVerdict,
    DispatchRole,
    Envelope,
    FusionCaptureGate,
    GateCode,
    KernelBackend,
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
    PromotionVerdict,
    QualityPair,
    Regime,
    SanitizerReport,
    ScheduleCandidate,
    ScheduleStatus,
    SiliconCeilingVerdict,
    SiliconEfficiencyGate,
    SiliconTier,
    SplitKReductionSpec,
    StageTiming,
    StrategyKind,
    StrideDiagnosticReport,
    SublayerDispatchGate,
    SublayerKind,
    TimingPair,
    TimingRun,
    UniversalKernelVerdict,
    Verdict,
    require_sha256,
)
from mindie_agent.core.sqlite import open_database, readonly_snapshot_policy
from mindie_agent.kernel.target_kit.sanitizer_runner import parse_mssanitizer_output


class RooflineScorecard(Protocol):
    """The Sim object exports slot values through its public JSON projection."""

    def to_dict(self) -> Mapping[str, object]: ...


LAUNCH_CUT_US = 15.0
MIN_OVERLAP = 0.35
ONE_SIDED_OVERLAP_CEILING = 0.15
MIN_PROMOTION_SPEEDUP = 1.15
MIN_LAUNCH_REDUCTION_SPEEDUP = 1.02
MAX_ORDER_EFFECT_PCT = 10.0
MIN_ABBA_BLOCKS = 4
DEFAULT_MAX_REL_L2 = 5e-3
DEFAULT_MIN_COSINE = 0.9999
DEFAULT_MAX_GRAPH_ABS = 5e-2  # Allows 1-ULP BF16 rounding (0.015625 @ |x|=2) while catching single-element graph spikes.
UNIVERSAL_BENCH_SCHEMA = "mindie-universal-bench/1"
_HBM_STAGE_RE = re.compile(
    r"^(?:hbm(?:_?(?:read|write|load|store|in|out|copy|dma))?|read|write|mte[23]|"
    r"dma_?(?:read|write|load|store))$",
    re.IGNORECASE,
)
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
    """Require CANN's own per-call markers, unified hazard parsing, and independent call count."""
    if not target or tool not in {"memcheck", "synccheck", "racecheck"} or type(calls) is not int or calls < 1:
        raise ValueError("expected a named target, sanitizer and positive call count")
    starts = ends = 0
    pending_starts = 0
    totals: list[int] = []
    errors: list[int] = []
    invalid = False
    for line in map(str.strip, log.splitlines()):
        if m := re.fullmatch(r"direct-elf kernel=(\S+) calls=(\d+)", line):
            invalid |= m[1] != target
            totals.append(int(m[2]))
        elif m := re.fullmatch(r"\[mssanitizer\] Start (\w+) sanitizer on kernel (.+)", line):
            invalid |= pending_starts != 0 or (m[1], m[2]) != (tool, target)
            if (m[1], m[2]) == (tool, target):
                starts += 1
                pending_starts += 1
        elif m := re.fullmatch(r"\[mssanitizer\] Sanitizer finished on kernel (.+?)\. (.+)", line):
            invalid |= pending_starts != 1 or m[1] != target
            if m[1] == target:
                ends += 1
                pending_starts = max(0, pending_starts - 1)
                if m[2] == "No error detected.":
                    errors.append(0)
                elif count := re.fullmatch(r"(\d+) errors? detected\.", m[2]):
                    errors.append(int(count[1]))
                else:
                    invalid = True
        elif re.match(r"^\[mssanitizer\]\s+(?:ERROR|WARN|WARNING)\s*[:\]]", line, re.IGNORECASE):
            # Parsed and surfaced as a hazard by parse_mssanitizer_output below.
            continue
        elif line.startswith(("[mssanitizer]", "direct-elf kernel=")):
            # Unknown or truncated sanitizer output cannot certify the run.
            invalid = True

    runner_rc = rc if type(rc) is int else -1
    runner_report = parse_mssanitizer_output(
        log,
        tool=tool,
        target_kernel=target,
        min_expected_hits=calls,
        exit_code=runner_rc,
    )
    actual = totals[0] if len(totals) == 1 else None
    summary_errors = sum(errors) if errors and len(errors) == ends else None
    hazard_count = runner_report.error_count + (
        0 if runner_report.passed or runner_report.error_count > 0 else (
            1 if any(r in {"silent_rc0_hazard_detected", "sanitizer_hazard_detected"} for r in runner_report.failure_reasons) else 0
        )
    )
    if summary_errors is not None:
        total: int | None = max(summary_errors, hazard_count)
    elif hazard_count > 0:
        total = hazard_count
    else:
        total = None

    success = (
        not invalid
        and runner_report.passed
        and runner_report.error_count == 0
        and hazard_count == 0
        and type(rc) is int
        and rc == 0
        and total == 0
        and pending_starts == 0
        and starts == ends == actual == calls
        and runner_report.verified_kernel_hits == calls
    )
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


def _stage_resource_group(stage: StageTiming) -> str:
    explicit = stage.resource_group.strip().lower()
    if explicit:
        return explicit
    name = stage.name.strip().lower()
    if _HBM_STAGE_RE.match(name):
        return "hbm"
    return f"stage:{name}"


def shared_resource_overlap_ceiling(
    stage_timings_us: Sequence[StageTiming],
    *,
    l_star_us: float = 0.0,
    launch_floor_us: float = 0.0,
    serial_pair: tuple[str, str] | None = None,
) -> tuple[float, float, float]:
    """Compute ``(summed_us, resource_floor_us, ideal_overlap_ratio)`` with shared-bus grouping.

    Stages sharing a physical resource (such as ``hbm_read`` and ``hbm_write`` on the
    shared HBM bus, or any explicit ``StageTiming.resource_group``) sum within that group
    before taking the maximum against independent groups, ``l_star_us``, and
    ``launch_floor_us``. When ``serial_pair`` names a validated Split-K ``(partial, reduce)``
    edge, those two stages also contribute their combined serial dependency floor.
    """
    l_star = _finite(l_star_us, "l_star_us", allow_zero=True)
    launch = _finite(launch_floor_us, "launch_floor_us", allow_zero=True)
    stages = tuple(stage_timings_us)
    if not stages:
        raise ValueError("shared_resource_overlap_ceiling requires at least one stage")
    group_totals: dict[str, float] = defaultdict(float)
    stage_durations: dict[str, float] = {}
    for stage in stages:
        dur = _finite(stage.stage_us, "stage_us")
        group_totals[_stage_resource_group(stage)] += dur
        stage_durations[stage.name.strip()] = dur
    summed = math.fsum(stage_durations.values())
    resource_floor = max(*group_totals.values(), l_star, launch)
    if serial_pair is not None:
        p_name, r_name = serial_pair[0].strip(), serial_pair[1].strip()
        if p_name in stage_durations and r_name in stage_durations and p_name != r_name:
            resource_floor = max(resource_floor, stage_durations[p_name] + stage_durations[r_name])
    ideal_overlap = max(0.0, min(1.0, 1.0 - resource_floor / summed))
    return summed, resource_floor, ideal_overlap


def effective_min_overlap(
    ideal_overlap_ratio: float,
    requested_min_overlap: float = MIN_OVERLAP,
) -> tuple[float, bool]:
    """Scale or waive the overlap gate from the physically achievable stage ceiling.

    Returns ``(effective_required_overlap, overlap_waived)`` guaranteeing that
    ``effective_required_overlap <= ideal_overlap_ratio`` so a wall-time target
    never drops below the shared-resource floor or ``L*``.
    """
    ideal = _finite(ideal_overlap_ratio, "ideal_overlap_ratio", allow_zero=True)
    req = _finite(requested_min_overlap, "requested_min_overlap", allow_zero=True)
    if ideal > 1.0 or req >= 1.0:
        raise ValueError("overlap ratios must lie in [0, 1)")
    if req == 0.0 or ideal < ONE_SIDED_OVERLAP_CEILING:
        return 0.0, True
    if ideal < req:
        return min(req, 0.50 * ideal), False
    return req, False


def evaluate_overlap(
    stage_timings_us: Sequence[StageTiming], global_barrier_count: int, total_measured_us: float, *,
    min_overlap: float = MIN_OVERLAP, fused: bool = False,
    l_star_us: float = 0.0, launch_floor_us: float = 0.0,
    split_k_reduction: bool = False, handoff_bytes: int = 0, stage_hbm_bytes: int = 0,
    split_k_partial_stage: str = "", split_k_reduce_stage: str = "",
    split_k_spec: SplitKReductionSpec | None = None,
    compulsory_hbm_bytes: int | None = None,
) -> AntiSerialOverlapGate:
    """Each logical stage counts once, even when observed across many lanes.

    Shared-bus stages (e.g. ``hbm_read`` + ``hbm_write``) are grouped before deriving
    the physically achievable overlap ceiling alongside ``l_star_us`` and
    ``launch_floor_us``. A validated Split-K exception requires explicit ``partial`` and
    ``reduce`` stage identities plus compact workspace handoff bytes (<= 5% of HBM bytes),
    waiving ONLY the unavoidable ``partial -> reduce`` barrier without excusing unrelated
    serial stages.
    """
    total = _finite(total_measured_us, "total_measured_us")
    if type(global_barrier_count) is not int or global_barrier_count < 0:
        raise ValueError("invalid global_barrier_count")
    if type(split_k_reduction) is not bool:
        raise ValueError("split_k_reduction must be a boolean")
    if (type(handoff_bytes) is not int or handoff_bytes < 0
            or type(stage_hbm_bytes) is not int or stage_hbm_bytes < 0):
        raise ValueError("handoff_bytes and stage_hbm_bytes must be nonnegative integers")
    if type(split_k_partial_stage) is not str or type(split_k_reduce_stage) is not str:
        raise ValueError("split_k_partial_stage and split_k_reduce_stage must be strings")
    if split_k_spec is not None and not isinstance(split_k_spec, SplitKReductionSpec):
        raise ValueError("split_k_spec must be a SplitKReductionSpec")
    if compulsory_hbm_bytes is not None and (type(compulsory_hbm_bytes) is not int or compulsory_hbm_bytes <= 0):
        raise ValueError("compulsory_hbm_bytes must be a positive integer when provided")
    if _finite(min_overlap, "min_overlap", allow_zero=True) >= 1:
        raise ValueError("min_overlap must lie in [0, 1)")
    stages = tuple(stage_timings_us)
    if not stages or len({s.name.strip() for s in stages}) != len(stages):
        raise ValueError("distinct stage timings required")
    spans: list[tuple[float, float]] = []
    stage_by_name: dict[str, StageTiming] = {}
    group_totals: dict[str, float] = defaultdict(float)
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
        stage_by_name[stage.name.strip()] = stage
        group_totals[_stage_resource_group(stage)] += stage.stage_us

    dominant = max(stages, key=lambda s: s.stage_us)
    covered = _union(spans) if spans else total
    summed, _resource_floor, base_ideal_overlap = shared_resource_overlap_ceiling(
        stages, l_star_us=l_star_us, launch_floor_us=launch_floor_us,
    )
    if min(summed, covered) < 0.99 * total:
        raise ValueError("stage coverage below 99% of the measured duration")
    overlap = max(0.0, min(1.0, 1.0 - total / summed))
    group_floor = max(group_totals.values())
    exposed = max(0.0, (covered - min(covered, group_floor)) / total)

    active_split_k: SplitKReductionSpec | None = split_k_spec
    if active_split_k is None and split_k_reduction:
        p_name = split_k_partial_stage.strip()
        r_name = split_k_reduce_stage.strip()
        if p_name and r_name and p_name != r_name and handoff_bytes > 0 and stage_hbm_bytes > 0:
            active_split_k = SplitKReductionSpec(p_name, r_name, handoff_bytes, stage_hbm_bytes)

    split_k_used = False
    if (
        active_split_k is not None
        and len(stages) >= 2
        and global_barrier_count == 1
        and active_split_k.partial_stage.strip() in stage_by_name
        and active_split_k.reduce_stage.strip() in stage_by_name
    ):
        effective_hbm = (
            min(active_split_k.stage_hbm_bytes, compulsory_hbm_bytes)
            if compulsory_hbm_bytes is not None
            else active_split_k.stage_hbm_bytes
        )
        split_k_used = effective_hbm > 0 and (active_split_k.handoff_bytes / effective_hbm) <= MAX_GLOBAL_BARRIER_HANDOFF_RATIO

    if split_k_used and active_split_k is not None:
        _, _, ideal_overlap = shared_resource_overlap_ceiling(
            stages,
            l_star_us=l_star_us,
            launch_floor_us=launch_floor_us,
            serial_pair=(active_split_k.partial_stage, active_split_k.reduce_stage),
        )
    else:
        ideal_overlap = base_ideal_overlap

    if len(stages) == 1:
        eff_min_overlap, overlap_waived = (0.0, True) if min_overlap == 0.0 else (min_overlap, False)
    else:
        eff_min_overlap, overlap_waived = effective_min_overlap(ideal_overlap, min_overlap)

    multi_barrier_serial = global_barrier_count > 1 and (
        exposed > 0.15 or (ideal_overlap > 0.0 and overlap < 0.50 * ideal_overlap)
    )
    single_barrier_serial = (not split_k_used) and (global_barrier_count > 0 and exposed > 0.25)
    overlap_fail = (not overlap_waived) and (overlap < eff_min_overlap)
    serial = (fused or len(stages) >= 2) and (overlap_fail or multi_barrier_serial or single_barrier_serial)
    return AntiSerialOverlapGate(
        GateCode.SERIAL if serial else GateCode.PASS, overlap, eff_min_overlap, exposed,
        dominant.name, global_barrier_count, total, summed,
        ideal_overlap, overlap_waived, split_k_used,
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
    require_baseline: bool = True,
) -> LinearityEnvelopeGate:
    """Verify 2D (context x batch) linearity with neighbor coverage, matched baselines, and physical floors."""
    rows = tuple(points)
    req_ratio = _finite(min_neighbor_ratio, "min_neighbor_ratio")
    reg_limit = _finite(max_regression_ratio, "max_regression_ratio")
    if type(require_baseline) is not bool:
        raise ValueError("require_baseline must be a boolean")
    if req_ratio > 1.0 or reg_limit < 1.0:
        raise ValueError("invalid linearity ratio threshold")
    if len(rows) < 2:
        raise ValueError("at least two (context, batch) points are required for linearity gating")
    coords: set[tuple[int, int]] = set()
    efficiencies: dict[tuple[int, int], float] = {}
    fallbacks = 0
    regressions = 0
    unmeasured_baselines = 0
    floor_violations = 0
    worst_point: tuple[int, int] | None = None
    for pt in rows:
        coord = (pt.context, pt.batch)
        if coord in coords:
            raise ValueError(f"duplicate linearity coordinate {coord}")
        coords.add(coord)
        measured = _finite(pt.measured_us, "measured_us")
        floor = _finite(pt.floor_us, "floor_us")
        if floor > measured:
            floor_violations += 1
            worst_point = worst_point or coord
        if pt.fell_back:
            fallbacks += 1
            worst_point = worst_point or coord
        if pt.baseline_us is None or not pt.baseline_measured:
            unmeasured_baselines += 1
            worst_point = worst_point or coord
        else:
            baseline = _finite(pt.baseline_us, "baseline_us")
            if measured > baseline * reg_limit:
                regressions += 1
                worst_point = worst_point or coord
        efficiencies[coord] = floor / measured

    by_batch: dict[int, list[LinearityPoint]] = defaultdict(list)
    by_context: dict[int, list[LinearityPoint]] = defaultdict(list)
    for pt in rows:
        by_batch[pt.batch].append(pt)
        by_context[pt.context].append(pt)

    worst_neighbor: float | None = None
    context_comparisons = 0
    batch_comparisons = 0
    for dim, groups, sort_key in (
        ("context", by_batch.values(), lambda p: p.context),
        ("batch", by_context.values(), lambda p: p.batch),
    ):
        for group in groups:
            ordered = sorted(group, key=sort_key)
            for prev, curr in zip(ordered, ordered[1:], strict=False):
                if dim == "context":
                    context_comparisons += 1
                else:
                    batch_comparisons += 1
                eta_prev = efficiencies[(prev.context, prev.batch)]
                eta_curr = efficiencies[(curr.context, curr.batch)]
                ratio = min(eta_curr / eta_prev, eta_prev / eta_curr)
                if worst_neighbor is None or ratio < worst_neighbor:
                    worst_neighbor = ratio
                    if ratio < req_ratio:
                        worst_point = (curr.context, curr.batch)

    reasons: list[str] = []
    if floor_violations:
        reasons.append(f"{floor_violations} point(s) violate physical floor (floor_us > measured_us)")
    if fallbacks:
        reasons.append(f"{fallbacks} point(s) fell back inside certified envelope")
    if require_baseline and unmeasured_baselines:
        reasons.append(f"{unmeasured_baselines} point(s) missing independently measured baseline_us")
    if regressions:
        reasons.append(f"{regressions} point(s) regressed vs baseline")
    if len(by_context) >= 2 and context_comparisons == 0:
        reasons.append("no adjacent neighbor comparisons along context axis (disconnected/diagonal grid)")
    if len(by_batch) >= 2 and batch_comparisons == 0:
        reasons.append("no adjacent neighbor comparisons along batch axis (disconnected/diagonal grid)")
    if worst_neighbor is None:
        reasons.append("zero adjacent neighbor comparisons performed")
        reported_worst = 0.0
    else:
        reported_worst = worst_neighbor
        if worst_neighbor < req_ratio:
            reasons.append(f"adjacent normalized efficiency ratio {worst_neighbor:.3f} < {req_ratio:.2f}")
    return LinearityEnvelopeGate(
        GateCode.LINEARITY if reasons else GateCode.PASS,
        len(rows),
        req_ratio,
        reported_worst,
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
    split_k_reduction: bool = False,
    compulsory_hbm_bytes: int | None = None,
) -> SublayerDispatchGate:
    """Enforce zero-enumeration Residual_in -> Residual_out dispatch rules (2 sublayer kinds, 3+Split-K cuts, 0 glue)."""
    if sublayer_kind not in SUBLAYER_KINDS:
        raise ValueError(f"unsupported sublayer_kind: {sublayer_kind!r}")
    if type(split_k_reduction) is not bool:
        raise ValueError("split_k_reduction must be a boolean")
    if compulsory_hbm_bytes is not None and (type(compulsory_hbm_bytes) is not int or compulsory_hbm_bytes <= 0):
        raise ValueError("compulsory_hbm_bytes must be a positive integer when provided")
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
    validated_split_k_cuts: set[tuple[str, str]] = set()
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
        is_split_k_cut = cut.justification == "split_k_reduction"
        if is_split_k_cut:
            if cut.handoff_bytes <= 0 or cut.stage_hbm_bytes <= 0:
                reasons.append(
                    f"split_k_reduction cut {cut.upstream} -> {cut.downstream} requires positive handoff_bytes and stage_hbm_bytes"
                )
            else:
                denom_bytes = (
                    min(cut.stage_hbm_bytes, compulsory_hbm_bytes)
                    if compulsory_hbm_bytes is not None
                    else cut.stage_hbm_bytes
                )
                ratio = cut.handoff_bytes / denom_bytes
                if ratio > max_global_barrier_handoff_ratio:
                    reasons.append(
                        f"split_k_reduction cut {cut.upstream} -> {cut.downstream} handoff ratio "
                        f"{ratio:.4f} > {max_global_barrier_handoff_ratio:.2f} "
                        f"({cut.handoff_bytes}B / {denom_bytes}B)"
                    )
                elif up.role is not DispatchRole.CORE or down.role is not DispatchRole.CORE:
                    reasons.append(
                        f"split_k_reduction cut {cut.upstream} -> {cut.downstream} applies only between core stages"
                    )
                elif validated_split_k_cuts:
                    reasons.append(
                        f"at most 1 compact split_k_reduction barrier allowed per sublayer ({cut.upstream} -> {cut.downstream})"
                    )
                else:
                    validated_split_k_cuts.add(edge)
                    validated_core_cuts.add(edge)
        elif cut.justification == "global_barrier":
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
                elif up.role is DispatchRole.CORE and down.role is DispatchRole.CORE and sublayer_kind == "sequence_mixing":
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
        allowed_core = 1 + len(validated_split_k_cuts)
        max_total = allowed_core + 1
        if prolog > 0 or postlog > 0:
            reasons.append(
                f"token_parallel sublayer forbids separate prolog/postlog dispatches (prolog={prolog}, postlog={postlog})"
            )
        if core > allowed_core:
            if allowed_core == 1:
                reasons.append(f"token_parallel sublayer core dispatches {core} > 1 (max <= 1 core + <= 1 residual)")
            else:
                reasons.append(
                    f"token_parallel sublayer core dispatches {core} > {allowed_core} "
                    "(at most 1 compact split_k_reduction barrier allowed)"
                )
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
                    "global_barrier / split_k_reduction (handoff_bytes/stage_hbm_bytes <= 0.05) or inter_device_collective"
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


def evaluate_silicon_decoupled(
    scorecard: Mapping[str, object] | RooflineScorecard,
    *,
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT,
    scope: KernelScope = KernelScope.MEGAKERNEL,
    has_comm: bool = False,
    speedup_x: float | None = None,
    parity_passed: bool = False,
    launch_reduced: bool = False,
    min_speedup: float = MIN_PROMOTION_SPEEDUP,
) -> DecoupledSiliconVerdict:
    """Decouple serving promotion eligibility from strict silicon ceiling convergence.

    Preserves strict ``evaluate_silicon()`` scoring while explicitly surfacing
    ``EVOLVE_HEADROOM`` when a verified real speedup sits below the final
    60-70% MBU / 85% MFU silicon ceiling bar.
    """
    if type(parity_passed) is not bool or type(launch_reduced) is not bool:
        raise ValueError("parity_passed and launch_reduced must be booleans")
    req_speedup = _finite(min_speedup, "min_speedup")
    if req_speedup < 1.0:
        raise ValueError("min_speedup must be >= 1.0")
    silicon = evaluate_silicon(scorecard, tier=tier, scope=scope, has_comm=has_comm)
    l_star_us = silicon.measured_us / silicon.headroom_x
    remaining_gap_us = max(0.0, silicon.measured_us - l_star_us)
    remaining_recoverable_pct = max(0.0, remaining_gap_us / silicon.measured_us * 100.0)

    promo_reasons: list[str] = []
    silicon_reasons: list[str] = []
    if not silicon.physics_consistent:
        promo_reasons.append("scorecard violates physical L*/MFU consistency")
        silicon_reasons.append("scorecard violates physical L*/MFU consistency")
    if speedup_x is None:
        promotion = PromotionVerdict.FAIL if promo_reasons else PromotionVerdict.UNCOLLECTED
        promo_reasons.append("baseline/candidate speedup not supplied")
    else:
        ratio = _finite(speedup_x, "speedup_x")
        if not parity_passed:
            promo_reasons.append("numerical parity not verified")
        if ratio < 1.0:
            promo_reasons.append(f"candidate regressed vs baseline ({ratio:.3f}x < 1.00x)")
        elif ratio < req_speedup and not (launch_reduced and ratio >= MIN_LAUNCH_REDUCTION_SPEEDUP):
            promo_reasons.append(f"speedup {ratio:.3f}x below promotion bar {req_speedup:.2f}x")
        promotion = PromotionVerdict.FAIL if promo_reasons else PromotionVerdict.PASS

    if not silicon.physics_consistent:
        silicon_verdict = SiliconCeilingVerdict.FAIL
    elif silicon.code is GateCode.PASS:
        silicon_verdict = SiliconCeilingVerdict.CONVERGED
    elif promotion is PromotionVerdict.PASS:
        silicon_verdict = SiliconCeilingVerdict.EVOLVE_HEADROOM
        silicon_reasons.append(
            f"achieved {silicon.achieved_pct:.1f}% {silicon.metric} vs {silicon.required_pct:.0f}% "
            f"{silicon.tier} bar ({silicon.headroom_x:.2f}x above L*, {remaining_gap_us:.2f} us / "
            f"{remaining_recoverable_pct:.1f}% recoverable headroom for next evolution wave)"
        )
    else:
        silicon_verdict = SiliconCeilingVerdict.FAIL
        silicon_reasons.append(
            f"achieved {silicon.achieved_pct:.1f}% {silicon.metric} vs {silicon.required_pct:.0f}% "
            f"{silicon.tier} bar without verified promotion win"
        )
    return DecoupledSiliconVerdict(
        promotion_verdict=promotion,
        silicon_verdict=silicon_verdict,
        silicon=silicon,
        speedup_x=None if speedup_x is None else float(speedup_x),
        remaining_gap_us=remaining_gap_us,
        remaining_recoverable_pct=remaining_recoverable_pct,
        promotion_reasons=tuple(promo_reasons),
        silicon_reasons=tuple(silicon_reasons),
    )


def _require_nonempty_str(mapping: Mapping[str, object], key: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"expected nonempty string for {key}")
    return val.strip()


@dataclass(frozen=True, slots=True)
class _UniversalTiming:
    baseline_us: float
    candidate_us: float
    speedup_x: float
    order_effect_pct: float | None
    launch_before: int | None
    launch_after: int | None
    fail_reasons: tuple[str, ...]
    uncollected_reasons: tuple[str, ...]


def _optional_nonneg_int(mapping: Mapping[str, object], keys: tuple[str, ...], label: str) -> int | None:
    found: list[int] = []
    for key in keys:
        if key in mapping and mapping[key] is not None:
            raw = mapping[key]
            if type(raw) is not int or raw < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
            found.append(raw)
    if not found:
        return None
    if len(set(found)) > 1:
        raise ValueError(f"conflicting values for {label}")
    return found[0]


def _optional_finite_alias(
    mapping: Mapping[str, object], keys: tuple[str, ...], label: str, *, allow_zero: bool = True,
) -> float | None:
    found: list[float] = []
    for key in keys:
        if key in mapping and mapping[key] is not None:
            found.append(_finite(mapping[key], label, allow_zero=allow_zero))
    if not found:
        return None
    if any(not math.isclose(val, found[0], rel_tol=1e-9, abs_tol=1e-12) for val in found[1:]):
        raise ValueError(f"conflicting values for {label}")
    return found[0]


def _extract_raw_timing_blocks(
    timing_obj: Mapping[str, object], receipt_doc: Mapping[str, object],
) -> Sequence[object] | None:
    has_pairs = "pairs" in timing_obj and timing_obj["pairs"] is not None
    has_blocks = "blocks" in timing_obj and timing_obj["blocks"] is not None
    if has_pairs and has_blocks:
        raise ValueError("specify either timing.pairs or timing.blocks, not both")
    raw_seq: object = (
        timing_obj["pairs"] if has_pairs else (timing_obj["blocks"] if has_blocks else None)
    )
    if raw_seq is not None:
        if not isinstance(raw_seq, Sequence) or isinstance(raw_seq, (str, bytes)):
            raise ValueError("timing.pairs/blocks must be a sequence of AB/BA observations")
        return raw_seq
    top_blocks = receipt_doc.get("block_timings")
    if top_blocks is None:
        return None
    if not isinstance(top_blocks, Sequence) or isinstance(top_blocks, (str, bytes)):
        raise ValueError("block_timings must be a sequence of AB/BA observations")
    if not top_blocks:
        return ()
    cold_flag = receipt_doc.get("cold_l2")
    primary_mode: str | None = "cold_l2" if cold_flag is True else None
    if primary_mode is None and isinstance(top_blocks[0], Mapping):
        first_mode = top_blocks[0].get("mode")
        if isinstance(first_mode, str) and first_mode.strip():
            primary_mode = first_mode.strip()
    if primary_mode is None:
        return top_blocks
    filtered = [
        row for row in top_blocks
        if not isinstance(row, Mapping) or row.get("mode", primary_mode) == primary_mode
    ]
    return filtered


def _parse_universal_timing(
    timing_obj: object, receipt_doc: Mapping[str, object],
) -> _UniversalTiming:
    if not isinstance(timing_obj, Mapping):
        raise ValueError("universal bench receipt requires a 'timing' object")
    order_effect: float | None = None
    if "order_effect_pct" in timing_obj and timing_obj["order_effect_pct"] is not None:
        order_effect = _finite(timing_obj["order_effect_pct"], "order_effect_pct", allow_zero=True)
    fail_reasons: list[str] = []
    uncollected_reasons: list[str] = []
    raw_blocks = _extract_raw_timing_blocks(timing_obj, receipt_doc)
    if raw_blocks is not None and len(raw_blocks) > 0:
        ab_ratios: list[float] = []
        ba_ratios: list[float] = []
        bases: list[float] = []
        cands: list[float] = []
        all_ratios: list[float] = []
        for row in raw_blocks:
            if not isinstance(row, Mapping):
                raise ValueError("each timing observation must be an object")
            order = row.get("order")
            if order not in ("AB", "BA"):
                raise ValueError("timing observation order must be 'AB' or 'BA'")
            b_us = _finite(row.get("baseline_us"), "pair.baseline_us")
            c_us = _finite(row.get("candidate_us"), "pair.candidate_us")
            r = b_us / c_us
            if not math.isfinite(r) or r <= 0:
                raise ValueError("unrepresentable timing pair speedup ratio")
            bases.append(b_us)
            cands.append(c_us)
            all_ratios.append(r)
            if order == "AB":
                ab_ratios.append(r)
            else:
                ba_ratios.append(r)
        baseline_us = statistics.median(bases)
        candidate_us = statistics.median(cands)
        speedup_x = baseline_us / candidate_us
        if not math.isfinite(speedup_x) or speedup_x <= 0:
            raise ValueError("unrepresentable timing speedup ratio")
        if timing_obj.get("baseline_us") is not None:
            rep_b = _finite(timing_obj["baseline_us"], "timing.baseline_us")
            if not math.isclose(rep_b, baseline_us, rel_tol=0.02, abs_tol=1e-6):
                fail_reasons.append(
                    f"timing.baseline_us ({rep_b:.3f} us) disagrees with raw AB/BA median ({baseline_us:.3f} us)"
                )
        if timing_obj.get("candidate_us") is not None:
            rep_c = _finite(timing_obj["candidate_us"], "timing.candidate_us")
            if not math.isclose(rep_c, candidate_us, rel_tol=0.02, abs_tol=1e-6):
                fail_reasons.append(
                    f"timing.candidate_us ({rep_c:.3f} us) disagrees with raw AB/BA median ({candidate_us:.3f} us)"
                )
        declared_blocks = receipt_doc.get("blocks")
        if type(declared_blocks) is int and len(bases) != declared_blocks:
            fail_reasons.append(
                f"declared blocks ({declared_blocks}) disagrees with raw observations ({len(bases)})"
            )
        if ab_ratios and ba_ratios:
            ab_med = statistics.median(ab_ratios)
            ba_med = statistics.median(ba_ratios)
            all_med = statistics.median(all_ratios)
            computed_oe = abs(ab_med - ba_med) / all_med * 100.0
            order_effect = computed_oe if order_effect is None else max(order_effect, computed_oe)
        if len(ab_ratios) != len(ba_ratios):
            fail_reasons.append(
                f"unbalanced AB/BA timing observations (AB={len(ab_ratios)}, BA={len(ba_ratios)})"
            )
        elif len(bases) < MIN_ABBA_BLOCKS:
            uncollected_reasons.append(
                f"raw balanced AB/BA timing requires >= {MIN_ABBA_BLOCKS} observations (got {len(bases)})"
            )
    else:
        baseline_us = _finite(timing_obj.get("baseline_us"), "timing.baseline_us")
        candidate_us = _finite(timing_obj.get("candidate_us"), "timing.candidate_us")
        speedup_x = baseline_us / candidate_us
        if not math.isfinite(speedup_x) or speedup_x <= 0:
            raise ValueError("unrepresentable timing speedup ratio")
        uncollected_reasons.append(
            f"raw balanced AB/BA timing blocks (>= {MIN_ABBA_BLOCKS} observations) uncollected"
        )
    lb_raw = timing_obj.get("launch_count_before")
    la_raw = timing_obj.get("launch_count_after")
    if (lb_raw is None) != (la_raw is None):
        raise ValueError("launch_count_before and launch_count_after must be provided together")
    launch_before: int | None = None
    launch_after: int | None = None
    if lb_raw is not None and la_raw is not None:
        if type(lb_raw) is not int or type(la_raw) is not int or lb_raw < 1 or la_raw < 1:
            raise ValueError("launch counts must be positive integers")
        launch_before, launch_after = lb_raw, la_raw
    return _UniversalTiming(
        baseline_us=baseline_us,
        candidate_us=candidate_us,
        speedup_x=speedup_x,
        order_effect_pct=order_effect,
        launch_before=launch_before,
        launch_after=launch_after,
        fail_reasons=tuple(fail_reasons),
        uncollected_reasons=tuple(uncollected_reasons),
    )


def _parse_universal_parity(
    parity_raw: object,
    *,
    max_rel_l2: float,
    min_cosine: float,
    max_abs_tol: float | None,
) -> tuple[Verdict, tuple[str, ...], tuple[str, ...]]:
    if parity_raw is None:
        return Verdict.UNCOLLECTED, (), ("numerical parity evidence uncollected",)
    if not isinstance(parity_raw, Mapping):
        raise ValueError("parity must be a JSON object")
    fail_reasons: list[str] = []
    uncollected_reasons: list[str] = []
    if "passed" in parity_raw and parity_raw["passed"] is not None:
        if type(parity_raw["passed"]) is not bool:
            raise ValueError("parity.passed must be a boolean")
        if parity_raw["passed"] is False:
            fail_reasons.append("numerical parity check failed")
    nonfinite = _optional_nonneg_int(parity_raw, ("nonfinite_count", "nonfinite"), "parity.nonfinite_count")
    if nonfinite is None:
        uncollected_reasons.append("parity nonfinite_count uncollected")
    elif nonfinite > 0:
        fail_reasons.append(f"numerical parity detected {nonfinite} nonfinite value(s)")
    base_nonfinite = _optional_nonneg_int(
        parity_raw, ("baseline_nonfinite_count", "baseline_nonfinite"), "parity.baseline_nonfinite_count",
    )
    if base_nonfinite is not None and base_nonfinite > 0:
        fail_reasons.append(f"baseline output contains {base_nonfinite} nonfinite value(s)")
    checked_outputs = _optional_nonneg_int(parity_raw, ("checked_outputs",), "parity.checked_outputs")
    if checked_outputs is not None and checked_outputs < 1:
        fail_reasons.append("numerical parity checked zero output tensors (checked_outputs < 1)")

    rel_l2 = _optional_finite_alias(parity_raw, ("relative_l2", "rel_l2"), "parity.relative_l2")
    if rel_l2 is None:
        uncollected_reasons.append("parity relative_l2 measurement uncollected")
    else:
        receipt_rel_tol = _optional_finite_alias(
            parity_raw, ("relative_l2_tolerance", "rel_l2_tol"), "parity.relative_l2_tolerance",
        )
        eff_rel_tol = min(max_rel_l2, receipt_rel_tol) if receipt_rel_tol is not None else max_rel_l2
        if rel_l2 > eff_rel_tol:
            fail_reasons.append(f"relative_l2 {rel_l2:.6g} exceeds tolerance {eff_rel_tol:.6g}")

    max_abs = _optional_finite_alias(parity_raw, ("max_abs",), "parity.max_abs")
    if max_abs is None:
        uncollected_reasons.append("parity max_abs measurement uncollected")
    else:
        receipt_abs_tol = _optional_finite_alias(
            parity_raw, ("max_abs_tolerance", "max_abs_tol"), "parity.max_abs_tolerance",
        )
        eff_abs_tol: float | None = max_abs_tol
        if receipt_abs_tol is not None:
            eff_abs_tol = receipt_abs_tol if eff_abs_tol is None else min(eff_abs_tol, receipt_abs_tol)
        if eff_abs_tol is not None and max_abs > eff_abs_tol:
            fail_reasons.append(f"max_abs {max_abs:.6g} exceeds tolerance {eff_abs_tol:.6g}")

    cosine_raw = parity_raw.get("cosine")
    if cosine_raw is None:
        uncollected_reasons.append("parity cosine measurement uncollected")
    else:
        if isinstance(cosine_raw, bool) or not isinstance(cosine_raw, (int, float)) or not math.isfinite(cosine_raw):
            raise ValueError("invalid finite parity.cosine")
        cosine = float(cosine_raw)
        if not -1.0 <= cosine <= 1.0:
            raise ValueError("parity.cosine must lie in [-1.0, 1.0]")
        receipt_cos_raw = parity_raw.get("cosine_tolerance", parity_raw.get("cosine_tol"))
        eff_cos_tol = min_cosine
        if receipt_cos_raw is not None:
            if (isinstance(receipt_cos_raw, bool) or not isinstance(receipt_cos_raw, (int, float))
                    or not math.isfinite(receipt_cos_raw) or not -1.0 <= receipt_cos_raw <= 1.0):
                raise ValueError("parity cosine tolerance must lie in [-1.0, 1.0]")
            eff_cos_tol = max(min_cosine, float(receipt_cos_raw))
        if cosine < eff_cos_tol:
            fail_reasons.append(f"cosine {cosine:.8f} below tolerance {eff_cos_tol:.8f}")

    if fail_reasons:
        return Verdict.FAIL, tuple(fail_reasons), tuple(uncollected_reasons)
    if uncollected_reasons:
        return Verdict.UNCOLLECTED, (), tuple(uncollected_reasons)
    return Verdict.PASS, (), ()


def _parse_universal_graph_replay(
    replay_raw: object,
    receipt_doc: Mapping[str, object],
    *,
    max_graph_abs: float,
    max_rel_l2: float,
    min_cosine: float,
    require_graph_replay: bool,
    timing_device_savings_us: float | None = None,
) -> tuple[Verdict, tuple[str, ...], tuple[str, ...]]:
    if replay_raw is None:
        uncollected = ("graph_replay evidence uncollected",) if require_graph_replay else ()
        return Verdict.UNCOLLECTED, (), uncollected
    if not isinstance(replay_raw, Mapping):
        raise ValueError("graph_replay must be a JSON object")
    fail_reasons: list[str] = []
    uncollected_reasons: list[str] = []
    for flag_key, msg in (
        ("passed", "graph replay verification failed"),
        ("deterministic", "graph replay determinism check failed"),
    ):
        if flag_key in replay_raw and replay_raw[flag_key] is not None:
            if type(replay_raw[flag_key]) is not bool:
                raise ValueError(f"graph_replay.{flag_key} must be a boolean")
            if replay_raw[flag_key] is False:
                fail_reasons.append(msg)
    nonfinite = _optional_nonneg_int(replay_raw, ("nonfinite", "nonfinite_count"), "graph_replay.nonfinite")
    if nonfinite is not None and nonfinite > 0:
        fail_reasons.append(f"graph replay detected {nonfinite} nonfinite value(s)")
    replays = _optional_nonneg_int(replay_raw, ("replays", "replay_count", "checks"), "graph_replay.replays")
    if replays is None:
        replays = _optional_nonneg_int(receipt_doc, ("graph_replay_checks",), "graph_replay_checks")
    if replays is not None and replays < 2:
        fail_reasons.append(f"graph replay requires >= 2 replays (got {replays})")

    evg_abs = _optional_finite_alias(replay_raw, ("eager_vs_graph_max_abs",), "graph_replay.eager_vs_graph_max_abs")
    evg_rel = _optional_finite_alias(
        replay_raw, ("eager_vs_graph_rel_l2", "eager_vs_graph_relative_l2"), "graph_replay.eager_vs_graph_rel_l2",
    )
    if evg_abs is None and evg_rel is None:
        uncollected_reasons.append("graph_replay eager_vs_graph_max_abs/eager_vs_graph_rel_l2 uncollected")
    if evg_abs is not None:
        rec_abs_tol = _optional_finite_alias(
            replay_raw, ("max_abs_tolerance", "max_abs_tol"), "graph_replay.max_abs_tolerance",
        )
        eff_abs_tol = min(max_graph_abs, rec_abs_tol) if rec_abs_tol is not None else max_graph_abs
        if evg_abs > eff_abs_tol:
            fail_reasons.append(
                f"graph_replay eager_vs_graph_max_abs {evg_abs:.6g} exceeds tolerance {eff_abs_tol:.6g}"
            )
    if evg_rel is not None:
        rec_rel_tol = _optional_finite_alias(
            replay_raw, ("relative_l2_tolerance", "rel_l2_tol"), "graph_replay.relative_l2_tolerance",
        )
        eff_rel_tol = min(max_rel_l2, rec_rel_tol) if rec_rel_tol is not None else max_rel_l2
        if evg_rel > eff_rel_tol:
            fail_reasons.append(
                f"graph_replay eager_vs_graph_rel_l2 {evg_rel:.6g} exceeds tolerance {eff_rel_tol:.6g}"
            )
    evg_cos_raw = replay_raw.get("eager_vs_graph_cosine")
    if evg_cos_raw is not None:
        if (isinstance(evg_cos_raw, bool) or not isinstance(evg_cos_raw, (int, float))
                or not math.isfinite(evg_cos_raw) or not -1.0 <= evg_cos_raw <= 1.0):
            raise ValueError("graph_replay.eager_vs_graph_cosine must lie in [-1.0, 1.0]")
        if float(evg_cos_raw) < min_cosine:
            fail_reasons.append(
                f"graph_replay eager_vs_graph_cosine {float(evg_cos_raw):.8f} below tolerance {min_cosine:.8f}"
            )

    # Optional ACLGraph integration coverage / bucket / host-gap regression checks.
    base_cov_raw = replay_raw.get("baseline_captured_ratio")
    cand_cov_raw = replay_raw.get("candidate_captured_ratio")
    if (base_cov_raw is None) != (cand_cov_raw is None):
        raise ValueError(
            "graph_replay baseline_captured_ratio and candidate_captured_ratio must be supplied together"
        )
    if base_cov_raw is not None and cand_cov_raw is not None:
        for cov_name, cov_val in (
            ("baseline_captured_ratio", base_cov_raw),
            ("candidate_captured_ratio", cand_cov_raw),
        ):
            if (isinstance(cov_val, bool) or not isinstance(cov_val, (int, float))
                    or not math.isfinite(cov_val) or not 0.0 <= float(cov_val) <= 1.0):
                raise ValueError(f"graph_replay.{cov_name} must lie in [0.0, 1.0]")
        base_cov = float(base_cov_raw)
        cand_cov = float(cand_cov_raw)
        if cand_cov < base_cov - 1e-6:
            fail_reasons.append(
                f"ACLGraph capture coverage regressed ({cand_cov:.1%} < baseline {base_cov:.1%})"
            )

    base_bkt_raw = replay_raw.get("baseline_captured_buckets")
    cand_bkt_raw = replay_raw.get("candidate_captured_buckets")
    if (base_bkt_raw is None) != (cand_bkt_raw is None):
        raise ValueError(
            "graph_replay baseline_captured_buckets and candidate_captured_buckets must be supplied together"
        )
    if base_bkt_raw is not None and cand_bkt_raw is not None:
        parsed_buckets: list[set[int]] = []
        for bkt_name, bkt_val in (
            ("baseline_captured_buckets", base_bkt_raw),
            ("candidate_captured_buckets", cand_bkt_raw),
        ):
            if not isinstance(bkt_val, Sequence) or isinstance(bkt_val, (str, bytes)):
                raise ValueError(f"graph_replay.{bkt_name} must be a sequence of positive integers")
            bkt_set: set[int] = set()
            for item in bkt_val:
                if type(item) is not int or item <= 0:
                    raise ValueError(f"graph_replay.{bkt_name} entries must be positive integers")
                bkt_set.add(item)
            parsed_buckets.append(bkt_set)
        dropped_buckets = sorted(parsed_buckets[0] - parsed_buckets[1])
        if dropped_buckets:
            fail_reasons.append(
                f"ACLGraph dropped captured bucket(s) {dropped_buckets}"
            )

    base_gap_raw = replay_raw.get("baseline_host_gap_us")
    cand_gap_raw = replay_raw.get("candidate_host_gap_us")
    if (base_gap_raw is None) != (cand_gap_raw is None):
        raise ValueError(
            "graph_replay baseline_host_gap_us and candidate_host_gap_us must be supplied together"
        )
    if base_gap_raw is not None and cand_gap_raw is not None:
        base_gap = _finite(base_gap_raw, "graph_replay.baseline_host_gap_us", allow_zero=True)
        cand_gap = _finite(cand_gap_raw, "graph_replay.candidate_host_gap_us", allow_zero=True)
        host_gap_delta = cand_gap - base_gap
        dev_sav_raw = replay_raw.get("device_savings_us")
        base_dev_raw = replay_raw.get("baseline_device_us")
        cand_dev_raw = replay_raw.get("candidate_device_us")
        if (base_dev_raw is None) != (cand_dev_raw is None):
            raise ValueError(
                "graph_replay baseline_device_us and candidate_device_us must be supplied together"
            )
        if dev_sav_raw is not None:
            if isinstance(dev_sav_raw, bool) or not isinstance(dev_sav_raw, (int, float)) or not math.isfinite(dev_sav_raw):
                raise ValueError("graph_replay.device_savings_us must be a finite number")
            eff_savings_us = float(dev_sav_raw)
        elif base_dev_raw is not None and cand_dev_raw is not None:
            eff_savings_us = (
                _finite(base_dev_raw, "graph_replay.baseline_device_us", allow_zero=True)
                - _finite(cand_dev_raw, "graph_replay.candidate_device_us", allow_zero=True)
            )
        elif timing_device_savings_us is not None:
            eff_savings_us = timing_device_savings_us
        else:
            eff_savings_us = 0.0
        if host_gap_delta > max(0.0, eff_savings_us):
            fail_reasons.append(
                f"ACLGraph host-side dispatch gap expanded (+{host_gap_delta:.2f} us) "
                f"past device savings ({eff_savings_us:.2f} us)"
            )

    if fail_reasons:
        return Verdict.FAIL, tuple(fail_reasons), tuple(uncollected_reasons)
    if uncollected_reasons:
        return Verdict.UNCOLLECTED, (), tuple(uncollected_reasons)
    return Verdict.PASS, (), ()


def _parse_universal_overlap(
    overlap_obj: object, *, min_overlap: float, default_fused: bool,
    l_star_us: float = 0.0, compulsory_hbm_bytes: int | None = None,
) -> AntiSerialOverlapGate:
    if not isinstance(overlap_obj, Mapping):
        raise ValueError("overlap field must be an object")
    raw_stages = overlap_obj.get("stage_timings_us")
    if not isinstance(raw_stages, Sequence) or isinstance(raw_stages, (str, bytes)) or not raw_stages:
        raise ValueError("overlap.stage_timings_us requires a nonempty list")
    stages: list[StageTiming] = []
    for item in raw_stages:
        if not isinstance(item, Mapping):
            raise ValueError("each overlap stage must be an object")
        s_name = _require_nonempty_str(item, "name")
        s_us = _finite(item.get("stage_us"), "stage_us")
        intervals: tuple[tuple[float, float], ...] = ()
        if item.get("intervals_us") is not None:
            raw_iv = item["intervals_us"]
            if not isinstance(raw_iv, Sequence) or isinstance(raw_iv, (str, bytes)):
                raise ValueError("intervals_us must be a sequence of [start, end] pairs")
            parsed_iv: list[tuple[float, float]] = []
            for span in raw_iv:
                if not isinstance(span, Sequence) or isinstance(span, (str, bytes)) or len(span) != 2:
                    raise ValueError("each interval must be a [start, end] pair")
                parsed_iv.append((_finite(span[0], "interval.start", allow_zero=True), _finite(span[1], "interval.end")))
            intervals = tuple(parsed_iv)
        res_group = item.get("resource_group", "")
        if not isinstance(res_group, str):
            raise ValueError("stage resource_group must be a string")
        stages.append(StageTiming(s_name, s_us, intervals, res_group))
    barriers = overlap_obj.get("global_barrier_count")
    if type(barriers) is not int or barriers < 0:
        raise ValueError("overlap.global_barrier_count must be a nonnegative integer")
    total_us = _finite(overlap_obj.get("total_measured_us"), "overlap.total_measured_us")
    fused_val = overlap_obj.get("fused", default_fused)
    if type(fused_val) is not bool:
        raise ValueError("overlap.fused must be a boolean")
    eff_l_star = l_star_us
    if overlap_obj.get("l_star_us") is not None:
        eff_l_star = max(eff_l_star, _finite(overlap_obj["l_star_us"], "overlap.l_star_us", allow_zero=True))
    launch_floor = (
        _finite(overlap_obj["launch_floor_us"], "overlap.launch_floor_us", allow_zero=True)
        if overlap_obj.get("launch_floor_us") is not None else 0.0
    )
    split_k_spec: SplitKReductionSpec | None = None
    raw_spec = overlap_obj.get("split_k_spec", overlap_obj.get("split_k_cut"))
    if raw_spec is not None:
        if not isinstance(raw_spec, Mapping):
            raise ValueError("overlap.split_k_spec must be an object")
        hb_s = raw_spec.get("handoff_bytes")
        sb_s = raw_spec.get("stage_hbm_bytes")
        if type(hb_s) is not int or type(sb_s) is not int:
            raise ValueError("split_k_spec handoff_bytes and stage_hbm_bytes must be integers")
        reason_s = raw_spec.get("reason", "")
        if not isinstance(reason_s, str):
            raise ValueError("split_k_spec.reason must be a string")
        split_k_spec = SplitKReductionSpec(
            partial_stage=_require_nonempty_str(raw_spec, "partial_stage"),
            reduce_stage=_require_nonempty_str(raw_spec, "reduce_stage"),
            handoff_bytes=hb_s,
            stage_hbm_bytes=sb_s,
            reason=reason_s,
        )
    split_k = overlap_obj.get("split_k_reduction", False)
    if type(split_k) is not bool:
        raise ValueError("overlap.split_k_reduction must be a boolean")
    handoff_b = overlap_obj.get("handoff_bytes", 0)
    stage_b = overlap_obj.get("stage_hbm_bytes", 0)
    if type(handoff_b) is not int or type(stage_b) is not int:
        raise ValueError("overlap handoff_bytes and stage_hbm_bytes must be integers")
    partial_stage = overlap_obj.get("split_k_partial_stage", overlap_obj.get("partial_stage", ""))
    reduce_stage = overlap_obj.get("split_k_reduce_stage", overlap_obj.get("reduce_stage", ""))
    if not isinstance(partial_stage, str) or not isinstance(reduce_stage, str):
        raise ValueError("split_k partial_stage and reduce_stage must be strings")
    return evaluate_overlap(
        stages, barriers, total_us, min_overlap=min_overlap, fused=fused_val,
        l_star_us=eff_l_star, launch_floor_us=launch_floor,
        split_k_reduction=split_k, handoff_bytes=handoff_b, stage_hbm_bytes=stage_b,
        split_k_partial_stage=partial_stage, split_k_reduce_stage=reduce_stage,
        split_k_spec=split_k_spec, compulsory_hbm_bytes=compulsory_hbm_bytes,
    )


def _parse_universal_sublayer(
    sublayer_obj: object, *, compulsory_hbm_bytes: int | None = None,
) -> SublayerDispatchGate:
    if not isinstance(sublayer_obj, Mapping):
        raise ValueError("sublayer field must be an object")
    raw_kind = _require_nonempty_str(sublayer_obj, "sublayer_kind")
    if raw_kind == "token_parallel":
        kind: SublayerKind = "token_parallel"
    elif raw_kind == "sequence_mixing":
        kind = "sequence_mixing"
    else:
        raise ValueError(f"unsupported sublayer_kind: {raw_kind!r}")
    raw_dispatches = sublayer_obj.get("dispatches")
    if not isinstance(raw_dispatches, Sequence) or isinstance(raw_dispatches, (str, bytes)) or not raw_dispatches:
        raise ValueError("sublayer.dispatches requires a nonempty list")
    dispatches: list[BlockKernelDispatch] = []
    for item in raw_dispatches:
        if not isinstance(item, Mapping):
            raise ValueError("each sublayer dispatch must be an object")
        cf = item.get("comm_fused", False)
        if type(cf) is not bool:
            raise ValueError("comm_fused must be a boolean")
        dispatches.append(BlockKernelDispatch(_require_nonempty_str(item, "name"), DispatchRole(_require_nonempty_str(item, "role")), cf))
    cuts: list[KernelCutSpec] = []
    raw_cuts = sublayer_obj.get("cuts")
    if raw_cuts is not None:
        if not isinstance(raw_cuts, Sequence) or isinstance(raw_cuts, (str, bytes)):
            raise ValueError("sublayer.cuts must be a sequence")
        for item in raw_cuts:
            if not isinstance(item, Mapping):
                raise ValueError("each sublayer cut must be an object")
            raw_just = _require_nonempty_str(item, "justification")
            if raw_just not in CUT_JUSTIFICATIONS:
                raise ValueError(f"unsupported cut justification: {raw_just!r}")
            just: CutJustification
            if raw_just == "axis_flip":
                just = "axis_flip"
            elif raw_just == "global_barrier":
                just = "global_barrier"
            elif raw_just == "inter_device_collective":
                just = "inter_device_collective"
            else:
                just = "split_k_reduction"
            hb = item.get("handoff_bytes", 0)
            sb = item.get("stage_hbm_bytes", 0)
            if type(hb) is not int or type(sb) is not int:
                raise ValueError("cut handoff_bytes and stage_hbm_bytes must be integers")
            reason_val = item.get("reason", "")
            probe_val = item.get("hardware_probe_evidence", "")
            if not isinstance(reason_val, str) or not isinstance(probe_val, str):
                raise ValueError("cut reason and hardware_probe_evidence must be strings")
            coll_raw = item.get("collective_category")
            coll_cat: CollectiveCutCategory | None = None
            if coll_raw is not None:
                if coll_raw == "non_matmul_sequence_collective":
                    coll_cat = "non_matmul_sequence_collective"
                elif coll_raw == "hardware_no_device_launch":
                    coll_cat = "hardware_no_device_launch"
                else:
                    raise ValueError(f"unsupported collective_category: {coll_raw!r}")
            cuts.append(KernelCutSpec(
                _require_nonempty_str(item, "upstream"), _require_nonempty_str(item, "downstream"),
                just, hb, sb, reason_val, coll_cat, probe_val,
            ))
    split_k = sublayer_obj.get("split_k_reduction", False)
    if type(split_k) is not bool:
        raise ValueError("sublayer.split_k_reduction must be a boolean")
    return evaluate_sublayer_dispatch(
        kind, dispatches, cuts, split_k_reduction=split_k, compulsory_hbm_bytes=compulsory_hbm_bytes,
    )


def evaluate_universal_bench(
    receipt_doc: Mapping[str, object],
    *,
    tier: SiliconTier = SiliconTier.DEEPSEEK_STRICT,
    min_overlap: float = MIN_OVERLAP,
    min_speedup: float = MIN_PROMOTION_SPEEDUP,
    max_order_effect_pct: float = MAX_ORDER_EFFECT_PCT,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    min_cosine: float = DEFAULT_MIN_COSINE,
    max_abs_tol: float | None = None,
    max_graph_abs: float = DEFAULT_MAX_GRAPH_ABS,
    require_graph_replay: bool = True,
    require_cold_l2: bool = False,
) -> UniversalKernelVerdict:
    """Evaluate a format-agnostic ``mindie-universal-bench/1`` receipt across any backend.

    Separates exploratory scoring from verified promotion: granting
    ``PromotionVerdict.PASS`` requires execution identity, >= 4 balanced raw AB/BA
    observations, policy-recomputed numerical parity (never a bare producer boolean),
    verified eager-vs-graph replay evidence, cold-L2 confirmation when required/claimed,
    and physically consistent scorecard/sublayer/overlap evidence. Incomplete evidence
    returns ``PromotionVerdict.UNCOLLECTED``; violated thresholds or physical
    contradictions return ``PromotionVerdict.FAIL``.
    """
    if not isinstance(receipt_doc, Mapping):
        raise ValueError("receipt_doc must be a JSON object")
    if receipt_doc.get("schema") != UNIVERSAL_BENCH_SCHEMA:
        raise ValueError(f"unsupported universal bench schema; expected {UNIVERSAL_BENCH_SCHEMA!r}")
    req_speedup = _finite(min_speedup, "min_speedup")
    max_oe = _finite(max_order_effect_pct, "max_order_effect_pct", allow_zero=True)
    rel_tol_policy = _finite(max_rel_l2, "max_rel_l2", allow_zero=True)
    graph_abs_policy = _finite(max_graph_abs, "max_graph_abs", allow_zero=True)
    abs_tol_policy = (
        _finite(max_abs_tol, "max_abs_tol", allow_zero=True) if max_abs_tol is not None else None
    )
    if (isinstance(min_cosine, bool) or not isinstance(min_cosine, (int, float))
            or not math.isfinite(min_cosine) or not -1.0 <= min_cosine <= 1.0):
        raise ValueError("min_cosine must lie in [-1.0, 1.0]")
    if type(require_graph_replay) is not bool or type(require_cold_l2) is not bool:
        raise ValueError("require_graph_replay and require_cold_l2 must be booleans")
    if req_speedup < 1.0:
        raise ValueError("min_speedup must be >= 1.0")
    kernel_name = _require_nonempty_str(receipt_doc, "kernel_name")
    raw_region = receipt_doc.get("region")
    region = raw_region.strip() if isinstance(raw_region, str) and raw_region.strip() else kernel_name
    backend = KernelBackend(_require_nonempty_str(receipt_doc, "backend"))
    raw_scope = receipt_doc.get("scope", KernelScope.MEGAKERNEL.value)
    scope = KernelScope(raw_scope) if isinstance(raw_scope, str) else KernelScope(str(raw_scope))
    has_comm = receipt_doc.get("has_comm", False)
    if type(has_comm) is not bool:
        raise ValueError("has_comm must be a boolean")

    fail_reasons: list[str] = []
    uncollected_reasons: list[str] = []
    silicon_reasons: list[str] = []

    # Execution identity: require at least one validated artifact/source/kernel identity.
    has_identity = False
    for sha_key in ("artifact_sha256", "source_sha256"):
        sha_val = receipt_doc.get(sha_key)
        if sha_val is not None:
            if not isinstance(sha_val, str):
                raise ValueError(f"{sha_key} must be a lowercase SHA-256 string")
            require_sha256(sha_val)
            has_identity = True
    kern_id = receipt_doc.get("kernel_identity")
    if kern_id is not None:
        if not isinstance(kern_id, str) or not kern_id.strip():
            raise ValueError("kernel_identity must be a nonempty string")
        has_identity = True
    if not has_identity:
        uncollected_reasons.append(
            "execution identity (artifact_sha256, source_sha256, or kernel_identity) uncollected"
        )

    timing = _parse_universal_timing(receipt_doc.get("timing"), receipt_doc)
    baseline_us = timing.baseline_us
    candidate_us = timing.candidate_us
    speedup_x = timing.speedup_x
    order_effect_pct = timing.order_effect_pct
    launch_before = timing.launch_before
    launch_after = timing.launch_after
    fail_reasons.extend(timing.fail_reasons)
    uncollected_reasons.extend(timing.uncollected_reasons)
    launch_reduced = (
        launch_before is not None and launch_after is not None and launch_after < launch_before
    )

    if speedup_x < 1.0:
        fail_reasons.append(f"candidate regressed vs baseline ({speedup_x:.3f}x < 1.00x)")
    elif speedup_x < req_speedup and not (launch_reduced and speedup_x >= MIN_LAUNCH_REDUCTION_SPEEDUP):
        fail_reasons.append(
            f"speedup {speedup_x:.3f}x below promotion bar {req_speedup:.2f}x without launch+wall reduction"
        )
    if order_effect_pct is not None and order_effect_pct > max_oe:
        fail_reasons.append(f"AB/BA order effect {order_effect_pct:.2f}% exceeds {max_oe:.2f}% ceiling")

    poison_flag = receipt_doc.get("poison_check_passed")
    if poison_flag is not None and type(poison_flag) is not bool:
        raise ValueError("poison_check_passed must be a boolean")
    if poison_flag is False:
        fail_reasons.append("output NaN/sentinel poison check failed")

    # Cold-L2 coverage confirmation when required or claimed by the receipt.
    cold_l2_flag = receipt_doc.get("cold_l2")
    if cold_l2_flag is not None and type(cold_l2_flag) is not bool:
        raise ValueError("cold_l2 must be a boolean")
    timing_map = receipt_doc.get("timing")
    achieved_cold_l2 = receipt_doc.get("achieved_cold_l2")
    if achieved_cold_l2 is None and isinstance(timing_map, Mapping):
        achieved_cold_l2 = timing_map.get("achieved_cold_l2")
    if achieved_cold_l2 is not None and type(achieved_cold_l2) is not bool:
        raise ValueError("achieved_cold_l2 must be a boolean")
    if require_cold_l2:
        if cold_l2_flag is False or achieved_cold_l2 is False:
            fail_reasons.append("cold-L2 coverage required but not achieved")
        elif achieved_cold_l2 is None:
            uncollected_reasons.append("cold-L2 coverage evidence (achieved_cold_l2) uncollected")
    elif cold_l2_flag is True:
        if achieved_cold_l2 is False:
            fail_reasons.append("cold-L2 requested but achieved_cold_l2 is False")
        elif achieved_cold_l2 is None:
            uncollected_reasons.append("receipt claims cold_l2=True without achieved_cold_l2 verification")

    # Numerical parity: recompute from measured metrics against policy-owned thresholds.
    parity_verdict, parity_fails, parity_uncollected = _parse_universal_parity(
        receipt_doc.get("parity"),
        max_rel_l2=rel_tol_policy,
        min_cosine=float(min_cosine),
        max_abs_tol=abs_tol_policy,
    )
    fail_reasons.extend(parity_fails)
    uncollected_reasons.extend(parity_uncollected)

    # Graph replay evidence: require verified eager-vs-graph numeric comparison, never a bare boolean.
    graph_replay_verdict, replay_fails, replay_uncollected = _parse_universal_graph_replay(
        receipt_doc.get("graph_replay"),
        receipt_doc,
        max_graph_abs=graph_abs_policy,
        max_rel_l2=rel_tol_policy,
        min_cosine=float(min_cosine),
        require_graph_replay=require_graph_replay,
        timing_device_savings_us=baseline_us - candidate_us,
    )
    fail_reasons.extend(replay_fails)
    uncollected_reasons.extend(replay_uncollected)

    # Optional 2D (context x batch) linearity check (accepts point list or LinearitySweepSummary mapping).
    linearity_gate: LinearityEnvelopeGate | None = None
    linearity_raw = receipt_doc.get("linearity")
    if linearity_raw is not None:
        if isinstance(linearity_raw, Mapping):
            if "points" not in linearity_raw:
                raise ValueError("linearity mapping must contain 'points'")
            linearity_seq = linearity_raw["points"]
        else:
            linearity_seq = linearity_raw
        if not isinstance(linearity_seq, Sequence) or isinstance(linearity_seq, (str, bytes)):
            raise ValueError("linearity must be a sequence of (context, batch) measurements")
        pts: list[LinearityPoint] = []
        for pt_raw in linearity_seq:
            if not isinstance(pt_raw, Mapping):
                raise ValueError("each linearity point must be an object")
            ctx_v, bs_v = pt_raw.get("context"), pt_raw.get("batch")
            if type(ctx_v) is not int or type(bs_v) is not int:
                raise ValueError("linearity point requires integer context and batch")
            fb_v = pt_raw.get("fell_back", False)
            if type(fb_v) is not bool:
                raise ValueError("linearity fell_back must be a boolean")
            var_v = pt_raw.get("variant", "")
            if not isinstance(var_v, str):
                raise ValueError("linearity variant must be a string")
            raw_base = pt_raw.get("baseline_us")
            base_v = None if raw_base is None else _finite(raw_base, "linearity.baseline_us")
            bm_v = pt_raw.get("baseline_measured", base_v is not None)
            if type(bm_v) is not bool:
                raise ValueError("linearity baseline_measured must be a boolean")
            floor_v = _optional_finite_alias(pt_raw, ("floor_us", "physical_floor_us"), "linearity.floor_us", allow_zero=False)
            if floor_v is None:
                raise ValueError("linearity point requires floor_us")
            pts.append(LinearityPoint(
                ctx_v, bs_v, _finite(pt_raw.get("measured_us"), "linearity.measured_us"),
                base_v, floor_v, fb_v, var_v, bm_v,
            ))
        linearity_gate = evaluate_linearity(pts)
        if linearity_gate.code is not GateCode.PASS:
            fail_reasons.append(f"2D linearity failed: {linearity_gate.reason}")

    # Extract scorecard physical coordinates upfront so sublayer, overlap, and promotion share them.
    raw_card = receipt_doc.get("scorecard")
    card_hbm_bytes: int | None = None
    card_l_star: float = 0.0
    if raw_card is not None:
        if not isinstance(raw_card, Mapping):
            raise ValueError("scorecard must be a JSON object")
        raw_hbm = raw_card.get("compulsory_hbm_bytes")
        if not isinstance(raw_hbm, bool) and isinstance(raw_hbm, (int, float)) and math.isfinite(raw_hbm) and raw_hbm > 0:
            card_hbm_bytes = int(raw_hbm)
        raw_lstar = raw_card.get("l_star_us")
        if not isinstance(raw_lstar, bool) and isinstance(raw_lstar, (int, float)) and math.isfinite(raw_lstar) and raw_lstar > 0:
            card_l_star = float(raw_lstar)

    # Optional sublayer dispatch budget check (structural failure blocks BOTH promotion and silicon).
    sublayer_gate: SublayerDispatchGate | None = None
    if receipt_doc.get("sublayer") is not None:
        sublayer_gate = _parse_universal_sublayer(
            receipt_doc["sublayer"], compulsory_hbm_bytes=card_hbm_bytes,
        )
        if sublayer_gate.code is not GateCode.PASS:
            msg = f"{sublayer_gate.code.value}: {sublayer_gate.reason}"
            fail_reasons.append(msg)
            silicon_reasons.append(msg)

    # Optional stage overlap / anti-serial check.
    overlap_gate: AntiSerialOverlapGate | None = None
    if receipt_doc.get("overlap") is not None:
        overlap_gate = _parse_universal_overlap(
            receipt_doc["overlap"],
            min_overlap=min_overlap,
            default_fused=scope is KernelScope.MEGAKERNEL,
            l_star_us=card_l_star,
            compulsory_hbm_bytes=card_hbm_bytes,
        )
        if overlap_gate.code is not GateCode.PASS:
            msg = (
                f"{overlap_gate.code.value}: overlap={overlap_gate.overlap_ratio:.2%} "
                f"(required>={overlap_gate.required_overlap:.2%}, barriers={overlap_gate.global_barrier_count}, "
                f"exposed={overlap_gate.exposed_non_dominant_share:.2%})"
            )
            fail_reasons.append(msg)
            silicon_reasons.append(msg)

    # Evaluate scorecard BEFORE finalizing promotion so physical contradictions always fail promotion.
    silicon_gate: SiliconEfficiencyGate | None = None
    headroom_x: float | None = None
    remaining_gap_us: float | None = None
    remaining_recoverable_pct: float | None = None
    physical_contradiction = False
    effective_has_comm = has_comm or (sublayer_gate is not None and sublayer_gate.has_comm_fused)
    if raw_card is not None:
        silicon_gate = evaluate_silicon(raw_card, tier=tier, scope=scope, has_comm=effective_has_comm)
        l_star_us = silicon_gate.measured_us / silicon_gate.headroom_x
        headroom_x = silicon_gate.headroom_x
        remaining_gap_us = max(0.0, silicon_gate.measured_us - l_star_us)
        remaining_recoverable_pct = max(0.0, remaining_gap_us / silicon_gate.measured_us * 100.0)
        if not silicon_gate.physics_consistent:
            physical_contradiction = True
            msg = "scorecard violates physical L*/MFU consistency"
            fail_reasons.append(msg)
            silicon_reasons.append(msg)
        if not math.isclose(silicon_gate.measured_us, candidate_us, rel_tol=0.02, abs_tol=1e-6):
            physical_contradiction = True
            msg = (
                f"scorecard measured_us ({silicon_gate.measured_us:.3f} us) inconsistent with "
                f"AB/BA candidate median ({candidate_us:.3f} us)"
            )
            fail_reasons.append(msg)
            silicon_reasons.append(msg)
        if overlap_gate is not None and overlap_gate.total_measured_us * 1.02 < l_star_us:
            physical_contradiction = True
            msg = (
                f"overlap total_measured_us ({overlap_gate.total_measured_us:.3f} us) "
                f"violates scorecard L* ({l_star_us:.3f} us)"
            )
            fail_reasons.append(msg)
            silicon_reasons.append(msg)

    # Determine Tier-A Promotion Verdict (FAIL dominates UNCOLLECTED; incomplete never promotes).
    if fail_reasons:
        promotion_verdict = PromotionVerdict.FAIL
        promo_reasons = [*fail_reasons, *uncollected_reasons]
    elif uncollected_reasons:
        promotion_verdict = PromotionVerdict.UNCOLLECTED
        promo_reasons = list(uncollected_reasons)
    else:
        promotion_verdict = PromotionVerdict.PASS
        promo_reasons = []

    # Determine Tier-B Silicon Ceiling Verdict (decoupled EVOLVE_HEADROOM for honest non-converged wins).
    if (
        physical_contradiction
        or (overlap_gate is not None and overlap_gate.code is not GateCode.PASS)
        or (sublayer_gate is not None and sublayer_gate.code is not GateCode.PASS)
    ):
        silicon_verdict = SiliconCeilingVerdict.FAIL
        if silicon_gate is not None and silicon_gate.code is not GateCode.PASS and silicon_gate.physics_consistent:
            silicon_reasons.append(
                f"{GateCode.SILICON.value}: achieved {silicon_gate.achieved_pct:.1f}% {silicon_gate.metric} "
                f"vs {silicon_gate.required_pct:.0f}% {silicon_gate.tier} bar"
            )
    elif silicon_gate is None:
        silicon_verdict = SiliconCeilingVerdict.UNCOLLECTED
    elif silicon_gate.code is GateCode.PASS:
        silicon_verdict = SiliconCeilingVerdict.CONVERGED
    elif promotion_verdict is PromotionVerdict.PASS:
        silicon_verdict = SiliconCeilingVerdict.EVOLVE_HEADROOM
        silicon_reasons.append(
            f"achieved {silicon_gate.achieved_pct:.1f}% {silicon_gate.metric} vs "
            f"{silicon_gate.required_pct:.0f}% {silicon_gate.tier} bar "
            f"({silicon_gate.headroom_x:.2f}x above L*, {remaining_gap_us:.2f} us / "
            f"{remaining_recoverable_pct:.1f}% recoverable headroom for Wave k+1)"
        )
    else:
        silicon_verdict = SiliconCeilingVerdict.FAIL
        silicon_reasons.append(
            f"{GateCode.SILICON.value}: achieved {silicon_gate.achieved_pct:.1f}% {silicon_gate.metric} "
            f"vs {silicon_gate.required_pct:.0f}% {silicon_gate.tier} bar"
        )

    return UniversalKernelVerdict(
        schema=UNIVERSAL_BENCH_SCHEMA,
        kernel_name=kernel_name,
        region=region,
        backend=backend,
        et_exec_required=False,
        promotion_verdict=promotion_verdict,
        silicon_verdict=silicon_verdict,
        speedup_x=speedup_x,
        baseline_us=baseline_us,
        candidate_us=candidate_us,
        order_effect_pct=order_effect_pct,
        launch_count_before=launch_before,
        launch_count_after=launch_after,
        parity_verdict=parity_verdict,
        graph_replay_verdict=graph_replay_verdict,
        linearity=linearity_gate,
        overlap=overlap_gate,
        sublayer_dispatch=sublayer_gate,
        silicon=silicon_gate,
        headroom_x=headroom_x,
        remaining_gap_us=remaining_gap_us,
        remaining_recoverable_pct=remaining_recoverable_pct,
        promotion_reasons=tuple(promo_reasons),
        silicon_reasons=tuple(silicon_reasons),
    )
