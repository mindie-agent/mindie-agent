# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure analytical engines for ``mindie profiler op-pipe`` (BIU, CycleRing, Ablation, NPU-Rep).

[Role] Compute window-aligned BIU occupancy, strict 24B/32B CycleRing breakdowns,
  signed 5-PIPE ablation deltas, ``.npu-rep`` summaries, and PMU join coherence.
[Invariants] Missing lanes stay ``unobserved`` (never 0.0); ablation deltas are
  never clamped or summed as overlap; 24B/32B CycleRing formats stay disjoint;
  PMU joins reject ``globalTaskId``-only and conflicting IDs; stale reports fail closed.
[Timeouts & Locks] Pure in-memory analysis bounded by ``DEFAULT_MAX_BIU_ROWS`` and
  ``timeout_s`` when unpacking ``.npu-rep`` into an isolated temp dir; zero locks.
[Side-Effect Policy] Strictly read-only on user artifacts; temporary unpack dirs are
  cleaned automatically via ``tempfile.TemporaryDirectory``.
"""

from __future__ import annotations

import math
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.errors import CodecError
from mindie_agent.contracts.kernel import (
    CANONICAL_SKU_ALIASES,
    CANONICAL_SKU_PROFILES,
    BiuStart,
    Lane,
)
from mindie_agent.contracts.op_pipe import (
    AblationPipeDelta,
    BiuAnalysisResult,
    BiuPipeEntry,
    CycleAnalysisResult,
    CyclePhaseMetric,
    CycleTimer24BMeta,
    CycleTimer24BRecord,
    DispatchWindowRecord,
    MetricCompleteness,
    NpuRepAnalysisResult,
    NpuRepProvenance,
    OpPipeHint,
    OpPipeVerdict,
    PipeAblationAnalysisResult,
    PmuCoherenceReport,
    PmuCorrelationAssessment,
    PmuRecord,
    metric_from_number,
    metric_not_applicable,
    metric_unobserved,
)
from mindie_agent.profiler.analyze.accounting import Interval, union_length
from mindie_agent.profiler.analyze.cycle_ring import (
    CYCLE_RING_SCHEMA,
    SYSTEM_CYCLE_HZ,
    analyze_cycle_ring,
    decode_cycle_ring,
)
from mindie_agent.profiler.sources.errors import (
    ProfilerError,
    ProfilerSchemaError,
    ProfilerUsageError,
)
from mindie_agent.profiler.sources.op_pipe_sources import (
    DEFAULT_MAX_BIU_ROWS,
    DEFAULT_MAX_JSON_BYTES,
    DEFAULT_MAX_WIRE_BYTES,
    DEFAULT_UNPACK_TIMEOUT_S,
    MCR1_MAGIC,
    CycleFormatMismatchError,
    compute_file_sha256,
    decode_cycle_timer_24b_binary,
    decode_cycle_timer_24b_json,
    decode_cycle_timer_24b_meta,
    extract_hardware_product_and_sku,
    iter_biu_timeline_starts,
    provenance_sidecar_path,
    read_biu_db_table,
    read_bounded_bytes,
    read_npu_compute_provenance,
    read_npu_rep_unpacked_dir,
    unpack_npu_rep_archive,
)

ABLATION_PIPES: tuple[str, ...] = ("mte2", "cube", "fixpipe", "vec", "mte3")
NON_ABLATABLE_OBSERVED_PIPES: tuple[str, ...] = ("mte1",)
_ABLATION_ALIASES: Mapping[str, str] = {
    "baseline": "baseline",
    "mte2": "mte2",
    "drop_mte2": "mte2",
    "cube": "cube",
    "drop_cube": "cube",
    "fixpipe": "fixpipe",
    "drop_fixpipe": "fixpipe",
    "vec": "vec",
    "drop_vec": "vec",
    "mte3": "mte3",
    "drop_mte3": "mte3",
}
_DEFAULT_CYCLE_PHASES: tuple[str, ...] = ("head", "launch", "gmm_window", "tail")

MAX_BIU_CLOCK_SKEW_NS = 2.0
NS_PER_US_FLOAT = 1000.0
US_PER_SECOND_FLOAT = 1_000_000.0
MEDIAN_REL_TOL = 1e-3
MEDIAN_ABS_TOL = 1e-6
HIDDEN_OVERLAP_SHARE_THRESHOLD = 0.05
SIGNIFICANT_PIPE_SHARE_THRESHOLD = 0.15
SERIAL_EXPOSED_SUM_THRESHOLD = 0.90
FIXPIPE_EXPOSED_SHARE_THRESHOLD = 0.25
UNACCOUNTED_RESIDUAL_SHARE_THRESHOLD = 0.30
HIGH_UNACCOUNTED_SHARE_THRESHOLD = 0.50
HEADROOM_HIGH_SEVERITY_RATIO = 1.25
STRIDE_CONFLICT_RATIO_THRESHOLD = 1.25
LOW_BIU_UTILIZATION_THRESHOLD = 0.30
FIXP_BIU_HIGH_THRESHOLD = 0.45
MTE2_SATURATED_THRESHOLD = 0.60
CUBE_STARVED_THRESHOLD = 0.30
DEFAULT_WAIT_STALL_THRESHOLD = 0.25
HIGH_WAIT_STALL_THRESHOLD = 0.40
LANE_SKEW_WARN_RATIO = 1.30
LANE_SKEW_HIGH_RATIO = 1.50
PERCENT_MULTIPLIER = 100.0

_REQUIRED_PMU_CORRELATION_KEYS: tuple[str, ...] = (
    "worker",
    "capture_window",
    "device",
    "stream",
    "task_id",
    "order",
    "time_interval",
)
_SUPPORTED_BIU_CANN_VERSIONS: frozenset[str] = frozenset({"9.3.0"})


def _union_float_length(intervals: Sequence[tuple[float, float]]) -> float:
    ordered = sorted((left, right) for left, right in intervals if right > left)
    if not ordered:
        return 0.0
    total = 0.0
    cur_left, cur_right = ordered[0]
    for left, right in ordered[1:]:
        if left <= cur_right:
            if right > cur_right:
                cur_right = right
        else:
            total += cur_right - cur_left
            cur_left, cur_right = left, right
    total += cur_right - cur_left
    return total


def validate_pmu_correlation_scope(
    join_keys: Sequence[str],
    *,
    overlapping_tasks: bool = False,
    missing_clock_anchor: bool = False,
    dropped_samples: bool = False,
) -> PmuCorrelationAssessment:
    """Reject PMU correlation keyed solely by ``globalTaskId`` and audit attribution gaps."""
    normalized = tuple(sorted({str(k).strip() for k in join_keys if str(k).strip()}))
    lower_set = {k.lower() for k in normalized}
    if lower_set == {"globaltaskid"} or lower_set == {"global_task_id"} or (
        lower_set and lower_set <= {"globaltaskid", "global_task_id"}
    ):
        return PmuCorrelationAssessment(
            ok=False,
            reason="pmu_global_task_id_only_forbidden: ACLGraph replay reuses globalTaskId; require worker, window, device, stream, task, order, and interval",
            join_keys_present=normalized,
            missing_keys=_REQUIRED_PMU_CORRELATION_KEYS,
            global_task_id_only_rejected=True,
        )

    missing = tuple(k for k in _REQUIRED_PMU_CORRELATION_KEYS if k not in lower_set)
    reasons: list[str] = []
    if missing:
        reasons.append(f"missing_correlation_keys:{','.join(missing)}")
    if overlapping_tasks:
        reasons.append("overlapping_tasks_ambiguous")
    if missing_clock_anchor:
        reasons.append("cross_clock_anchor_missing")
    if dropped_samples:
        reasons.append("pmu_samples_dropped")
    if reasons:
        return PmuCorrelationAssessment(
            ok=False,
            reason="; ".join(reasons),
            join_keys_present=normalized,
            missing_keys=missing,
            global_task_id_only_rejected=False,
        )
    return PmuCorrelationAssessment(
        ok=True,
        reason="aligned",
        join_keys_present=normalized,
        missing_keys=(),
        global_task_id_only_rejected=False,
    )


def verify_pmu_join_coherence(
    pmu_records: Sequence[PmuRecord],
    dispatch_records: Sequence[DispatchWindowRecord],
    *,
    max_timestamp_skew_ns: int = 1_000_000,
) -> PmuCoherenceReport:
    """Enforce record-level PMU <-> dispatch coherence beyond ``globalTaskId`` alone.

    Every PMU record MUST carry non-empty ``device_id``, ``stream_id``, ``kernel_name``,
    and ``[start_ns, end_ns]`` bounds that uniquely align with a dispatch window on the
    same device, stream, kernel, and coherent timestamp interval.
    """
    if max_timestamp_skew_ns < 0:
        raise ProfilerUsageError("max_timestamp_skew_ns must be non-negative")
    if not pmu_records:
        return PmuCoherenceReport(
            ok=False,
            matched_count=0,
            rejected_count=0,
            global_task_id_only_rejected=False,
            reasons=("empty_pmu_records",),
        )
    if not dispatch_records:
        return PmuCoherenceReport(
            ok=False,
            matched_count=0,
            rejected_count=len(pmu_records),
            global_task_id_only_rejected=False,
            reasons=("empty_dispatch_windows",),
        )

    matched = 0
    rejected = 0
    gtid_only_rejected = False
    reasons: list[str] = []

    for idx, rec in enumerate(pmu_records):
        missing_fields: list[str] = []
        if rec.device_id is None:
            missing_fields.append("device_id")
        if rec.stream_id is None:
            missing_fields.append("stream_id")
        if rec.kernel_name is None or not rec.kernel_name.strip():
            missing_fields.append("kernel_name")
        if rec.start_ns is None:
            missing_fields.append("start_ns")
        if rec.end_ns is None:
            missing_fields.append("end_ns")

        if missing_fields:
            rejected += 1
            if (
                rec.global_task_id is not None
                and len(missing_fields) == 5
            ):
                gtid_only_rejected = True
                reasons.append(
                    f"pmu[{idx}]:pmu_global_task_id_only_forbidden: globalTaskId={rec.global_task_id!r} "
                    "cannot be joined without device_id, stream_id, kernel_name, and timestamps"
                )
            else:
                reasons.append(f"pmu[{idx}]:missing_coherence_keys:{','.join(missing_fields)}")
            continue

        assert rec.device_id is not None
        assert rec.stream_id is not None
        assert rec.kernel_name is not None
        assert rec.start_ns is not None
        assert rec.end_ns is not None

        if rec.start_ns < 0 or rec.end_ns < rec.start_ns:
            rejected += 1
            reasons.append(f"pmu[{idx}]:invalid_pmu_timestamp_bounds:{rec.start_ns}..{rec.end_ns}")
            continue

        rec_kernel = rec.kernel_name.strip()
        exact_matches: list[DispatchWindowRecord] = []
        same_gtid_dispatches = [
            d
            for d in dispatch_records
            if rec.global_task_id is not None and d.global_task_id == rec.global_task_id
        ]
        for disp in dispatch_records:
            if disp.device_id != rec.device_id:
                continue
            if disp.stream_id != rec.stream_id:
                continue
            if disp.kernel_name.strip() != rec_kernel:
                continue
            if rec.order is not None and disp.order is not None and disp.order != rec.order:
                continue
            if (
                rec.global_task_id is not None
                and disp.global_task_id is not None
                and disp.global_task_id != rec.global_task_id
            ):
                continue
            if rec.start_ns <= disp.end_ns + max_timestamp_skew_ns and disp.start_ns <= rec.end_ns + max_timestamp_skew_ns:
                exact_matches.append(disp)

        if len(exact_matches) == 1:
            matched += 1
            continue
        rejected += 1
        if len(exact_matches) > 1:
            reasons.append(
                f"pmu[{idx}]:ambiguous_multi_dispatch_match: {len(exact_matches)} overlapping windows "
                f"for device={rec.device_id} stream={rec.stream_id} kernel={rec_kernel!r}"
            )
            continue

        # Explain specifically why no dispatch window matched (including globalTaskId collisions/conflicts).
        mismatches: list[str] = []
        gtid_conflict_dispatches = [
            d
            for d in dispatch_records
            if (
                d.device_id == rec.device_id
                and d.stream_id == rec.stream_id
                and d.kernel_name.strip() == rec_kernel
                and (rec.order is None or d.order is None or d.order == rec.order)
                and rec.start_ns <= d.end_ns + max_timestamp_skew_ns
                and d.start_ns <= rec.end_ns + max_timestamp_skew_ns
                and rec.global_task_id is not None
                and d.global_task_id is not None
                and d.global_task_id != rec.global_task_id
            )
        ]
        if gtid_conflict_dispatches:
            d_conf = gtid_conflict_dispatches[0]
            mismatches.append(f"global_task_id_mismatch({rec.global_task_id!r}!={d_conf.global_task_id!r})")
        if same_gtid_dispatches:
            d0 = same_gtid_dispatches[0]
            if d0.device_id != rec.device_id:
                mismatches.append(f"device_mismatch({rec.device_id}!={d0.device_id})")
            if d0.stream_id != rec.stream_id:
                mismatches.append(f"stream_mismatch({rec.stream_id}!={d0.stream_id})")
            if d0.kernel_name.strip() != rec_kernel:
                mismatches.append(f"kernel_mismatch({rec_kernel!r}!={d0.kernel_name.strip()!r})")
            if rec.order is not None and d0.order is not None and d0.order != rec.order:
                mismatches.append(f"order_mismatch({rec.order}!={d0.order})")
            if not (rec.start_ns <= d0.end_ns + max_timestamp_skew_ns and d0.start_ns <= rec.end_ns + max_timestamp_skew_ns):
                mismatches.append(
                    f"timestamp_incoherent(pmu={rec.start_ns}..{rec.end_ns},dispatch={d0.start_ns}..{d0.end_ns})"
                )
        detail = ";".join(mismatches) if mismatches else "no_coherent_dispatch_window"
        reasons.append(f"pmu[{idx}]:{detail}")

    return PmuCoherenceReport(
        ok=(rejected == 0 and matched == len(pmu_records)),
        matched_count=matched,
        rejected_count=rejected,
        global_task_id_only_rejected=gtid_only_rejected,
        reasons=tuple(reasons),
    )


def _format_lane_key(group: int | str | None, core: str | None, block: int | str | None = None) -> str:
    g_part = str(group) if group is not None else "?"
    c_part = str(core).strip().lower() if core is not None and str(core).strip() else "?"
    if block is not None and str(block).strip():
        return f"{g_part}:{c_part}:b{block}"
    return f"{g_part}:{c_part}"


def parse_expected_lane_spec(spec: str) -> Lane:
    """Parse an expected BIU lane specifier ``GROUP:CORE`` (e.g. ``0:aic``, ``0:aiv0``)."""
    text = spec.strip()
    if ":" not in text:
        raise ProfilerUsageError(f"invalid --expected-lane {spec!r}; expected GROUP:CORE (e.g. 0:aic)")
    raw_group, raw_core = text.split(":", 1)
    try:
        group = int(raw_group.strip())
    except ValueError as exc:
        raise ProfilerUsageError(f"invalid lane group in {spec!r}") from exc
    core = raw_core.strip().lower()
    if group < 0 or core not in {"aic", "aiv0", "aiv1"}:
        raise ProfilerUsageError(f"invalid --expected-lane {spec!r}; group >= 0 and core in (aic, aiv0, aiv1)")
    return Lane(group, core)


def parse_window_ns(spec: str) -> tuple[int, int]:
    """Parse ``START:END`` integer nanoseconds window."""
    text = spec.strip()
    if ":" not in text:
        raise ProfilerUsageError(f"invalid --window-ns {spec!r}; expected START:END integer nanoseconds")
    raw_lo, raw_hi = text.split(":", 1)
    try:
        lo, hi = int(raw_lo.strip()), int(raw_hi.strip())
    except ValueError as exc:
        raise ProfilerUsageError(f"invalid --window-ns {spec!r}; bounds must be integers") from exc
    if lo < 0 or hi <= lo:
        raise ProfilerUsageError(f"invalid --window-ns {spec!r}; require 0 <= START < END")
    return lo, hi


def _build_biu_hints(
    pipes: Sequence[BiuPipeEntry],
    *,
    window_units: float,
    total_events: int,
    unit_label: str,
) -> tuple[OpPipeHint, ...]:
    valid_pipes = [p for p in pipes if p.occupancy.state in ("value", "measured_zero") and p.occupancy.value is not None]
    if not valid_pipes:
        return ()
    ordered = sorted(valid_pipes, key=lambda p: (-float(p.occupancy.value or 0.0), -p.total_ticks, p.pipe))
    dominant = ordered[0]
    dom_val = float(dominant.occupancy.value or 0.0)
    hints: list[OpPipeHint] = []

    if dom_val < LOW_BIU_UTILIZATION_THRESHOLD:
        hints.append(
            OpPipeHint(
                code="LOW_BIU_PIPE_UTILIZATION",
                severity="high",
                bottleneck_pipe=dominant.pipe.lower(),
                summary="All observed BIU hardware pipes have <30% busy ratio over the capture window.",
                evidence=(
                    f"top pipe {dominant.pipe} occupancy={dom_val * PERCENT_MULTIPLIER:.1f}% "
                    f"across {len(dominant.observed_lanes)} lane(s) and {total_events} events over {window_units:.1f} {unit_label}."
                ),
                suggested_mutation=(
                    "Inspect barrier stalls, scalar loop overhead, or insufficient work per core; "
                    "pair with cycle-ring WORK vs WAIT spans."
                ),
            )
        )

    upper_map = {item.pipe.upper(): item for item in valid_pipes}
    fixp = upper_map.get("FIXP") or upper_map.get("FIXPIPE")
    if (
        fixp is not None
        and fixp.occupancy.value is not None
        and float(fixp.occupancy.value) >= FIXP_BIU_HIGH_THRESHOLD
        and dominant.pipe.upper() in {"FIXP", "FIXPIPE"}
    ):
        hints.append(
            OpPipeHint(
                code="FIXPIPE_L0C_BOTTLENECK",
                severity="high",
                bottleneck_pipe="fixpipe",
                summary="BIU trace shows Fixpipe dominates the hardware execution window.",
                evidence=(
                    f"{fixp.pipe} occupancy={float(fixp.occupancy.value) * PERCENT_MULTIPLIER:.1f}% "
                    f"across {len(fixp.observed_lanes)} lane(s)."
                ),
                suggested_mutation="Increase K-loop accumulation before L0C drain and fuse epilogue operations into Fixpipe.",
            )
        )

    mte2 = upper_map.get("MTE2")
    cube = upper_map.get("CUBE")
    if (
        mte2 is not None
        and cube is not None
        and mte2.occupancy.value is not None
        and cube.occupancy.value is not None
        and float(mte2.occupancy.value) >= MTE2_SATURATED_THRESHOLD
        and float(cube.occupancy.value) < CUBE_STARVED_THRESHOLD
    ):
        hints.append(
            OpPipeHint(
                code="MTE2_MEMORY_BOUND_STARVING_CUBE",
                severity="high",
                bottleneck_pipe="mte2",
                summary="MTE2 is heavily saturated while Cube utilization stays below 30%.",
                evidence=(
                    f"MTE2 occupancy={float(mte2.occupancy.value) * PERCENT_MULTIPLIER:.1f}% vs "
                    f"CUBE occupancy={float(cube.occupancy.value) * PERCENT_MULTIPLIER:.1f}%."
                ),
                suggested_mutation=(
                    "Increase L1/L0 data reuse (larger M/N tiles or swizzled L2 tile order), apply quantized weights, "
                    "and prefetch next K-tile asynchronously into double-buffered L1."
                ),
            )
        )
    return tuple(hints)


def analyze_biu_strict(
    db_path: Path,
    starts: Iterable[BiuStart],
    *,
    expected_lanes: tuple[Lane, ...],
    hwts_frequency_mhz: float,
    window_ns: tuple[int, int],
    overlap: bool = False,
    tool_version: str = "cann-9.3.0",
    max_rows: int = DEFAULT_MAX_BIU_ROWS,
    pmu_join_keys: Sequence[str] | None = None,
) -> BiuAnalysisResult:
    """Strict BIU analysis aligned against timeline markers, clock domain, and expected lanes."""
    expected_labels = tuple(f"{lane.group}:{lane.core}" for lane in expected_lanes)
    pmu_check = (
        validate_pmu_correlation_scope(pmu_join_keys, overlapping_tasks=overlap)
        if pmu_join_keys is not None
        else None
    )

    def _unknown(status: str, error: str, *, table_name: str = "", columns: tuple[str, ...] = ()) -> BiuAnalysisResult:
        win_metric = metric_unobserved(
            "biu.window_duration_ns",
            source="biu_perf.db",
            tool_version=tool_version,
            raw_unit="ns",
            normalized_unit="ns",
            sampling_scope="strict_aligned",
            missing_reason=status,
        )
        return BiuAnalysisResult(
            db_path=str(db_path),
            mode="strict_aligned",
            verdict="attribution_unknown",
            status=status,
            error=error,
            tool_version=tool_version,
            table_name=table_name,
            columns=columns,
            total_events=0,
            window_duration=win_metric,
            expected_lanes=expected_labels,
            observed_lanes=(),
            missing_expected_lanes=expected_labels,
            clipped_events=0,
            dominant_pipe=None,
            pipes=(),
            hints=(),
            limitations=(error,),
            pmu_correlation=pmu_check,
        )

    lo, hi = window_ns
    if (
        lo < 0
        or hi <= lo
        or not math.isfinite(hwts_frequency_mhz)
        or hwts_frequency_mhz <= 0.0
        or not expected_lanes
        or len(set(expected_lanes)) != len(expected_lanes)
    ):
        return _unknown("invalid_window_frequency_or_channels", "invalid window_ns, hwts_frequency_mhz, or duplicate expected_lanes")
    if overlap:
        return _unknown("ambiguous_overlapping_tasks", "overlapping device tasks invalidate strict BIU attribution")
    if pmu_check is not None and not pmu_check.ok:
        return _unknown("invalid_pmu_correlation", pmu_check.reason)

    markers_by_lane: dict[Lane, list[BiuStart]] = defaultdict(list)
    for event in starts:
        if event.lane not in expected_lanes or not event.pipe or min(event.block, event.start_ns) < 0:
            return _unknown("invalid_json_event", f"unexpected or invalid BIU timeline event for lane {event.lane}")
        markers_by_lane[event.lane].append(event)
    if not markers_by_lane:
        return _unknown("empty_capture", "no BIU timeline markers found for device")

    try:
        raw_table = read_biu_db_table(db_path, max_rows=max_rows, strict_schema=True)
    except FileNotFoundError as exc:
        return _unknown("missing_db", str(exc))
    except ProfilerError as exc:
        return _unknown("db_or_schema_error", str(exc))

    window_len_ns = float(hi - lo)
    counts: dict[Lane, int] = defaultdict(int)
    intervals_by_pipe_lane: dict[str, dict[Lane, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    event_counts: dict[str, int] = defaultdict(int)
    total_ticks_by_pipe: dict[str, int] = defaultdict(int)
    cores_by_pipe: dict[str, set[str]] = defaultdict(set)
    groups_by_pipe: dict[str, set[int]] = defaultdict(set)
    observed_lane_set: set[Lane] = set()
    clipped = 0
    origin: tuple[int, float] | None = None
    total_events = 0

    for raw_pipe, raw_dur, raw_ts, raw_core, raw_group, raw_block, raw_ckpt in raw_table.rows:
        if type(raw_group) is not int or not isinstance(raw_core, str):
            return _unknown("unsupported_schema", "invalid group_id/core_type in BiuInstrStatus", table_name=raw_table.table_name, columns=raw_table.columns)
        lane = Lane(raw_group, raw_core)
        idx = counts[lane]
        if idx >= len(markers_by_lane[lane]):
            return _unknown("unmatched_db_event", f"DB row for lane {lane} has no matching timeline marker", table_name=raw_table.table_name, columns=raw_table.columns)
        marker = markers_by_lane[lane][idx]
        counts[lane] += 1
        pipe_name = str(raw_pipe)
        if (raw_block, pipe_name, raw_ckpt) != (marker.block, marker.pipe, marker.checkpoint):
            return _unknown(
                "misaligned_block_pipe_or_checkpoint",
                f"DB row ({raw_block}, {pipe_name}, {raw_ckpt}) != timeline ({marker.block}, {marker.pipe}, {marker.checkpoint})",
                table_name=raw_table.table_name,
                columns=raw_table.columns,
            )
        if (
            isinstance(raw_ts, bool)
            or isinstance(raw_dur, bool)
            or not isinstance(raw_ts, (int, float))
            or not isinstance(raw_dur, (int, float))
        ):
            return _unknown("invalid_db_ticks", "non-numeric tick or duration in BiuInstrStatus", table_name=raw_table.table_name, columns=raw_table.columns)
        tick_f = float(raw_ts)
        dur_f = float(raw_dur)
        if not math.isfinite(tick_f) or not math.isfinite(dur_f) or dur_f <= 0.0 or tick_f < 0.0:
            return _unknown("invalid_db_ticks", "non-positive duration or invalid tick in BiuInstrStatus", table_name=raw_table.table_name, columns=raw_table.columns)
        if origin is None:
            origin = (marker.start_ns, tick_f)
        skew = (marker.start_ns - origin[0]) - (tick_f - origin[1]) * NS_PER_US_FLOAT / hwts_frequency_mhz
        if abs(skew) > MAX_BIU_CLOCK_SKEW_NS:
            return _unknown(
                "unaligned_clock_domain",
                f"BIU clock skew {skew:.3f}ns exceeds tolerance {MAX_BIU_CLOCK_SKEW_NS}ns",
                table_name=raw_table.table_name,
                columns=raw_table.columns,
            )
        start_ns = marker.start_ns - lo
        end_ns = start_ns + dur_f * NS_PER_US_FLOAT / hwts_frequency_mhz
        if start_ns < window_len_ns and end_ns > 0.0:
            clipped += int(start_ns < 0.0 or end_ns > window_len_ns)
            intervals_by_pipe_lane[pipe_name][lane].append((max(0.0, float(start_ns)), min(window_len_ns, float(end_ns))))
            observed_lane_set.add(lane)
            event_counts[pipe_name] += 1
            total_ticks_by_pipe[pipe_name] += int(round(dur_f))
            cores_by_pipe[pipe_name].add(raw_core)
            groups_by_pipe[pipe_name].add(raw_group)
            total_events += 1

    if any(counts[lane] != len(items) for lane, items in markers_by_lane.items()):
        return _unknown("unmatched_json_event", "timeline markers exceed DB rows", table_name=raw_table.table_name, columns=raw_table.columns)
    if not intervals_by_pipe_lane:
        return _unknown("no_events_in_window", "no BIU events overlapped window_ns", table_name=raw_table.table_name, columns=raw_table.columns)

    observed_labels = tuple(f"{lane.group}:{lane.core}" for lane in sorted(observed_lane_set))
    missing_lanes = tuple(f"{lane.group}:{lane.core}" for lane in expected_lanes if lane not in observed_lane_set)
    all_expected_present = len(missing_lanes) == 0

    win_metric = metric_from_number(
        "biu.window_duration_ns",
        hi - lo,
        source="biu_perf.db",
        tool_version=tool_version,
        raw_unit="ns",
        normalized_unit="ns",
        sampling_scope="expected_lanes_complete" if all_expected_present else "observed_biu_subset_only",
        completeness="complete" if all_expected_present else "partial",
    )

    pipe_entries: list[BiuPipeEntry] = []
    expected_count = len(expected_lanes)
    for pipe_name in sorted(intervals_by_pipe_lane):
        lane_map = intervals_by_pipe_lane[pipe_name]
        obs_lanes_pipe = tuple(f"{lane.group}:{lane.core}" for lane in sorted(lane_map))
        union_ns = sum(_union_float_length(spans) for spans in lane_map.values())
        subset_denom = len(lane_map) * window_len_ns
        subset_ratio = min(1.0, union_ns / subset_denom) if subset_denom > 0.0 else 0.0
        subset_metric = metric_from_number(
            f"biu.{pipe_name}.observed_subset_occupancy",
            subset_ratio,
            source="biu_perf.db",
            tool_version=tool_version,
            raw_unit="ns",
            normalized_unit="ratio",
            sampling_scope="observed_biu_subset_only",
            numerator=union_ns,
            denominator=subset_denom,
            completeness="partial" if not all_expected_present else "complete",
        )
        if all_expected_present:
            full_denom = expected_count * window_len_ns
            full_ratio = min(1.0, union_ns / full_denom)
            full_metric = metric_from_number(
                f"biu.{pipe_name}.occupancy",
                full_ratio,
                source="biu_perf.db",
                tool_version=tool_version,
                raw_unit="ns",
                normalized_unit="ratio",
                sampling_scope="expected_lanes_complete",
                numerator=union_ns,
                denominator=full_denom,
                completeness="complete",
            )
        else:
            full_metric = metric_unobserved(
                f"biu.{pipe_name}.occupancy",
                source="biu_perf.db",
                tool_version=tool_version,
                raw_unit="ns",
                normalized_unit="ratio",
                sampling_scope="partial_expected_lanes",
                completeness="partial",
                missing_reason=f"missing_expected_lanes:{','.join(missing_lanes)}",
            )

        pipe_entries.append(
            BiuPipeEntry(
                pipe=pipe_name,
                event_count=event_counts[pipe_name],
                total_ticks=total_ticks_by_pipe[pipe_name],
                union_ticks=int(round(union_ns)),
                observed_lanes=obs_lanes_pipe,
                expected_lane_count=expected_count,
                occupancy=full_metric,
                observed_subset_occupancy=subset_metric,
                core_types=tuple(sorted(cores_by_pipe[pipe_name])),
                groups=tuple(sorted(groups_by_pipe[pipe_name])),
            )
        )

    pipe_entries.sort(
        key=lambda item: (
            -(float(item.occupancy.value) if item.occupancy.value is not None else -1.0),
            -(float(item.observed_subset_occupancy.value) if item.observed_subset_occupancy and item.observed_subset_occupancy.value is not None else -1.0),
            -item.total_ticks,
            item.pipe,
        )
    )
    dominant = pipe_entries[0].pipe if all_expected_present and pipe_entries else None
    limitations: list[str] = [
        "distinct_pipes_may_overlap_do_not_sum_occupancies_to_100pct",
    ]
    if missing_lanes:
        limitations.append(
            f"missing_expected_lanes ({', '.join(missing_lanes)}): full pipe occupancy is unobserved; never zero-filled"
        )
    if clipped > 0:
        limitations.append(f"{clipped} BIU event interval(s) clipped to window boundaries")

    verdict: OpPipeVerdict = "pass" if all_expected_present else "attribution_unknown"
    status = "parsed" if all_expected_present else "missing_expected_lanes"
    error = "" if all_expected_present else f"missing expected lane(s): {', '.join(missing_lanes)}"
    hints = _build_biu_hints(pipe_entries, window_units=window_len_ns, total_events=total_events, unit_label="ns") if all_expected_present else ()

    return BiuAnalysisResult(
        db_path=str(db_path),
        mode="strict_aligned",
        verdict=verdict,
        status=status,
        error=error,
        tool_version=tool_version,
        table_name=raw_table.table_name,
        columns=raw_table.columns,
        total_events=total_events,
        window_duration=win_metric,
        expected_lanes=expected_labels,
        observed_lanes=observed_labels,
        missing_expected_lanes=missing_lanes,
        clipped_events=clipped,
        dominant_pipe=dominant,
        pipes=tuple(pipe_entries),
        hints=hints,
        limitations=tuple(limitations),
        pmu_correlation=pmu_check,
    )


def analyze_biu_profile_dir(
    profile_dir: Path,
    *,
    device: int,
    expected_lanes: tuple[Lane, ...],
    window_ns: tuple[int, int],
    overlap: bool = False,
    max_rows: int = DEFAULT_MAX_BIU_ROWS,
    pmu_join_keys: Sequence[str] | None = None,
) -> BiuAnalysisResult:
    """Read a ``PROF_*`` capture directory and run strict BIU analysis."""
    dev_root = profile_dir / f"device_{device}"
    db_path = dev_root / "sqlite" / "biu_perf.db"
    expected_labels = tuple(f"{lane.group}:{lane.core}" for lane in expected_lanes)

    def _fail(status: str, error: str, *, version: str = "unknown") -> BiuAnalysisResult:
        return BiuAnalysisResult(
            db_path=str(db_path),
            mode="strict_aligned",
            verdict="attribution_unknown",
            status=status,
            error=error,
            tool_version=version,
            table_name="",
            columns=(),
            total_events=0,
            window_duration=metric_unobserved(
                "biu.window_duration_ns",
                source="biu_perf.db",
                tool_version=version,
                raw_unit="ns",
                normalized_unit="ns",
                sampling_scope="strict_aligned",
                missing_reason=status,
            ),
            expected_lanes=expected_labels,
            observed_lanes=(),
            missing_expected_lanes=expected_labels,
            clipped_events=0,
            dominant_pipe=None,
            pipes=(),
            hints=(),
            limitations=(error,),
        )

    if not db_path.is_file():
        return _fail("missing_db", f"biu_perf.db not found under {dev_root}")
    info_path = dev_root / f"info.json.{device}"
    try:
        info = load_json(read_bounded_bytes(info_path, max_bytes=DEFAULT_MAX_JSON_BYTES), max_bytes=DEFAULT_MAX_JSON_BYTES)
    except TimeoutError:
        raise
    except (FileNotFoundError, OSError, CodecError, ProfilerError) as exc:
        return _fail("missing_or_invalid_info_json", f"cannot read {info_path}: {exc}")

    if not isinstance(info, Mapping):
        return _fail("invalid_info_json", f"{info_path} must be a JSON object")
    cann_ver = str(info.get("cannVersion") or "").strip()
    if cann_ver not in _SUPPORTED_BIU_CANN_VERSIONS:
        return _fail(
            "unsupported_cann_version",
            f"unsupported CANN version {cann_ver!r} for strict BIU alignment (verified: {sorted(_SUPPORTED_BIU_CANN_VERSIONS)})",
            version=cann_ver or "unknown",
        )
    dev_infos = info.get("DeviceInfo")
    devices = [d for d in dev_infos if isinstance(d, Mapping) and d.get("id") == device] if isinstance(dev_infos, list) else []
    traces = tuple(sorted((profile_dir / "mindstudio_profiler_output").glob("msprof_*.json")))
    if len(devices) != 1 or len(traces) != 1:
        return _fail(
            "missing_or_ambiguous_device_timeline",
            f"expected 1 DeviceInfo for device {device} and 1 msprof_*.json, found {len(devices)} and {len(traces)}",
            version=f"cann-{cann_ver}",
        )
    try:
        freq_mhz = float(devices[0]["hwts_frequency"])
    except (KeyError, TypeError, ValueError) as exc:
        return _fail("invalid_hwts_frequency", f"missing or invalid hwts_frequency: {exc}", version=f"cann-{cann_ver}")

    try:
        starts = tuple(iter_biu_timeline_starts(traces[0], device))
    except ProfilerError as exc:
        return _fail("invalid_biu_timeline", str(exc), version=f"cann-{cann_ver}")

    return analyze_biu_strict(
        db_path,
        starts,
        expected_lanes=expected_lanes,
        hwts_frequency_mhz=freq_mhz,
        window_ns=window_ns,
        overlap=overlap,
        tool_version=f"cann-{cann_ver}",
        max_rows=max_rows,
        pmu_join_keys=pmu_join_keys,
    )


def analyze_biu_db(
    db_path: Path,
    *,
    expected_lanes: tuple[Lane, ...] = (),
    tool_version: str = "biu_perf_db/readonly",
    max_rows: int = DEFAULT_MAX_BIU_ROWS,
    pmu_join_keys: Sequence[str] | None = None,
    overlap: bool = False,
) -> BiuAnalysisResult:
    """Analyze a standalone ``biu_perf.db`` read-only, rejecting missing expected lanes and bad PMU joins."""
    expected_labels = tuple(f"{lane.group}:{lane.core}" for lane in expected_lanes)
    pmu_check = (
        validate_pmu_correlation_scope(pmu_join_keys, overlapping_tasks=overlap)
        if pmu_join_keys is not None
        else None
    )

    def _error(
        verdict: OpPipeVerdict,
        status: str,
        error: str,
        *,
        table_name: str = "",
        columns: tuple[str, ...] = (),
    ) -> BiuAnalysisResult:
        return BiuAnalysisResult(
            db_path=str(db_path),
            mode="db_summary",
            verdict=verdict,
            status=status,
            error=error,
            tool_version=tool_version,
            table_name=table_name,
            columns=columns,
            total_events=0,
            window_duration=metric_unobserved(
                "biu.window_ticks",
                source="biu_perf.db",
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ticks",
                sampling_scope="observed_biu_subset_only",
                missing_reason=status,
            ),
            expected_lanes=expected_labels,
            observed_lanes=(),
            missing_expected_lanes=expected_labels,
            clipped_events=0,
            dominant_pipe=None,
            pipes=(),
            hints=(),
            limitations=(error,),
            pmu_correlation=pmu_check,
        )

    if pmu_check is not None and not pmu_check.ok:
        return _error("attribution_unknown", "invalid_pmu_correlation", pmu_check.reason)
    if overlap:
        return _error("attribution_unknown", "ambiguous_overlapping_tasks", "overlapping tasks prevent reliable BIU pipe attribution")

    try:
        raw_table = read_biu_db_table(db_path, max_rows=max_rows, strict_schema=False)
    except FileNotFoundError as exc:
        return _error("fail", "missing_db", str(exc))
    except ProfilerError as exc:
        status = "missing_table" if "missing_table" in str(exc) else "unsupported_schema" if "unsupported_schema" in str(exc) else "db_error"
        return _error("fail", status, str(exc))

    if not raw_table.rows:
        return _error("fail", "empty_table", f"table {raw_table.table_name} contains zero rows", table_name=raw_table.table_name, columns=raw_table.columns)

    event_counts: dict[str, int] = defaultdict(int)
    total_ticks_by_pipe: dict[str, int] = defaultdict(int)
    intervals_by_pipe_lane: dict[str, dict[str, list[Interval]]] = defaultdict(lambda: defaultdict(list))
    lanes_by_pipe: dict[str, set[str]] = defaultdict(set)
    cores_by_pipe: dict[str, set[str]] = defaultdict(set)
    groups_by_pipe: dict[str, set[int]] = defaultdict(set)
    observed_group_core: set[str] = set()
    observed_lane_keys: set[str] = set()
    min_ts: int | None = None
    max_end: int | None = None
    valid_events = 0
    timestamped_events = 0
    missing_ts_events = 0

    for raw_pipe, raw_dur, raw_ts, raw_core, raw_group, raw_block, _raw_ckpt in raw_table.rows:
        if raw_pipe is None or raw_dur is None:
            continue
        pipe_name = str(raw_pipe).strip()
        if not pipe_name:
            continue
        if isinstance(raw_dur, bool) or not isinstance(raw_dur, (int, float)) or not math.isfinite(raw_dur) or raw_dur <= 0:
            return _error(
                "fail",
                "unsupported_schema",
                f"invalid non-positive duration {raw_dur!r} in {raw_table.table_name}",
                table_name=raw_table.table_name,
                columns=raw_table.columns,
            )
        dur = int(round(raw_dur))
        event_counts[pipe_name] += 1
        total_ticks_by_pipe[pipe_name] += dur
        valid_events += 1

        core_str = str(raw_core).strip().lower() if raw_core is not None and str(raw_core).strip() else None
        group_val: int | str | None = (
            raw_group
            if type(raw_group) is int
            else (str(raw_group).strip() if raw_group is not None and type(raw_group) is not bool else None)
        )
        block_val: int | str | None = (
            raw_block
            if type(raw_block) is int
            else (str(raw_block).strip() if raw_block is not None and type(raw_block) is not bool else None)
        )
        canonical_lane = (
            f"{group_val}:{core_str}"
            if (group_val is not None and core_str is not None)
            else _format_lane_key(group_val, core_str, block_val)
        )
        lanes_by_pipe[pipe_name].add(canonical_lane)
        observed_lane_keys.add(canonical_lane)
        if group_val is not None and core_str is not None:
            observed_group_core.add(canonical_lane)

        if raw_ts is not None:
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(raw_ts) or raw_ts < 0:
                return _error(
                    "fail",
                    "unsupported_schema",
                    f"invalid timestamp {raw_ts!r} in {raw_table.table_name}",
                    table_name=raw_table.table_name,
                    columns=raw_table.columns,
                )
            start = int(round(raw_ts))
            end = start + dur
            intervals_by_pipe_lane[pipe_name][canonical_lane].append((start, end))
            min_ts = start if min_ts is None else min(min_ts, start)
            max_end = end if max_end is None else max(max_end, end)
            timestamped_events += 1
        else:
            missing_ts_events += 1

        if core_str is not None:
            cores_by_pipe[pipe_name].add(str(raw_core).strip())
        if type(raw_group) is int:
            groups_by_pipe[pipe_name].add(raw_group)

    if valid_events == 0:
        return _error("fail", "empty_table", f"table {raw_table.table_name} contains no valid BIU rows", table_name=raw_table.table_name, columns=raw_table.columns)

    missing_expected = tuple(label for label in expected_labels if label not in observed_group_core)
    observed_report_lanes = tuple(sorted(observed_group_core)) if expected_labels else tuple(sorted(observed_lane_keys))

    window_incomplete = (
        raw_table.ts_col is None
        or missing_ts_events > 0
        or timestamped_events != valid_events
        or min_ts is None
        or max_end is None
        or max_end <= min_ts
    )
    if window_incomplete:
        w_status = "incomplete_timestamps" if (timestamped_events > 0 and missing_ts_events > 0) else "unknown_window"
        w_err = (
            f"{missing_ts_events}/{valid_events} BIU rows missing timestamps; occupancy denominator is unobserved"
            if w_status == "incomplete_timestamps"
            else f"table {raw_table.table_name} lacks valid timestamps or non-zero capture window"
        )
        entries = tuple(
            BiuPipeEntry(
                pipe=pipe_name,
                event_count=event_counts[pipe_name],
                total_ticks=total_ticks_by_pipe[pipe_name],
                union_ticks=None,
                observed_lanes=tuple(sorted(lanes_by_pipe[pipe_name])),
                expected_lane_count=len(expected_labels) if expected_labels else None,
                occupancy=metric_unobserved(
                    f"biu.{pipe_name}.occupancy",
                    source="biu_perf.db",
                    tool_version=tool_version,
                    raw_unit="ticks",
                    normalized_unit="ratio",
                    sampling_scope="observed_biu_subset_only",
                    missing_reason=w_status,
                ),
                observed_subset_occupancy=None,
                core_types=tuple(sorted(cores_by_pipe[pipe_name])),
                groups=tuple(sorted(groups_by_pipe[pipe_name])),
            )
            for pipe_name in sorted(event_counts, key=lambda p: (-total_ticks_by_pipe[p], p))
        )
        return BiuAnalysisResult(
            db_path=str(db_path),
            mode="db_summary",
            verdict="attribution_unknown",
            status=w_status,
            error=w_err,
            tool_version=tool_version,
            table_name=raw_table.table_name,
            columns=raw_table.columns,
            total_events=valid_events,
            window_duration=metric_unobserved(
                "biu.window_ticks",
                source="biu_perf.db",
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ticks",
                sampling_scope="observed_biu_subset_only",
                missing_reason=w_status,
            ),
            expected_lanes=expected_labels,
            observed_lanes=observed_report_lanes,
            missing_expected_lanes=missing_expected,
            clipped_events=0,
            dominant_pipe=None,
            pipes=entries,
            hints=(),
            limitations=(w_err, "distinct_pipes_may_overlap_do_not_sum_occupancies_to_100pct"),
            pmu_correlation=pmu_check,
        )

    assert min_ts is not None and max_end is not None
    window_ticks = max_end - min_ts
    has_expected_contract = len(expected_labels) > 0
    expected_complete = has_expected_contract and len(missing_expected) == 0
    scope = (
        "expected_lanes_complete"
        if expected_complete
        else ("partial_expected_lanes" if has_expected_contract else "observed_biu_subset_only")
    )
    win_metric = metric_from_number(
        "biu.window_ticks",
        window_ticks,
        source="biu_perf.db",
        tool_version=tool_version,
        raw_unit="ticks",
        normalized_unit="ticks",
        sampling_scope=scope,
        completeness="complete" if (not has_expected_contract or expected_complete) else "partial",
    )

    pipe_entries: list[BiuPipeEntry] = []
    for pipe_name in sorted(event_counts):
        lane_map = intervals_by_pipe_lane[pipe_name]
        union_ticks = int(round(sum(union_length(spans) for spans in lane_map.values())))
        active_lanes = max(1, len(lane_map))
        subset_denom = active_lanes * window_ticks
        subset_ratio = min(1.0, union_ticks / subset_denom)
        subset_metric = metric_from_number(
            f"biu.{pipe_name}.observed_subset_occupancy",
            subset_ratio,
            source="biu_perf.db",
            tool_version=tool_version,
            raw_unit="ticks",
            normalized_unit="ratio",
            sampling_scope="observed_biu_subset_only",
            numerator=union_ticks,
            denominator=subset_denom,
            completeness="partial" if not expected_complete else "complete",
        )
        if has_expected_contract and not expected_complete:
            occ_metric = metric_unobserved(
                f"biu.{pipe_name}.occupancy",
                source="biu_perf.db",
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ratio",
                sampling_scope="partial_expected_lanes",
                completeness="partial",
                missing_reason=f"missing_expected_lanes:{','.join(missing_expected)}",
            )
        elif expected_complete:
            full_denom = len(expected_labels) * window_ticks
            occ_metric = metric_from_number(
                f"biu.{pipe_name}.occupancy",
                min(1.0, union_ticks / full_denom),
                source="biu_perf.db",
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ratio",
                sampling_scope="expected_lanes_complete",
                numerator=union_ticks,
                denominator=full_denom,
                completeness="complete",
            )
        else:
            occ_metric = metric_from_number(
                f"biu.{pipe_name}.occupancy",
                subset_ratio,
                source="biu_perf.db",
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ratio",
                sampling_scope="observed_biu_subset_only",
                numerator=union_ticks,
                denominator=subset_denom,
                completeness="partial",
                missing_reason="no_expected_lanes_declared_summary_only",
            )
        pipe_entries.append(
            BiuPipeEntry(
                pipe=pipe_name,
                event_count=event_counts[pipe_name],
                total_ticks=total_ticks_by_pipe[pipe_name],
                union_ticks=union_ticks,
                observed_lanes=tuple(sorted(lanes_by_pipe[pipe_name])),
                expected_lane_count=len(expected_labels) if has_expected_contract else None,
                occupancy=occ_metric,
                observed_subset_occupancy=subset_metric,
                core_types=tuple(sorted(cores_by_pipe[pipe_name])),
                groups=tuple(sorted(groups_by_pipe[pipe_name])),
            )
        )

    pipe_entries.sort(
        key=lambda item: (
            -(float(item.occupancy.value) if item.occupancy.value is not None else -1.0),
            -item.total_ticks,
            item.pipe,
        )
    )
    limitations: list[str] = ["distinct_pipes_may_overlap_do_not_sum_occupancies_to_100pct"]
    if not has_expected_contract:
        limitations.append("observed_biu_subset_only: pass --expected-lane or --profile-dir for full expected-lane attribution")
    if missing_expected:
        limitations.append(
            f"missing_expected_lanes ({', '.join(missing_expected)}): complete occupancy is unobserved; never zero-filled"
        )

    verdict: OpPipeVerdict = "attribution_unknown" if missing_expected else "pass"
    status = "missing_expected_lanes" if missing_expected else "parsed"
    error = f"missing expected lane(s): {', '.join(missing_expected)}" if missing_expected else ""
    dominant = pipe_entries[0].pipe if (not missing_expected and pipe_entries) else None
    hints = _build_biu_hints(pipe_entries, window_units=float(window_ticks), total_events=valid_events, unit_label="ticks") if not missing_expected else ()

    return BiuAnalysisResult(
        db_path=str(db_path),
        mode="db_summary",
        verdict=verdict,
        status=status,
        error=error,
        tool_version=tool_version,
        table_name=raw_table.table_name,
        columns=raw_table.columns,
        total_events=valid_events,
        window_duration=win_metric,
        expected_lanes=expected_labels,
        observed_lanes=observed_report_lanes,
        missing_expected_lanes=missing_expected,
        clipped_events=0,
        dominant_pipe=dominant,
        pipes=tuple(pipe_entries),
        hints=hints,
        limitations=tuple(limitations),
        pmu_correlation=pmu_check,
    )


def _analyze_24b_records(
    input_path: str,
    records: tuple[CycleTimer24BRecord, ...],
    *,
    meta: CycleTimer24BMeta | None,
    expected_lanes: tuple[int, ...] = (),
    wait_threshold: float = DEFAULT_WAIT_STALL_THRESHOLD,
) -> CycleAnalysisResult:
    source = "cycle_timer_24b"
    tool_version = "cycle_timer_hpp/24b"
    cycle_hz = meta.cycle_hz if meta is not None else SYSTEM_CYCLE_HZ
    rank = meta.rank if meta is not None else None
    launch_id = meta.launch_id if meta is not None else None
    phase_name_map = dict(meta.phase_names) if meta is not None else {}

    decl_expected = tuple(sorted(set(expected_lanes))) if expected_lanes else (meta.expected_lanes if meta is not None else ())
    observed_lanes_set: set[int] = set()
    lane_phase_kind_spans: dict[tuple[int, int, str], list[Interval]] = defaultdict(list)
    phase_record_counts: dict[int, int] = defaultdict(int)
    lane_bounds: dict[int, tuple[int, int]] = {}
    phase_ids: set[int] = set()
    records_per_lane_counts: dict[int, int] = defaultdict(int)

    for rec in records:
        observed_lanes_set.add(rec.lane_id)
        phase_ids.add(rec.phase_id)
        phase_record_counts[rec.phase_id] += 1
        records_per_lane_counts[rec.lane_id] += 1
        if rec.end_tick > rec.start_tick:
            lane_phase_kind_spans[(rec.lane_id, rec.phase_id, rec.kind)].append((rec.start_tick, rec.end_tick))
        if rec.lane_id not in lane_bounds:
            lane_bounds[rec.lane_id] = (rec.start_tick, rec.end_tick)
        else:
            prev_lo, prev_hi = lane_bounds[rec.lane_id]
            lane_bounds[rec.lane_id] = (min(prev_lo, rec.start_tick), max(prev_hi, rec.end_tick))

    observed_lanes = tuple(sorted(observed_lanes_set))
    missing_lanes = tuple(lane for lane in decl_expected if lane not in observed_lanes_set)

    limitations: list[str] = []
    overflow_detected = False
    truncation_verifiable = False
    if meta is not None:
        dropped_map = dict(meta.dropped_counts_by_lane)
        valid_map = dict(meta.valid_counts_by_lane)
        required_lanes = set(decl_expected) | observed_lanes_set
        dropped_lanes = sorted(lane for lane, cnt in dropped_map.items() if cnt > 0)
        saturated_lanes = sorted(
            lane
            for lane, cnt in valid_map.items()
            if lane not in dropped_map and cnt >= meta.records_per_lane
        )
        if dropped_lanes:
            overflow_detected = True
            limitations.append(f"cycle_timer_24b_overflow: dropped events on lanes {dropped_lanes}")
        if saturated_lanes:
            overflow_detected = True
            limitations.append(
                f"cycle_timer_24b_possibly_truncated: lanes {saturated_lanes} reached capacity={meta.records_per_lane} without dropped_counts proof"
            )
        if not dropped_map and not valid_map:
            limitations.append("cycle_timer_24b_sidecar_missing_counts: truncation cannot be verified")
        else:
            unverified_lanes = sorted(
                lane
                for lane in required_lanes
                if lane not in dropped_map and lane not in valid_map
            )
            if unverified_lanes:
                limitations.append(
                    f"cycle_timer_24b_partial_truncation_evidence: lanes {unverified_lanes} missing dropped_counts/valid_counts"
                )
            elif required_lanes:
                truncation_verifiable = True
    else:
        limitations.append(
            "cycle_timer_24b_no_sidecar_meta: local_diagnostic_only; truncation, rank, launch_id, and cycle_hz provenance are unverified"
        )

    if missing_lanes:
        limitations.append(f"missing_expected_lanes:{','.join(str(x) for x in missing_lanes)}")

    completeness: MetricCompleteness = (
        "complete"
        if (truncation_verifiable and not overflow_detected and not missing_lanes and bool(decl_expected))
        else "partial"
    )
    sampling_scope = (
        "expected_lanes_complete"
        if completeness == "complete"
        else ("partial_expected_lanes" if missing_lanes else "local_diagnostic_only")
    )

    work_by_phase: dict[int, int] = defaultdict(int)
    wait_by_phase: dict[int, int] = defaultdict(int)
    async_by_phase: dict[int, int] = defaultdict(int)
    for (_lane_id, pid, kind), spans in lane_phase_kind_spans.items():
        merged = int(round(union_length(spans)))
        if kind == "work":
            work_by_phase[pid] += merged
        elif kind == "wait":
            wait_by_phase[pid] += merged
        else:
            # Keep ASYNC intact as async; NEVER fabricate submit/drain pairs.
            async_by_phase[pid] += merged

    phase_rows: list[CyclePhaseMetric] = []
    for pid in sorted(phase_ids):
        if pid in phase_name_map:
            pname = phase_name_map[pid]
        elif pid < len(_DEFAULT_CYCLE_PHASES):
            pname = _DEFAULT_CYCLE_PHASES[pid]
        else:
            pname = f"phase_{pid}"
        w_t = work_by_phase[pid]
        wt_t = wait_by_phase[pid]
        a_t = async_by_phase[pid]
        active = w_t + wt_t
        wait_share_metric = (
            metric_from_number(
                f"cycle.phase.{pname}.wait_share",
                wt_t / active,
                source=source,
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ratio",
                sampling_scope=sampling_scope,
                numerator=wt_t,
                denominator=active,
                completeness=completeness,
            )
            if active > 0
            else metric_unobserved(
                f"cycle.phase.{pname}.wait_share",
                source=source,
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ratio",
                sampling_scope=sampling_scope,
                missing_reason="no_work_or_wait_ticks_in_phase",
                completeness=completeness,
            )
        )
        phase_rows.append(
            CyclePhaseMetric(
                phase_id=pid,
                phase_name=pname,
                record_count=phase_record_counts[pid],
                work_ticks=metric_from_number(
                    f"cycle.phase.{pname}.work_ticks",
                    w_t,
                    source=source,
                    tool_version=tool_version,
                    raw_unit="ticks",
                    normalized_unit="ticks",
                    sampling_scope=sampling_scope,
                    completeness=completeness,
                ),
                wait_ticks=metric_from_number(
                    f"cycle.phase.{pname}.wait_ticks",
                    wt_t,
                    source=source,
                    tool_version=tool_version,
                    raw_unit="ticks",
                    normalized_unit="ticks",
                    sampling_scope=sampling_scope,
                    completeness=completeness,
                ),
                async_ticks=metric_from_number(
                    f"cycle.phase.{pname}.async_ticks",
                    a_t,
                    source=source,
                    tool_version=tool_version,
                    raw_unit="ticks",
                    normalized_unit="ticks",
                    sampling_scope=sampling_scope,
                    completeness=completeness,
                ),
                wait_share=wait_share_metric,
            )
        )

    total_work = sum(work_by_phase.values())
    total_wait = sum(wait_by_phase.values())
    denom = total_work + total_wait
    overall_wait = (
        metric_from_number(
            "cycle.overall_wait_share",
            total_wait / denom,
            source=source,
            tool_version=tool_version,
            raw_unit="ticks",
            normalized_unit="ratio",
            sampling_scope=sampling_scope,
            numerator=total_wait,
            denominator=denom,
            completeness=completeness,
        )
        if denom > 0
        else metric_unobserved(
            "cycle.overall_wait_share",
            source=source,
            tool_version=tool_version,
            raw_unit="ticks",
            normalized_unit="ratio",
            sampling_scope=sampling_scope,
            missing_reason="no_work_or_wait_ticks",
            completeness=completeness,
        )
    )

    overlap_metric = metric_not_applicable(
        "cycle.aic_aiv_work_overlap_ticks",
        source=source,
        tool_version=tool_version,
        raw_unit="ticks",
        normalized_unit="ticks",
        sampling_scope=sampling_scope,
        missing_reason="timer_24b_does_not_carry_mix_engine_role_headers",
    )

    hints: list[OpPipeHint] = []
    us_per_tick = US_PER_SECOND_FLOAT / cycle_hz
    for row in phase_rows:
        if row.wait_share.value is not None and float(row.wait_share.value) >= wait_threshold and int(row.wait_ticks.value or 0) > 0:
            ws = float(row.wait_share.value)
            hints.append(
                OpPipeHint(
                    code="CYCLE_PHASE_WAIT_STALL",
                    severity="high" if ws >= HIGH_WAIT_STALL_THRESHOLD else "medium",
                    bottleneck_pipe="sync",
                    summary=f"Phase '{row.phase_name}' spends {ws * PERCENT_MULTIPLIER:.1f}% of active cycles waiting.",
                    evidence=(
                        f"phase_id={row.phase_id}: wait={row.wait_ticks.value} ticks ({int(row.wait_ticks.value or 0) * us_per_tick:.2f}us) "
                        f"vs work={row.work_ticks.value} ticks."
                    ),
                    suggested_mutation="Overlap producer/consumer work with deeper double buffering or finer sync flags.",
                )
            )
    if len(lane_bounds) >= 2:
        spans_by_lane = [hi - lo for lo, hi in lane_bounds.values() if hi > lo]
        if len(spans_by_lane) >= 2:
            min_s, max_s = min(spans_by_lane), max(spans_by_lane)
            skew = max_s / min_s
            if skew >= LANE_SKEW_WARN_RATIO:
                hints.append(
                    OpPipeHint(
                        code="LANE_LOAD_IMBALANCE",
                        severity="high" if skew >= LANE_SKEW_HIGH_RATIO else "medium",
                        bottleneck_pipe="schedule",
                        summary="Significant execution-time skew detected across active lanes.",
                        evidence=f"max_lane_span={max_s} vs min_lane_span={min_s} ticks (skew={skew:.2f}x).",
                        suggested_mutation="Rebalance tile assignment across lanes or enable Split-K.",
                    )
                )

    if overflow_detected:
        verdict: OpPipeVerdict = "fail"
        status = "overflow_or_truncated"
        error = "cycle_timer_24b buffer overflowed or reached capacity without drop-free proof"
    elif missing_lanes:
        verdict = "attribution_unknown"
        status = "missing_expected_lanes"
        error = f"missing expected lane(s): {', '.join(str(x) for x in missing_lanes)}"
    else:
        verdict = "pass"
        status = "parsed" if completeness == "complete" else "parsed_local_diagnostic"
        error = ""

    return CycleAnalysisResult(
        input_path=input_path,
        format_kind="timer_24b",
        verdict=verdict,
        status=status,
        error=error,
        tool_version=tool_version,
        sampling_scope=sampling_scope,
        completeness=completeness,
        truncation_verifiable=truncation_verifiable,
        overflow_detected=overflow_detected,
        rank=rank,
        launch_id=launch_id,
        cycle_hz=cycle_hz,
        record_count=len(records),
        observed_lanes=observed_lanes,
        expected_lanes=decl_expected,
        missing_expected_lanes=missing_lanes,
        phases=tuple(phase_rows),
        aic_aiv_work_overlap_ticks=overlap_metric,
        overall_wait_share=overall_wait,
        hints=tuple(hints),
        limitations=tuple(limitations),
    )


def analyze_cycle_artifact(
    path: Path,
    *,
    cycle_format: Literal["auto", "mcr1_32b", "timer_24b"] = "auto",
    meta_path: Path | None = None,
    expected_lanes: tuple[int, ...] = (),
) -> CycleAnalysisResult:
    """Decode and analyze a CycleRing artifact with strict 24B vs 32B format separation."""
    if cycle_format not in ("auto", "mcr1_32b", "timer_24b"):
        raise ProfilerUsageError(f"unsupported --cycle-format: {cycle_format!r}")
    if meta_path is not None and cycle_format == "mcr1_32b":
        raise CycleFormatMismatchError("--cycle-meta is only valid for 24B timer_24b buffers, not 32B mcr1_32b")

    raw = read_bounded_bytes(path, max_bytes=DEFAULT_MAX_WIRE_BYTES)
    sidecar_meta = decode_cycle_timer_24b_meta(meta_path) if meta_path is not None else None

    stripped = raw.lstrip()
    is_json = stripped.startswith((b"{", b"["))

    if is_json:
        try:
            doc = load_json(raw, max_bytes=DEFAULT_MAX_WIRE_BYTES)
        except CodecError as exc:
            raise CycleFormatMismatchError(f"invalid cycle JSON in {path}: {exc.code}") from exc
        is_mcr1_json = isinstance(doc, Mapping) and doc.get("schema") == CYCLE_RING_SCHEMA
        if cycle_format == "mcr1_32b":
            if not is_mcr1_json:
                raise CycleFormatMismatchError(
                    "format_mismatch: --cycle-format mcr1_32b requires JSON schema 'mindie-cycle-ring/1'"
                )
            resolved_format: Literal["mcr1_32b", "timer_24b"] = "mcr1_32b"
        elif cycle_format == "timer_24b":
            if is_mcr1_json:
                raise CycleFormatMismatchError(
                    "format_mismatch: JSON payload has schema 'mindie-cycle-ring/1' (32B MCR1), rejected by timer_24b"
                )
            resolved_format = "timer_24b"
        else:
            resolved_format = "mcr1_32b" if is_mcr1_json else "timer_24b"

        if resolved_format == "timer_24b":
            records, embedded_meta = decode_cycle_timer_24b_json(doc)
            effective_meta = sidecar_meta if sidecar_meta is not None else embedded_meta
            return _analyze_24b_records(str(path), records, meta=effective_meta, expected_lanes=expected_lanes)
        if not isinstance(doc, Mapping):
            raise CycleFormatMismatchError("format_mismatch: MCR1 JSON payload must be a JSON object")
        ring = decode_cycle_ring(doc)
        return _summarize_mcr1_ring(str(path), ring, expected_lanes=expected_lanes)

    # Binary payload path: strict magic & format separation.
    starts_with_mcr1 = raw[: len(MCR1_MAGIC)] == MCR1_MAGIC
    if cycle_format == "mcr1_32b":
        if not starts_with_mcr1:
            raise CycleFormatMismatchError(
                "format_mismatch: binary payload does not start with 32B 'MCR1' header (possible 24B cycle_timer buffer)"
            )
        ring = decode_cycle_ring(raw)
        return _summarize_mcr1_ring(str(path), ring, expected_lanes=expected_lanes)

    if cycle_format == "timer_24b":
        records = decode_cycle_timer_24b_binary(raw, meta=sidecar_meta)
        return _analyze_24b_records(str(path), records, meta=sidecar_meta, expected_lanes=expected_lanes)

    # auto binary mode: MCR1 magic -> 32B only; non-MCR1 requires sidecar metadata (never guess ambiguous raw bytes!).
    if starts_with_mcr1:
        if sidecar_meta is not None:
            raise CycleFormatMismatchError(
                "format_mismatch: binary starts with 32B 'MCR1' header but 24B --cycle-meta sidecar was supplied"
            )
        ring = decode_cycle_ring(raw)
        return _summarize_mcr1_ring(str(path), ring, expected_lanes=expected_lanes)

    if sidecar_meta is None:
        raise CycleFormatMismatchError(
            "format_mismatch: raw binary lacks 'MCR1' magic header and has no --cycle-meta; "
            "specify --cycle-format timer_24b (and optionally --cycle-meta) explicitly to avoid 24B/32B confusion"
        )
    records = decode_cycle_timer_24b_binary(raw, meta=sidecar_meta)
    return _analyze_24b_records(str(path), records, meta=sidecar_meta, expected_lanes=expected_lanes)


def _summarize_mcr1_ring(
    input_path: str,
    ring: object,
    *,
    expected_lanes: tuple[int, ...] = (),
) -> CycleAnalysisResult:
    from mindie_agent.profiler.analyze.cycle_ring import CycleRing

    assert isinstance(ring, CycleRing)
    analysis = analyze_cycle_ring(ring)
    source = "cycle_ring_mcr1_32b"
    tool_version = CYCLE_RING_SCHEMA

    observed_lanes = tuple(sorted(lane.lane_id for lane in ring.lanes))
    observed_set = set(observed_lanes)
    decl_expected = tuple(sorted(set(expected_lanes))) if expected_lanes else observed_lanes
    missing_lanes = tuple(lane for lane in decl_expected if lane not in observed_set)
    completeness: MetricCompleteness = (
        "complete"
        if (ring.coverage_scope == "full_kernel_engines" and not missing_lanes)
        else "partial"
    )
    sampling_scope = "partial_expected_lanes" if missing_lanes else ring.coverage_scope

    work_by_phase: dict[int, int] = defaultdict(int)
    wait_by_phase: dict[int, int] = defaultdict(int)
    async_by_phase: dict[int, int] = defaultdict(int)
    counts_by_phase: dict[int, int] = defaultdict(int)
    names_by_phase: dict[int, str] = {}
    total_records = 0

    for lane_timing in analysis.lanes:
        for span in lane_timing.spans:
            dur = span.end_tick - span.start_tick
            names_by_phase[span.phase_id] = span.phase
            counts_by_phase[span.phase_id] += 1
            if span.kind == "work":
                work_by_phase[span.phase_id] += dur
            elif span.kind == "wait":
                wait_by_phase[span.phase_id] += dur
            else:
                async_by_phase[span.phase_id] += dur
    for lane in ring.lanes:
        total_records += len(lane.records)

    phase_rows: list[CyclePhaseMetric] = []
    for pid in sorted(counts_by_phase):
        pname = names_by_phase[pid]
        w_t = work_by_phase[pid]
        wt_t = wait_by_phase[pid]
        a_t = async_by_phase[pid]
        active = w_t + wt_t
        wait_metric = (
            metric_from_number(
                f"cycle.phase.{pname}.wait_share",
                wt_t / active,
                source=source,
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ratio",
                sampling_scope=sampling_scope,
                numerator=wt_t,
                denominator=active,
                completeness=completeness,
            )
            if active > 0
            else metric_unobserved(
                f"cycle.phase.{pname}.wait_share",
                source=source,
                tool_version=tool_version,
                raw_unit="ticks",
                normalized_unit="ratio",
                sampling_scope=sampling_scope,
                missing_reason="no_work_or_wait_ticks_in_phase",
                completeness=completeness,
            )
        )
        phase_rows.append(
            CyclePhaseMetric(
                phase_id=pid,
                phase_name=pname,
                record_count=counts_by_phase[pid],
                work_ticks=metric_from_number(
                    f"cycle.phase.{pname}.work_ticks",
                    w_t,
                    source=source,
                    tool_version=tool_version,
                    raw_unit="ticks",
                    normalized_unit="ticks",
                    sampling_scope=sampling_scope,
                    completeness=completeness,
                ),
                wait_ticks=metric_from_number(
                    f"cycle.phase.{pname}.wait_ticks",
                    wt_t,
                    source=source,
                    tool_version=tool_version,
                    raw_unit="ticks",
                    normalized_unit="ticks",
                    sampling_scope=sampling_scope,
                    completeness=completeness,
                ),
                async_ticks=metric_from_number(
                    f"cycle.phase.{pname}.async_ticks",
                    a_t,
                    source=source,
                    tool_version=tool_version,
                    raw_unit="ticks",
                    normalized_unit="ticks",
                    sampling_scope=sampling_scope,
                    completeness=completeness,
                ),
                wait_share=wait_metric,
            )
        )

    total_work = sum(t.work_only_ticks for t in analysis.lanes)
    total_wait = sum(t.wait_ticks for t in analysis.lanes)
    denom = total_work + total_wait
    overall_wait = (
        metric_from_number(
            "cycle.overall_wait_share",
            total_wait / denom,
            source=source,
            tool_version=tool_version,
            raw_unit="ticks",
            normalized_unit="ratio",
            sampling_scope=sampling_scope,
            numerator=total_wait,
            denominator=denom,
            completeness=completeness,
        )
        if denom > 0
        else metric_unobserved(
            "cycle.overall_wait_share",
            source=source,
            tool_version=tool_version,
            raw_unit="ticks",
            normalized_unit="ratio",
            sampling_scope=sampling_scope,
            missing_reason="no_work_or_wait_ticks",
            completeness=completeness,
        )
    )
    overlap_metric = metric_from_number(
        "cycle.aic_aiv_work_overlap_ticks",
        analysis.aic_aiv_work_overlap_ticks,
        source=source,
        tool_version=tool_version,
        raw_unit="ticks",
        normalized_unit="ticks",
        sampling_scope=sampling_scope,
        completeness=completeness,
    )

    limitations: list[str] = []
    if ring.coverage_scope != "full_kernel_engines":
        limitations.append(f"partial_coverage_scope:{ring.coverage_scope}")
    if missing_lanes:
        limitations.append(f"missing_expected_lanes:{','.join(str(x) for x in missing_lanes)}")

    verdict: OpPipeVerdict = "attribution_unknown" if missing_lanes else "pass"
    status = "missing_expected_lanes" if missing_lanes else "parsed"
    error = f"missing expected lane(s): {', '.join(str(x) for x in missing_lanes)}" if missing_lanes else ""

    return CycleAnalysisResult(
        input_path=input_path,
        format_kind="mcr1_32b",
        verdict=verdict,
        status=status,
        error=error,
        tool_version=tool_version,
        sampling_scope=sampling_scope,
        completeness=completeness,
        truncation_verifiable=True,
        overflow_detected=False,
        rank=ring.rank,
        launch_id=ring.launch_id,
        cycle_hz=ring.cycle_hz,
        record_count=total_records,
        observed_lanes=observed_lanes,
        expected_lanes=decl_expected,
        missing_expected_lanes=missing_lanes,
        phases=tuple(phase_rows),
        aic_aiv_work_overlap_ticks=overlap_metric,
        overall_wait_share=overall_wait,
        hints=(),
        limitations=tuple(limitations),
    )


def _require_nonneg_number(value: object, label: str, *, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProfilerSchemaError(f"{label} must be a finite number, got {value!r}")
    num = float(value)
    if strictly_positive and num <= 0.0:
        raise ProfilerSchemaError(f"{label} must be strictly positive, got {num!r}")
    if not strictly_positive and num < 0.0:
        raise ProfilerSchemaError(f"{label} must be non-negative, got {num!r}")
    return num


def analyze_pipe_ablation_v2(source: Path | Mapping[str, object]) -> PipeAblationAnalysisResult:
    """Analyze 5-PIPE ablation measurements preserving signed ``delta_drop = T_full - T_drop``."""
    input_path = str(source) if isinstance(source, Path) else "<in-memory>"
    if isinstance(source, Path):
        raw = read_bounded_bytes(source, max_bytes=DEFAULT_MAX_JSON_BYTES)
        try:
            doc = load_json(raw, max_bytes=DEFAULT_MAX_JSON_BYTES)
        except CodecError as exc:
            raise ProfilerSchemaError(f"invalid ablation JSON in {source}: {exc.code}") from exc
    else:
        doc = source

    if not isinstance(doc, Mapping) or not isinstance(doc.get("samples"), list):
        raise ProfilerSchemaError("ablation payload must be a JSON object with a 'samples' list")

    tool_version = str(doc.get("tool_version") or "mindie-5pipe-ablation/2")
    raw_declared = doc.get("declared_ablatable_pipes")
    if raw_declared is not None:
        if not isinstance(raw_declared, list) or not all(isinstance(p, str) for p in raw_declared):
            raise ProfilerSchemaError("declared_ablatable_pipes must be a list of pipe names")
        declared_pipes = tuple(str(p).strip().lower() for p in raw_declared if str(p).strip())
    else:
        declared_pipes = ABLATION_PIPES

    by_pipe: dict[str, tuple[float, tuple[float, ...]]] = {}
    for idx, row in enumerate(doc["samples"]):
        if not isinstance(row, Mapping):
            raise ProfilerSchemaError(f"ablation samples[{idx}] must be a JSON object")
        raw_pipe = row.get("pipe")
        if not isinstance(raw_pipe, str) or not raw_pipe.strip():
            raise ProfilerSchemaError(f"ablation samples[{idx}] missing string field 'pipe'")
        norm_key = raw_pipe.strip().lower()
        if norm_key not in _ABLATION_ALIASES:
            raise ProfilerSchemaError(
                f"ablation samples[{idx}] has unsupported pipe {raw_pipe!r}; expected one of {sorted(_ABLATION_ALIASES)}"
            )
        canonical_pipe = _ABLATION_ALIASES[norm_key]
        if canonical_pipe in by_pipe:
            raise ProfilerSchemaError(f"duplicate ablation sample for pipe {canonical_pipe!r}")
        if "median_us" not in row:
            raise ProfilerSchemaError(f"ablation samples[{idx}] missing numeric field 'median_us'")
        median_us = _require_nonneg_number(
            row["median_us"],
            f"samples[{idx}].median_us",
            strictly_positive=(canonical_pipe == "baseline"),
        )
        series: tuple[float, ...] = ()
        if "samples_us" in row and row["samples_us"] is not None:
            raw_series = row["samples_us"]
            if not isinstance(raw_series, list) or not raw_series:
                raise ProfilerSchemaError(f"ablation samples[{idx}].samples_us must be a non-empty list")
            series = tuple(
                _require_nonneg_number(v, f"samples[{idx}].samples_us[{j}]")
                for j, v in enumerate(raw_series)
            )
            recomputed = float(statistics.median(series))
            if canonical_pipe == "baseline" and recomputed <= 0.0:
                raise ProfilerSchemaError("baseline median(samples_us) must be strictly positive")
            if not math.isclose(median_us, recomputed, rel_tol=MEDIAN_REL_TOL, abs_tol=MEDIAN_ABS_TOL):
                raise ProfilerSchemaError(
                    f"median_us ({median_us}) disagrees with median(samples_us) ({recomputed}) for pipe {canonical_pipe!r}"
                )
            median_us = recomputed
        by_pipe[canonical_pipe] = (median_us, series)

    if "baseline" not in by_pipe:
        raise ProfilerSchemaError("ablation samples must include a 'baseline' measurement")
    measured_pipes = tuple(pipe for pipe in ABLATION_PIPES if pipe in by_pipe)
    if not measured_pipes:
        raise ProfilerSchemaError("ablation samples must include at least one ablated pipe besides 'baseline'")

    active_cores = doc.get("active_cores")
    total_cores = doc.get("total_cores")
    if (active_cores is None) != (total_cores is None):
        raise ProfilerSchemaError("active_cores and total_cores must be provided together")
    if active_cores is not None and total_cores is not None and (
        type(active_cores) is not int
        or type(total_cores) is not int
        or total_cores <= 0
        or not 0 <= active_cores <= total_cores
    ):
        raise ProfilerSchemaError("invalid active_cores/total_cores bounds")

    l_star_us = _require_nonneg_number(doc["l_star_us"], "l_star_us", strictly_positive=True) if doc.get("l_star_us") is not None else None
    real_stride_ratio = (
        _require_nonneg_number(doc["real_stride_ratio"], "real_stride_ratio", strictly_positive=True)
        if doc.get("real_stride_ratio") is not None
        else None
    )
    barrier_count = doc.get("barrier_count")
    if barrier_count is not None and (type(barrier_count) is not int or barrier_count < 0):
        raise ProfilerSchemaError("barrier_count must be a non-negative integer")

    baseline_us, baseline_samples = by_pipe["baseline"]
    sampling_scope = "per_pipe_ablation"
    completeness: MetricCompleteness = "complete" if set(declared_pipes) <= set(measured_pipes) else "partial"

    baseline_metric = metric_from_number(
        "ablation.baseline_us",
        baseline_us,
        source="pipe_ablation",
        tool_version=tool_version,
        raw_unit="us",
        normalized_unit="us",
        sampling_scope=sampling_scope,
        completeness="complete",
    )

    deltas: list[AblationPipeDelta] = []
    hints: list[OpPipeHint] = []
    for pipe in measured_pipes:
        ablated_us, raw_samples = by_pipe[pipe]
        # CRITICAL: preserve signed delta_drop = T_full - T_drop (NEVER clamp negatives to zero!).
        signed_delta_us = baseline_us - ablated_us
        signed_share = signed_delta_us / baseline_us
        slower = signed_delta_us < 0.0
        hidden: bool | None = None if slower else (signed_share < HIDDEN_OVERLAP_SHARE_THRESHOLD)
        deltas.append(
            AblationPipeDelta(
                pipe=pipe,
                ablated_latency=metric_from_number(
                    f"ablation.{pipe}.ablated_us",
                    ablated_us,
                    source="pipe_ablation",
                    tool_version=tool_version,
                    raw_unit="us",
                    normalized_unit="us",
                    sampling_scope=sampling_scope,
                    completeness="complete",
                ),
                delta_drop=metric_from_number(
                    f"ablation.{pipe}.delta_drop_us",
                    signed_delta_us,
                    source="pipe_ablation",
                    tool_version=tool_version,
                    raw_unit="us",
                    normalized_unit="us",
                    sampling_scope=sampling_scope,
                    numerator=signed_delta_us,
                    denominator=baseline_us,
                    completeness="complete",
                ),
                signed_delta_share=metric_from_number(
                    f"ablation.{pipe}.signed_delta_share",
                    signed_share,
                    source="pipe_ablation",
                    tool_version=tool_version,
                    raw_unit="ratio",
                    normalized_unit="ratio",
                    sampling_scope=sampling_scope,
                    numerator=signed_delta_us,
                    denominator=baseline_us,
                    completeness="complete",
                ),
                slower_when_ablated=slower,
                hidden_by_overlap=hidden,
                raw_samples_us=raw_samples,
            )
        )
        if slower:
            hints.append(
                OpPipeHint(
                    code="NEGATIVE_ABLATION_DELTA",
                    severity="medium",
                    bottleneck_pipe=pipe,
                    summary=f"Ablating '{pipe}' increased latency (signed delta_drop={signed_delta_us:.2f}us < 0).",
                    evidence=(
                        f"baseline={baseline_us:.2f}us vs drop_{pipe}={ablated_us:.2f}us "
                        f"(delta_drop={signed_delta_us:.2f}us, share={signed_share * PERCENT_MULTIPLIER:.1f}%)."
                    ),
                    suggested_mutation=(
                        "Check for synchronization bubble shift, L2/L1 cache residency perturbation, "
                        "or compiler schedule change when dropping this pipe; do not clamp to zero."
                    ),
                )
            )

    non_ablatable = tuple(
        metric_not_applicable(
            f"ablation.{pipe}.delta_drop_us",
            source="pipe_ablation",
            tool_version=tool_version,
            raw_unit="us",
            normalized_unit="us",
            sampling_scope=sampling_scope,
            missing_reason=f"{pipe}_not_ablatable_by_5pipe_macros",
        )
        for pipe in NON_ABLATABLE_OBSERVED_PIPES
    )
    unobserved = tuple(
        metric_unobserved(
            f"ablation.{pipe}.delta_drop_us",
            source="pipe_ablation",
            tool_version=tool_version,
            raw_unit="us",
            normalized_unit="us",
            sampling_scope=sampling_scope,
            missing_reason="pipe_not_measured_in_ablation",
        )
        for pipe in ABLATION_PIPES
        if pipe not in by_pipe
    )

    sum_signed = sum(float(row.delta_drop.value or 0.0) for row in deltas)
    residual_us = baseline_us - sum_signed
    sum_signed_metric = metric_from_number(
        "ablation.sum_signed_delta_us",
        sum_signed,
        source="pipe_ablation",
        tool_version=tool_version,
        raw_unit="us",
        normalized_unit="us",
        sampling_scope=sampling_scope,
        completeness=completeness,
    )
    residual_metric = metric_from_number(
        "ablation.residual_unexplained_us",
        residual_us,
        source="pipe_ablation",
        tool_version=tool_version,
        raw_unit="us",
        normalized_unit="us",
        sampling_scope=sampling_scope,
        completeness=completeness,
    )

    positive_deltas = [row for row in deltas if float(row.delta_drop.value or 0.0) > 0.0]
    top_positive = max(positive_deltas, key=lambda r: float(r.delta_drop.value or 0.0)) if positive_deltas else None
    dominant_pipe = top_positive.pipe if top_positive is not None else "scalar_or_sync"

    by_delta = {row.pipe: row for row in deltas}
    pos_exposed_sum = sum(float(row.delta_drop.value or 0.0) for row in positive_deltas)
    significant_pipes = [
        row for row in positive_deltas if float(row.signed_delta_share.value or 0.0) >= SIGNIFICANT_PIPE_SHARE_THRESHOLD
    ]
    if pos_exposed_sum > SERIAL_EXPOSED_SUM_THRESHOLD * baseline_us and len(significant_pipes) >= 2:
        pipe_desc = ", ".join(
            f"{r.pipe}={float(r.signed_delta_share.value or 0.0) * PERCENT_MULTIPLIER:.1f}% ({float(r.delta_drop.value or 0.0):.2f}us)"
            for r in significant_pipes
        )
        hints.append(
            OpPipeHint(
                code="SERIAL_PIPE_NO_OVERLAP",
                severity="high",
                bottleneck_pipe=dominant_pipe,
                summary="Multiple hardware pipes appear exposed serially across single-pipe ablations.",
                evidence=f"positive marginal drops ({pipe_desc}) sum to {pos_exposed_sum:.2f}us vs baseline {baseline_us:.2f}us.",
                suggested_mutation=(
                    "Introduce ping-pong double buffering across MTE2/Cube/Fixpipe/Vec and replace coarse PIPE_ALL "
                    "barriers with fine-grained SetFlag/WaitFlag pairs; confirm true overlap with BIU or CycleRing."
                ),
            )
        )

    if active_cores is not None and total_cores is not None and active_cores < 0.5 * total_cores:
        hints.append(
            OpPipeHint(
                code="CORE_UNDERUTILIZATION_TRY_SPLIT_K",
                severity="high",
                bottleneck_pipe=dominant_pipe,
                summary="Fewer than half of available NPU cores are active.",
                evidence=f"active_cores={active_cores} / total_cores={total_cores}.",
                suggested_mutation="Enable Split-K or finer tile partitioning without exceeding L1/UB capacity.",
            )
        )

    if dominant_pipe == "mte2" and real_stride_ratio is not None and real_stride_ratio >= STRIDE_CONFLICT_RATIO_THRESHOLD:
        mte2 = by_delta["mte2"]
        hints.append(
            OpPipeHint(
                code="HBM_STRIDE_BANK_CONFLICT",
                severity="high",
                bottleneck_pipe="mte2",
                summary="MTE2 dominates runtime while strided HBM reads suffer bandwidth degradation.",
                evidence=(
                    f"mte2 delta_drop={float(mte2.delta_drop.value or 0.0):.2f}us "
                    f"with real_stride_ratio={real_stride_ratio:.2f}x."
                ),
                suggested_mutation="Coalesce GM->L1/UB bursts or pad power-of-two strides.",
            )
        )

    fixpipe = by_delta.get("fixpipe")
    if fixpipe is not None and float(fixpipe.signed_delta_share.value or 0.0) >= FIXPIPE_EXPOSED_SHARE_THRESHOLD:
        hints.append(
            OpPipeHint(
                code="FIXPIPE_L0C_BOTTLENECK",
                severity="high" if dominant_pipe == "fixpipe" else "medium",
                bottleneck_pipe="fixpipe",
                summary="Fixpipe L0C drain accounts for a large exposed share of kernel latency.",
                evidence=(
                    f"fixpipe delta_drop={float(fixpipe.delta_drop.value or 0.0):.2f}us "
                    f"({float(fixpipe.signed_delta_share.value or 0.0) * PERCENT_MULTIPLIER:.1f}% of baseline)."
                ),
                suggested_mutation="Fuse post-ops into Fixpipe epilogue and deepen K-loop accumulation.",
            )
        )

    unexplained_positive_residual = baseline_us - pos_exposed_sum
    if unexplained_positive_residual > UNACCOUNTED_RESIDUAL_SHARE_THRESHOLD * baseline_us:
        share = unexplained_positive_residual / baseline_us
        high_sev = (
            share > HIGH_UNACCOUNTED_SHARE_THRESHOLD
            or (barrier_count is not None and barrier_count > 0)
            or (l_star_us is not None and baseline_us > HEADROOM_HIGH_SEVERITY_RATIO * l_star_us)
        )
        hints.append(
            OpPipeHint(
                code="UNACCOUNTED_SCALAR_OR_SYNC_OVERHEAD",
                severity="high" if high_sev else "medium",
                bottleneck_pipe="scalar_or_sync" if dominant_pipe == "scalar_or_sync" else dominant_pipe,
                summary="More than 30% of baseline time is not exposed by single-pipe ablations.",
                evidence=(
                    f"residual={unexplained_positive_residual:.2f}us ({share * PERCENT_MULTIPLIER:.1f}% of baseline); "
                    "cannot be interpreted as overlap ratio without BIU or CycleRing timelines."
                ),
                suggested_mutation="Audit scalar loop/barrier overhead and verify overlap via BIU or CycleRing.",
            )
        )

    limitations = [
        "marginal_drops_are_non_additive: never sum delta_drop values or treat residual as overlap ratio; use BIU or CycleRing for true overlap",
        "mte1_is_not_ablatable_by_current_5pipe_macros",
    ]
    if unobserved:
        limitations.append(
            f"unmeasured_ablation_pipes:{','.join(m.name.split('.')[1] for m in unobserved)}"
        )

    return PipeAblationAnalysisResult(
        input_path=input_path,
        verdict="pass",
        status="parsed",
        error="",
        tool_version=tool_version,
        baseline_latency=baseline_metric,
        baseline_samples_us=baseline_samples,
        dominant_pipe=dominant_pipe,
        measured_pipes=measured_pipes,
        declared_ablatable_pipes=declared_pipes,
        pipes=tuple(deltas),
        non_ablatable_pipes=non_ablatable,
        unobserved_pipes=unobserved,
        sum_signed_delta_us=sum_signed_metric,
        residual_unexplained_us=residual_metric,
        overlap_derivable_from_ablation=False,
        hints=tuple(hints),
        limitations=tuple(limitations),
    )


def _normalize_expected_sku(raw_sku: str | None) -> str | None:
    if raw_sku is None:
        return None
    cleaned = raw_sku.strip()
    if not cleaned:
        return None
    if cleaned in CANONICAL_SKU_PROFILES:
        return cleaned
    alias_hit = CANONICAL_SKU_ALIASES.get(cleaned.lower())
    if alias_hit in CANONICAL_SKU_PROFILES:
        return alias_hit
    return cleaned


def _verify_npu_rep_provenance(
    *,
    hw_info: tuple[tuple[str, str], ...],
    report_sha256: str | None,
    prov: NpuRepProvenance | None,
    expected_run_id: str | None,
    expected_sku: str | None,
    expected_artifact_sha256: str | None,
    expected_binary_sha256: str | None,
) -> tuple[str | None, str | None, bool | None, str, str]:
    """Validate anti-stale provenance and return (product, detected_sku, verified, status, error)."""
    product, detected_sku = extract_hardware_product_and_sku(hw_info)
    norm_expected_sku = _normalize_expected_sku(expected_sku)
    norm_prov_sku = _normalize_expected_sku(prov.sku) if prov is not None else None

    any_check = (
        prov is not None
        or expected_run_id is not None
        or norm_expected_sku is not None
        or expected_artifact_sha256 is not None
        or expected_binary_sha256 is not None
    )
    if not any_check:
        return product, detected_sku, None, "", ""

    errors: list[str] = []
    status = "stale_or_mismatched_report"

    if prov is not None:
        if report_sha256 is not None and prov.report_sha256 is not None and prov.report_sha256 != report_sha256:
            status = "stale_or_tampered_report"
            errors.append(
                f"report_sha256 mismatch: artifact={report_sha256[:16]} != provenance={prov.report_sha256[:16]}"
            )
        if norm_prov_sku is not None and detected_sku is not None and norm_prov_sku != detected_sku:
            errors.append(
                f"sku mismatch: provenance sku={norm_prov_sku!r} != HardwareInfo sku={detected_sku!r}"
            )

    if expected_run_id is not None:
        exp_run = expected_run_id.strip()
        if prov is None or prov.run_id is None:
            errors.append(f"expected run_id={exp_run!r} cannot be verified: provenance sidecar missing run_id")
        elif prov.run_id != exp_run:
            errors.append(f"stale run_id mismatch: report run_id={prov.run_id!r} != expected={exp_run!r}")

    if expected_artifact_sha256 is not None:
        exp_art = expected_artifact_sha256.strip().lower()
        if prov is None or prov.artifact_sha256 is None:
            errors.append("expected artifact_sha256 cannot be verified: provenance sidecar missing artifact_sha256")
        elif prov.artifact_sha256 != exp_art:
            errors.append(
                f"stale artifact_sha256 mismatch: report={prov.artifact_sha256[:16]} != expected={exp_art[:16]}"
            )

    if expected_binary_sha256 is not None:
        exp_bin = expected_binary_sha256.strip().lower()
        if prov is None or prov.binary_sha256 is None:
            errors.append("expected binary_sha256 cannot be verified: provenance sidecar missing binary_sha256")
        elif prov.binary_sha256 != exp_bin:
            errors.append(
                f"stale binary_sha256 mismatch: report={prov.binary_sha256[:16]} != expected={exp_bin[:16]}"
            )

    if norm_expected_sku is not None:
        observed_skus = [s for s in (detected_sku, norm_prov_sku) if s is not None]
        if not observed_skus:
            errors.append(
                f"expected sku={norm_expected_sku!r} cannot be verified: neither HardwareInfo nor provenance records SKU"
            )
        else:
            for obs in observed_skus:
                if obs != norm_expected_sku:
                    errors.append(f"sku mismatch: observed={obs!r} != expected={norm_expected_sku!r}")

    if errors:
        return product, detected_sku, False, status, "; ".join(errors)
    return product, detected_sku, True, "", ""


def analyze_npu_rep(
    path: Path,
    *,
    timeout_s: float = DEFAULT_UNPACK_TIMEOUT_S,
    expected_run_id: str | None = None,
    expected_sku: str | None = None,
    expected_artifact_sha256: str | None = None,
    expected_binary_sha256: str | None = None,
    provenance_path: Path | None = None,
) -> NpuRepAnalysisResult:
    """Analyze a ``.npu-rep`` archive (unpacking into an isolated temp dir) or an unpacked directory.

    Fails closed on stale/mismatched ``run_id``, SKU, ``artifact_sha256``, ``binary_sha256``,
    or tampered ``report_sha256`` so an old report is NEVER cross-used for a new binary.
    """
    prov: NpuRepProvenance | None = None
    candidate_prov_path = provenance_path if provenance_path is not None else provenance_sidecar_path(path)
    if provenance_path is not None or candidate_prov_path.is_file():
        try:
            prov = read_npu_compute_provenance(candidate_prov_path)
        except (FileNotFoundError, ProfilerError) as exc:
            return NpuRepAnalysisResult(
                input_path=str(path),
                unpacked_dir=str(path) if path.is_dir() else None,
                verdict="fail",
                status="invalid_provenance",
                error=f"failed reading npu-compute provenance {candidate_prov_path}: {exc}",
                tool_version="npu-compute",
                hardware_info=(),
                sub_results=(),
                limitations=(f"invalid_provenance:{exc}",),
                provenance=None,
                provenance_verified=False,
            )

    if path.is_dir():
        try:
            hw_info, sub_results, lims = read_npu_rep_unpacked_dir(
                path,
                tool_version=prov.tool_version if prov is not None else "npu-compute/unpacked",
            )
        except (FileNotFoundError, ProfilerError) as exc:
            return NpuRepAnalysisResult(
                input_path=str(path),
                unpacked_dir=str(path),
                verdict="fail",
                status="invalid_npu_rep",
                error=str(exc),
                tool_version=prov.tool_version if prov is not None else "npu-compute/unpacked",
                hardware_info=(),
                sub_results=(),
                limitations=(str(exc),),
                provenance=prov,
                provenance_verified=False if prov is not None else None,
            )
        detected_ver = next(
            (v for k, v in hw_info if k.lower() in {"tool_version", "cann_version", "version"}),
            prov.tool_version if prov is not None else "npu-compute/unpacked",
        )
        product, detected_sku, prov_ok, fail_status, fail_error = _verify_npu_rep_provenance(
            hw_info=hw_info,
            report_sha256=None,
            prov=prov,
            expected_run_id=expected_run_id,
            expected_sku=expected_sku,
            expected_artifact_sha256=expected_artifact_sha256,
            expected_binary_sha256=expected_binary_sha256,
        )
        if prov_ok is False:
            return NpuRepAnalysisResult(
                input_path=str(path),
                unpacked_dir=str(path),
                verdict="fail",
                status=fail_status,
                error=fail_error,
                tool_version=detected_ver,
                hardware_info=hw_info,
                sub_results=(),
                limitations=(*lims, fail_error),
                product=product,
                detected_sku=detected_sku,
                report_sha256=None,
                provenance=prov,
                provenance_verified=False,
            )
        return NpuRepAnalysisResult(
            input_path=str(path),
            unpacked_dir=str(path),
            verdict="pass",
            status="parsed",
            error="",
            tool_version=detected_ver,
            hardware_info=hw_info,
            sub_results=sub_results,
            limitations=(*lims, "sub_results_kept_isolated_never_concatenated"),
            product=product,
            detected_sku=detected_sku,
            report_sha256=None,
            provenance=prov,
            provenance_verified=prov_ok,
        )

    if not path.is_file():
        return NpuRepAnalysisResult(
            input_path=str(path),
            unpacked_dir=None,
            verdict="fail",
            status="missing_npu_rep",
            error=f".npu-rep artifact not found: {path}",
            tool_version="npu-compute",
            hardware_info=(),
            sub_results=(),
            limitations=(f"missing file: {path}",),
            provenance=prov,
            provenance_verified=False if prov is not None else None,
        )

    try:
        actual_report_sha256 = compute_file_sha256(path)
    except (FileNotFoundError, ProfilerError) as exc:
        return NpuRepAnalysisResult(
            input_path=str(path),
            unpacked_dir=None,
            verdict="fail",
            status="unreadable_npu_rep",
            error=str(exc),
            tool_version="npu-compute",
            hardware_info=(),
            sub_results=(),
            limitations=(str(exc),),
            provenance=prov,
            provenance_verified=False if prov is not None else None,
        )

    # Fast fail-closed before invoking npu-compute unpack if sidecar/provenance already detects
    # tamper or stale run_id / binary_sha256 / artifact_sha256 / known SKU mismatch.
    pre_expected_sku = expected_sku if (prov is not None and prov.sku is not None) else None
    pre_prod, pre_sku, pre_ok, pre_status, pre_err = _verify_npu_rep_provenance(
        hw_info=(),
        report_sha256=actual_report_sha256,
        prov=prov,
        expected_run_id=expected_run_id,
        expected_sku=pre_expected_sku,
        expected_artifact_sha256=expected_artifact_sha256,
        expected_binary_sha256=expected_binary_sha256,
    )
    if pre_ok is False:
        return NpuRepAnalysisResult(
            input_path=str(path),
            unpacked_dir=None,
            verdict="fail",
            status=pre_status,
            error=pre_err,
            tool_version=prov.tool_version if prov is not None else "npu-compute",
            hardware_info=(),
            sub_results=(),
            limitations=(pre_err,),
            product=prov.product if prov is not None else pre_prod,
            detected_sku=_normalize_expected_sku(prov.sku) if prov is not None else pre_sku,
            report_sha256=actual_report_sha256,
            provenance=prov,
            provenance_verified=False,
        )

    with tempfile.TemporaryDirectory(prefix="mindie-npu-rep-unpack-") as tmp_dir:
        try:
            unpacked_path, tool_ver = unpack_npu_rep_archive(path, Path(tmp_dir), timeout_s=timeout_s)
            effective_ver = (
                prov.tool_version
                if prov is not None and tool_ver in {"npu-compute/unknown", "npu-compute"}
                else tool_ver
            )
            hw_info, sub_results, lims = read_npu_rep_unpacked_dir(unpacked_path, tool_version=effective_ver)
        except ProfilerUsageError as exc:
            is_unavail = "tool_unavailable" in str(exc)
            return NpuRepAnalysisResult(
                input_path=str(path),
                unpacked_dir=None,
                verdict="tool_unavailable" if is_unavail else "fail",
                status="tool_unavailable" if is_unavail else "usage_error",
                error=str(exc),
                tool_version="npu-compute",
                hardware_info=(),
                sub_results=(),
                limitations=(str(exc),),
                report_sha256=actual_report_sha256,
                provenance=prov,
                provenance_verified=None,
            )
        except ProfilerError as exc:
            return NpuRepAnalysisResult(
                input_path=str(path),
                unpacked_dir=None,
                verdict="fail",
                status="unpack_or_parse_failed",
                error=str(exc),
                tool_version="npu-compute",
                hardware_info=(),
                sub_results=(),
                limitations=(str(exc),),
                report_sha256=actual_report_sha256,
                provenance=prov,
                provenance_verified=None,
            )
        detected_ver = next(
            (v for k, v in hw_info if k.lower() in {"tool_version", "cann_version", "version"}),
            effective_ver,
        )
        product, detected_sku, prov_ok, fail_status, fail_error = _verify_npu_rep_provenance(
            hw_info=hw_info,
            report_sha256=actual_report_sha256,
            prov=prov,
            expected_run_id=expected_run_id,
            expected_sku=expected_sku,
            expected_artifact_sha256=expected_artifact_sha256,
            expected_binary_sha256=expected_binary_sha256,
        )
        if prov_ok is False:
            return NpuRepAnalysisResult(
                input_path=str(path),
                unpacked_dir=str(unpacked_path),
                verdict="fail",
                status=fail_status,
                error=fail_error,
                tool_version=detected_ver,
                hardware_info=hw_info,
                sub_results=(),
                limitations=(*lims, fail_error),
                product=product,
                detected_sku=detected_sku,
                report_sha256=actual_report_sha256,
                provenance=prov,
                provenance_verified=False,
            )
        return NpuRepAnalysisResult(
            input_path=str(path),
            unpacked_dir=str(unpacked_path),
            verdict="pass",
            status="parsed",
            error="",
            tool_version=detected_ver,
            hardware_info=hw_info,
            sub_results=sub_results,
            limitations=(*lims, "sub_results_kept_isolated_never_concatenated"),
            product=product,
            detected_sku=detected_sku,
            report_sha256=actual_report_sha256,
            provenance=prov,
            provenance_verified=prov_ok,
        )


def parse_expected_cycle_lanes(specs: Sequence[str]) -> tuple[int, ...]:
    """Parse integer cycle-ring lane IDs for ``--expected-lane`` on ``--cycle-ring``."""
    lanes: list[int] = []
    for raw in specs:
        text = raw.strip()
        try:
            lane = int(text)
        except ValueError as exc:
            raise ProfilerUsageError(f"invalid cycle --expected-lane {raw!r}; expected non-negative integer lane ID") from exc
        if lane < 0:
            raise ProfilerUsageError(f"invalid cycle --expected-lane {raw!r}; lane ID must be >= 0")
        lanes.append(lane)
    if len(set(lanes)) != len(lanes):
        raise ProfilerUsageError("duplicate --expected-lane values")
    return tuple(lanes)
