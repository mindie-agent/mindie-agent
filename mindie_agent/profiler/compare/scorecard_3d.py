# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Duration, BlockNum, and PMU parity for calibration and holdout evidence."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Literal, cast

from mindie_agent.contracts.reconciliation import (
    ReconciliationReport,
    Scorecard3DReport,
    ScorecardFamilyRow,
)

L_STAR_BREACH_RATIO = 1.05
BLOCK_NUM_CLOSE_TOLERANCE = 0.10
P50_QUANTILE = 0.50
P90_QUANTILE = 0.90
DEFAULT_TOP_FAMILIES = 20
DEFAULT_L2_SAMPLE_LIMIT = 8
PERCENT_SCALE = 100.0
US_PER_MS = 1000.0
DENOM_FLOOR_US = 1e-9
MIN_FAMILY_COLUMN_WIDTH = 22

_Row = Mapping[str, object]
_ModeComparison = Literal["piecewise_vs_full", "eager_vs_full"]
_PMU_BUCKETS = {
    bound: frozenset(pipes)
    for bounds, pipes in (
        ("hbm dram l2 mte2 memory kv_read weight_read", ("aic_mte2", "aiv_mte2", "aiv_mte3")),
        ("aic cube mac compute mmad", ("aic_mac", "aic_mte1", "aic_fixpipe")),
        ("fixpipe aic_fixpipe", ("aic_fixpipe",)),
        ("aiv vector vec sfu alu reduce", ("aiv_vec", "aiv_scalar")),
        ("launch prologue sync barrier floor", ("launch_or_prologue", "low_util_or_sync")),
        ("link comm hccl aicpu", ("comm_or_aicpu",)),
    )
    for bound in bounds.split()
}
_HCOM_SUFFIX = re.compile(r"_{1,2}\d+_\d+_\d+$")
_FLOAT_TEXT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_SKU_MARKERS = (("A5", ("950", "A5")), ("A3", ("9362", "9382", "A3")), ("A2", ("910B", "A2")))


@dataclass(frozen=True, slots=True)
class ScorecardSample:
    pred_us: float
    obs_us: float
    pred_l_star_us: float | None = None
    pred_block_num: int | None = None
    obs_block_num: int | None = None
    pred_bound_type: str | None = None
    obs_dominant_pipe: str | None = None
    pipe_bottleneck_match: bool | None = None


@dataclass(frozen=True, slots=True)
class L1ScorecardSummary:
    family: str
    truth_rows_total: int
    matched_truth_rows: int
    unmatched_preds: int
    calib_train: ScorecardFamilyRow
    holdout_val: ScorecardFamilyRow
    holdout_unseen_shape_strict: ScorecardFamilyRow


@dataclass(frozen=True, slots=True)
class L2SubgraphSample:
    subgraph_kind: str
    layer_type: str
    sku: str
    mode: str
    model_key: str
    quant: str
    kv_dtype: str
    split: str
    reps: int
    n_kernels: int
    n_streams: int
    n_comm: int
    wall_span_us: float
    busy_union_us: float
    busy_ratio: float
    compute_busy_us: float
    comm_busy_us: float
    overlap_saved_us: float
    max_gap_us: float
    freq_mhz: float
    bundle: str
    op_seq: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class L2SubgraphSummary:
    total_records: int
    filtered_records: int
    by_subgraph_kind: tuple[tuple[str, int], ...]
    by_layer_type: tuple[tuple[str, int], ...]
    by_sku: tuple[tuple[str, int], ...]
    by_split: tuple[tuple[str, int], ...]
    samples: tuple[L2SubgraphSample, ...]


@dataclass(frozen=True, slots=True)
class L3ModeComparisonRow:
    sku: str
    comparison: _ModeComparison
    sample_count: int
    median_delta_wall_us: float
    median_delta_gap_us: float
    median_delta_comm_skew_us: float
    median_delta_overhead_unit_us: float
    median_compute_busy_ratio: float


@dataclass(frozen=True, slots=True)
class L3ModePairSummary:
    total_groups: int
    by_mode_combo: tuple[tuple[str, int], ...]
    tokens_exact_match_counts: tuple[tuple[bool, int], ...]
    piecewise_vs_full: tuple[L3ModeComparisonRow, ...]
    eager_vs_full: tuple[L3ModeComparisonRow, ...]


def map_pred_bound_to_pmu_bucket(pred_bound: str) -> frozenset[str]:
    """Return the observed pipes compatible with a predicted bottleneck."""
    bound = pred_bound.strip().lower()
    return _PMU_BUCKETS.get(bound) or (frozenset({bound}) if bound else frozenset())


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    last = len(ordered) - 1
    return ordered[min(last, max(0, int(q * last)))]


def _percentage(count: int, total: int) -> float | None:
    return round(PERCENT_SCALE * count / total, 1) if total else None


def score_samples(
    samples: Sequence[ScorecardSample], label: str, *, include_total_obs_ms: bool = True,
) -> ScorecardFamilyRow:
    """Score valid durations and compare BlockNum and PMU where both sides have evidence."""
    apes: list[float] = []
    tot_obs = tot_abs_err = tot_sgn_err = 0.0
    breaches = bn_total = bn_exact = bn_close = pipe_total = pipe_match = 0
    for sample in samples:
        pred, obs = sample.pred_us, sample.obs_us
        if isinstance(pred, bool) or not isfinite(pred) or not _positive_duration(obs):
            continue
        err = pred - obs
        apes.append(abs(err) / obs * PERCENT_SCALE)
        tot_obs += obs
        tot_abs_err += abs(err)
        tot_sgn_err += err

        l_star = sample.pred_l_star_us
        breaches += (
            l_star is not None and not isinstance(l_star, bool) and isfinite(l_star) and l_star > obs * L_STAR_BREACH_RATIO
        )
        pred_block, obs_block = sample.pred_block_num, sample.obs_block_num
        if (
            pred_block is not None and not isinstance(pred_block, bool)
            and obs_block is not None and not isinstance(obs_block, bool) and obs_block > 0
        ):
            bn_total += 1
            bn_exact += pred_block == obs_block
            bn_close += abs(pred_block - obs_block) / obs_block <= BLOCK_NUM_CLOSE_TOLERANCE
        bound = (sample.pred_bound_type or "").strip()
        obs_pipe = sample.obs_dominant_pipe
        if sample.pipe_bottleneck_match is not None:
            pipe_total += 1
            pipe_match += sample.pipe_bottleneck_match
        elif bound and _real_pipe(obs_pipe):
            pipe_total += 1
            pipe_match += obs_pipe in map_pred_bound_to_pmu_bucket(bound)

    if not apes:
        return ScorecardFamilyRow(label=label, sample_count=0)
    w_abs = PERCENT_SCALE * tot_abs_err / max(DENOM_FLOOR_US, tot_obs)
    w_sgn = PERCENT_SCALE * tot_sgn_err / max(DENOM_FLOOR_US, tot_obs)
    return ScorecardFamilyRow(
        label=label, sample_count=len(apes),
        total_obs_ms=round(tot_obs / US_PER_MS, 1) if include_total_obs_ms else 0.0,
        p50_ape_pct=round(_quantile(apes, P50_QUANTILE), 2), p90_ape_pct=round(_quantile(apes, P90_QUANTILE), 2),
        weighted_abs_err_pct=round(w_abs, 2), weighted_signed_err_pct=round(w_sgn, 2),
        plus_minus_cancel_pct=round(w_abs - abs(w_sgn), 2), l_star_gt_obs_breaches=breaches,
        block_num_exact_pct=_percentage(bn_exact, bn_total), block_num_within10_pct=_percentage(bn_close, bn_total),
        pipe_bottleneck_match_pct=_percentage(pipe_match, pipe_total),
    )


def _real_pipe(pipe: str | None) -> bool:
    return bool(pipe and pipe != "no_pmu")


def _positive_duration(value: float | None) -> bool:
    return value is not None and not isinstance(value, bool) and isfinite(value) and value > 0


def _family_report(
    families: Mapping[str, list[ScorecardSample]], top_k: int | None,
    real_pmu_ops: int, prior_fallback_ops: int, source_label: str,
) -> Scorecard3DReport:
    if top_k is not None and (type(top_k) is not int or top_k < 0):
        raise ValueError("top_k_must_be_non_negative_int")
    ordered = sorted(families.items(), key=lambda item: sum(sample.obs_us for sample in item[1]), reverse=True)
    return Scorecard3DReport(
        families=tuple(score_samples(samples, family) for family, samples in ordered[:top_k]),
        real_pmu_ops=real_pmu_ops, prior_fallback_ops=prior_fallback_ops, source_label=source_label,
    )


def score_reconciliation_reports(
    reports: Sequence[ReconciliationReport], *, top_k: int | None = DEFAULT_TOP_FAMILIES, source_label: str = "",
) -> Scorecard3DReport:
    """Score matched operators from typed reconciliation reports."""
    families: dict[str, list[ScorecardSample]] = defaultdict(list)
    real_pmu_ops = 0
    for report in reports:
        for op in report.layer1_ops:
            pred, obs = op.pred_duration_us, op.obs_duration_us
            if op.match_status != "matched" or pred is None or obs is None:
                continue
            if not (_positive_duration(pred) and _positive_duration(obs)):
                continue
            pipe = op.obs_dominant_pipe if _real_pipe(op.obs_dominant_pipe) else None
            real_pmu_ops += pipe is not None
            families[op.family or "unknown"].append(ScorecardSample(
                pred, obs, op.pred_l_star_us, op.pred_block_num, op.obs_block_num, op.pred_bound_type, pipe,
                pipe_bottleneck_match=op.pipe_bottleneck_match,
            ))
    return _family_report(families, top_k, real_pmu_ops, 0, source_label)


def _row(value: object) -> _Row:
    if not isinstance(value, Mapping):
        raise TypeError("expected a JSON object")
    return cast(_Row, value)


def _items(value: object) -> Sequence[object]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return value
    raise TypeError("expected a JSON array")


def _number(value: object) -> float | None:
    match value:
        case bool():
            return None
        case int() | float():
            parsed = float(value)
        case str():
            stripped = value.strip()
            if not _FLOAT_TEXT.fullmatch(stripped):
                return None
            parsed = float(stripped)
        case _:
            return None
    return parsed if isfinite(parsed) else None


def _block_num(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    parsed = _number(value)
    return int(parsed) if parsed is not None and parsed.is_integer() else None


def _text(value: object) -> str:
    return str(value or "")


def _sku_bucket(sku: str) -> str:
    sku = sku.upper()
    return next((bucket for bucket, markers in _SKU_MARKERS if any(m in sku for m in markers)), "OTHER")


def _kernel_key(name: str) -> str:
    if name.startswith("hcom_"):
        return _HCOM_SUFFIX.sub("", name).rstrip("_") or name
    return name


def _modal_priors(truth_dir: Path) -> dict[tuple[str, str], tuple[str, int]]:
    l1_dir = truth_dir / "l1_by_family"
    if not l1_dir.is_dir():
        raise FileNotFoundError(f"missing_l1_truth_dir:{l1_dir}")
    by_pipe: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    by_bn: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    for path in sorted(l1_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = _row(json.loads(line))
                n_obs = _block_num(row.get("n_obs", 1))
                if n_obs is None or n_obs <= 0:
                    continue
                key = (_sku_bucket(_text(row["sku"])), _text(row["nm"]))
                pipe = _text(row["obs_dominant_pipe"])
                bn = _block_num(row["bn"]) or 0
                by_pipe[key][pipe] += n_obs
                by_bn[key][bn] += n_obs
    return {key: (counter.most_common(1)[0][0], by_bn[key].most_common(1)[0][0]) for key, counter in by_pipe.items()}


def score_rescore_payload(
    payload: Mapping[str, object], *, truth_dir: Path | None = None,
    top_k: int | None = DEFAULT_TOP_FAMILIES, source_label: str = "",
) -> Scorecard3DReport:
    """Score rescore JSON and apply an explicit truth prior to legacy rows with no pipe."""
    families: dict[str, list[ScorecardSample]] = defaultdict(list)
    priors = None
    real_pmu_ops = prior_fallback_ops = 0
    for observation in _items(payload.get("device_observations")):
        report_value = _row(observation).get("report")
        if report_value is None:
            continue
        report = _row(report_value)
        sku = _sku_bucket(_text(report.get("sku_id")))
        for value in _items(report.get("layer1_ops")):
            op = _row(value)
            if op.get("match_status") != "matched":
                continue
            pred, obs = _number(op.get("pred_duration_us")), _number(op.get("obs_duration_us"))
            if pred is None or obs is None or not (_positive_duration(pred) and _positive_duration(obs)):
                continue
            pipe = _text(op.get("obs_dominant_pipe"))
            obs_block_num = _block_num(op.get("obs_block_num"))
            real_pmu_ops += _real_pipe(pipe)
            if not pipe and truth_dir is not None:
                prior_fallback_ops += 1
                if priors is None:
                    priors = _modal_priors(truth_dir)
                pipe, prior_bn = priors.get((sku, _kernel_key(_text(op.get("obs_kernel_name")))), ("no_pmu", 0))
                if obs_block_num is None and prior_bn > 0:
                    obs_block_num = prior_bn
            families[_text(op.get("family")) or "unknown"].append(ScorecardSample(
                pred_us=pred, obs_us=obs, pred_l_star_us=_number(op.get("pred_l_star_us")),
                pred_block_num=_block_num(op.get("pred_block_num")), obs_block_num=obs_block_num,
                pred_bound_type=_text(op.get("pred_bound_type")) or None,
                obs_dominant_pipe=pipe if _real_pipe(pipe) else None,
            ))
    return _family_report(families, top_k, real_pmu_ops, prior_fallback_ops, source_label)


def _l1_shape_sig(row: _Row) -> tuple[str, ...]:
    return (
        str(row.get("sku", "")), str(row.get("nm", "")), str(row.get("ish", "")),
        str(row.get("idt", "")), str(row.get("ifm", "")), str(row.get("op_state", "static")),
    )


def _l1_composite_key(row: _Row) -> tuple[object, ...]:
    extra_ctx = row.get("extra_ctx", "")
    return (
        row.get("sku", ""), row.get("nm", ""), row.get("ish", ""), row.get("idt", ""), row.get("ifm", ""),
        row.get("op_state", "static"), row.get("is_graph"), row.get("bn"), row.get("mbn"),
        json.dumps(extra_ctx, sort_keys=True) if isinstance(extra_ctx, Mapping) else str(extra_ctx),
        row.get("split", ""),
    )


def score_l1_truth(
    truth_rows: Sequence[Mapping[str, object]], pred_rows: Sequence[Mapping[str, object]], *,
    family: str, freq_normalized: bool = False,
) -> L1ScorecardSummary:
    """Join L1 predictions to truth and score training and strictly unseen holdout shapes."""
    if freq_normalized:
        raise ValueError("freq_normalized_disabled_physical_distortion")
    train = "calib_train"
    holdout = "holdout_val"
    unseen = "holdout_unseen_shape_strict"
    truth_by_full = {_l1_composite_key(row): row for row in truth_rows}
    truth_by_shape: defaultdict[tuple[str, ...], list[_Row]] = defaultdict(list)
    for row in truth_rows:
        truth_by_shape[_l1_shape_sig(row)].append(row)
    train_shapes = {_l1_shape_sig(row) for row in truth_rows if row.get("split") != holdout}
    train_recs: list[ScorecardSample] = []
    val_recs: list[ScorecardSample] = []
    unseen_val_recs: list[ScorecardSample] = []
    matched_truth_rows = unmatched_preds = 0
    for pred in pred_rows:
        full_key = _l1_composite_key(pred)
        targets = [truth_by_full[full_key]] if full_key in truth_by_full else truth_by_shape.get(_l1_shape_sig(pred), [])
        if not targets:
            unmatched_preds += 1
            continue
        pred_us = _number(pred.get("pred_duration_us"))
        if pred_us is None:
            continue
        for truth in targets:
            obs_us = _number(truth.get("dur_p50_us"))
            if obs_us is None or obs_us <= 0:
                continue
            matched_truth_rows += 1
            sample = ScorecardSample(
                pred_us=pred_us, obs_us=obs_us, pred_l_star_us=_number(pred.get("pred_l_star_us")),
                pred_block_num=_block_num(pred.get("pred_block_num")), obs_block_num=_block_num(truth.get("bn")),
                pred_bound_type=_text(pred.get("pred_bound_type")) or None,
                obs_dominant_pipe=_text(truth.get("obs_dominant_pipe")) or None,
            )
            if truth.get("split") == holdout:
                val_recs.append(sample)
                if _l1_shape_sig(truth) not in train_shapes:
                    unseen_val_recs.append(sample)
            else:
                train_recs.append(sample)
    return L1ScorecardSummary(
        family, len(truth_rows), matched_truth_rows, unmatched_preds,
        score_samples(train_recs, train, include_total_obs_ms=False),
        score_samples(val_recs, holdout, include_total_obs_ms=False),
        score_samples(unseen_val_recs, unseen, include_total_obs_ms=False),
    )


def _l2_sample(row: _Row) -> L2SubgraphSample:
    busy_union = _number(row.get("busy_union_us")) or 0.0
    compute_busy = _number(row.get("compute_busy_us"))
    return L2SubgraphSample(
        subgraph_kind=_text(row.get("subgraph_kind")), layer_type=_text(row.get("layer_type")),
        sku=_text(row.get("sku")), mode=_text(row.get("mode")), model_key=_text(row.get("model_key")),
        quant=_text(row.get("quant")), kv_dtype=_text(row.get("kv_dtype")), split=_text(row.get("split")),
        reps=_block_num(row.get("reps")) or 0, n_kernels=_block_num(row.get("n_kernels")) or 0,
        n_streams=_block_num(row.get("n_streams")) or 0, n_comm=_block_num(row.get("n_comm")) or 0,
        wall_span_us=_number(row.get("wall_span_us")) or 0.0, busy_union_us=busy_union,
        busy_ratio=_number(row.get("busy_ratio")) or 0.0,
        compute_busy_us=busy_union if compute_busy is None else compute_busy,
        comm_busy_us=_number(row.get("comm_busy_us")) or 0.0,
        overlap_saved_us=_number(row.get("overlap_saved_us")) or 0.0, max_gap_us=_number(row.get("max_gap_us")) or 0.0,
        freq_mhz=_number(row.get("freq_mhz")) or 0.0, bundle=_text(row.get("bundle")),
        op_seq=tuple(str(op) for op in _items(row.get("op_seq"))),
    )


def summarize_l2_subgraphs(
    rows: Sequence[Mapping[str, object]], *, kind: str = "", sku: str = "", model: str = "",
    sample_limit: int = DEFAULT_L2_SAMPLE_LIMIT,
) -> L2SubgraphSummary:
    """Count all semantic subgraphs and select diverse samples from the filtered rows."""
    if type(sample_limit) is not int or sample_limit < 0:
        raise ValueError("sample_limit_must_be_non_negative_int")
    sku, model = sku.lower(), model.lower()
    filtered = [
        row for row in rows
        if (not kind or _text(row.get("subgraph_kind")) == kind)
        and (not sku or sku in _text(row.get("sku")).lower())
        and (not model or model in _text(row.get("model_key")).lower())
    ]
    ordered = sorted(filtered, key=lambda row: (
        -(_block_num(row.get("reps")) or 0), _text(row.get("model_key")), _text(row.get("layer_type")),
    ))
    samples: list[L2SubgraphSample] = []
    seen: set[tuple[str, ...]] = set()
    for row in ordered:
        if len(samples) >= sample_limit:
            break
        key = tuple(_text(row.get(field)) for field in ("sku", "model_key", "layer_type", "subgraph_kind"))
        if key not in seen:
            seen.add(key)
            samples.append(_l2_sample(row))
    return L2SubgraphSummary(
        len(rows), len(filtered),
        tuple(Counter(_text(row.get("subgraph_kind")) for row in rows).most_common()),
        tuple(Counter(_text(row.get("layer_type")) for row in rows).most_common()),
        tuple(Counter(_text(row.get("sku")) for row in rows).most_common()),
        tuple(Counter(_text(row.get("split")) for row in rows).most_common()),
        tuple(samples),
    )


def _l3_comparisons(rows: Sequence[_Row], comparison: _ModeComparison) -> tuple[L3ModeComparisonRow, ...]:
    mode, unit = ("pw", "layer") if comparison == "piecewise_vs_full" else ("eager", "kernel")
    delta = f"{mode}_minus_full"
    gap_key = f"{delta}_host_bubble_us"
    fields = (
        (f"{delta}_step_wall_us", ""), (gap_key, ""), (f"{delta}_comm_skew_us", ""),
        (f"{delta}_overhead_per_{unit}_us", f"{delta}_bubble_per_{unit}_us"),
        (f"{mode}_over_full_compute_busy_ratio", f"{mode}_over_full_npu_busy_ratio"),
    )
    grouped: dict[str, list[_Row]] = defaultdict(list)
    for row in rows:
        if _number(row.get(gap_key)) is None:
            continue
        mode_group = row.get("mode_group")
        group_sku = mode_group.split("/")[1] if isinstance(mode_group, str) and "/" in mode_group else ""
        grouped[group_sku or _text(row.get("sku"))].append(row)

    def metric(pair: _Row, key: str, fallback: str) -> float:
        value = _number(pair.get(key))
        if value is None and fallback:
            value = _number(pair.get(fallback))
        return value if value is not None else 0.0

    summaries = []
    for sku, pairs in sorted(grouped.items()):
        wall, gap, comm, overhead, busy = (
            median(metric(pair, key, fallback) for pair in pairs) for key, fallback in fields
        )
        summaries.append(L3ModeComparisonRow(sku, comparison, len(pairs), wall, gap, comm, overhead, busy))
    return tuple(summaries)


def summarize_l3_mode_pairs(rows: Sequence[Mapping[str, object]]) -> L3ModePairSummary:
    """Summarize capture-mode groups and their per-SKU paired deltas."""
    combos: Counter[str] = Counter()
    for row in rows:
        if "modes" in row:
            combo = "+".join(str(mode) for mode in _items(row["modes"]))
        else:
            combo = _text(row.get("mode_combo"))
        combos[combo] += 1
    return L3ModePairSummary(
        len(rows), tuple(combos.most_common()),
        tuple(Counter(bool(row.get("tokens_exact_match")) for row in rows).most_common()),
        _l3_comparisons(rows, "piecewise_vs_full"), _l3_comparisons(rows, "eager_vs_full"),
    )


def format_scorecard_table(report: Scorecard3DReport) -> str:
    """Render the referee-style family table as ASCII text."""
    def metric(value: float | None, spec: str) -> str:
        return format(value, spec) if value is not None else "-"

    width = max(MIN_FAMILY_COLUMN_WIDTH, max((len(row.label) for row in report.families), default=0))
    layout = "{:<{width}} {:>9} {:>7} {:>7} {:>8} {:>8} {:>8} {:>7} {:>7}"
    lines = [layout.format(
        "family", "obs_ms", "n", "P50%", "w_abs%", "w_sgn%", "cancel%", "L*>Obs", "7pipe%", width=width,
    )]
    for row in report.families:
        lines.append(layout.format(
            row.label, f"{row.total_obs_ms:.1f}", row.sample_count, metric(row.p50_ape_pct, ".2f"),
            metric(row.weighted_abs_err_pct, ".2f"), metric(row.weighted_signed_err_pct, "+.2f"),
            metric(row.plus_minus_cancel_pct, ".2f"), row.l_star_gt_obs_breaches,
            metric(row.pipe_bottleneck_match_pct, ".1f"), width=width,
        ))
    return "\n".join(lines)
